"""Run DAAAM's real 2D segmentation/tracking; reject missing poses before 3D.

This is an input/frontend probe, not a complete DAAAM mapping or DAM-caption run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import torch


def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--daaam-root', type=Path, default=Path('/home/jialianzheng/DAAAM'))
    parser.add_argument('--device', default='cuda:0', help='CUDA_VISIBLE_DEVICES selects physical GPU')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from daaam.config import SegmentationConfig, TrackingConfig
    from daaam.datasets import ImageSequenceDataset
    from daaam.segmentation.services import SegmentationService
    from daaam.tracking.services import TrackingService

    dataset = ImageSequenceDataset(args.dataset, depth_scale=1., compute_velocities=False)
    expected_ts = np.array(json.loads((args.dataset/'timestamps.json').read_text()))
    index = json.loads((args.dataset/'frame-index.json').read_text())
    if len(dataset) != len(expected_ts) or len(index) != len(dataset):
        raise RuntimeError('Source index/timestamp count mismatch')
    pose_missing = []
    for i in range(len(dataset)):
        frame = dataset[i]
        if frame.transform is None:
            pose_missing.append(i)
        if frame.timestamp != expected_ts[i]:
            raise RuntimeError('DAAAM loader did not preserve source timestamps')
        if frame.depth_image is None or frame.depth_image.shape != frame.rgb_image.shape[:2]:
            raise RuntimeError('Missing or misaligned depth')
    first = dataset[0]
    height, width = first.rgb_image.shape[:2]
    # FastSAM requires stride-32 dimensions: pad to 736x1280, preserving pixel scale.
    inference_size = (int(np.ceil(height/32)*32), int(np.ceil(width/32)*32))
    preflight = {'frames': len(dataset), 'width': width, 'height': height,
                 'actual_timestamps_preserved': True, 'frames_without_pose': len(pose_missing),
                 'three_dimensional_mapping_ready': not pose_missing,
                 'three_dimensional_mapping_executed': False,
                 'blockers': ['No T_world_camera per source frame. Refuse DAAAM identity-pose fallback.'] if pose_missing else [],
                 'scope': 'This command runs only the 2D frontend, even when poses are present.'}
    (args.output/'preflight.json').write_text(json.dumps(preflight, indent=2)+'\n')
    model = args.daaam_root/'checkpoints/fastsam/FastSAM-x.pt'
    reid = args.daaam_root/'checkpoints/reid_weights/clip_general.pt'
    provenance = {'daaam_root': str(args.daaam_root.resolve()),
                  'git_revision': subprocess.check_output(['git', '-C', str(args.daaam_root), 'rev-parse', 'HEAD'], text=True).strip(),
                  'local_source_changes': subprocess.check_output(['git', '-C', str(args.daaam_root), 'status', '--short'], text=True).splitlines(),
                  'fastsam_sha256': sha256(model), 'reid_sha256': sha256(reid),
                  'module_paths': [__import__('daaam').__file__],
                  'api': ['SegmentationService.segmenter.__call__ (exception propagation)', 'TrackingService.update'],
                  'model_input_hw_requested': list(inference_size), 'source_hw': [height, width],
                  'color_encoding': 'Loader returns RGB; convert to BGR for Ultralytics NumPy input and BoxMOT ReID crops.',
                  'depth_scale': 1., 'device': args.device,
                  'other_stages': 'DAM captions, 3D fusion and hierarchy postprocessing are not executed.'}
    (args.output/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    if args.device.startswith('cuda'):
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats()
    segmenter = SegmentationService(SegmentationConfig(model_name=str(model), model_config_path=None,
                                    device=args.device, min_mask_region_area=300, imgsz=inference_size))
    tracker = TrackingService(TrackingConfig(device=args.device, reid_weights=str(reid), with_reid=True))
    input_shapes = []
    # Record the model tensor shape so internal resizing cannot be hidden by full-size output masks.
    hook = segmenter.segmenter.segmenter.model_instance.model.register_forward_pre_hook(
        lambda module, inputs: input_shapes.append(list(inputs[0].shape)))
    records, track_ids = [], set()
    started = time.monotonic()
    try:
        for i in range(len(dataset)):
            frame = dataset[i]
            before = time.monotonic()
            # The service's public segment() catches errors and returns empty arrays;
            # use its initialized adapter so errors fail this probe visibly.
            bgr = cv2.cvtColor(frame.rgb_image, cv2.COLOR_RGB2BGR)
            detections, masks = segmenter.segmenter(bgr)
            if len(detections) != len(masks) or any(mask.shape != (height, width) for mask in masks):
                raise RuntimeError('Invalid model mask count or size')
            tracks = tracker.update(detections, bgr)
            ids = [int(row[4]) for row in tracks]
            track_ids.update(ids)
            records.append({'frame': i, 'source_color_frame': index[i]['source_color_frame'],
                            'timestamp_s': frame.timestamp, 'detections': len(detections),
                            'tracks': len(tracks), 'track_ids': ids,
                            'elapsed_s': time.monotonic()-before})
            if i in {0, len(dataset)//2, len(dataset)-1}:
                labels = np.zeros((height, width), dtype=np.uint16)
                for j, mask in enumerate(masks, 1):
                    labels[np.asarray(mask, dtype=bool)] = j
                cv2.imwrite(str(args.output/f'labels-{i:06d}.png'), labels)
                overlay = cv2.cvtColor(frame.rgb_image, cv2.COLOR_RGB2BGR)
                colors = np.random.default_rng(0).integers(30, 240, (len(masks)+1, 3), dtype=np.uint8)
                foreground = labels > 0
                overlay[foreground] = (.55*overlay[foreground]+.45*colors[labels[foreground]]).astype(np.uint8)
                for row in tracks:
                    x0, y0, x1, y1 = np.rint(row[:4]).astype(int)
                    cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 255, 255), 1)
                    cv2.putText(overlay, str(int(row[4])), (x0, max(15, y0)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
                cv2.imwrite(str(args.output/f'overlay-{i:06d}.png'), overlay)
            if i % 30 == 0:
                print(f'DAAAM frontend {i+1}/{len(dataset)}: detections={len(detections)}, tracks={len(tracks)}', flush=True)
    finally:
        hook.remove()
        (args.output/'frames.json').write_text(json.dumps(records, indent=2)+'\n')
    report = {**preflight, 'frontend_processed_frames': len(records),
              'frames_with_detections': sum(r['detections'] > 0 for r in records),
              'frames_with_tracks': sum(r['tracks'] > 0 for r in records),
              'unique_2d_track_ids': len(track_ids), 'elapsed_s_including_first_inference': time.monotonic()-started,
              'model_tensor_shapes': sorted(set(tuple(s) for s in input_shapes)),
              'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated() if args.device.startswith('cuda') else None,
              'source_span_s': float(expected_ts[-1]-expected_ts[0]),
              'frontend_completed': len(records) == len(dataset),
              'full_daaam_mapping_completed': False}
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    if not report['frames_with_detections'] or not report['frames_with_tracks']:
        raise RuntimeError('No model detections or tracks; frontend probe did not pass')


if __name__ == '__main__':
    main()
