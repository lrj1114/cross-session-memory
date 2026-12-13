#!/usr/bin/env python3
"""Run a small real FastSAM/BoT-SORT -> native DAAAM selection -> DAM check.

This creates an isolated evidence directory, never a live-stream run or a
production current pointer. It deliberately does not read saved captions or
camera poses. Passing this check establishes integration, not accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import time


DEFAULT_DATASET = '/home/jialianzheng/daaam-runtime/all-sessions-20261106/20260914_111154/rgbd'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path(DEFAULT_DATASET))
    parser.add_argument('--output', type=Path, default=Path('artifacts/online/native-dam-smoke'))
    parser.add_argument('--gpu', default='7', help='Physical GPU exposed before CUDA imports')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--frames', type=int, default=20)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--tracks', type=int, default=2)
    parser.add_argument('--timeout', type=float, default=240.)
    args = parser.parse_args()
    if args.frames < 8 or args.stride < 1 or args.tracks < 1:
        parser.error('Use at least 8 frames, positive stride and positive tracks')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ.setdefault('OMP_NUM_THREADS', '4')

    import numpy as np
    from PIL import Image, ImageDraw
    import torch
    from park_memory.native_semantics import NativeSemanticStream
    from park_memory.realtime_perception import SafetyPerception

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'report.json').exists():
        raise FileExistsError(f'Use a fresh result directory: {out}')
    times = json.loads((args.dataset / 'timestamps.json').read_text())
    camera = json.loads((args.dataset / 'camera_info.json').read_text())
    intrinsics = np.asarray(camera['intrinsics'], dtype=float)
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    frames, counts, areas = [], Counter(), defaultdict(list)
    print(json.dumps(dict(stage='models', gpu=args.gpu, dataset=str(args.dataset)), ensure_ascii=False), flush=True)
    perception = SafetyPerception(device='cuda:0', semantic_model='daaam_native_dam')
    for index in range(args.start, args.start + args.frames * args.stride, args.stride):
        rgb_path = args.dataset / 'rgb' / f'{index:06d}.png'
        rgb = np.asarray(Image.open(rgb_path).convert('RGB'))
        depth = np.load(args.dataset / 'depth' / f'{index:06d}.npy')
        result = perception.process(rgb, index, times[index], depth=depth,
                                    camera_intrinsics=intrinsics)
        observations = {item['track_id']: item for item in result['observations']}
        tracks = []
        for track in result['native_tracks']:
            track = dict(track)
            track['depth_valid'] = observations[track['track_id']]['position'] is not None
            mask = np.unpackbits(track['mask_bits'], count=int(np.prod(track['mask_shape']))).reshape(track['mask_shape'])
            area = int(mask.sum())
            # A reproducible small integration sample: stable visible regions,
            # excluding almost-full-frame surfaces, without category labels.
            if track['depth_valid'] and 75 <= area <= .60 * rgb.shape[0] * rgb.shape[1]:
                counts[track['track_id']] += 1
                areas[track['track_id']].append(area)
                tracks.append(track)
        frames.append(dict(frame_id=index, timestamp=times[index], rgb=rgb, tracks=tracks,
                           rgb_path=str(rgb_path), timings=result['timings']))
        print(json.dumps(dict(stage='perception', frame_id=index,
                              tracked_masks=result['tracked_mask_count'], eligible=len(tracks)), ensure_ascii=False), flush=True)
    eligible = [tid for tid, count in counts.items() if count >= 8]
    chosen = sorted(eligible, key=lambda tid: (-counts[tid], -float(np.median(areas[tid])), tid))[:args.tracks]
    if not chosen:
        raise RuntimeError(f'No track survived 8 depth-valid observations: {dict(counts)}')
    selection_input = []
    (out / 'masks').mkdir(exist_ok=True)
    for frame in frames:
        frame['tracks'] = [track for track in frame['tracks'] if track['track_id'] in chosen]
        selection_input.append(dict(frame_id=frame['frame_id'], timestamp=frame['timestamp'],
                                    rgb_path=frame['rgb_path'], track_ids=[t['track_id'] for t in frame['tracks']],
                                    timings=frame['timings']))
        for track in frame['tracks']:
            mask = np.unpackbits(track['mask_bits'], count=int(np.prod(track['mask_shape']))).reshape(track['mask_shape'])
            Image.fromarray(mask.astype(np.uint8)*255, mode='L').save(out / 'masks' / f"{frame['frame_id']:06d}-{track['track_id']}.png")
    (out / 'input.json').write_text(json.dumps(dict(dataset=str(args.dataset), selected_tracks=chosen,
        counts=dict(counts), frames=selection_input, selection='Stable native tracker masks, no category or caption used'), indent=2))
    config = dict(cuda_visible_devices=args.gpu, min_observations=8,
                  selection_interval=args.frames, history_frames=args.frames,
                  max_masks_per_batch=2, max_pending_batches=2,
                  max_tracks_per_frame=args.tracks, max_new_tokens=64,
                  input_queue_size=args.frames+2, selection_mode='native_mip', max_attempts=1)
    stream = NativeSemanticStream(config, device='cuda:0', output_dir=out / 'sources')
    updates, submitted_at = [], {}
    try:
        for frame in frames:
            submitted_at[frame['frame_id']] = time.monotonic()
            if not stream.submit(frame['rgb'], frame['tracks'], frame['frame_id'], frame['timestamp']):
                raise RuntimeError(f"Smoke input unexpectedly dropped source frame {frame['frame_id']}")
        deadline, last_status = time.monotonic() + args.timeout, 0.
        while time.monotonic() < deadline:
            for update in stream.poll():
                update['observed_return_delay_s'] = time.monotonic() - submitted_at[update['frame_id']]
                update['received_at'] = time.time()
                updates.append(update)
                print(json.dumps(dict(stage='description', track_id=update['track_id'],
                    frame_id=update['frame_id'], description=update['description'],
                    delay_s=update['observed_return_delay_s']), ensure_ascii=False), flush=True)
            stats = stream.stats
            if time.monotonic()-last_status >= 5.:
                print(json.dumps(dict(stage='semantics', stats=stats), ensure_ascii=False), flush=True)
                last_status = time.monotonic()
            if len({u['track_id'] for u in updates}) >= len(chosen):
                break
            if stats.get('accepted') == len(frames) and stats.get('model_ready') and not stats.get('pending'):
                for update in stream.drain(timeout=min(10., max(1., deadline-time.monotonic()))):
                    update['observed_return_delay_s'] = time.monotonic() - submitted_at[update['frame_id']]
                    update['received_at'] = time.time()
                    updates.append(update)
            if stats.get('error') and not stats.get('alive'):
                raise RuntimeError(stats['error'])
            time.sleep(.1)
        updates.extend(stream.drain(timeout=20.))
        final_stats = stream.stats
    finally:
        stream.close(timeout=3.)
    by_frame = {f['frame_id']: f for f in frames}
    for update in updates:
        frame = by_frame[update['frame_id']]
        track = next(t for t in frame['tracks'] if t['track_id'] == update['track_id'])
        assert update['observed_at'] == frame['timestamp']
        assert list(update['bbox']) == list(track['bbox'])
        assert update['metadata']['source_frame_id'] == frame['frame_id']
        assert update['metadata']['selected_at_frame_id'] >= frame['frame_id']
        update['mask_path'] = str(out / 'masks' / f"{frame['frame_id']:06d}-{track['track_id']}.png")
        image = Image.fromarray(frame['rgb'].copy())
        draw = ImageDraw.Draw(image)
        draw.rectangle(update['bbox'], outline='#00ff8a', width=3)
        draw.text((update['bbox'][0], max(0, update['bbox'][1]-14)), update['track_id'], fill='#00ff8a')
        image_path = out / f"evidence-{update['frame_id']:06d}-{update['track_id']}.png"
        image.save(image_path)
        update['overlay_path'] = str(image_path)
        update.pop('source_rgb', None)
    report = dict(passed=len({u['track_id'] for u in updates}) == len(chosen),
                  source='current RGB and measured FastSAM masks with BoT-SORT tracks',
                  dataset=str(args.dataset), physical_gpu=args.gpu,
                  frames_processed=len(frames), selected_track_ids=chosen,
                  updates=updates, semantic_stats=final_stats,
                  semantic_stats_after_close=stream.stats,
                  total_elapsed_s=time.monotonic()-started,
                  perception_peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,
                  limitations=['Small integration check, not a precision/recall evaluation',
                      'No physical identity or semantic accuracy independently verified',
                      'No offline camera poses or saved descriptions read',
                      'Only a bounded stable-track sample is submitted'])
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k != 'updates'}, ensure_ascii=False), flush=True)
    if not report['passed']:
        raise RuntimeError('Not all sampled native tracks received a DAM description')


if __name__ == '__main__':
    main()
