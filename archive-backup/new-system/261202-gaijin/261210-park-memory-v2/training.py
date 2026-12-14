"""Regenerate SAM pseudo-masks from traceable reviewed boxes and fine-tune YOLO11."""
from __future__ import annotations

import argparse
from ast import literal_eval
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sqlite3

import cv2
import numpy as np

from ingestion import REPO, ROOT, atomic_json
from perception import PARK_CLASSES

WARM_START = ROOT / 'models/yolo11m-seg.pt'
SAM_WEIGHTS = REPO / 'daaam-runtime/models/sam2/sam2.1_b.pt'
REVIEWED_DB = ROOT / 'backup/ledger/master_memory-reviewed.sqlite3'
OUT = ROOT / 'training'
HUMANS = {
    '20260813_152548': ROOT.parent / 'phase1-gdino-sam2-v2-9940/map/humans-detected.jsonl',
    '20260827_151638': ROOT.parent / 'phase2-gdino-sam2-5989/map/humans-detected.jsonl',
}


def reviewed_labels():
    verified = {}
    for path in sorted((OUT / 'review-source').glob('*.json')):
        sidecar = json.loads(path.read_text())
        for entity, evidence in sidecar['grate_review'].items():
            if evidence['verdict'] == 'verified':
                verified[entity] = evidence['views']
    query = """SELECT o.session_id, e.entity_id, e.class_name, o.source_frame_path,
                      o.bbox_2d, o.evidence_json
               FROM entity_observations o JOIN entities e USING (entity_id)
               WHERE o.observation_kind IN ('seen','member')
                  AND o.bbox_2d IS NOT NULL AND o.source_frame_path IS NOT NULL
                  AND e.entity_kind='object' ORDER BY e.entity_id, o.session_id, o.obs_id"""
    uri = REVIEWED_DB.resolve().as_uri() + '?mode=ro&immutable=1'
    rows = defaultdict(dict)
    with sqlite3.connect(uri, uri=True) as db:
        for sid, entity, label, original, bbox, evidence in db.execute(query):
            if label not in PARK_CLASSES:
                continue
            meta = json.loads(evidence)
            source = meta.get('box_source')
            supported = {'review', 'gdino_refined', 'original_frame_review'}
            if label == 'drain_grate':
                for view in verified.get(entity, []):
                    if view['session_id'] == sid and view['box_source'] != 'projection_for_review':
                        rows[(sid, view['path'])][entity] = (label, view['box'], 'verified_grate_context')
            elif source in supported:
                rows[(sid, original)][entity] = (label, json.loads(bbox), source)
                for view in meta.get('review_views', []):
                    if view['session_id'] == sid and view.get('box') is not None:
                        rows[(sid, view['path'])][entity] = (label, view['box'], 'same_session_review_view')
    humans = {}
    for sid, path in HUMANS.items():
        with path.open() as stream:
            humans[sid] = {row['frame_index']: row['humans'] for row in map(json.loads, stream)}
    for (sid, path), labels in rows.items():
        frame = int(Path(path).stem)
        for i, det in enumerate(humans[sid].get(frame, [])):
            if det['class_name'] == 'person' and det['confidence'] >= .65:
                labels[f'person-proposal:{sid}:{frame}:{i}'] = ('person', det['bbox_xyxy'], 'detector_person_proposal')
    return rows


def choose_split(frame_labels):
    # Keep all frames of each reviewed entity in one split. If several
    # entities share a source frame, they move together.
    owned = defaultdict(set)
    for key, labels in frame_labels.items():
        for entity in labels:
            owned[entity].add(key)
    pending = set(frame_labels)
    components = []
    while pending:
        entry = min(pending)
        frontier = [entry]
        connected = {entry}
        while frontier:
            frame = frontier.pop()
            for entity in frame_labels[frame]:
                for neighbor in owned[entity] - connected:
                    connected.add(neighbor)
                    frontier.append(neighbor)
        pending -= connected
        components.append(sorted(connected))
    all_counts = Counter(label for values in frame_labels.values() for label, *_ in values.values())
    val = set()
    for component in components:
        if len(val) >= max(8, .15 * len(frame_labels)):
            break
        counts = Counter(label for frame in component for label, *_ in frame_labels[frame].values())
        if len(component) <= max(10, .15 * len(frame_labels)) and all(all_counts[label] - n > 0 for label, n in counts.items()):
            val.update(component)
            all_counts.subtract(counts)
    return val


def polygon(mask, box, width, height):
    x0, y0, x1, y1 = np.clip(np.rint(box).astype(int), [0, 0, 0, 0], [width, height, width, height])
    if (x1 - x0) < 8 or (y1 - y0) < 8:
        return None
    if mask.shape != (height, width):
        return None
    foreground = np.asarray(mask > .5, np.uint8)
    inside = foreground[y0:y1, x0:x1].sum()
    if inside < 20 or inside / max(1, foreground.sum()) < .72 or inside / ((x1 - x0) * (y1 - y0)) < .10:
        return None
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 18:
        return None
    pts = cv2.approxPolyDP(largest, .003 * cv2.arcLength(largest, True), True).reshape(-1, 2)
    if len(pts) < 3:
        return None
    return np.clip(pts / [width, height], 0, 1)


def prepare(data, device):
    from ultralytics import SAM
    model = SAM(str(SAM_WEIGHTS))
    frames = reviewed_labels()
    validation = choose_split(frames)
    rows, skipped = [], Counter()
    for split in ('train', 'val'):
        for kind in ('images', 'labels'):
            (data / kind / split).mkdir(parents=True, exist_ok=True)
    for count, ((sid, path), by_entity) in enumerate(sorted(frames.items())):
        source_path = REPO / path
        image = cv2.imread(str(source_path))
        if image is None:
            skipped['source_image_unreadable'] += 1
            continue
        entities = list(by_entity)
        labels = list(by_entity.values())
        boxes = [box for _, box, _ in labels]
        result = model.predict(image, bboxes=boxes, device=device, verbose=False)[0]
        if result.masks is None or len(result.masks.data) != len(labels):
            skipped['SAM_result_count_mismatch'] += len(labels)
            continue
        h, w = image.shape[:2]
        mask_data = result.masks.data.detach().cpu().numpy()
        output_lines, saved, object_provenance = [], [], []
        for entity, (label, box, source), mask in zip(entities, labels, mask_data):
            poly = polygon(mask, box, w, h)
            if poly is None:
                skipped['bad_mask_geometry'] += 1
                continue
            coords = ' '.join(f'{coord:.6f}' for coord in poly.reshape(-1))
            output_lines.append(f'{PARK_CLASSES.index(label)} {coords}')
            saved.append(label)
            object_provenance.append({'entity': entity, 'class': label, 'bbox_xyxy': box, 'bbox_source': source})
        if not output_lines:
            continue
        name = f'{sid}-{Path(path).stem}'
        split = 'val' if (sid, path) in validation else 'train'
        if not cv2.imwrite(str(data / 'images' / split / f'{name}.jpg'), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise OSError(f'could not create sample image {name}')
        (data / 'labels' / split / f'{name}.txt').write_text('\n'.join(output_lines) + '\n')
        rows.append({'session_id': sid, 'path': path, 'split': split, 'sample': name, 'classes': saved,
                     'instances': object_provenance})
        if count % 30 == 0:
            print('SAM label generation', count + 1, '/', len(frames), flush=True)
    yaml = 'path: ' + json.dumps(str(data.resolve())) + '\ntrain: images/train\nval: images/val\nnames:\n'
    yaml += ''.join(f'  {i}: {label}\n' for i, label in enumerate(PARK_CLASSES))
    (data / 'dataset.yaml').write_text(yaml)
    metrics = {split: dict(Counter(label for row in rows if row['split'] == split for label in row['classes']))
               for split in ('train', 'val')}
    report = {'source': 'reviewed historical boxes, earlier anonymous person detections, and regenerated SAM 2.1 masks',
              'labels_are_pseudomasks': True, 'exhaustive_annotation': False, 'person_proposals_independently_reviewed': False,
              'validation_is_independent_ground_truth': False,
              'training_frames': sum(r['split'] == 'train' for r in rows),
              'validation_frames': sum(r['split'] == 'val' for r in rows),
              'class_support': metrics, 'skipped': dict(skipped), 'frames': rows}
    atomic_json(data / 'provenance.json', report)
    return {key: value for key, value in report.items() if key != 'frames'}


def tune(data, device, epochs, image_size, weights):
    from ultralytics import YOLO
    model = YOLO(str(weights), task='segment')
    model.train(data=str(data / 'dataset.yaml'), device=device, imgsz=image_size, epochs=epochs, batch=8,
                workers=2, project=str(OUT), name='yolo11m-weak-label', exist_ok=False,
                pretrained=True, seed=1729, plots=False, cache=False, mosaic=.0, close_mosaic=0,
                degrees=0., fliplr=0., val=True)
    return {'run': str(model.trainer.save_dir), 'best_weights': str(model.trainer.best),
            'epochs_requested': epochs, 'training_scope': 'non-exhaustive teacher pseudo-masks'}


def compile_engine(onnx_path, output, device):
    """Build a TensorRT FP16 plan from the already exported fixed-shape ONNX."""
    import onnx
    import torch
    import tensorrt
    from ultralytics.utils.export.engine import onnx2engine

    if device == 'cpu':
        raise ValueError('TensorRT engine compilation requires a CUDA device')
    torch.cuda.set_device(int(device.removeprefix('cuda:')))
    graph = onnx.load(onnx_path, load_external_data=False)
    shape = tuple(dim.dim_value for dim in graph.graph.input[0].type.tensor_type.shape.dim)
    if len(shape) != 4 or shape[:2] != (1, 3) or not all(shape):
        raise ValueError('require a static batch-1, three-channel ONNX input')
    metadata = {pair.key: pair.value for pair in graph.metadata_props}
    for key in ('stride', 'batch', 'imgsz', 'names', 'args', 'channels', 'end2end'):
        if key in metadata:
            metadata[key] = literal_eval(metadata[key])
    if metadata.get('task') != 'segment' or not metadata.get('names'):
        raise ValueError('require an Ultralytics segmentation export with class-name metadata')
    metadata.setdefault('args', {}).update(quantize=16, dynamic=False)
    engine = onnx2engine(str(onnx_path), output, workspace=2, quantize=16,
                         dynamic=False, shape=shape, metadata=metadata)
    return {'engine': str(engine), 'tensorrt_version': tensorrt.__version__, 'precision': 'FP16',
            'input_shape': list(shape), 'gpu': torch.cuda.get_device_name()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='0')
    parser.add_argument('--data', type=Path, default=OUT / 'pseudo-labels')
    actions = parser.add_subparsers(dest='mode', required=True)
    actions.add_parser('prepare')
    train = actions.add_parser('train')
    train.add_argument('--epochs', type=int, default=3)
    train.add_argument('--imgsz', type=int, default=640)
    train.add_argument('--weights', type=Path, default=WARM_START)
    onnx_export = actions.add_parser('export-onnx')
    onnx_export.add_argument('--imgsz', type=int, default=640)
    onnx_export.add_argument('--weights', type=Path, required=True)
    export = actions.add_parser('export-engine')
    export.add_argument('--onnx', type=Path, required=True)
    export.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.mode == 'prepare':
        if args.data.exists():
            parser.error('use a fresh output dataset directory')
        print(json.dumps(prepare(args.data, args.device), indent=2))
    elif args.mode == 'train':
        print(json.dumps(tune(args.data, args.device, args.epochs, args.imgsz, args.weights), indent=2))
    else:
        os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
        if args.mode == 'export-engine':
            print(json.dumps(compile_engine(args.onnx, args.output, args.device), indent=2))
        else:
            from ultralytics import YOLO
            print(YOLO(str(args.weights), task='segment').export(format='onnx', device=args.device, imgsz=args.imgsz,
                  batch=1, dynamic=False, opset=17, simplify=True))



if __name__ == '__main__':
    main()
