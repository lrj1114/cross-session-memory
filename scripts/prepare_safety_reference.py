"""Attach inspectable first-session visual identity features without rewriting its seed.

Only original endpoint pixels uniquely contained by a same-category detector box
are accepted. No nearest-box guess, query-session data or offline query pose is
used. The result is a derived sidecar; original captions, positions and IDs stay
in the unchanged seed file.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from park_memory.entity_labels import presentation_fields
from park_memory.live_bridge import intrinsics_matrix
from park_memory.realtime_perception import CATEGORIES, CATEGORY_THRESHOLDS, GroundedSafetyDetector, SafetyPerception


def select_unique_boxes(observations, detections):
    """Return one-to-one source-pixel links, with a reason for every rejection."""
    proposed, rejected = {}, {}
    for index, observation in enumerate(observations):
        pixel = observation.get('evidence', {}).get('pixel')
        if (not isinstance(pixel, (list, tuple)) or len(pixel) != 2
                or not np.isfinite(np.asarray(pixel, float)).all()):
            rejected[index] = 'missing_source_pixel'
            continue
        containing = [i for i, row in enumerate(detections)
                      if row['bbox'][0] <= pixel[0] < row['bbox'][2]
                      and row['bbox'][1] <= pixel[1] < row['bbox'][3]]
        if len(containing) != 1:
            rejected[index] = 'no_containing_box' if not containing else 'ambiguous_overlapping_boxes'
            continue
        chosen = containing[0]
        if detections[chosen]['category'] != presentation_fields(observation)['display_category']:
            rejected[index] = 'category_mismatch'
            continue
        proposed[index] = chosen
    counts = Counter(proposed.values())
    for index, chosen in list(proposed.items()):
        if counts[chosen] > 1:
            rejected[index] = 'multiple_seed_observations_share_box'
            del proposed[index]
    return proposed, rejected


def build_reference(seed, dataset, session, output, detector):
    seed, dataset, output = Path(seed), Path(dataset), Path(output)
    source_rows, ignored = defaultdict(list), 0
    target_categories = dict(CATEGORIES)
    with seed.open() as stream:
        for line in stream:
            packet = json.loads(line)
            if packet['session_id'] != session:
                ignored += 1
                continue
            for observation in packet['observations']:
                if presentation_fields(observation)['display_category'] not in target_categories:
                    continue
                frame_id = int(observation['evidence']['frame_id'])
                source_rows[frame_id].append(observation)
    times = np.asarray(json.loads((dataset/'timestamps.json').read_text()), float)
    k = intrinsics_matrix(json.loads((dataset/'camera_info.json').read_text())['intrinsics'])
    annotations, frame_diagnostics, seen_keys = {}, [], set()
    reasons, categories, timings = Counter(), Counter(), []
    started = time.perf_counter()
    for frame_id, observations in sorted(source_rows.items()):
        if not 0 <= frame_id < len(times):
            reasons['source_frame_out_of_range'] += len(observations)
            continue
        rgb_path = dataset/'rgb'/f'{frame_id:06d}.png'
        depth_path = dataset/'depth'/f'{frame_id:06d}.npy'
        rgb = np.asarray(Image.open(rgb_path).convert('RGB'))
        depth = np.load(depth_path, allow_pickle=False)
        before = time.perf_counter()
        detections = detector.detect(rgb)
        elapsed_ms = (time.perf_counter()-before)*1000
        timings.append(elapsed_ms)
        accepted, rejected = select_unique_boxes(observations, detections)
        reasons.update(rejected.values())
        source_hash = hashlib.sha256(rgb_path.read_bytes()).hexdigest()
        for source_index, detection_index in accepted.items():
            old, detection = observations[source_index], detections[detection_index]
            row = {**detection, 'track_id': old['track_id'], 'mask': None,
                   'bbox_source': 'historical_source_grounding_dino_detection',
                   'semantic_source_frame_id': frame_id, 'semantic_observed_at': float(times[frame_id])}
            measured = SafetyPerception._observation(row, rgb, depth, k, frame_id, float(times[frame_id]))
            key = f"{frame_id}:{old['track_id']}"
            # A duplicate seed key cannot silently overwrite another identity's
            # visual record, even when its original source was duplicated.
            if key in seen_keys:
                prior = annotations.pop(key, None)
                reasons['duplicate_source_key'] += 2 if prior is not None else 1
                if prior is not None:
                    categories[prior['category']] -= 1
                continue
            seen_keys.add(key)
            annotations[key] = {
                'session_id': session, 'frame_id': frame_id, 'track_id': old['track_id'],
                'category': detection['category'], 'embedding': measured['embedding'],
                'embedding_kind': measured['embedding_kind'],
                'evidence': {'bbox': measured['evidence']['bbox'], 'bbox_format': 'xyxy',
                    'bbox_source': row['bbox_source'], 'detector_score': detection['score'],
                    'image_width': rgb.shape[1], 'image_height': rgb.shape[0],
                    'reference_annotation_method': 'unique_same_category_box_contains_original_endpoint_pixel',
                    'original_source_pixel': old['evidence']['pixel'],
                    'source_rgb_sha256': source_hash, 'source_sensor_timestamp': float(times[frame_id]),
                    'source_frame_id': frame_id, 'identity_confirmed': False,
                    'embedding_kind': measured['embedding_kind']}}
            categories[detection['category']] += 1
        frame_diagnostics.append({'frame_id': frame_id, 'source_timestamp': float(times[frame_id]),
            'source_rgb_sha256': source_hash, 'detector_ms': elapsed_ms,
            'detections': detections, 'accepted': len(accepted),
            'rejections': [{'track_id': observations[i]['track_id'], 'reason': reason}
                           for i, reason in rejected.items()]})
        print(f'frame={frame_id} matched={len(accepted)}/{len(observations)} detector_ms={elapsed_ms:.1f}', flush=True)
    result = {'version': 1, 'reference_session': session,
        'method': 'historical_source_grounding_dino_640_unique_pixel_link',
        'reference_dataset': str(dataset.resolve()), 'seed_file': str(seed.resolve()),
        'seed_sha256': hashlib.sha256(seed.read_bytes()).hexdigest(),
        'source_sessions_used': [session], 'query_inputs_used': False,
        'original_seed_modified': False, 'annotations': annotations,
        'diagnostics': {'eligible_observations': sum(map(len, source_rows.values())),
            'source_frames': len(source_rows), 'matched_observations': len(annotations),
            'matched_categories': dict(categories), 'rejection_counts': dict(reasons),
            'ignored_other_session_packets': ignored, 'wall_s': time.perf_counter()-started,
            'detector_mean_ms': float(np.mean(timings)) if timings else None,
            'detector_p95_ms': float(np.quantile(timings,.95)) if timings else None,
            'category_score_gates': CATEGORY_THRESHOLDS,
            'limitations': ['Source-pixel association and class are model evidence, not verified identity.',
                           'A color histogram is an identity feature, not proof that two assets are the same.',
                           'Unmatched observations retain their original evidence; no bounding box is invented.']},
        'frames': frame_diagnostics}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    detector = GroundedSafetyDetector(args.device, short_side=640)
    result = build_reference(config['seed_file'], config['reference_dataset'],
                             config['reference_session'], args.output, detector)
    print(json.dumps(result['diagnostics'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
