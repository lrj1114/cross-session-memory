"""Frame-specific image evidence for the online replay.

Saved endpoints are points, never implicit boxes. Optional sidecar boxes come
from explicitly rerunning segmentation on the original image. They are display
evidence only: this module never changes identity, geometry or observation time.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

from .online import _id


def _finite_numbers(value, length):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        return None
    try:
        values = [float(v) for v in value]
    except (TypeError, ValueError):
        return None
    return values if all(math.isfinite(v) for v in values) else None


def valid_bbox(value, width, height):
    """Accept a real, in-image xyxy box, without expanding a point into a box."""
    box = _finite_numbers(value, 4)
    if box and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height:
        return box
    return None


def select_endpoint_masks(masks, pixels, *, min_area=75, max_fraction=.80):
    """Conservative point-to-mask candidates; overlaps/collisions stay unresolved.

    A unique containing mask is only a segmentation candidate, not proof of
    semantic identity. A mask containing two saved endpoints is not assigned to
    either object. This avoids an arbitrary smallest-mask or nearest-box rule.
    """
    import numpy as np
    masks = [np.asarray(mask, bool) for mask in masks]
    choices, details = [], []
    for pixel in pixels:
        point = _finite_numbers(pixel, 2)
        candidates = []
        if point:
            x, y = map(int, point)
            for index, mask in enumerate(masks):
                if mask.ndim != 2 or not (0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]):
                    continue
                area = int(mask.sum())
                if mask[y, x] and min_area <= area <= mask.size * max_fraction:
                    candidates.append(index)
        choices.append(candidates[0] if len(candidates) == 1 else None)
        details.append({'candidate_count': len(candidates), 'reason':
                        'unique_containing_mask' if len(candidates) == 1 else
                        'overlapping_masks' if candidates else 'no_valid_containing_mask'})
    counts = Counter(index for index in choices if index is not None)
    for index, choice in enumerate(choices):
        if choice is not None and counts[choice] > 1:
            choices[index] = None
            details[index]['reason'] = 'mask_contains_multiple_endpoints'
    return choices, details


class OverlayIndex:
    def __init__(self, folder, start_timestamp=0):
        self.folder = Path(folder)
        self.start_timestamp = float(start_timestamp)
        self.path = self.folder / 'overlay-boxes.ndjson'
        self._stamp = None
        self._boxes = {}
        self._image_sizes = {}
        self._refresh()

    def _refresh(self):
        stamp = (self.path.stat().st_mtime_ns, self.path.stat().st_size) if self.path.exists() else None
        if stamp == self._stamp:
            return
        boxes = {}
        if stamp:
            for line in self.path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    boxes[(str(row['session_id']), str(row['track_id']), str(row['frame_id']))] = row
        self._boxes, self._stamp = boxes, stamp

    def decorate(self, packet, associations=(), deferred=()):
        """Return original evidence frames for an already-ingested packet.

        ``offset_s`` is seconds from video start; ``observed_at`` and
        ``available_at`` are sensor-clock epoch seconds. Continuous-video clients
        must also require abs(video time - offset_s) <= valid_window_s. A delayed
        semantic result may instead be shown on its explicitly dated source image.
        """
        self._refresh()
        if not packet:
            return []
        session, frame = str(packet['session_id']), str(packet['frame_id'])
        association_by_id = {a['observation_id']: a for a in associations if a.get('observation_id')}
        deferred_ids = {row.get('observation_id') for row in deferred}
        deferred_tracks = {str(row.get('track_id')) for row in deferred}
        frames = {}
        for index, observation in enumerate(packet.get('observations', [])):
            evidence = observation.get('evidence') or {}
            observed = evidence.get('observed_at', evidence.get('sensor_timestamp', packet['timestamp']))
            available = evidence.get('available_at', packet['timestamp'])
            if not all(isinstance(t, (int, float)) and math.isfinite(t) for t in (observed, available)):
                continue
            if observed > packet['timestamp'] + 1e-6 or available > packet['timestamp'] + 1e-6:
                continue
            source_frame = evidence.get('frame_id', packet['frame_id'])
            path = evidence.get('rgb_path', evidence.get('image_path'))
            width, height = evidence.get('image_width'), evidence.get('image_height')
            if not width or not height:
                if not path:
                    continue
                if path not in self._image_sizes:
                    try:
                        from PIL import Image
                        with Image.open(path) as image:
                            self._image_sizes[path] = image.size
                    except (OSError, ValueError):
                        self._image_sizes[path] = None
                if self._image_sizes[path] is None:
                    continue
                width, height = self._image_sizes[path]
            width, height = int(width), int(height)
            oid = observation.get('observation_id') or _id('obs', session, frame, index)
            association = association_by_id.get(oid, observation.get('association', {}))
            is_deferred = oid in deferred_ids or str(observation.get('track_id')) in deferred_tracks
            item = dict(observation_id=oid, track_id=observation.get('track_id'),
                        entity_id=association.get('entity_id'), category=observation.get('category'),
                        description=observation.get('description', ''),
                        status='deferred' if is_deferred else association.get('status', 'unassociated'),
                        reason=association.get('reasons', []), available_at=available,
                        identity_confirmed=False)
            key = (str(source_frame), observed, str(path))
            current = frames.setdefault(key, dict(session_id=session, frame_id=source_frame, observed_at=observed,
                available_at=available, offset_s=observed-self.start_timestamp,
                image_width=width, image_height=height, valid_window_s=.15,
                source_kind='saved_frame_evidence', evidence={'rgb_path': path} if path else {},
                boxes=[], points=[]))
            current['available_at'] = max(current['available_at'], available)
            box = valid_bbox(evidence.get('bbox'), width, height) if evidence.get('bbox_format') == 'xyxy' else None
            if box:
                current['boxes'].append({**item, 'bbox_xyxy': box,
                    'source_kind': evidence.get('bbox_source', 'current_daaam_mask'),
                    'box_status': 'saved_current_frame_mask'})
                continue
            sidecar = self._boxes.get((session, str(observation.get('track_id')), str(source_frame)), {})
            # A sidecar for a different image/version must not silently attach.
            same_source = (sidecar.get('source_rgb_path') == path and
                           sidecar.get('source_sha256') == evidence.get('source_sha256') and
                           sidecar.get('pixel') == evidence.get('pixel') and
                           sidecar.get('image_width') == width and sidecar.get('image_height') == height and
                           abs(sidecar.get('observed_at', -1) - observed) <= 1e-6)
            candidate = valid_bbox(sidecar.get('bbox_xyxy'), width, height) if same_source else None
            if candidate:
                current['boxes'].append({**item, 'bbox_xyxy': candidate,
                    'source_kind': 'recomputed_fastsam_endpoint_candidate',
                    'box_status': 'unverified_candidate', 'segmentation_score': sidecar.get('segmentation_score'),
                    'box_reason': sidecar.get('reason'), 'source_rgb_sha256': sidecar.get('source_rgb_sha256')})
                continue
            point = _finite_numbers(evidence.get('pixel'), 2)
            if point and 0 <= point[0] < width and 0 <= point[1] < height:
                current['points'].append({**item, 'pixel': point, 'source_kind': 'saved_endpoint_pixel',
                    'point_status': evidence.get('endpoint_timestamp_status', 'saved_point'),
                    'box_reason': sidecar.get('reason', 'no_saved_box') if same_source else 'no_saved_box'})
        return sorted((row for row in frames.values() if row['boxes'] or row['points']),
                      key=lambda row: (row['observed_at'], str(row['frame_id'])))

    def history_frame(self, observation, *, replay_session_id=None, entity_id=None):
        """Annotate one committed observation on its own original source image.

        Callers must obtain the observation from the consumed memory branch, not
        from future replay packets. Historical sessions have no video offset:
        their sensor clocks cannot be used to seek the current recording.
        """
        evidence = observation.get('evidence') or {}
        path = evidence.get('rgb_path', evidence.get('image_path'))
        if not path:
            return None
        session = str(observation.get('session_id', ''))
        timestamp = observation.get('timestamp')
        observed = evidence.get('observed_at', evidence.get('sensor_timestamp', timestamp))
        available = evidence.get('available_at', timestamp)
        if not all(isinstance(t, (float, int)) and math.isfinite(t)
                   for t in (timestamp, observed, available)):
            return None
        if observed > timestamp + 1e-6 or available > timestamp + 1e-6:
            return None
        association = {**observation.get('association', {}),
                       'observation_id': observation.get('observation_id'),
                       'entity_id': entity_id or observation.get('entity_id')}
        packet = dict(session_id=session, frame_id=observation.get('frame_id'),
                      timestamp=timestamp, observations=[observation])
        frames = self.decorate(packet, [association])
        if frames:
            frame = frames[0]
        else:
            # An image may be valid even when its old export retained neither a
            # mask nor an endpoint. Show the image with an explicit limitation.
            dimensions = self._image_sizes.get(path)
            if not dimensions:
                try:
                    from PIL import Image
                    with Image.open(path) as image:
                        dimensions = image.size
                    self._image_sizes[path] = dimensions
                except (OSError, ValueError):
                    return None
            frame = dict(session_id=session, frame_id=evidence.get('frame_id', observation.get('frame_id')),
                         observed_at=observed, available_at=available,
                         image_width=dimensions[0], image_height=dimensions[1],
                         evidence={'rgb_path': path}, boxes=[], points=[], valid_window_s=.15,
                         source_kind='saved_frame_evidence')
        same_session = replay_session_id is not None and session == str(replay_session_id)
        frame.update(archive=True, same_replay_session=same_session,
                     offset_s=observed-self.start_timestamp if same_session else None,
                     observation_id=observation.get('observation_id'),
                     entity_id=entity_id or observation.get('entity_id'),
                     annotation_status='box' if frame['boxes'] else 'point' if frame['points'] else 'not_saved')
        return frame


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_sidecar(folder, checkpoint, *, device='cpu', max_offset=None):
    """Run existing local FastSAM weights only; preserve all original inputs."""
    import numpy as np
    import torch
    from PIL import Image
    from ultralytics import FastSAM
    folder, checkpoint = Path(folder), Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError('local FastSAM checkpoint required; no model downloads are performed')
    manifest = json.loads((folder/'manifest.json').read_text())
    start = manifest['start_timestamp']
    groups = defaultdict(list)
    for line in (folder/manifest.get('replay_file', 'replay.ndjson')).open():
        packet = json.loads(line)
        for obs in packet.get('observations', []):
            evidence = obs.get('evidence') or {}
            if not evidence.get('rgb_path') or evidence.get('pixel') is None:
                continue
            if max_offset is not None and evidence['observed_at']-start > max_offset:
                continue
            groups[evidence['rgb_path']].append((packet['session_id'], obs))
    path = folder/'overlay-boxes.ndjson'
    existing = [json.loads(line) for line in path.open()] if path.exists() else []
    by_key = {(str(row['session_id']), str(row['track_id']), row['frame_id']): row for row in existing}
    checkpoint_hash = sha256(checkpoint)
    torch.set_num_threads(4)
    model = FastSAM(str(checkpoint)).to(device)
    processed = 0
    for rgb_path, entries in sorted(groups.items(), key=lambda row: min(e['evidence']['observed_at'] for _, e in row[1])):
        if all((str(session), str(obs['track_id']), obs['evidence']['frame_id']) in by_key for session, obs in entries):
            continue
        rgb = np.asarray(Image.open(rgb_path).convert('RGB'))
        # Match the existing DAAAM wrapper's ndarray input/config exactly.
        result = model(source=rgb, retina_masks=True, conf=.3, iou=.5,
                       imgsz=(384, 640), half=str(device).startswith('cuda'), verbose=False)[0]
        masks = result.masks.data.cpu().numpy().astype(bool) if result.masks is not None else []
        boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else []
        scores = result.boxes.conf.cpu().numpy() if result.boxes is not None else []
        choices, details = select_endpoint_masks(masks, [obs['evidence']['pixel'] for _, obs in entries])
        image_hash = sha256(rgb_path)
        for (session, obs), choice, detail in zip(entries, choices, details):
            evidence = obs['evidence']
            row = dict(session_id=session, track_id=obs['track_id'], frame_id=evidence['frame_id'],
                       observed_at=evidence['observed_at'], available_at=evidence['available_at'],
                       source_rgb_path=rgb_path, source_rgb_sha256=image_hash,
                       source_sha256=evidence.get('source_sha256'), image_width=rgb.shape[1], image_height=rgb.shape[0],
                       source_kind='recomputed_fastsam_endpoint_candidate', identity_confirmed=False,
                       model_checkpoint=str(checkpoint), model_sha256=checkpoint_hash, pixel=evidence['pixel'], **detail)
            if choice is not None and choice < len(boxes):
                box = valid_bbox(boxes[choice].tolist(), rgb.shape[1], rgb.shape[0])
                if box:
                    row.update(bbox_xyxy=box, segmentation_score=float(scores[choice]))
            by_key[(str(session), str(obs['track_id']), evidence['frame_id'])] = row
        processed += 1
        if processed % 25 == 0:
            print(json.dumps({'processed_frames': processed, 'total_frames': len(groups)}, ensure_ascii=False), flush=True)
    records = sorted(by_key.values(), key=lambda row: (row['observed_at'], row['track_id']))
    prepared_at = time.time()
    for row in records:
        row.setdefault('prepared_at_unix_s', prepared_at)
        row['availability_clock'] = 'Original semantic evidence release time; recomputed boxes are retrospective display candidates.'
    temporary = folder/'overlay-boxes.ndjson.tmp'
    temporary.write_text(''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n' for row in records))
    temporary.replace(path)
    report = dict(observations=len(records), frames=len({row['frame_id'] for row in records}),
                  candidate_boxes=sum('bbox_xyxy' in row for row in records),
                  reasons=dict(Counter(row['reason'] for row in records)), model_sha256=checkpoint_hash,
                  model_checkpoint=str(checkpoint), prepared_at_unix_s=prepared_at,
                  source_timestamp_gate='observed_at and original available_at <= packet timestamp; draw on source frame only',
                  source_frame_tolerance_s=.15,
                  source_kind='recomputed_fastsam_endpoint_candidate', original_saved_boxes=0,
                  identity_confirmed=False, complete=max_offset is None,
                  limitation='Original DAAAM run saved endpoint pixels only. Boxes are recomputed segmentation candidates bound by unique containing mask; no continuous tracks or verified semantic box identity.')
    (folder/'overlay-audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--max-offset', type=float)
    args = parser.parse_args()
    prepare_sidecar(args.folder, args.checkpoint, device=args.device, max_offset=args.max_offset)
