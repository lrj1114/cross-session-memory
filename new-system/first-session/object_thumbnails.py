"""Attach representative RGB thumbnails to the saved DAAAM scene graph."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from stat import S_IMODE
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image


THUMBNAIL_SIZE = 160
MAX_CANDIDATES = 18
TIMESTAMP_TOLERANCE_S = 1e-5


def _frame_indices(timestamps, observed):
    values = np.asarray(observed, dtype=float).reshape(-1)
    if not len(values):
        return np.empty(0, dtype=int)
    right = np.searchsorted(timestamps, values).clip(0, len(timestamps) - 1)
    left = (right - 1).clip(0)
    index = np.where(abs(timestamps[left] - values) <= abs(timestamps[right] - values), left, right)
    return np.where(abs(timestamps[index] - values) <= TIMESTAMP_TOLERANCE_S, index, -1)


def _samples(frames):
    frames = np.unique(frames)
    return frames[np.linspace(0, len(frames) - 1, min(len(frames), MAX_CANDIDATES), dtype=int)]


def _world_points(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        return np.empty((0, 3))
    points = np.unique(points[np.isfinite(points).all(axis=1)], axis=0)
    return points[np.linspace(0, len(points) - 1, min(len(points), 1200), dtype=int)]


def _crop_from_depth(points, pose, intrinsics, depth):
    if len(points) < 8:
        return None
    camera_points = (points - pose[:3, 3]) @ pose[:3, :3]
    camera_points = camera_points[(camera_points[:, 2] > .25) & (camera_points[:, 2] <= 8)]
    z = camera_points[:, 2]
    pixels = np.rint((camera_points @ intrinsics.T)[:, :2] / z[:, None]).astype(int)
    height, width = depth.shape
    in_frame = (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    pixels, z = pixels[in_frame], z[in_frame]
    if len(pixels) < .55 * len(points):
        return None
    measured = depth[pixels[:, 1], pixels[:, 0]]
    supported = np.isfinite(measured) & (measured > .25) & (abs(measured - z) <= np.clip(.045 * z, .15, .32))
    if supported.sum() < max(8, .30 * len(points)):
        return None
    lo, hi = np.percentile(pixels[supported], [4, 96], axis=0)
    extent = hi - lo
    if np.min(extent) < 4 or np.prod(extent) < 40:
        return None
    padding = np.clip(extent * .16, 5, 18)
    lo = np.maximum(np.floor(lo - padding).astype(int), 0)
    hi = np.minimum(np.ceil(hi + padding).astype(int), [width, height])
    score = np.prod(extent) * np.sqrt(supported.sum() / len(points))
    return score, [*lo.tolist(), *hi.tolist()]


class Recording:
    """Match native observations to the RGB-D inputs used to build the map."""

    def __init__(self, dataset):
        self.dataset = dataset
        values = json.loads((dataset / 'timestamps.json').read_text())
        self.timestamps = np.asarray([float(value['timestamp_ms']) / 1000 if isinstance(value, dict)
                                      else float(value) for value in values])
        if not len(self.timestamps) or not np.isfinite(self.timestamps).all() or np.any(np.diff(self.timestamps) <= 0):
            raise ValueError('Thumbnail source timestamps must be finite and strictly increasing')
        # Match ImageSequenceDataset ordering, including recordings with nonnumeric RGB names.
        rgb_paths = sorted(path for path in (dataset / 'rgb').iterdir()
                           if path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'})
        if len(rgb_paths) != len(self.timestamps):
            raise ValueError('Thumbnail source RGB files and timestamps do not match')
        self.rgb = dict(enumerate(rgb_paths))
        pose_path = dataset / 'pose' / 'poses.txt'
        self.poses = np.loadtxt(pose_path).reshape(-1, 4, 4) if pose_path.is_file() else None
        camera_path = dataset / 'camera_info.json'
        self.intrinsics = self.image_size = None
        if camera_path.is_file():
            camera = json.loads(camera_path.read_text())
            self.intrinsics = np.asarray(camera['intrinsics'], dtype=float).reshape(3, 3)
            self.image_size = (int(camera['width']), int(camera['height']))

    def _observation_frames(self, attributes):
        history = (attributes.get('metadata') or {}).get('temporal_history', {})
        frames = _frame_indices(self.timestamps, history.get('timestamps', []))
        frames = [int(frame) for frame in frames if frame in self.rgb]
        if frames:
            frames = _samples(frames)
            return frames, frames, 'track_observation'

        starts = np.asarray(attributes.get('first_observed_ns', []), dtype=float) / 1e9
        ends = np.asarray(attributes.get('last_observed_ns', []), dtype=float) / 1e9
        boundaries = _frame_indices(self.timestamps, np.r_[starts, ends])
        boundaries = _samples([int(frame) for frame in boundaries if frame in self.rgb])
        window = list(boundaries)
        for start, end in zip(starts, ends):
            lo, hi = np.searchsorted(self.timestamps, [start - TIMESTAMP_TOLERANCE_S, end + TIMESTAMP_TOLERANCE_S])
            window.extend(frame for frame in _samples(np.arange(lo, hi)) if frame in self.rgb)
        return _samples(window), boundaries, 'native_observation_window'

    def _project(self, frame, points):
        path = self.dataset / 'depth' / f'{self.rgb[frame].stem}.npy'
        if (self.poses is None or frame >= len(self.poses) or self.intrinsics is None
                or len(points) < 8 or not path.is_file()):
            return None
        depth = np.load(path, allow_pickle=False, mmap_mode='r')
        if depth.shape != self.image_size[::-1]:
            return None
        return _crop_from_depth(points, self.poses[frame], self.intrinsics, depth)

    def representative(self, attributes):
        frames, directly_observed, source = self._observation_frames(attributes)
        best = None
        trajectory = attributes.get('trajectory_timestamps', [])
        if trajectory:
            observed = _frame_indices(self.timestamps, np.asarray(trajectory, dtype=float) / 1e9)
            by_frame = {int(frame): idx for idx, frame in enumerate(observed) if frame in self.rgb}
            points_by_observation = attributes.get('dynamic_object_points', [])
            if by_frame:
                frames, source = _samples(list(by_frame)), 'native_trajectory_observation'
                directly_observed = frames
                for frame in frames:
                    index = by_frame[frame]
                    if index >= len(points_by_observation):
                        continue
                    points = _world_points(points_by_observation[index])
                    crop = self._project(frame, points)
                    if crop and (best is None or crop[0] > best[0]):
                        best = (crop[0], frame, crop[1], 'dynamic_points_depth_crop')
        else:
            mesh = attributes.get('mesh') or {}
            center = np.asarray((attributes.get('bounding_box') or {}).get('world_P_center'), dtype=float)
            points = _world_points(mesh.get('points', []))
            if center.shape == (3,) and np.isfinite(center).all():
                points += center
                for frame in frames:
                    crop = self._project(frame, points)
                    if crop and (best is None or crop[0] > best[0]):
                        best = (crop[0], frame, crop[1], 'mesh_depth_crop')
        if best:
            _, frame, box, kind = best
            return int(frame), box, kind, source
        if len(directly_observed):
            if source == 'native_observation_window':
                source = 'native_observation_boundary'
            return int(directly_observed[len(directly_observed) // 2]), None, 'frame_context', source
        return None, None, 'unavailable', None


def _atomic_write(path, write, *, binary=False):
    mode = S_IMODE(path.stat().st_mode) if path.exists() else 0o644
    kwargs = {'mode': 'wb'} if binary else {'mode': 'w', 'encoding': 'utf-8'}
    with NamedTemporaryFile(dir=path.parent, delete=False, **kwargs) as output:
        temporary = Path(output.name)
        try:
            write(output)
            output.close()
            temporary.chmod(mode)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _save_thumbnail(recording, node, assets):
    frame, box, kind, observation_source = recording.representative(node['attributes'])
    if frame is None:
        return {'kind': 'unavailable', 'reason': 'no_matching_rgb_observation'}
    image_path = recording.rgb[frame]
    with Image.open(image_path) as raw:
        image = raw.convert('RGB')
    source_width, source_height = image.size
    if box is not None and image.size == recording.image_size:
        image = image.crop(box)
    else:
        box, kind = None, 'frame_context'
    image.thumbnail((THUMBNAIL_SIZE, THUMBNAIL_SIZE), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, format='JPEG', quality=82, optimize=True)
    contents = buffer.getvalue()
    name = f'{node["id"]}-{sha256(contents).hexdigest()[:16]}.jpg'
    path = assets / name
    if not path.is_file() or path.read_bytes() != contents:
        _atomic_write(path, lambda output: output.write(contents), binary=True)
    return {
        'kind': kind,
        'path': f'{assets.name}/{name}',
        'width': image.width,
        'height': image.height,
        'frame_index': frame,
        'timestamp_s': float(recording.timestamps[frame]),
        'source_rgb': image_path.relative_to(recording.dataset).as_posix(),
        'source_size_px': [source_width, source_height],
        'crop_xyxy': box,
        'observation_source': observation_source,
    }


def save_object_thumbnails(dsg_path: Path, dataset: Path) -> dict:
    """Write thumbnails and add their relative paths to the final graph's OBJECTS."""
    dsg_path = Path(dsg_path).resolve(strict=True)
    with dsg_path.open(encoding='utf-8') as input_file:
        graph = json.load(input_file)
    objects = [node for node in graph['nodes'] if node['layer'] == 2 and node['partition'] == 0]
    counts = Counter()
    if objects:
        recording = Recording(Path(dataset))
        assets = dsg_path.parent / 'object-thumbnails'
        assets.mkdir(exist_ok=True)
        changed = False
        for node in objects:
            thumbnail = _save_thumbnail(recording, node, assets)
            attributes = node['attributes']
            metadata = attributes.get('metadata') or {}
            if metadata.get('thumbnail') != thumbnail:
                metadata['thumbnail'] = thumbnail
                attributes['metadata'] = metadata
                changed = True
            counts[thumbnail['kind']] += 1
        # The published graph always points to complete images, including during retries.
        if changed:
            _atomic_write(dsg_path, lambda output: json.dump(graph, output, ensure_ascii=False, separators=(',', ':'), allow_nan=False))
    return {'objects': len(objects), 'saved': len(objects) - counts['unavailable'], 'by_kind': dict(counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsg', type=Path, required=True, help='Final map/dsg.json to update')
    parser.add_argument('--dataset', type=Path, required=True, help='Prepared recording used to build that map')
    args = parser.parse_args()
    print(json.dumps(save_object_thumbnails(args.dsg, args.dataset), ensure_ascii=False))


if __name__ == '__main__':
    main()
