"""Version-locked, local transfer into the published common TSDF coordinates.

The original DSG objects are whole-session centroids, not depth pixels. Per-frame
corrections are therefore evaluated over their recorded observations. A low
correction spread only supports a local approximation; it is NOT independent
localization accuracy or physical identity verification. Never use one rigid
transform for an entire repaired session. Missing/remapped frames are matched by
sensor timestamp and verified against the actual RGB file (or file checksum).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def match_frames(source_times, target_times, tolerance_s=1e-6):
    """Map source indices to target indices; dropped frames remain -1."""
    a, b = np.asarray(source_times), np.asarray(target_times)
    if a.ndim != 1 or b.ndim != 1 or not len(b):
        raise ValueError('invalid timestamp arrays')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('nonfinite sensor timestamps')
    if np.any(np.diff(a) <= 0) or np.any(np.diff(b) <= 0):
        raise ValueError('sensor timestamps must be strictly increasing')
    i = np.searchsorted(b, a).clip(0, len(b) - 1)
    prev = np.maximum(0, i - 1)
    i = np.where(abs(b[prev] - a) < abs(b[i] - a), prev, i)
    i[abs(b[i] - a) > tolerance_s] = -1
    return i


def transfer_local_point(point, source_poses, target_poses):
    """Apply different camera-to-world corrections to the SAME source point."""
    point = np.asarray(point, dtype=float)
    source, target = np.asarray(source_poses), np.asarray(target_poses)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError('point must be a finite xyz vector')
    if source.shape != target.shape or source.ndim != 3 or source.shape[1:] != (4, 4) or not len(source):
        raise ValueError('paired pose matrices required')
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('nonfinite pose')
    for poses in (source, target):
        if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-7):
            raise ValueError('invalid homogeneous pose')
        rot = poses[:, :3, :3]
        if not np.allclose(np.swapaxes(rot, 1, 2) @ rot, np.eye(3), atol=1e-4) or np.any(np.linalg.det(rot) < .999):
            raise ValueError('invalid pose rotation')
    corrected = (target @ np.linalg.inv(source) @ np.r_[point, 1])[:, :3]
    center = np.median(corrected, axis=0)
    distances = np.linalg.norm(corrected - center, axis=1)
    return center, {'correction_spread_p90_m': float(np.quantile(distances, .9)),
                    'correction_spread_max_m': float(distances.max()),
                    'correction_sample_count': len(corrected)}


def check_source_camera_snapshot(source_poses, camera_snapshot, tolerance_m=.002):
    """Compare the 20261111 export's 900 uniform translation samples.

    export_explainable_private_map.py uses unique(linspace(0,N-1,900,int))
    and rounds xyz to three decimals. This detects stale translations at sampled
    frames; it cannot prove unchanged rotations or unsampled poses.
    """
    source = np.asarray(source_poses)
    snapshot = np.asarray(camera_snapshot, dtype=float)
    if source.ndim != 3 or source.shape[1:] != (4, 4) or not len(source):
        raise ValueError('invalid source pose sequence for camera snapshot')
    indices = np.unique(np.linspace(0, len(source)-1, 900, dtype=int))
    if snapshot.shape != (len(indices), 3) or not np.isfinite(snapshot).all():
        raise ValueError('source camera snapshot sample count or coordinates invalid')
    current = source[indices, :3, 3]
    if not np.isfinite(current).all():
        raise ValueError('nonfinite source camera translation')
    distances = np.linalg.norm(current - snapshot, axis=1)
    maximum = float(distances.max())
    if maximum > tolerance_m:
        raise ValueError(f'source pose translations differ from original map camera snapshot: {maximum:.6f}m > {tolerance_m:.6f}m')
    return dict(sample_count=len(indices), max_difference_m=maximum, tolerance_m=tolerance_m,
                sampling='unique(linspace(0,N-1,900,dtype=int)); snapshot xyz rounded to 0.001m',
                scope='sampled camera translations only; rotations and unsampled poses not historically verified')


class SourceVersionError(ValueError):
    def __init__(self, message, provenance):
        super().__init__(message)
        self.provenance = provenance


class SharedCoordinates:
    """Read-only transfer against the exact frozen poses used by the live mesh.

    map_observation returns shared_position=None when evidence/version guards
    fail. map_point is for geometry context (places/regions), never for identity.
    Both functions explicitly retain accuracy_accepted=False.
    """
    def __init__(self, runtime, *, memory_db=None, max_spread_p90_m=.5, max_spread_m=1.5,
                 max_camera_distance_m=12.):
        self.runtime = Path(runtime)
        self.root = self.runtime / 'unified-registration-road-core-20261113'
        self.mesh_root = self.runtime / 'shared-tsdf-road-26-20261113'
        self.manifest = json.loads((self.root / 'input-manifest.json').read_text())
        self.status = json.loads((self.mesh_root / 'status.json').read_text())
        holdout = json.loads((self.mesh_root / 'mesh-holdout.json').read_text())
        published = json.loads((self.runtime / 'multi-session-20261031/technical-guide/共同地图核验.json').read_text())
        self.mesh_hash = sha256(self.mesh_root / 'shared-mesh.ply')
        if self.mesh_hash != holdout['mesh_sha256']:
            raise ValueError('published mesh checksum mismatch')
        if not self.status['completed'] or published['mesh_status']['pose_sha256'] != self.status['pose_sha256']:
            raise ValueError('live page and reconstruction use different frozen poses')
        self.coordinate_frame = 'shared:tsdf:' + self.mesh_hash[:16]
        from .registry import memory_database
        source_registry = memory_database(runtime, memory_db)
        conn = sqlite3.connect(source_registry.as_uri() + '?mode=ro', uri=True)
        try:
            self.sessions = {d['id']: d for (p,) in conn.execute('select payload from sessions') for d in [json.loads(p)]}
        finally:
            conn.close()
        self.max_spread_p90_m = max_spread_p90_m
        self.max_spread_m = max_spread_m
        self.max_camera_distance_m = max_camera_distance_m
        self._cache, self._image_verified = {}, {}
        self.provenance = dict(mesh_path=str(self.mesh_root / 'shared-mesh.ply'), mesh_sha256=self.mesh_hash,
            shared_pose_root=str(self.root / 'joint'), coordinate_frame=self.coordinate_frame,
            source_registry=str(source_registry),
            method='P_shared[sensor_frame] @ inverse(P_source[sensor_frame]) per observation; median transformed fused centroid',
            frame_match='sensor timestamps within 1 microsecond AND RGB resolved path or bytes',
            threshold_scope='local approximation display screening, NOT original map-accuracy acceptance thresholds',
            limits=['Whole-session object centroid; not newly triangulated object mask or per-frame trajectory',
                    'Correction spread measures deformation consistency, not true object position error',
                    'Common mesh has unresolved validation failures; identity must be verified separately'],
            thresholds=dict(max_spread_p90_m=max_spread_p90_m,max_spread_m=max_spread_m,max_camera_distance_m=max_camera_distance_m),
            accuracy_accepted=False)

    def _session(self, sid):
        if sid in self._cache:
            return self._cache[sid]
        entry, target = self.sessions[sid], self.manifest['sessions'][sid]
        source_ds, target_ds = Path(entry['dataset']), Path(target['dataset'])
        source_path = source_ds / 'pose/poses.txt'
        shared_path = self.root / 'joint' / (sid + '-poses.txt')
        shared_hash = sha256(shared_path)
        if shared_hash != self.status['pose_sha256'][sid]:
            raise ValueError('shared pose checksum mismatch: ' + sid)
        if sha256(target_ds / 'pose/poses.txt') != target['pose_sha256']:
            raise ValueError('fusion input pose checksum mismatch: ' + sid)
        source = np.loadtxt(source_path).reshape(-1, 4, 4)
        shared = np.loadtxt(shared_path).reshape(-1, 4, 4)
        source_hash = sha256(source_path)
        snapshot_path = self.runtime / 'visual-review-20261111' / sid / 'map-evidence.json'
        source_provenance = dict(source_pose_sha256=source_hash,
            source_camera_snapshot_path=str(snapshot_path),
            source_camera_snapshot_sha256=sha256(snapshot_path))
        snapshot = json.loads(snapshot_path.read_text())
        try:
            if snapshot['meta']['dataset'] != str(source_ds) or snapshot['meta']['map_root'] != entry['map_root']:
                raise ValueError('source camera snapshot references a different dataset or map version')
            source_provenance['source_camera_snapshot_check'] = check_source_camera_snapshot(source, snapshot['camera'])
        except (ValueError, KeyError) as exc:
            raise SourceVersionError(str(exc), source_provenance) from exc
        a = np.asarray(json.loads((source_ds / 'timestamps.json').read_text()))
        b = np.asarray(json.loads((target_ds / 'timestamps.json').read_text()))
        if len(source) != len(a) or len(shared) != len(b):
            raise ValueError('pose/timestamp count mismatch')
        if source_ds.resolve() != target_ds.resolve():
            if (source_ds / 'camera_info.json').read_bytes() != (target_ds / 'camera_info.json').read_bytes():
                raise ValueError('camera calibration differs; centroid transfer unsupported')
        result = dict(source=source, shared=shared, frame_map=match_frames(a, b),
            source_times=a, target_times=b, source_ds=source_ds, target_ds=target_ds,
            provenance=dict(**source_provenance,shared_pose_sha256=shared_hash,
                source_pose_path=str(source_path),shared_pose_path=str(shared_path),
                source_map_version=entry['map_root'],mesh_sha256=self.mesh_hash))
        self._cache[sid] = result
        return result

    def _same_rgb(self, sid, source_frame, target_frame, data):
        key = sid, source_frame, target_frame
        if key not in self._image_verified:
            a = data['source_ds'] / 'rgb' / f'{source_frame:06d}.png'
            b = data['target_ds'] / 'rgb' / f'{target_frame:06d}.png'
            self._image_verified[key] = a.exists() and b.exists() and (a.resolve() == b.resolve() or sha256(a) == sha256(b))
        return self._image_verified[key]

    def _result(self, reasons=None):
        return dict(shared_position=None, status='unlocated', quality='unlocated',
            reasons=list(reasons or []), metrics={}, coordinate_frame=self.coordinate_frame,
            provenance={}, accuracy_accepted=False)

    def _map(self, sid, point, frames, representative, *, observation=None, approximate_kind='recorded_observation'):
        result = self._result()
        try:
            data = self._session(sid)
            result['provenance'] = data['provenance']
            point = np.asarray(point, dtype=float)
            if point.shape != (3,) or not np.isfinite(point).all():
                raise ValueError('nonfinite source point')
            frames = np.unique(np.asarray(frames, dtype=int))
            if not len(frames) or frames.min() < 0 or frames.max() >= len(data['source']):
                raise ValueError('missing or out-of-range observation frames')
            if representative < 0 or representative >= len(data['source']):
                raise ValueError('representative source frame out of range')
            matched = data['frame_map'][frames]
            valid = matched >= 0
            coverage = float(valid.mean())
            frames, matched = frames[valid], matched[valid]
            if not len(frames):
                raise ValueError('no matching RGB-D sensor frames in shared reconstruction')
            # Verify actual files on the retained sequence, not only a numeric index.
            probe = np.unique(np.linspace(0, len(frames)-1, min(12,len(frames)), dtype=int))
            if any(not self._same_rgb(sid, int(frames[k]), int(matched[k]), data) for k in probe):
                raise ValueError('sensor timestamp matches but RGB source differs')
            rep_target = int(data['frame_map'][representative])
            if rep_target < 0:
                result['reasons'].append('representative frame omitted by reconstruction; used remaining observed frames')
            elif not self._same_rgb(sid, representative, rep_target, data):
                raise ValueError('representative RGB source mismatch')
            center, metrics = transfer_local_point(point, data['source'][frames], data['shared'][matched])
            distances = np.linalg.norm(data['source'][frames,:3,3] - point, axis=1)
            representative_distance = float(np.linalg.norm(data['source'][representative,:3,3] - point))
            metrics.update(source_camera_distance_m=float(distances.min()),
                representative_camera_distance_m=representative_distance,
                representative_source_frame=int(representative), representative_shared_frame=rep_target,
                sample_count=int(len(frames)), sensor_frame_coverage=coverage,
                sample_timestamp_max_difference_s=float(np.max(abs(data['source_times'][frames]-data['target_times'][matched]))),
                approximate_kind=approximate_kind)
            result['metrics'] = metrics
            if metrics['correction_spread_p90_m'] > self.max_spread_p90_m or metrics['correction_spread_max_m'] > self.max_spread_m:
                result['reasons'].append('local pose corrections disagree across source observations; reproject object depth to locate')
            if metrics['source_camera_distance_m'] > self.max_camera_distance_m:
                result['reasons'].append('fused center lies beyond supported local camera neighborhood')
            if coverage < .8:
                result['reasons'].append('fewer than 80% of observed sensor frames survive frame mapping')
            rejected = any(x for x in result['reasons'] if not x.startswith('representative frame omitted'))
            if rejected:
                return result
            result.update(shared_position=center.tolist(),status='approximate',
                quality='stable_local' if len(frames)>=3 and metrics['correction_spread_p90_m']<=.15 else 'uncertain_local')
            return result
        except (ValueError, KeyError, OSError, IndexError) as exc:
            result['reasons'].append(str(exc))
            if hasattr(exc, 'provenance'):
                result['provenance'] = exc.provenance
            return result

    def map_observation(self, observation):
        sid = observation.get('session_id')
        if sid not in self.sessions:
            return self._result(['unknown source session'])
        entry = self.sessions[sid]
        if observation.get('coordinate_frame') != entry['coordinate_frame'] or observation.get('map_version') != entry['map_root']:
            return self._result(['source object map/version differs from registered source poses'])
        if observation.get('source_graph') and str(Path(observation['source_graph']).parent) != entry['map_root']:
            return self._result(['source graph path differs from object map/version'])
        frames = [sample['frame'] for sample in observation.get('samples', [])]
        if not frames:
            return self._result(['object has no recorded source frames'])
        representative = int(observation.get('representative_frame', frames[len(frames)//2]))
        if representative not in frames:
            return self._result(['representative image is not in object observation history'])
        try:
            data = self._session(sid)
            if any(int(sample['frame']) < 0 or int(sample['frame']) >= len(data['source_times'])
                   or abs(float(sample['time']) - data['source_times'][int(sample['frame'])]) > 1e-6
                   for sample in observation['samples']):
                return self._result(['recorded observation time differs from source frame timestamp'])
            if observation.get('rgb_path'):
                expected = data['source_ds'] / 'rgb' / f'{representative:06d}.png'
                if Path(observation['rgb_path']).resolve() != expected.resolve():
                    return self._result(['representative image path differs from registered source frame'])
        except (ValueError, KeyError, OSError, IndexError) as exc:
            result = self._result([str(exc)])
            if hasattr(exc, 'provenance'):
                result['provenance'] = exc.provenance
            return result
        return self._map(sid, observation.get('position'), frames, representative, observation=observation)

    def map_point(self, sid, xyz, frame=None):
        """Approximate places/regions by nearby source camera corrections.

        Without an explicit frame, spatial neighbors may include several visits;
        disagreement between visits rejects the point instead of hiding drift.
        """
        try:
            data = self._session(sid)
            point = np.asarray(xyz, dtype=float)
            distances = np.linalg.norm(data['source'][:,:3,3] - point, axis=1)
            representative = int(np.argmin(distances)) if frame is None else int(frame)
            if frame is None:
                near = np.flatnonzero(distances <= distances.min() + .75)
                frames = near[np.unique(np.linspace(0,len(near)-1,min(64,len(near)),dtype=int))]
            else:
                frames = np.arange(max(0,representative-5),min(len(distances),representative+6))
            result = self._map(sid, point, frames, representative, approximate_kind='nearest_camera_context')
            result['metrics']['nearest_source_camera_distance_m'] = float(distances.min())
            result['metrics']['nearest_source_frame'] = int(np.argmin(distances))
            return result
        except (ValueError, KeyError, OSError, IndexError) as exc:
            result = self._result([str(exc)])
            if hasattr(exc, 'provenance'):
                result['provenance'] = exc.provenance
            return result
