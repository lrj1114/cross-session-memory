"""Causal RGB-D localization: only current/past pixels and persistent landmarks.

The local tracker does not accept poses. An existing reference map can be built
from *reference-session-only* poses, or incrementally from causal bootstrap
odometry. A new session must earn a map anchor using image/depth geometry and
agreement across distinct times. Lost or stale anchors never yield a world pose.
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import sqlite3
import time

import numpy as np

from .live_bridge import intrinsics_matrix, pose_matrix, unproject, transform_points


def _pack(**arrays):
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue()


def _unpack(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def _rotation_distance(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b)-1)/2, -1., 1.))))


def sample_depth(depth, pixels, *, max_depth=12.):
    """Robust 3x3 depth, rejecting invalid depth and discontinuity boundaries."""
    depth = np.asarray(depth, np.float32)
    xy = np.rint(pixels).astype(int)
    safe = ((xy[:, 0] >= 1) & (xy[:, 1] >= 1) &
            (xy[:, 0] < depth.shape[1]-1) & (xy[:, 1] < depth.shape[0]-1))
    z = np.full(len(xy), np.nan, np.float32)
    ids = np.flatnonzero(safe)
    if not len(ids):
        return z
    offsets = np.array([(x, y) for y in [-1, 0, 1] for x in [-1, 0, 1]])
    patches = depth[(xy[ids, None, 1]+offsets[:, 1]), (xy[ids, None, 0]+offsets[:, 0])]
    valid = np.isfinite(patches) & (patches > .3) & (patches < max_depth)
    # Avoid all-NaN median warnings and do not fill missing depth with invented geometry.
    enough = valid.sum(axis=1) >= 5
    patches = np.where(valid[enough], patches[enough], np.nan)
    if len(patches):
        median = np.nanmedian(patches, axis=1)
        spread = np.nanmax(patches, axis=1)-np.nanmin(patches, axis=1)
        accept = spread <= (.12+.015*median)
        z[ids[enough][accept]] = median[accept]
    return z


def verify_pose(xyz, pixels, depth, k, shape, *, min_inliers=25, min_ratio=.45,
                reprojection_px=2.5, min_coverage=.08, depth_tolerance=.25, max_depth=12.):
    """PnP plus withheld current-depth checks. Returns no pose on any failed gate."""
    import cv2
    xyz, pixels = np.asarray(xyz, np.float64), np.asarray(pixels, np.float64)
    valid = np.isfinite(xyz).all(axis=1) & np.isfinite(pixels).all(axis=1)
    xyz, pixels = xyz[valid], pixels[valid]
    info = {'matches': len(xyz), 'status': 'rejected', 'reason': 'insufficient_depth_matches'}
    if len(xyz) < min_inliers:
        return None, info
    ok, rv, tv, inliers = cv2.solvePnPRansac(xyz, pixels, k, None, iterationsCount=300,
        reprojectionError=reprojection_px, confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    info['inliers'] = 0 if inliers is None else len(inliers)
    if not ok or inliers is None or len(inliers) < min_inliers or len(inliers)/len(xyz) < min_ratio:
        return None, {**info, 'reason': 'pnp_support'}
    ids = inliers[:, 0]
    rv, tv = cv2.solvePnPRefineLM(xyz[ids], pixels[ids], k, None, rv, tv)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(rv)[0], tv[:, 0]
    camera = transform_points(xyz[ids], pose)
    projected, _ = cv2.projectPoints(xyz[ids], rv, tv, k, None)
    err = np.linalg.norm(projected[:, 0]-pixels[ids], axis=1)
    coverage = float(np.prod(np.ptp(pixels[ids], axis=0))/(shape[0]*shape[1]))
    cells = np.unique(np.clip((pixels[ids]/[shape[1], shape[0]]*[8, 4]).astype(int), [0, 0], [7, 3]), axis=0)
    info.update(reprojection_p90_px=float(np.quantile(err, .9)), image_coverage=coverage,
                occupied_grid_cells=len(cells), inlier_fraction=len(ids)/len(xyz))
    if info['reprojection_p90_px'] > reprojection_px or coverage < min_coverage or len(cells) < 6 or (camera[:, 2] > 0).mean() < .98:
        return None, {**info, 'reason': 'reprojection_or_spatial_coverage'}
    current_z = sample_depth(depth, pixels[ids], max_depth=max_depth)
    independent = np.isfinite(current_z)
    if independent.sum() < 12:
        return None, {**info, 'reason': 'insufficient_independent_current_depth'}
    current_xyz = unproject(pixels[ids][independent], current_z[independent], k)
    errors = np.linalg.norm(current_xyz-camera[independent], axis=1)
    # Tolerance grows mildly at long range but never exceeds 40 cm.
    tolerance = np.minimum(.4, depth_tolerance+.01*current_z[independent])
    info.update(independent_depth_matches=int(independent.sum()),
                depth_error_median_m=float(np.median(errors)),
                depth_agreement_fraction=float(np.mean(errors < tolerance)))
    if np.median(errors) > depth_tolerance or info['depth_agreement_fraction'] < .7:
        return None, {**info, 'reason': 'current_depth_disagreement'}
    return pose, {**info, 'status': 'accepted', 'reason': 'visual_and_depth_geometry_passed'}


class RGBDOdometry:
    """One-frame-latency local motion, from RGB-D and optical flow only.

    The epoch increments on tracking loss. A caller must not join epochs without
    relocalization. No future frames, trajectory files, or global optimization.
    """
    def __init__(self, *, max_gap_s=.8, max_speed_m_s=4., max_rotation_deg_s=180., max_features=900):
        import cv2
        self.cv = cv2
        self.max_gap_s, self.max_speed_m_s = max_gap_s, max_speed_m_s
        self.max_rotation_deg_s, self.max_features = max_rotation_deg_s, max_features
        self.previous = None
        self.last_received_time = None
        self.local_T_camera = np.eye(4)
        self.epoch = 0
        self.distance = 0.

    def process(self, rgb, depth, k, timestamp):
        started = time.perf_counter()
        rgb, depth, k = np.asarray(rgb), np.asarray(depth, np.float32), intrinsics_matrix(k)
        if rgb.ndim != 3 or rgb.shape[:2] != depth.shape:
            raise ValueError('aligned RGB and metric depth must have the same image dimensions')
        gray = self.cv.cvtColor(rgb, self.cv.COLOR_RGB2GRAY)
        timestamp = float(timestamp)
        if not math.isfinite(timestamp):
            raise ValueError('finite sensor timestamp required')
        if self.last_received_time is not None and timestamp <= self.last_received_time:
            raise ValueError('causal odometry requires strictly increasing timestamps')
        self.last_received_time = timestamp
        reset_reference = True
        if self.previous is None:
            result = {'status': 'initializing', 'reason': 'first_raw_rgbd_frame'}
        else:
            previous = self.previous
            dt = timestamp-previous['timestamp']
            result = {'status': 'lost', 'reason': 'sensor_gap'}
            if dt <= self.max_gap_s and gray.shape == previous['gray'].shape:
                p0 = previous['pixels'].astype(np.float32).reshape(-1, 1, 2)
                if len(p0) >= 30:
                    p1, ok, _ = self.cv.calcOpticalFlowPyrLK(previous['gray'], gray, p0, None,
                        winSize=(21, 21), maxLevel=3,
                        criteria=(self.cv.TERM_CRITERIA_EPS | self.cv.TERM_CRITERIA_COUNT, 30, .01))
                    back, back_ok, _ = self.cv.calcOpticalFlowPyrLK(gray, previous['gray'], p1, None,
                        winSize=(21, 21), maxLevel=3,
                        criteria=(self.cv.TERM_CRITERIA_EPS | self.cv.TERM_CRITERIA_COUNT, 30, .01))
                    valid = (ok[:, 0] > 0) & (back_ok[:, 0] > 0) & (np.linalg.norm(back[:, 0]-p0[:, 0], axis=1) < 1.)
                    uv = p1[:, 0][valid]
                    xyz = previous['xyz'][valid]
                    delta, diagnostics = verify_pose(xyz, uv, depth, k, gray.shape,
                        min_inliers=30, min_ratio=.55, min_coverage=.08, depth_tolerance=.2, max_depth=25.)
                    result = {**diagnostics, 'status': 'lost'}
                    if delta is not None:
                        translation = float(np.linalg.norm(delta[:3, 3]))
                        rotation = _rotation_distance(np.eye(3), delta[:3, :3])
                        if translation <= self.max_speed_m_s*dt+.06 and rotation <= self.max_rotation_deg_s*dt+2.:
                            self.local_T_camera = self.local_T_camera @ np.linalg.inv(delta)
                            self.distance += translation
                            result.update(status='tracked', translation_m=translation, rotation_deg=rotation)
                        else:
                            result['reason'] = 'implausible_motion'
                else:
                    result['reason'] = 'insufficient_prior_depth_features'
            if result['status'] == 'lost':
                if dt <= self.max_gap_s:
                    # Retain the last measured frame briefly. Missing depth in one
                    # image must not irreversibly sever an otherwise valid epoch.
                    reset_reference = False
                else:
                    self.epoch += 1
                    self.local_T_camera = np.eye(4)
                    self.distance = 0.
        depth_mask = self.cv.erode((np.isfinite(depth) & (depth > .3) & (depth < 25.)).astype(np.uint8), np.ones((3, 3), np.uint8))
        corners = self.cv.goodFeaturesToTrack(gray, self.max_features, .01, 9, mask=depth_mask, blockSize=7)
        uv = np.empty((0, 2), np.float32) if corners is None else corners[:, 0]
        z = sample_depth(depth, uv, max_depth=25.)
        valid = np.isfinite(z)
        if reset_reference:
            self.previous = {'gray': gray, 'pixels': uv[valid], 'xyz': unproject(uv[valid], z[valid], k), 'timestamp': timestamp}
        return {**result, 'method': 'causal_rgbd_lk_pnp', 'epoch': self.epoch,
                'timestamp': timestamp, 'reference_timestamp': self.previous['timestamp'], 'local_T_camera': self.local_T_camera.tolist(),
                'travelled_distance_m': self.distance, 'processing_ms': (time.perf_counter()-started)*1000}


class LearnedLandmarkLocalizer:
    """SuperPoint descriptor voting + LightGlue + measured RGB-D geometry.

    Persisted map descriptor votes replace mean-ORB-bit signatures. Current
    query depth is an independent rejection check, never used to invent a pose.
    Existing weights must be local; the constructor refuses silent downloads.
    """
    def __init__(self, database, *, device='cuda:0', weights_dir=None, max_features=1024,
                 retrieval_count=5, min_inliers=25, match_score_threshold=.3, max_depth=12.,
                 guided_retrieval_count=0, check_guided_with_global=False):
        import os
        import torch
        import cv2
        from lightglue import SuperPoint, LightGlue
        self.torch, self.cv = torch, cv2
        self.device, self.max_features = device, max_features
        if weights_dir:
            weights_dir = Path(weights_dir)
            needed = ['superpoint_v1.pth', 'superpoint_lightglue_v0-1_arxiv.pth']
            if any(not (weights_dir/'hub/checkpoints'/name).exists() for name in needed):
                raise FileNotFoundError('local SuperPoint and LightGlue checkpoints required')
            # Local loader lookup only; no download occurs because both files exist.
            os.environ['TORCH_HOME'] = str(weights_dir)
            torch.hub.set_dir(str(weights_dir/'hub'))
        else:
            cache = Path(torch.hub.get_dir())/'checkpoints'
            if any(not (cache/name).exists() for name in ['superpoint_v1.pth', 'superpoint_lightglue_v0-1_arxiv.pth']):
                raise FileNotFoundError('explicit local weights_dir required; model download is disabled')
        self.extractor = SuperPoint(max_num_keypoints=max_features).eval().to(device)
        self.matcher = LightGlue(features='superpoint', mp=device.startswith('cuda')).eval().to(device)
        self.retrieval_count, self.min_inliers = retrieval_count, min_inliers
        self.match_score_threshold = match_score_threshold
        self.max_depth = float(max_depth)
        self.guided_retrieval_count = int(guided_retrieval_count)
        self.check_guided_with_global = bool(check_guided_with_global)
        self.db = sqlite3.connect(database)
        self.db.execute('CREATE TABLE IF NOT EXISTS learned_keyframes(id TEXT PRIMARY KEY, session_id TEXT, timestamp REAL, features BLOB, world_T_camera TEXT, provenance TEXT)')
        self._rows = None
        self._retrieval_desc = None
        self._retrieval_ids = None
        self.last_attempts = []

    def close(self):
        self.db.close()

    def count(self):
        return self.db.execute('SELECT count(*) FROM learned_keyframes').fetchone()[0]

    def preload(self):
        """Read historical descriptors and prepare GPU search before intake."""
        started = time.perf_counter()
        self._load()
        if self.device.startswith('cuda'):
            self.torch.cuda.synchronize(self.device)
        return {'historical_keyframes': len(self._rows), 'sensor_frames_consumed': 0,
                'processing_ms': (time.perf_counter()-started)*1000}

    def features(self, rgb):
        array = np.asarray(rgb)
        tensor = self.torch.from_numpy(array.copy()).permute(2, 0, 1).float().to(self.device)/255.
        with self.torch.inference_mode():
            data = self.extractor.extract(tensor, resize=None)
        return {key: value for key, value in data.items() if key in {'keypoints', 'descriptors', 'keypoint_scores', 'image_size'}}

    def add(self, session_id, frame_id, timestamp, rgb, depth_m, intrinsics, world_T_camera,
            exclusion_mask=None, provenance=None):
        key = str(session_id)+':'+str(frame_id)
        if self.db.execute('SELECT 1 FROM learned_keyframes WHERE id=?', (key,)).fetchone():
            return False
        features = self.features(rgb)
        arrays = {name: value[0].detach().cpu().numpy() for name, value in features.items()}
        uv = arrays['keypoints']
        z = sample_depth(depth_m, uv, max_depth=self.max_depth)
        if exclusion_mask is not None:
            xy = np.rint(uv).astype(int)
            inside = (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < rgb.shape[1]) & (xy[:, 1] < rgb.shape[0])
            blocked = np.ones(len(uv), bool)
            blocked[inside] = np.asarray(exclusion_mask, bool)[xy[inside, 1], xy[inside, 0]]
            z[blocked] = np.nan
        if np.isfinite(z).sum() < self.min_inliers:
            return False
        arrays['world_points'] = transform_points(unproject(uv, z, intrinsics_matrix(intrinsics)), pose_matrix(world_T_camera)).astype(np.float32)
        arrays['descriptors'] = arrays['descriptors'].astype(np.float16)
        with self.db:
            self.db.execute('INSERT INTO learned_keyframes VALUES(?,?,?,?,?,?)',
                (key, str(session_id), float(timestamp), _pack(**arrays), json.dumps(pose_matrix(world_T_camera).tolist()), json.dumps(provenance or {})))
        self._rows = self._retrieval_desc = self._retrieval_ids = None
        return True

    def _load(self):
        if self._rows is not None:
            return
        self._rows = []
        retrieval, ids = [], []
        for row in self.db.execute('SELECT id,session_id,timestamp,features,world_T_camera FROM learned_keyframes ORDER BY timestamp'):
            key, session, timestamp, blob, pose = row
            data = _unpack(blob)
            self._rows.append({'key': key, 'session_id': session, 'timestamp': timestamp,
                               'data': data, 'pose': np.asarray(json.loads(pose))})
            # Even sampling of high-score learned features; world depth need not be
            # available for retrieval, but is required later for geometric voting.
            selected = np.arange(0, len(data['descriptors']), max(1, len(data['descriptors'])//512))[:512]
            retrieval.append(data['descriptors'][selected])
            ids.extend([len(self._rows)-1]*len(selected))
        if retrieval:
            self._retrieval_desc = self.torch.from_numpy(np.concatenate(retrieval)).to(self.device).to(self.torch.float16 if self.device.startswith('cuda') else self.torch.float32)
            self._retrieval_ids = self.torch.tensor(ids, dtype=self.torch.long, device=self.device)

    def _retrieve(self, features, exclude_session):
        self._load()
        if not self._rows:
            return []
        query = features['descriptors'][0]
        query = query[::max(1, len(query)//256)][:256].to(self._retrieval_desc.dtype)
        scores = self.torch.zeros(len(self._rows), device=self.device)
        with self.torch.inference_mode():
            # Exact feature nearest-neighbor votes: unlike mean descriptor bits,
            # distinct image features vote for the images in which they occur.
            top_values, top_indices = [], []
            for chunk in range(0, len(self._retrieval_desc), 32768):
                similarities = query @ self._retrieval_desc[chunk:chunk+32768].T
                values, indices = similarities.topk(min(4, similarities.shape[1]), dim=1)
                top_values.append(values)
                top_indices.append(indices+chunk)
            values = self.torch.cat(top_values, dim=1)
            indices = self.torch.cat(top_indices, dim=1)
            values, order = values.topk(min(4, values.shape[1]), dim=1)
            indices = self.torch.gather(indices, 1, order)
            frame_ids = self._retrieval_ids[indices]
            weights = ((values.float()-.5).clamp_min(0))**2
            scores.scatter_add_(0, frame_ids.reshape(-1), weights.reshape(-1))
        ranking = scores.detach().cpu().numpy()
        return [int(i) for i in np.argsort(-ranking) if self._rows[i]['session_id'] != exclude_session][:self.retrieval_count]

    def _guided_candidates(self, pose_hint, exclude_session, excluded):
        """A prior proposes search locations only; it never validates a pose."""
        if pose_hint is None or not self.guided_retrieval_count:
            return []
        pose = np.asarray(pose_hint, dtype=float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            return []
        proposals = []
        for index, row in enumerate(self._rows):
            if index in excluded or row['session_id'] == exclude_session:
                continue
            distance = np.linalg.norm(row['pose'][:3, 3]-pose[:3, 3])
            angle = _rotation_distance(row['pose'][:3, :3], pose[:3, :3])
            if distance <= 18. and angle <= 85.:
                proposals.append((float(distance+.08*angle), index))
        selected = []
        for _, index in sorted(proposals):
            reference = self._rows[index]['pose']
            if any(np.linalg.norm(reference[:3, 3]-self._rows[other]['pose'][:3, 3]) < 1.5
                   and _rotation_distance(reference[:3, :3], self._rows[other]['pose'][:3, :3]) < 12.
                   for other in selected):
                continue
            selected.append(index)
            if len(selected) >= self.guided_retrieval_count:
                break
        return selected

    def localize(self, rgb, intrinsics, *, depth_m, exclude_session=None, pose_hint=None):
        started = time.perf_counter()
        k = intrinsics_matrix(intrinsics)
        features = self.features(rgb)
        candidates = self._retrieve(features, exclude_session)
        global_count = len(candidates)
        guided = self._guided_candidates(pose_hint, exclude_session, set(candidates))
        candidates.extend(guided)
        solutions, self.last_attempts = [], []
        matched_samples = []
        visited = []
        for position, index in enumerate(candidates):
            if position == global_count and solutions and not self.check_guided_with_global:
                break
            visited.append(index)
            row = self._rows[index]
            data = row['data']
            ref = {name: self.torch.from_numpy(data[name].astype(np.float32))[None].to(self.device)
                   for name in ['keypoints', 'descriptors', 'image_size']}
            with self.torch.inference_mode():
                prediction = self.matcher({'image0': ref, 'image1': features})
                matches = prediction['matches'][0].detach().cpu().numpy()
                confidence = prediction['scores'][0].detach().cpu().numpy()
                selected = confidence >= self.match_score_threshold
                matches, confidence = matches[selected], confidence[selected]
            if len(matches) >= 8:
                matched_samples.append((row, matches, confidence))
            if len(matches) < self.min_inliers:
                self.last_attempts.append({'reference': row['key'], 'matches': len(matches), 'reason': 'insufficient_learned_matches'})
                continue
            xyz = data['world_points'][matches[:, 0]]
            uv = features['keypoints'][0].detach().cpu().numpy()[matches[:, 1]]
            camera_T_world, diagnostic = verify_pose(xyz, uv, depth_m, k, rgb.shape,
                min_inliers=self.min_inliers, min_ratio=.45, min_coverage=.08, max_depth=self.max_depth)
            self.last_attempts.append({'reference': row['key'], **diagnostic})
            if camera_T_world is not None:
                solutions.append({**diagnostic, 'world_T_camera': np.linalg.inv(camera_T_world).tolist(),
                                  'reference_keyframe': row['key']})
        # Nearby historical keyframes contribute distinct landmarks when one view
        # alone lacks enough depth-backed support. Each query pixel has one vote;
        # the highest-confidence feature match wins across overlapping frames.
        seen_groups = set()
        for anchor, _, _ in matched_samples:
            group = [(row, matches, scores) for row, matches, scores in matched_samples
                     if np.linalg.norm(row['pose'][:3, 3]-anchor['pose'][:3, 3]) <= 8.
                     and _rotation_distance(row['pose'][:3, :3], anchor['pose'][:3, :3]) <= 60.]
            keys = tuple(sorted(row['key'] for row, _, _ in group))
            if len(group) < 2 or keys in seen_groups:
                continue
            seen_groups.add(keys)
            votes = {}
            for row, matches, scores in group:
                for (reference_id, query_id), score in zip(matches, scores):
                    point = row['data']['world_points'][reference_id]
                    if not np.isfinite(point).all():
                        continue
                    if int(query_id) not in votes or score > votes[int(query_id)][0]:
                        votes[int(query_id)] = (float(score), point)
            if len(votes) < self.min_inliers:
                continue
            xyz = np.array([value[1] for value in votes.values()])
            uv = features['keypoints'][0].detach().cpu().numpy()[list(votes)]
            camera_T_world, diagnostic = verify_pose(xyz, uv, depth_m, k, rgb.shape,
                min_inliers=self.min_inliers, min_ratio=.45, min_coverage=.08, max_depth=self.max_depth)
            self.last_attempts.append({'reference': list(keys), 'pooled_distinct_query_landmarks': True, **diagnostic})
            if camera_T_world is not None:
                solutions.append({**diagnostic, 'world_T_camera': np.linalg.inv(camera_T_world).tolist(),
                    'reference_keyframe': keys[0], 'reference_keyframes': list(keys),
                    'pooled_distinct_query_landmarks': True})
        solutions.sort(key=lambda item: (-item['inliers'], item['reprojection_p90_px']))
        result = {'status': 'unlocalized', 'reason': 'no_verified_landmark_match'}
        if solutions:
            result = {**solutions[0], 'status': 'localized'}
            best = np.array(result['world_T_camera'])
            for candidate in solutions[1:]:
                if candidate['inliers'] < result['inliers']*.8:
                    continue
                other = np.array(candidate['world_T_camera'])
                if np.linalg.norm(best[:3, 3]-other[:3, 3]) > 1. or _rotation_distance(best[:3, :3], other[:3, :3]) > 15.:
                    result = {'status': 'unlocalized', 'reason': 'conflicting_visual_localizations'}
                    break
        return {**result, 'method': 'superpoint_lightglue_rgbd_pnp', 'metric_accuracy_validated': False,
                'candidate_count': len(visited), 'guided_candidates_checked': max(0, len(visited)-global_count),
                'pose_hint_is_search_only': True, 'processing_ms': (time.perf_counter()-started)*1000}


class StreamingRGBDTracker:
    """Raw frame -> local pose -> temporally checked historical-map pose.

    Two independent timestamps must agree with measured local motion before a
    new cross-session map anchor is accepted. World output expires after bounded
    distance/time and immediately disappears on local odometry loss. A process
    restart starts unlocalized; persistent keyframes survive, transient pose does
    not silently become valid after a restart.
    """
    def __init__(self, localizer, session_id, *, bootstrap=False, relocalize_interval_s=1.,
                 max_anchor_age_s=8., max_anchor_distance_m=12., odometry=None):
        self.localizer, self.session_id = localizer, str(session_id)
        self.bootstrap = bool(bootstrap and localizer.count() == 0)
        self.origin_session = self.bootstrap
        self.bootstrap_session = self.bootstrap
        self.odometry = odometry or RGBDOdometry()
        self.relocalize_interval_s = relocalize_interval_s
        self.max_anchor_age_s, self.max_anchor_distance_m = max_anchor_age_s, max_anchor_distance_m
        self.world_T_local = None
        self.retrieval_T_local = None
        self.retrieval_anchor_time = self.retrieval_anchor_distance = None
        self.anchor_time = self.anchor_distance = None
        self.pending = None
        self.last_attempt_time = None
        self.last_keyframe_time = None
        self.previous_epoch = None
        self.last_localization = {'status': 'unlocalized', 'reason': 'awaiting_visual_relocalization'}

    def process(self, rgb, depth_m, intrinsics, timestamp, frame_id):
        started = time.perf_counter()
        timestamp = float(timestamp)
        motion = self.odometry.process(rgb, depth_m, intrinsics, timestamp)
        local = np.asarray(motion['local_T_camera'])
        if self.previous_epoch is not None and motion['epoch'] != self.previous_epoch:
            self.world_T_local = None
            self.retrieval_T_local = None
            self.pending = None
            self.last_localization = {'status': 'unlocalized', 'reason': 'local_odometry_lost'}
            self.origin_session = False
        self.previous_epoch = motion['epoch']
        motion_valid = motion['status'] in {'tracked', 'initializing'}
        if self.bootstrap and motion_valid:
            self.world_T_local = np.eye(4)
            self.anchor_time, self.anchor_distance = timestamp, 0.
            self.last_localization = {'status': 'localized', 'method': 'causal_first_session_origin',
                                      'reason': 'first_session_raw_rgbd_bootstrap', 'metric_accuracy_validated': False}
            self.bootstrap = False
        attempt = None
        if motion_valid and not self.origin_session and (self.last_attempt_time is None or timestamp-self.last_attempt_time >= self.relocalize_interval_s):
            self.last_attempt_time = timestamp
            hint = None
            if (self.retrieval_T_local is not None
                    and timestamp-self.retrieval_anchor_time <= 45.
                    and motion['travelled_distance_m']-self.retrieval_anchor_distance <= 60.):
                hint = self.retrieval_T_local @ local
            attempt = self.localizer.localize(rgb, intrinsics, depth_m=depth_m,
                exclude_session=None if self.bootstrap_session else self.session_id, pose_hint=hint)
            if attempt['status'] == 'localized':
                candidate_world = np.asarray(attempt['world_T_camera'])
                candidate = candidate_world @ np.linalg.inv(local)
                if self.pending and timestamp-self.pending['timestamp'] > max(4., 3*self.relocalize_interval_s):
                    self.pending = None
                prior = self.world_T_local if self.world_T_local is not None else (self.pending['pose'] if self.pending else None)
                if prior is not None:
                    predicted_world = prior @ local
                    difference = float(np.linalg.norm(candidate_world[:3, 3]-predicted_world[:3, 3]))
                    angle = _rotation_distance(candidate_world[:3, :3], predicted_world[:3, :3])
                    if difference <= .8 and angle <= 12.:
                        self.world_T_local = candidate
                        self.anchor_time, self.anchor_distance = timestamp, motion['travelled_distance_m']
                        self.retrieval_T_local = candidate
                        self.retrieval_anchor_time, self.retrieval_anchor_distance = self.anchor_time, self.anchor_distance
                        self.last_localization = {key: value for key, value in attempt.items() if key != 'world_T_camera'}
                        self.last_localization.update(temporal_verified=True, temporal_translation_difference_m=difference,
                                                      temporal_rotation_difference_deg=angle)
                        self.pending = None
                    else:
                        self.pending = {'pose': candidate, 'timestamp': timestamp}
                        self.world_T_local = None
                        self.last_localization = {'status': 'unlocalized', 'reason': 'temporal_anchor_disagreement'}
                else:
                    self.pending = {'pose': candidate, 'timestamp': timestamp}
                    self.last_localization = {'status': 'unlocalized', 'reason': 'awaiting_second_temporal_anchor'}
            elif self.world_T_local is None:
                self.last_localization = attempt
        # Anchor expiry is applied even if no new landmark query is scheduled.
        age = timestamp-self.anchor_time if self.anchor_time is not None else None
        distance = motion['travelled_distance_m']-self.anchor_distance if self.anchor_distance is not None else None
        if self.world_T_local is not None and not self.origin_session and (age > self.max_anchor_age_s or distance > self.max_anchor_distance_m):
            self.world_T_local = None
            self.last_localization = {'status': 'unlocalized', 'reason': 'historical_anchor_expired'}
        world = self.world_T_local @ local if self.world_T_local is not None and motion_valid else None
        if self.origin_session and world is not None and motion['status'] in {'tracked', 'initializing'} and (self.last_keyframe_time is None or timestamp-self.last_keyframe_time >= 2.):
            self.localizer.add(self.session_id, frame_id, timestamp, rgb, depth_m, intrinsics, world,
                provenance={'pose_source': motion.get('method', 'causal_rgbd_lk_pnp'), 'future_frames_used': False})
            self.last_keyframe_time = timestamp
        localization = {**self.last_localization, **({'reason': 'local_odometry_'+motion['status']} if not motion_valid else {}), 'status': 'localized' if world is not None else 'unlocalized',
                        'version': 'causal-rgbd-v1', 'anchor_age_s': age, 'anchor_distance_m': distance,
                        'last_visual_verification_at': self.anchor_time,
                        'no_query_pose_input': True, 'sensor_timestamp': timestamp}
        return {'frame_id': frame_id, 'timestamp': timestamp, 'local_T_camera': local.tolist(),
                'world_T_camera': world.tolist() if world is not None else None,
                'localization': localization, 'odometry': motion, 'relocalization_attempt': attempt,
                'processing_ms': (time.perf_counter()-started)*1000}
