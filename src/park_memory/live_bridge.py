"""Attach persistent spatial/entity memory to *current* DAAAM frame outputs.

No second TSDF is run. A small RGB-D keyframe index supplies restart
relocalization; DAAAM/Hydra remains responsible for native dense reconstruction.
This adapter's persistent geometry consists of sampled surface cells, not a
serialized native Hydra TSDF. OpenCV is optional until the bridge is used.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import io
import json
import re
import sqlite3
import time
import numpy as np

SESSION_LOCAL_CATEGORIES = {'person', 'vehicle', 'clothing'}


def intrinsics_matrix(intrinsics):
    if isinstance(intrinsics, dict):
        result = np.array([[intrinsics['fx'], 0, intrinsics['cx']],
                           [0, intrinsics['fy'], intrinsics['cy']], [0, 0, 1.]], float)
    else:
        result = np.asarray(intrinsics, float)
    if result.shape != (3, 3) or not np.isfinite(result).all() or min(result[0, 0], result[1, 1]) <= 0:
        raise ValueError('valid camera intrinsics required')
    return result


def pose_matrix(value):
    from scipy.spatial.transform import Rotation
    value = np.asarray(value, float)
    if value.shape == (7,):
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(value[3:]).as_matrix()
        matrix[:3, 3] = value[:3]
    else:
        matrix = value
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError('camera-to-world pose must be a finite rigid transform')
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or abs(np.linalg.det(rotation)-1) > 1e-4:
        raise ValueError('pose must have a proper rotation')
    return matrix


def unproject(uv, depth, intrinsics):
    uv = np.asarray(uv, float)
    return np.c_[(uv[:, 0]-intrinsics[0, 2])*depth/intrinsics[0, 0],
                 (uv[:, 1]-intrinsics[1, 2])*depth/intrinsics[1, 1], depth]


def transform_points(points, pose):
    return np.asarray(points) @ pose[:3, :3].T + pose[:3, 3]


def prepare_causal_native_frame(frame):
    """Keep native DAAAM spatial observations in the accepted memory frame.

    Native DAAAM treats a missing transform as camera coordinates in its world
    map. Therefore an unlocalized frame must also withhold native intrinsics to
    skip its 3D-position branch. RGB, depth, masks and tracking remain available;
    the memory bridge keeps the original calibration in a separate attribute.
    The operation is idempotent for callers using both the CLI and bridge.step.
    """
    result = getattr(frame, 'memory_pose_result', None)
    if result is None:
        return frame
    if abs(float(result['timestamp'])-float(frame.timestamp)) > 1e-6:
        raise ValueError('RGB-D localization result must belong to the current frame')
    calibration = getattr(frame, 'memory_camera_intrinsics', frame.camera_intrinsics)
    frame.memory_camera_intrinsics = calibration
    value = result.get('world_T_camera')
    if value is None:
        frame.transform = None
        frame.camera_intrinsics = None
        frame.memory_native_geometry = 'disabled_unlocalized'
    else:
        if result['localization'].get('status') != 'localized':
            raise ValueError('world pose requires accepted current localization')
        from scipy.spatial.transform import Rotation
        world_pose = pose_matrix(value)
        if calibration is None:
            raise ValueError('localized native geometry requires camera intrinsics')
        intrinsics_matrix(calibration)
        frame.transform = np.r_[world_pose[:3, 3], Rotation.from_matrix(world_pose[:3, :3]).as_quat()]
        frame.camera_intrinsics = calibration
        frame.memory_native_geometry = 'persistent_world'
    return frame


def _blob(array):
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def _array(blob):
    return np.load(io.BytesIO(blob), allow_pickle=False)


class KeyframeLocalizer:
    """Persistent visual landmarks; new sessions are never aligned by fiat.

    ORB retrieval -> ratio/unique matches -> PnP RANSAC -> reprojection, coverage
    and positive-depth gates. Multiple incompatible accepted poses are rejected.
    This supplies a measured localization candidate, not survey-grade accuracy.
    """
    def __init__(self, database, *, min_inliers=20, max_keyframes=1500, retrieval_count=10):
        import cv2
        self.cv = cv2
        self.db = sqlite3.connect(database)
        self.db.execute('CREATE TABLE IF NOT EXISTS visual_keyframes(id TEXT PRIMARY KEY, session_id TEXT, timestamp REAL, descriptors BLOB, world_points BLOB, signature BLOB, camera_pose TEXT)')
        self.orb = cv2.ORB_create(nfeatures=1100)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.min_inliers, self.max_keyframes, self.retrieval_count = min_inliers, max_keyframes, retrieval_count

    def close(self):
        self.db.close()

    def count(self):
        return self.db.execute('SELECT count(*) FROM visual_keyframes').fetchone()[0]

    def features(self, rgb):
        gray = self.cv.cvtColor(np.asarray(rgb), self.cv.COLOR_RGB2GRAY)
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        pixels = np.array([k.pt for k in keypoints], dtype=np.float32).reshape(-1, 2)
        return pixels, descriptors

    @staticmethod
    def signature(descriptors):
        return np.unpackbits(descriptors, axis=1).mean(axis=0).astype(np.float32)

    def add(self, session_id, frame_id, timestamp, rgb, depth_m, intrinsics, world_T_camera, exclusion_mask=None):
        key = str(session_id) + ':' + str(frame_id)
        if self.db.execute('SELECT 1 FROM visual_keyframes WHERE id=?', (key,)).fetchone():
            return False
        if self.count() >= self.max_keyframes:
            return False
        pixels, desc = self.features(rgb)
        if desc is None:
            return False
        image_signature = self.signature(desc)
        k, pose = intrinsics_matrix(intrinsics), pose_matrix(world_T_camera)
        ij = np.rint(pixels).astype(int)
        depth = np.asarray(depth_m)
        valid = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < depth.shape[1]) & (ij[:, 1] < depth.shape[0])
        ij, pixels, desc = ij[valid], pixels[valid], desc[valid]
        z = depth[ij[:, 1], ij[:, 0]]
        valid = np.isfinite(z) & (z > .3) & (z < 12)
        if exclusion_mask is not None:
            valid &= ~np.asarray(exclusion_mask, bool)[ij[:, 1], ij[:, 0]]
        pixels, desc, z = pixels[valid], desc[valid], z[valid]
        if len(z) < self.min_inliers:
            return False
        world = transform_points(unproject(pixels, z, k), pose)
        with self.db:
            self.db.execute('INSERT INTO visual_keyframes VALUES(?,?,?,?,?,?,?)',
                (key, str(session_id), float(timestamp), _blob(desc), _blob(world),
                 _blob(image_signature), json.dumps(pose.tolist())))
        return True

    def localize(self, rgb, intrinsics, *, exclude_session=None):
        started = time.perf_counter()
        pixels, desc = self.features(rgb)
        failure = {'status': 'unlocalized', 'method': 'orb_depth_pnp', 'reason': 'no_verified_landmark_match'}
        if desc is None or len(desc) < self.min_inliers:
            return {**failure, 'reason': 'insufficient_image_features'}
        k = intrinsics_matrix(intrinsics)
        signature = self.signature(desc)
        candidates = [(float(np.linalg.norm(_array(sig)-signature)), key) for key, session, sig in
                      self.db.execute('SELECT id,session_id,signature FROM visual_keyframes') if session != exclude_session]
        candidates.sort()
        solutions = []
        for _, key in candidates[:self.retrieval_count]:
            descriptors, world = self.db.execute('SELECT descriptors,world_points FROM visual_keyframes WHERE id=?', (key,)).fetchone()
            reference, world = _array(descriptors), _array(world)
            matches = self.matcher.knnMatch(desc, reference, k=2)
            good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < .72*pair[1].distance]
            # One reference landmark cannot vote repeatedly for a pose.
            distinct = {}
            for match in sorted(good, key=lambda m: m.distance):
                distinct.setdefault(match.trainIdx, match)
            good = list(distinct.values())
            if len(good) < self.min_inliers:
                continue
            xyz = np.asarray([world[m.trainIdx] for m in good], np.float64)
            uv = np.asarray([pixels[m.queryIdx] for m in good], np.float64)
            ok, rotation, translation, inliers = self.cv.solvePnPRansac(xyz, uv, k, None,
                iterationsCount=150, reprojectionError=3., confidence=.999, flags=self.cv.SOLVEPNP_EPNP)
            if not ok or inliers is None or len(inliers) < self.min_inliers or len(inliers)/len(good) < .45:
                continue
            use = inliers[:, 0]
            rotation, translation = self.cv.solvePnPRefineLM(xyz[use], uv[use], k, None, rotation, translation)
            projected, _ = self.cv.projectPoints(xyz[use], rotation, translation, k, None)
            errors = np.linalg.norm(projected[:, 0]-uv[use], axis=1)
            coverage = np.prod(np.ptp(uv[use], axis=0)) / (rgb.shape[0]*rgb.shape[1])
            camera_T_world = np.eye(4)
            camera_T_world[:3, :3] = self.cv.Rodrigues(rotation)[0]
            camera_T_world[:3, 3] = translation[:, 0]
            positive = (transform_points(xyz[use], camera_T_world)[:, 2] > 0).mean()
            if np.quantile(errors, .9) > 3. or coverage < .08 or positive < .95:
                continue
            solutions.append(dict(status='localized', method='orb_depth_pnp', reference_keyframe=key,
                world_T_camera=np.linalg.inv(camera_T_world).tolist(), inliers=len(use),
                match_count=len(good), reprojection_p90_px=float(np.quantile(errors, .9)),
                image_coverage=float(coverage), metric_accuracy_validated=False))
        solutions.sort(key=lambda s: (-s['inliers'], s['reprojection_p90_px']))
        if not solutions:
            return {**failure, 'processing_ms': (time.perf_counter()-started)*1000}
        best = solutions[0]
        for alternative in solutions[1:]:
            if alternative['inliers'] < best['inliers']*.8:
                continue
            distance = np.linalg.norm(np.array(best['world_T_camera'])[:3, 3]-np.array(alternative['world_T_camera'])[:3, 3])
            rotation_delta = np.array(best['world_T_camera'])[:3, :3].T @ np.array(alternative['world_T_camera'])[:3, :3]
            angle = np.degrees(np.arccos(np.clip((np.trace(rotation_delta)-1)/2, -1., 1.)))
            if distance > 1. or angle > 15.:
                return {**failure, 'reason': 'conflicting_visual_localizations'}
        return {**best, 'processing_ms': (time.perf_counter()-started)*1000}


def coarse_category(description):
    text = description.lower()
    groups = {'person': ('person', 'pedestrian', 'man', 'men', 'woman', 'women', 'people', 'child', 'children', '人'),
              'clothing': ('trouser', 'pants', 'shirt', 'jacket', 'coat', 'uniform', 'shoe', 'boot', '衣服', '裤', '鞋'),
              'door': ('door', '门'),
              'tree': ('tree', 'palm', '树'), 'plant': ('plant', 'pot', '植物'),
              'chair': ('chair', 'seat', 'bench', '椅'), 'vehicle': ('car', 'vehicle', 'truck', 'bus', 'bicycle', 'motorcycle', '汽车', '车辆'),
              'bin': ('trash', 'bin', '垃圾'), 'cabinet': ('cabinet', '柜'),
              'sign': ('sign', 'notice', '标牌'), 'fire_equipment': ('extinguisher', 'hydrant', '消防')}
    def contains(word):
        if word.isascii():
            return re.search(r'\b'+re.escape(word)+r'(?:s|es)?\b', text) is not None
        return word in text
    return next((kind for kind, words in groups.items() if any(contains(word) for word in words)), 'object')


class DAAAMMemoryBridge:
    """Synchronous post-frame adapter; success acknowledges the SQLite commit.

    session_id identifies one continuous local-odometry epoch (use a new ID on
    restart). bootstrap=True is permitted only for an empty landmark database.
    No final DSG, whole-session centroid or future correction is read here.
    """
    def __init__(self, memory, localizer, session_id, evidence_dir, *, bootstrap=False,
                 depth_scale=1., keyframe_interval=60, relocalize_interval=60, mission='all'):
        if mission not in {'all', 'safety'}:
            raise ValueError('mission must be all or safety')
        self.mission = mission
        self.memory, self.localizer, self.session_id = memory, localizer, str(session_id)
        self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.bootstrap = bootstrap and localizer is not None and localizer.count() == 0
        self.depth_scale = float(depth_scale)
        if self.depth_scale <= 0:
            raise ValueError('explicit positive depth scale to metres required')
        self.keyframe_interval, self.relocalize_interval = keyframe_interval, relocalize_interval
        self.world_T_local = None
        self.localization = {'status': 'unlocalized', 'version': 'landmarks-v1'}
        self.last_result = None
        self.last_packet = None
        self.world_T_camera = None
        self.last_verified_timestamp = None
        self._semantic_sources = {}
        self._semantic_labels = {}
        self._last_sensor_time = None
        self._last_frame_monotonic = None
        self.semantic_deltas = []

    def process(self, pipeline, frame):
        from PIL import Image
        rgb = np.asarray(frame.rgb_image)
        depth = np.asarray(frame.depth_image, float)*self.depth_scale if frame.depth_image is not None else None
        calibration = getattr(frame, 'memory_camera_intrinsics', frame.camera_intrinsics)
        k = intrinsics_matrix(calibration) if calibration is not None else None
        frame_id, timestamp = int(frame.frame_id), float(frame.timestamp)
        causal_pose = getattr(frame, 'memory_pose_result', None)
        # The causal path already contains a world pose. Native frame.transform
        # is the same world pose and must never be applied as a second transform.
        local_pose = pose_matrix(frame.transform) if causal_pose is None and frame.transform is not None else None
        if causal_pose is not None:
            # This result is produced from this frame's raw RGB-D before DAAAM.
            # Do not fall back to supplied/offline poses after a visual failure.
            if abs(float(causal_pose['timestamp'])-timestamp) > 1e-6:
                raise ValueError('RGB-D localization result must belong to the current frame')
            self.localization = dict(causal_pose['localization'])
            value = causal_pose.get('world_T_camera')
            world_pose = pose_matrix(value) if value is not None else None
            if world_pose is not None and self.localization.get('status') != 'localized':
                raise ValueError('world pose requires accepted current localization')
            self.last_verified_timestamp = self.localization.get('last_visual_verification_at')
        elif self.bootstrap and local_pose is not None and depth is not None and k is not None:
            self.world_T_local = np.linalg.inv(local_pose)
            self.localization = {'status': 'localized', 'version': 'landmarks-v1', 'method': 'first_session_origin'}
            self.last_verified_timestamp = timestamp
            self.bootstrap = False
        elif self.localizer is not None and k is not None and local_pose is not None and (self.world_T_local is None or frame_id % self.relocalize_interval == 0):
            attempt = self.localizer.localize(rgb, k, exclude_session=self.session_id)
            if attempt['status'] == 'localized':
                self.world_T_local = np.asarray(attempt['world_T_camera']) @ np.linalg.inv(local_pose)
                self.localization = {key: value for key, value in attempt.items() if key != 'world_T_camera'}
                self.localization['version'] = 'landmarks-v1'
                self.last_verified_timestamp = timestamp
            elif self.world_T_local is None:
                self.localization = {**attempt, 'version': 'landmarks-v1'}
        if causal_pose is None:
            world_pose = self.world_T_local @ local_pose if self.world_T_local is not None and local_pose is not None else None
        self.world_T_camera = world_pose
        localized = world_pose is not None
        tracks = list(frame.tracks or [])
        evidence_path, image_hash = None, None
        if tracks:
            encoded = io.BytesIO()
            Image.fromarray(rgb).save(encoded, format='JPEG', quality=80)
            content = encoded.getvalue()
            image_hash = hashlib.sha256(content).hexdigest()
            evidence_path = self.evidence_dir / (image_hash+'.jpg')
            # A conflicting retry must never overwrite previously cited evidence.
            if not evidence_path.exists():
                evidence_path.write_bytes(content)
            elif hashlib.sha256(evidence_path.read_bytes()).hexdigest() != image_hash:
                raise ValueError('stored observation image checksum mismatch')
        observations, excluded = [], np.zeros(rgb.shape[:2], bool)
        semantic_sources = {}
        for track in tracks:
            mask = np.asarray(track.get_mask(), bool)
            if mask.shape != rgb.shape[:2]:
                continue
            mask_y, mask_x = np.nonzero(mask)
            # Preserve the exact current mask extent and image coordinate system.
            # Tracker boxes can be predicted or padded; neither is substituted
            # for a current-frame object mask in the video overlay.
            mask_bbox = [int(mask_x.min()), int(mask_y.min()), int(mask_x.max())+1,
                         int(mask_y.max())+1] if len(mask_x) else None
            semantic_id = pipeline.object_labels.get(track.id)
            correction = pipeline.scene_graph_service.corrections.get(semantic_id)
            description = str(getattr(correction, 'semantic_label', '') or '')
            category = coarse_category(description)
            if category in SESSION_LOCAL_CATEGORIES:
                excluded |= mask
            position, dimensions = None, None
            if depth is not None and k is not None and getattr(track, 'depth_valid', True):
                yy, xx = np.nonzero(mask & np.isfinite(depth) & (depth > .3) & (depth < 12))
                if len(xx) >= 20:
                    stride = max(1, len(xx)//400)
                    points = unproject(np.c_[xx[::stride], yy[::stride]], depth[yy[::stride], xx[::stride]], k)
                    if localized:
                        points = transform_points(points, world_pose)
                        position = np.median(points, axis=0).tolist()
                        dimensions = np.maximum(.01, np.quantile(points, .9, axis=0)-np.quantile(points, .1, axis=0)).tolist()
            colors = rgb[mask]
            embedding = None
            if len(colors):
                hist = np.concatenate([np.histogram(colors[:, c], bins=16, range=(0, 256))[0] for c in range(3)]).astype(float)
                embedding = (hist / max(np.linalg.norm(hist), 1)).tolist()
            observations.append(dict(track_id=str(track.id), category=category, description=description,
                position=position, dimensions=dimensions, embedding=embedding,
                evidence={'rgb_path': str(evidence_path), 'sha256': image_hash, 'bbox': mask_bbox,
                    'bbox_format': 'xyxy', 'bbox_source': 'current_daaam_mask',
                    'image_width': int(rgb.shape[1]), 'image_height': int(rgb.shape[0]),
                    'frame_id': frame_id, 'observed_at': timestamp, 'available_at': timestamp,
                    'semantic_id': semantic_id, 'sensor_timestamp': timestamp,
                    'identity_policy': 'session_local' if category in SESSION_LOCAL_CATEGORIES else 'persistent',
                    'method': 'current_daaam_mask_rgbd', 'embedding_kind': 'rgb_histogram_48',
                    'semantic_availability': 'correction_present_at_frame_callback'}))
            if semantic_id is not None:
                semantic_sources[semantic_id] = dict(track_id=str(track.id), observed_at=timestamp,
                    evidence=dict(observations[-1]['evidence']), label=description)
        points = []
        if localized and depth is not None and k is not None:
            yy, xx = np.mgrid[0:depth.shape[0]:24, 0:depth.shape[1]:24]
            z = depth[yy, xx]
            valid = np.isfinite(z) & (z > .3) & (z < 12) & ~excluded[yy, xx]
            points = transform_points(unproject(np.c_[xx[valid], yy[valid]], z[valid], k), world_pose).tolist()
            if causal_pose is None and self.localizer is not None and (self.localizer.count() == 0 or frame_id % self.keyframe_interval == 0):
                self.localizer.add(self.session_id, frame_id, timestamp, rgb, depth, k, world_pose, excluded)
        localization = {**self.localization, 'last_visual_verification_at': self.last_verified_timestamp,
            'pose_source': self.localization.get('pose_source', 'causal_rgbd_visual_anchor') if causal_pose is not None else 'odometry_propagated_from_anchor' if localized else 'unlocalized',
            'metric_accuracy_validated': False} if localized else {**self.localization, 'status': 'unlocalized'}
        packet = dict(session_id=self.session_id, frame_id=frame_id, timestamp=timestamp,
            coordinate_frame='world', localization=localization, observations=observations, map_points=points,
            camera_position=world_pose[:3, 3].tolist() if localized else None,
            source={'mode': 'live_daaam_post_frame', 'depth_scale_to_m': self.depth_scale})
        self.last_packet = packet
        self.last_result = (self.memory.ingest(packet) if self.mission == 'all'
                            else self.memory.ingest(packet, mission=self.mission))
        self._last_sensor_time, self._last_frame_monotonic = timestamp, time.monotonic()
        self._semantic_sources.update(semantic_sources)
        for semantic_id, source in semantic_sources.items():
            self._semantic_labels[semantic_id] = source['label']
        self.semantic_deltas = self.flush_semantics(pipeline)
        return self.last_result

    def flush_semantics(self, pipeline, available_at=None):
        """Persist corrections arriving after an object left the current view.

        These are semantic revisions of earlier evidence, not new sightings.
        Call once after pipeline.stop() to consume shutdown-drained corrections.
        """
        if self._last_sensor_time is None:
            return []
        if available_at is None:
            available_at = self._last_sensor_time + max(0., time.monotonic()-self._last_frame_monotonic)
        deltas = []
        for semantic_id, correction in pipeline.scene_graph_service.corrections.copy().items():
            source = self._semantic_sources.get(semantic_id)
            label = str(getattr(correction, 'semantic_label', '') or '')
            if not source or not label or label == self._semantic_labels.get(semantic_id):
                continue
            evidence = {**source['evidence'], 'semantic_id': semantic_id,
                'identity_policy': 'session_local' if coarse_category(label) in SESSION_LOCAL_CATEGORIES else 'persistent',
                'method': 'async_daaam_semantic_revision', 'available_wall_unix_s': time.time(),
                'availability_clock': 'latest_sensor_timestamp_plus_elapsed_monotonic',
                'source_observed_at': source['observed_at']}
            result = self.memory.revise_semantics(self.session_id, source['track_id'], label,
                coarse_category(label), source['observed_at'], available_at, evidence)
            if result['status'] != 'track_not_found':
                self._semantic_labels[semantic_id] = label
            deltas.append(result)
        return deltas

    def step(self, pipeline, frame, hydra=None):
        """Run the current DAAAM frame, memory, then optional native map update.

        A robot can call this repeatedly on arriving RGB-D frames. Keeping one
        Hydra instance continues its TSDF. After process restart the saved
        memory/keyframe base survives; Hydra writes a new localized submap.
        Loading an old native TSDF into Hydra is not claimed by this adapter.
        """
        from scipy.spatial.transform import Rotation
        if getattr(pipeline.process_frame, '_park_memory_hook', False):
            raise ValueError('use either step or attach, not both')
        prepare_causal_native_frame(frame)
        labels, colors = pipeline.process_frame(frame)
        delta = self.process(pipeline, frame)
        native_status = 'not_requested'
        if hydra is not None:
            if self.world_T_camera is None:
                native_status = 'waiting_for_localization'
            else:
                transform = np.r_[self.world_T_camera[:3, 3], Rotation.from_matrix(self.world_T_camera[:3, :3]).as_quat()]
                ok = hydra.process_frame(timestamp=frame.timestamp, rgb_image=frame.rgb_image,
                    depth_image=np.asarray(frame.depth_image)*self.depth_scale,
                    semantic_labels=labels, transform=transform)
                native_status = 'integrated' if ok else 'failed'
        return {'memory': delta, 'native_geometry': native_status}, labels, colors

    def attach(self, pipeline):
        """Returns a detach callable; the existing DAAAM result is preserved."""
        original = pipeline.process_frame
        if getattr(original, '_park_memory_hook', False):
            raise ValueError('memory bridge already attached')
        def wrapped(frame, *args, **kwargs):
            prepare_causal_native_frame(frame)
            result = original(frame, *args, **kwargs)
            self.process(pipeline, frame)
            return result
        wrapped._park_memory_hook = True
        pipeline.process_frame = wrapped
        def detach():
            if pipeline.process_frame is wrapped:
                pipeline.process_frame = original
        return detach
