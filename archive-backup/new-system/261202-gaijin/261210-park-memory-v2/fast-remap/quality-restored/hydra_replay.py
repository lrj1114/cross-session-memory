"""Replay native Hydra/Khronos background geometry without redoing object inference."""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
import time

# The native library environment has to load before cv2 brings in image libraries.
import hydra_python as hydra
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml


HERE = Path(__file__).resolve().parent
V2 = HERE.parents[1]
REPO = V2.parents[2]
sys.path[:0] = [str(V2), str(HERE.parent)]
from geometry import prefetch_ordered
from ingestion import RGBDSource, atomic_json


ARCHIVES = {
    '20260813_152548': 'phase1-gdino-sam2-v2-9940',
    '20260827_151638': 'phase2-gdino-sam2-5989',
}
KHRONOS = REPO / 'daaam-runtime/recovery-quality-20261110/native/lib/libkhronos.so'


def load_config(archive, out, source):
    base_path = archive / 'hydra.yaml'
    effective_path = archive / 'map/hydra_output/hydra_config.yaml'
    loader = getattr(yaml, 'CSafeLoader', yaml.SafeLoader)
    stored = yaml.load(effective_path.read_text(), Loader=loader)
    conf = yaml.load(base_path.read_text(), Loader=loader)
    sensors = stored.pop('sensors')
    conf.update(stored)
    conf['log_path'] = str(out / 'native')
    conf['frontend'].setdefault('type', 'GraphBuilder')
    conf['backend'].setdefault('type', 'BackendModule')
    disabled = ['metadata_sync', 'zz_metadata_audit']
    for name in disabled:
        conf['backend']['update_functors'].pop(name, None)
    for module in ('frontend', 'backend', 'active_window'):
        if conf[module].get('sinks'):
            raise ValueError(f'Unexpected configured outputs under {module}')
    motion = Path(conf['active_window']['motion_detector']['verification_mask_dir'])
    if not motion.is_dir():
        raise FileNotFoundError(motion)

    old_camera = sensors['daaam_camera']
    calibration = {
        'fx': source.k[0, 0], 'fy': source.k[1, 1],
        'cx': source.k[0, 2], 'cy': source.k[1, 2],
        'height': source.shape[0], 'width': source.shape[1],
    }
    for key, value in calibration.items():
        if not np.isclose(old_camera[key], value, atol=1e-3, rtol=0):
            raise ValueError(f'Archived camera and source disagree about {key}')
    if (old_camera['extrinsics']['body_R_sensor'] != {'w': 1, 'x': 0, 'y': 0, 'z': 0}
            or tuple(old_camera['extrinsics']['body_p_sensor']) != (0, 0, 0)):
        raise ValueError('Expected the recorded camera pose and identity body-to-sensor')
    calibration.update(min_range=old_camera['min_range'], max_range=old_camera['max_range'], name='daaam_camera')
    dumper = getattr(yaml, 'CSafeDumper', yaml.SafeDumper)
    contents = yaml.dump(conf, Dumper=dumper, sort_keys=False)
    (out / 'hydra-replay.yaml').write_text(contents)
    return contents, calibration, conf['active_window']['volumetric_map'], motion, disabled


def prepare(source, frame):
    rgb, depth = source.read(frame)
    # Match the old Hydra adapter's uint16 millimetre conversion.
    valid = np.isfinite(depth) & (depth >= 0.0) & (depth < 65.535)
    return rgb, (np.where(valid, depth, 0) * 1000).astype(np.uint16)


def mesh_counts(path):
    info = {}
    with path.open('rb') as stream:
        for line in stream:
            fields = line.decode('ascii').split()
            if fields and fields[0] == 'end_header':
                break
            if len(fields) == 3 and fields[0] == 'element':
                info[fields[1]] = int(fields[2])
    if info['vertex'] < 1 or info['face'] < 1:
        raise ValueError('Native output contains no mesh')
    return info['vertex'], info['face']


def run(args):
    started = time.monotonic()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    archive = V2.parent / ARCHIVES[args.session]
    source = RGBDSource(V2/'sessions'/args.session, with_poses=True)
    if source.shape != (720, 1280):
        raise ValueError('Expected original 1280×720 RGB-D source')
    count = min(len(source.times), args.limit) if args.limit else len(source.times)
    contents, camera, volume, motion, disabled = load_config(archive, out, source)
    cv2.setNumThreads(1)

    plugins = hydra.ExternalPluginConfig()
    plugins.paths = [str(KHRONOS)]
    hydra.init_plugins(plugins)
    pipeline = hydra.HydraPipeline.from_config(contents, hydra.make_camera(**camera), use_step_mode=True)
    pipeline.enable_parallel(args.queue)
    labels = np.zeros(source.shape, dtype=np.int32)
    positions = source.poses[:count, :3, 3].copy()
    quaternion = Rotation.from_matrix(source.poses[:count, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
    stamps = [int(float(stamp) * 1e9) for stamp in source.times[:count]]
    fusion_started = time.monotonic()
    print(json.dumps({'stage': 'start', 'frames': count, 'dataset_frames': len(source.times),
                      'resolution': [1280, 720], 'voxel_size_m': volume['voxel_size']}), flush=True)
    for idx, (rgb, depth) in enumerate(prefetch_ordered(list(range(count)), partial(prepare, source), args.readers)):
        if not pipeline.step(stamps[idx], positions[idx], quaternion[idx], depth, labels, rgb):
            raise RuntimeError(f'Hydra rejected RGB-D frame {idx}')
        if (idx + 1) % args.progress_every == 0 or idx + 1 == count:
            print(json.dumps({'stage': 'feed', 'accepted_frames': idx+1,
                              'elapsed_s': round(time.monotonic()-fusion_started, 3)}), flush=True)
    fusion_done = time.monotonic()
    pipeline.finish_parallel()
    drained = time.monotonic()
    native = out / 'native'
    pipeline.save(native)
    mesh = native / 'backend/mesh.ply'
    vertices, faces = mesh_counts(mesh)
    with mesh.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    finished = time.monotonic()
    coordinate = 'map_v1' if args.session == '20260813_152548' else 'phase2_recording_pose_frame'
    report = {
        'session_id': args.session, 'method': 'Native Hydra/Khronos background geometry, zero instance labels',
        'source_frames': len(source.times), 'integrated_frames': count, 'resolution': [1280, 720],
        'coordinate_frame': coordinate, 'frame_indices': [0, count], 'mesh': str(mesh),
        'vertices': vertices, 'triangles': faces, 'mesh_sha256': digest,
        'historical_config': str(archive/'hydra.yaml'), 'native_khronos_plugin': str(KHRONOS),
        'motion_evidence': str(motion), 'volumetric_map': volume, 'disabled_old_writers': disabled,
        'fusion_and_read_s': round(fusion_done-fusion_started, 3), 'queue_drain_s': round(drained-fusion_done, 3),
        'save_and_verify_s': round(finished-drained, 3), 'elapsed_s': round(finished-started, 3),
    }
    atomic_json(out/'metrics.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', choices=ARCHIVES)
    parser.add_argument('output', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--queue', type=int, default=2)
    parser.add_argument('--readers', type=int, default=4)
    parser.add_argument('--progress-every', type=int, default=100)
    args = parser.parse_args()
    if min(args.queue, args.readers, args.progress_every) < 1 or (args.limit is not None and args.limit < 1):
        parser.error('Frame counts, queue depth, and reader count must be positive')
    run(args)
