"""Build or replay the fixed map_v1 visual localization reference."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import json
import sqlite3
import tempfile
import time

import cv2
import numpy as np

from ingestion import PROCESSED, REPO, ROOT, RGBDSource, atomic_json
from reused_localization.online_localization import LearnedLandmarkLocalizer, StreamingRGBDTracker

BASE = '20260813_152548'
REFERENCE = REPO / 'new-system/261130/dataset-1280x720'
GAIJIN = ROOT.parent
MAP = ROOT / 'map_v1'
MESH = GAIJIN / 'phase1-gdino-sam2-v2-9940/map/hydra_output/backend/mesh.ply'
WEIGHTS = REPO / 'daaam-runtime/models/lightglue'
CLIP = REPO / 'daaam-runtime/models/clip-verified/ViT-B-16-state.pt'
SCENE_ENCODER = 'openai-clip-vit-b-16'


class SceneEncoder:
    """Normalized OpenAI CLIP global vectors from an explicit local checkpoint."""
    def __init__(self, weights=CLIP, device='cpu'):
        import open_clip
        import torch
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(weights)
        self.torch, self.device = torch, device
        self.model, _, self.transform = open_clip.create_model_and_transforms(
            'ViT-B-16', pretrained=str(weights), device=device)
        self.model.eval()

    def encode(self, images):
        from PIL import Image
        batch = self.torch.stack([self.transform(Image.fromarray(np.asarray(rgb))) for rgb in images]).to(self.device)
        with self.torch.inference_mode():
            features = self.model.encode_image(batch).float()
            return self.torch.nn.functional.normalize(features, dim=1).cpu().numpy()


def downscale(rgb, depth, intrinsics, width=640):
    if width == rgb.shape[1]:
        return rgb, depth, intrinsics
    height = round(rgb.shape[0] * width / rgb.shape[1])
    sx, sy = width / rgb.shape[1], height / rgb.shape[0]
    scale = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    return (cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA),
            cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST),
            scale @ intrinsics)


def keyframe_indices(poses, spacing=1.5, turn_deg=30.):
    last = 0
    travel = 0.
    yield last
    for i in range(1, len(poses)):
        travel += float(np.linalg.norm(poses[i, :3, 3] - poses[i - 1, :3, 3]))
        look = np.clip(poses[last, :3, 2] @ poses[i, :3, 2], -1., 1.)
        if travel >= spacing or np.degrees(np.arccos(look)) >= turn_deg:
            yield i
            last = i
            travel = 0.


def mesh_to_pcd(source, output):
    # The historical Hydra PLY uses ASCII and presents vertices before faces.
    with source.open('rb') as stream:
        if stream.readline() != b'ply\n' or stream.readline() != b'format ascii 1.0\n':
            raise ValueError('expected ASCII Hydra PLY')
        vertex_count = None
        properties = []
        in_vertices = False
        for raw in stream:
            line = raw.decode('ascii').strip().split()
            if line == ['end_header']:
                break
            if line[:1] == ['element']:
                in_vertices = line[1] == 'vertex'
                if in_vertices:
                    vertex_count = int(line[2])
            if in_vertices and line[:1] == ['property']:
                properties.append(line[-1])
        if not vertex_count:
            raise ValueError('PLY has no vertices')
        xyz = np.loadtxt(stream, max_rows=vertex_count, dtype='<f4',
                         usecols=[properties.index(axis) for axis in 'xyz'])
    if len(xyz) != vertex_count or not np.isfinite(xyz).all():
        raise ValueError('invalid mesh vertices')
    header = (
        '# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n'
        f'WIDTH {len(xyz)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(xyz)}\nDATA binary\n'
    ).encode('ascii')
    with output.open('wb') as stream:
        stream.write(header)
        stream.write(xyz.tobytes())
    return len(xyz)


def create_localizer(path, device):
    return LearnedLandmarkLocalizer(path, device=device, weights_dir=WEIGHTS, max_features=1024,
                                    retrieval_count=8, guided_retrieval_count=4, max_depth=25.)


def exclusions(path):
    records = {}
    if path.is_file():
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                records[int(row['frame_index'])] = [obj['bbox_xyxy'] for obj in row['humans']]
    return records


def build(map_dir, reference, mesh, device, spacing):
    map_dir.mkdir(parents=True, exist_ok=True)
    source = RGBDSource(reference, with_poses=True)
    selected = list(keyframe_indices(source.poses, spacing))
    humans = exclusions(GAIJIN / 'phase1-gdino-sam2-v2-9940/map/humans-detected.jsonl')
    print('selected reference keyframes:', len(selected), flush=True)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=map_dir) as path:
        stage = Path(path)
        database = stage / 'landmarks.sqlite3'
        encoder = SceneEncoder(device=device)
        localizer = create_localizer(database, device)
        images, vectors = [], []
        try:
            for sequence, frame in enumerate(selected):
                rgb, depth = source.read(frame)
                images.append(rgb)
                width_scale = 640 / source.shape[1]
                rgb_small, depth_small, k = downscale(rgb, depth, source.k)
                mask = np.zeros(rgb_small.shape[:2], bool)
                for box in humans.get(frame, []):
                    x1, y1, x2, y2 = np.clip(np.rint(np.asarray(box) * width_scale).astype(int),
                                              0, np.asarray(mask.shape[::-1] * 2))
                    mask[y1:y2, x1:x2] = True
                localizer.add(BASE, frame, source.times[frame], rgb_small, depth_small, k, source.poses[frame],
                              exclusion_mask=mask, provenance={'map_version': 'map_v1', 'reference_only': True})
                if len(images) >= 12 or sequence + 1 == len(selected):
                    vectors.extend(encoder.encode(images))
                    images.clear()
                if sequence % 60 == 0:
                    print('built reference frame', sequence, '/', len(selected), flush=True)
            landmarks = localizer.count()
        finally:
            localizer.close()
        vectors = np.asarray(vectors)
        np.savez_compressed(stage / 'scene_index.npz', embeddings=vectors, frames=selected,
                            timestamps=source.times[selected], poses=source.poses[selected],
                            session_id=BASE, encoder=SCENE_ENCODER)
        points = mesh_to_pcd(mesh, stage / 'map_v1.pcd')
        with mesh.open('rb') as stream:
            mesh_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        manifest = {'map_version': 'map_v1', 'reference_session': BASE, 'reference_path': str(reference),
                    'mesh_path': str(mesh), 'mesh_sha256': mesh_hash, 'pcd_vertices': points,
                    'reference_spacing_m': spacing, 'retained_turn_deg': 30,
                    'scene_encoder': SCENE_ENCODER, 'scene_vectors': list(vectors.shape),
                    'superpoint_keyframes': landmarks, 'device': device,
                    'elapsed_s': time.perf_counter() - start,
                    'query_session_poses_used': False}
        atomic_json(stage / 'manifest.json', manifest)
        for filename in ('landmarks.sqlite3', 'scene_index.npz', 'map_v1.pcd', 'manifest.json'):
            (stage / filename).replace(map_dir / filename)
    return manifest


def replay(map_dir, source, session_id, output, device, start_frame, limit, stride, scene_retrieval=False):
    source = RGBDSource(source)
    if not 0 <= start_frame < len(source.times) or limit < 1 or stride < 1:
        raise ValueError('invalid replay window')
    frames = range(start_frame, min(len(source.times), start_frame + limit * stride), stride)
    output.parent.mkdir(parents=True, exist_ok=True)
    uri = (map_dir / 'landmarks.sqlite3').resolve().as_uri() + '?mode=ro'
    # SQLite's CREATE IF NOT EXISTS in the inherited initializer can be avoided
    # by opening the immutable reference as a read-only connection.
    class ReadOnlyLandmarkLocalizer(LearnedLandmarkLocalizer):
        def __init__(self):
            super().__init__(':memory:', device=device, weights_dir=WEIGHTS, max_features=1024,
                             retrieval_count=8, guided_retrieval_count=4, max_depth=25.)
            self.db.close()
            self.db = sqlite3.connect(uri, uri=True)
            self.scene_encoder = None
            if scene_retrieval:
                self.scene_encoder = SceneEncoder(device=device)
                with np.load(map_dir / 'scene_index.npz', allow_pickle=False) as index:
                    self.scene_vectors = index['embeddings']
                    self.scene_keyframes = [str(index['session_id'].item()) + ':' + str(frame)
                                            for frame in index['frames']]
            self.scene_query = None

        def localize(self, rgb, *args, **kwargs):
            if self.scene_encoder is not None:
                self.scene_query = self.scene_encoder.encode([rgb])[0]
            try:
                return super().localize(rgb, *args, **kwargs)
            finally:
                self.scene_query = None

        def _retrieve(self, features, exclude_session):
            learned = super()._retrieve(features, exclude_session)
            if self.scene_query is None:
                return learned
            identifiers = {row['key']: index for index, row in enumerate(self._rows)
                           if row['session_id'] != exclude_session}
            scores = self.scene_vectors @ self.scene_query
            best = np.argsort(-scores)[:5]
            scene = [identifiers[self.scene_keyframes[index]] for index in best
                     if self.scene_keyframes[index] in identifiers]
            return list(dict.fromkeys([*learned, *scene]))

    start = time.perf_counter()
    localizer = ReadOnlyLandmarkLocalizer()
    tracker = StreamingRGBDTracker(localizer, session_id, relocalize_interval_s=1.)
    systems = Counter()
    errors = []
    latencies = []
    caught = None
    with tempfile.NamedTemporaryFile('w', dir=output.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            for frame in frames:
                rgb, depth, k = downscale(*source.read(frame), source.k)
                row = tracker.process(rgb, depth, k, float(source.times[frame]), frame)
                file.write(json.dumps(row, allow_nan=False) + '\n')
                systems[row['localization']['status']] += 1
                if row['localization']['status'] != 'localized':
                    systems[row['localization']['reason']] += 1
                latencies.append(row['processing_ms'])
                if row['relocalization_attempt'] and row['relocalization_attempt']['status'] == 'localized':
                    errors.append(row['relocalization_attempt']['depth_error_median_m'])
                if len(latencies) % 60 == 0:
                    print(session_id, 'replayed', len(latencies), 'localized', systems['localized'], flush=True)
        except BaseException as exc:
            caught = exc
            raise
        finally:
            localizer.close()
            file.close()
            if caught is not None:
                tmp.unlink(missing_ok=True)
    tmp.replace(output)
    report = {'session_id': session_id, 'method': 'causal_rgbd_superpoint_lightglue_pnp',
              'frame_count': len(latencies), 'start_frame': start_frame, 'stride': stride,
              'coarse_retrieval': 'OpenCLIP plus SuperPoint' if scene_retrieval else 'SuperPoint votes',
              'covers_source': start_frame == 0 and stride == 1 and len(latencies) == len(source.times),
              'counts': dict(systems), 'pnp_depth_residual_median_m': float(np.median(errors)) if errors else None,
              'processing_p50_ms': float(np.median(latencies)), 'processing_p95_ms': float(np.percentile(latencies, 95)),
              'elapsed_s': time.perf_counter() - start, 'device': device, 'query_pose_files_used': False,
              'independent_accuracy_accepted': False, 'frames': str(output)}
    atomic_json(output.with_suffix('.json'), report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, default=MAP)
    parser.add_argument('--device', default='cpu')
    commands = parser.add_subparsers(dest='action', required=True)
    make = commands.add_parser('build')
    make.add_argument('--reference', type=Path, default=REFERENCE)
    make.add_argument('--mesh', type=Path, default=MESH)
    make.add_argument('--spacing', type=float, default=1.5)
    trial = commands.add_parser('replay')
    trial.add_argument('session')
    trial.add_argument('--source', type=Path)
    trial.add_argument('--start', type=int, default=0)
    trial.add_argument('--limit', type=int, default=180)
    trial.add_argument('--stride', type=int, default=1)
    trial.add_argument('--output', type=Path)
    trial.add_argument('--scene-retrieval', action='store_true')
    batch = commands.add_parser('replay-cohort')
    batch.add_argument('sessions', nargs='+')
    batch.add_argument('--limit', type=int, default=300)
    batch.add_argument('--scene-retrieval', action='store_true')
    args = parser.parse_args()
    import torch
    cv2.setNumThreads(3)
    cv2.setRNGSeed(1729)
    torch.set_num_threads(3)
    if args.action == 'build':
        if args.spacing <= 0:
            parser.error('spacing must be positive')
        report = build(args.map, args.reference, args.mesh, args.device, args.spacing)
    elif args.action == 'replay-cohort':
        for session in args.sessions:
            output = ROOT / 'audit' / f'visual-{session}.ndjson'
            print(json.dumps(replay(args.map, PROCESSED / session / 'rgbd', session,
                                    output, args.device, 0, args.limit, 1, args.scene_retrieval)), flush=True)
        return
    else:
        source = args.source or PROCESSED / args.session / 'rgbd'
        output = args.output or ROOT / 'audit' / f'visual-{args.session}.ndjson'
        report = replay(args.map, source, args.session, output, args.device, args.start, args.limit, args.stride, args.scene_retrieval)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
