"""Build a read-only browser preview from the two independent fast-remap outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np

HERE = Path(__file__).resolve().parent
REMAP = HERE.parent
VIEWER = REMAP.parent / 'viewer'
SESSIONS = {'20260813_152548': '第 1 期 · 2026-08-13', '20260827_151638': '第 2 期 · 2026-08-27'}
PLY_TYPES = {
    'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1',
    'short': 'i2', 'int16': 'i2', 'ushort': 'u2', 'uint16': 'u2',
    'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4',
    'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8',
}


def write_atomic(destination: Path, text: str):
    with NamedTemporaryFile('w', dir=destination.parent, encoding='utf-8', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(destination, data):
    write_atomic(destination, json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False))


def read_mesh(path: Path):
    """Read the colored, triangular Open3D PLY export without importing Open3D."""
    properties = {}
    counts = {}
    format_name = None
    with path.open('rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ValueError(f'Missing PLY signature in {path}')
        current = None
        for raw in stream:
            keys = raw.decode('ascii').split()
            if not keys:
                continue
            command, *args = keys
            if command == 'end_header':
                break
            if command == 'format':
                format_name = args[0]
            elif command == 'element':
                current, count = args
                counts[current] = int(count)
                properties[current] = []
            elif command == 'property':
                properties[current].append(args)
        else:
            raise ValueError(f'Missing PLY end_header in {path}')

        if list(counts) != ['vertex', 'face'] or min(counts.values()) <= 0:
            raise ValueError('Expected nonempty vertex and face elements')
        attributes = properties['vertex']
        if any(len(row) != 2 for row in attributes):
            raise ValueError('Expected scalar vertex properties')
        names = [name for _, name in attributes]
        dimensions = ('x', 'y', 'z')
        channels = ('red', 'green', 'blue')
        if not set((*dimensions, *channels)).issubset(names):
            raise ValueError('Expected x/y/z plus three vertex colors')
        face_properties = properties['face']
        if (len(face_properties) != 1 or len(face_properties[0]) != 4 or face_properties[0][0] != 'list'
                or face_properties[0][3] not in {'vertex_indices', 'vertex_index'}):
            raise ValueError('Expected a single vertex-index list per triangular face')
        _, count_type, index_type, _ = face_properties[0]
        if format_name == 'ascii':
            selected = [names.index(name) for name in (*dimensions, *channels)]
            rows = np.loadtxt(stream, max_rows=counts['vertex'], usecols=selected, ndmin=2)
            vertices, colors = rows[:, :3], rows[:, 3:]
            face_rows = np.loadtxt(stream, max_rows=counts['face'], dtype=np.int64, ndmin=2)
            if face_rows.shape[1] != 4:
                raise ValueError('Expected all triangular faces')
            face_sizes, faces = face_rows[:, 0], face_rows[:, 1:]
        elif format_name in {'binary_little_endian', 'binary_big_endian'}:
            endian = '<' if format_name == 'binary_little_endian' else '>'
            vertex_dtype = np.dtype([(name, endian + PLY_TYPES[kind]) for kind, name in attributes])
            rows = np.fromfile(stream, dtype=vertex_dtype, count=counts['vertex'])
            vertices = np.column_stack([rows[name] for name in dimensions])
            colors = np.column_stack([rows[name] for name in channels])
            face_dtype = np.dtype([('size', endian + PLY_TYPES[count_type]), ('indices', endian + PLY_TYPES[index_type], (3,))])
            face_rows = np.fromfile(stream, dtype=face_dtype, count=counts['face'])
            face_sizes, faces = face_rows['size'], face_rows['indices']
        else:
            raise ValueError(f'Unsupported PLY format {format_name!r}')
    if len(vertices) != counts['vertex'] or len(faces) != counts['face'] or not np.all(face_sizes == 3):
        raise ValueError('Truncated mesh or non-triangular faces')
    if not np.isfinite(vertices).all() or not np.isfinite(colors).all() or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError('Invalid vertex, color or face values')
    property_types = dict((name, kind) for kind, name in attributes)
    if all(PLY_TYPES[property_types[name]].startswith('f') for name in channels):
        colors = colors * 255 if colors.max() <= 1 else colors
    if colors.min() < 0 or colors.max() > 255:
        raise ValueError('Expected RGB colors in [0, 255] or float colors in [0, 1]')
    return vertices, colors, faces


def cluster_mesh(vertices, colors, faces, voxel):
    # Same display-only clustering principle as the backed-up v2 renderer.
    cells = np.floor(vertices / voxel).astype(np.int32)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    reduced = inverse[faces]
    different = (reduced[:, 0] != reduced[:, 1]) & (reduced[:, 1] != reduced[:, 2]) & (reduced[:, 0] != reduced[:, 2])
    reduced = reduced[different]
    _, indices = np.unique(np.sort(reduced, axis=1), axis=0, return_index=True)
    reduced = reduced[np.sort(indices)]
    if not len(reduced):
        raise ValueError('The display voxel removed every triangle')

    used, remapped = np.unique(reduced, return_inverse=True)
    def means(arr):
        return np.column_stack([np.bincount(inverse, weights=arr[:, axis])[used] / counts[used] for axis in range(3)])

    return {'v': np.round(means(vertices), 3).tolist(), 'rgb': np.round(means(colors)).astype(np.uint8).tolist(),
            'f': remapped.reshape(-1, 3).tolist()}


def display_mesh(path, voxel, face_limit):
    vertices, colors, faces = read_mesh(path)
    while True:
        mesh = cluster_mesh(vertices, colors, faces, voxel)
        if len(mesh['f']) <= face_limit:
            break
        voxel = round(voxel * 1.25, 3)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return mesh, {
        'source_vertices': len(vertices), 'source_faces': len(faces), 'source_sha256': digest,
        'display_vertices': len(mesh['v']), 'display_faces': len(mesh['f']), 'display_voxel_m': voxel,
    }


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def semantic_display(session_id, remap):
    source = remap / 'semantic'
    report = read_json(source / f'{session_id}-report.json')
    if not report:
        return None, []
    records = read_json(source / f'{session_id}-candidates.json').get('tracks', [])
    points = []
    for track in records:
        xyz = track.get('position_m')
        name = track.get('class_name')
        ident = track.get('track_id')
        if not isinstance(xyz, list) or len(xyz) != 3 or any(number(value) is None for value in xyz):
            continue
        if not isinstance(name, str) or name in {'person', 'rider'} or type(ident) not in (int, str):
            continue
        points.append({'id': str(ident), 'class_name': name, 'position': xyz,
                       'confidence': number(track.get('confidence')), 'support_count': number(track.get('support_count')),
                       'truncated_only': track.get('truncated_only') is True})
    return {
        'method': report.get('method') if isinstance(report.get('method'), str) else None,
        'dataset_frames': number(report.get('dataset_frames')), 'wall_s': number(report.get('wall_s')),
        'inferred_frames': number(report.get('counts', {}).get('inferred_frames')),
        'tracking_median_ms': number(report.get('inference_and_tracking_p50_ms')),
        'sampled_frames_per_wall_second': number(report.get('sampled_frames_per_wall_second')),
        'input_frames_per_wall_second': number(report.get('input_frames_per_wall_second')),
        'candidate_count': len(points),
    }, points


def build_page(destination):
    source = (VIEWER / 'index.html').read_text(encoding='utf-8')
    head, separator, _ = source.partition('</head>')
    if not separator or 'plotly.js' not in head:
        raise ValueError('The v2 viewer no longer contains the offline Plotly bundle')
    head = re.sub(r'<title>[^<]+</title>', '<title>园区两期重建 · RGB-D</title>', head, count=1)
    layout = (HERE / 'layout.html').read_text(encoding='utf-8')
    write_atomic(destination, f'{head}<link rel="stylesheet" href="/fast-remap/remap.css"></head>{layout}')


def build(remap, output, voxel, face_limit, weighted):
    output.mkdir(parents=True, exist_ok=True)
    routes = []
    prefix = 'weighted-' if weighted else ''
    for session_id, label in SESSIONS.items():
        folder = (remap / 'quality-restored' / session_id / 'weighted' if weighted
                  else remap / 'results' / session_id)
        ply = folder / 'mesh.ply'
        entry = {'session_id': session_id, 'label': label, 'ready': all(
            (folder / name).is_file() for name in ('mesh.ply', 'mesh.metrics.json', 'mesh.frames.json'))}
        if entry['ready']:
            mesh, diagnostics = display_mesh(ply, voxel, face_limit)
            geometry, route = render_geometry(folder, session_id, weighted)
            semantic, points = (None, []) if weighted else semantic_display(session_id, remap)
            data = {
                'session_id': session_id, 'label': label, 'coordinates': 'map_v1',
                'mesh': mesh, 'route': route, 'geometry': geometry, 'mesh_info': diagnostics,
                'semantic': semantic, 'candidate_points': points,
            }
            if weighted:
                data['depth_check'] = depth_check(folder, diagnostics['source_sha256'])
                data['full_mesh_download'] = f'/fast-remap/weighted-{session_id}.ply'
            write_json(output / f'{prefix}{session_id}.json', data)
            entry['display_faces'] = diagnostics['display_faces']
        routes.append(entry)
    build_page(output / 'index.html')
    write_json(output / f'{prefix}manifest.json', {'sessions': routes})
    return routes


def depth_check(folder, digest):
    document = read_json(folder / 'mesh.comparison.json')
    candidate = document['meshes']['candidate']
    if candidate['sha256'] != digest or not document['against_historical']['candidate']['gate_pass']:
        raise ValueError('The full-frame preview requires a validated mesh')
    historical = document['meshes']['historical']
    return {'frames': len(document['sample_frames']), 'rays': candidate['query_rays'],
            'coverage_before': historical['coverage'], 'coverage_after': candidate['coverage'],
            'within_10cm_before': historical['fraction_within_m']['0.1'],
            'within_10cm_after': candidate['fraction_within_m']['0.1'],
            'median_error_before_m': historical['p50_abs_depth_m'],
            'median_error_after_m': candidate['p50_abs_depth_m']}


def render_geometry(folder, session_id, weighted):
    # Geometry exports are already in map_v1. This renderer only reads coordinates.
    report = read_json(folder / 'mesh.metrics.json')
    replay = read_json(folder / 'mesh.frames.json')
    alignment = np.asarray(report['target_from_recording'])
    if alignment.shape != (4, 4) or not np.isfinite(alignment).all() or report['old_mesh_used'] is not False:
        raise ValueError('Expected a new RGB-D mesh and an explicit finite pose alignment')
    if session_id == '20260813_152548' and not np.allclose(alignment, np.eye(4)):
        raise ValueError('The first recording must use the reference world coordinates')
    if session_id == '20260827_151638' and not report.get('pose_transform'):
        raise ValueError('The second recording must record its alignment to map_v1')
    if weighted and (report['resolution'] != [1280, 720] or report['skipped_frames'] != 0
                     or replay['integrated_frame_indices'] != list(range(report['source_dataset_frames']))):
        raise ValueError('The full-frame preview requires all original 1280×720 frames')
    positions = np.asarray(replay['integrated_camera_positions_m'])
    if (positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all()
            or len(positions) != report['integrated_frames'] or not len(positions)):
        raise ValueError('Expected a finite world-frame camera trajectory')
    indices = np.linspace(0, len(positions) - 1, min(1800, len(positions)), dtype=int)
    route = np.round(positions[indices], 3).tolist()
    return {
        'camera_positions': len(positions), 'display_route_points': len(route),
        'integrated_frames': number(report.get('integrated_frames')),
        'source_frames': number(report.get('source_frames')),
        'source_duration_s': number(report.get('source_duration_s')),
        'source_path_length_m': number(report.get('source_path_length_m')),
        'voxel_m': number(report.get('voxel_size_m')), 'wall_s': number(report.get('elapsed_s')),
        'resolution': report.get('resolution'),
    }, route


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--remap', type=Path, default=REMAP)
    parser.add_argument('--output', type=Path, default=HERE)
    parser.add_argument('--display-voxel', type=float)
    parser.add_argument('--face-limit', type=int)
    parser.add_argument('--weighted', action='store_true', help='publish validated full-frame weighted maps')
    args = parser.parse_args()
    if args.display_voxel is None:
        args.display_voxel = .28 if args.weighted else .22
    if args.face_limit is None:
        args.face_limit = 260_000 if args.weighted else 160_000
    if not math.isfinite(args.display_voxel) or args.display_voxel < 0.01 or args.face_limit < 1:
        parser.error('Require a finite display voxel of at least 0.01 m and a positive face limit')
    print(json.dumps(build(args.remap, args.output, args.display_voxel, args.face_limit, args.weighted), ensure_ascii=False))
