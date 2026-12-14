"""Summarize finished mapping runs and project saved trajectory centers into six source frames."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'first-session-motion-mask-ab'
SETUP = json.loads((BASE / 'experiment.json').read_text())
DATA = Path(SETUP['dataset'])
CASES = {
    'baseline': BASE / 'mask-off',
    'baseline-repeat': ROOT / 'runs/baseline-repeat',
    'mask-on': BASE / 'mask-on',
    'no-rectification': ROOT / 'runs/no-rectification',
    'full-resolution': ROOT / 'runs/full-resolution',
    'no-stride': ROOT / 'runs/no-stride',
}


def read(path):
    return json.loads(path.read_text())


def mesh_size(path):
    counts = {}
    with path.open() as stream:
        for line in stream:
            if line.split()[:1] == ['element']:
                _, element, count = line.split()
                counts[element] = int(count)
            if line.strip() == 'end_header':
                return counts
    raise ValueError(f'PLY header missing at {path}')


def summarize(run, reference_samples, poses, times, k):
    report = read(run / 'map/end-to-end-report.json')
    execution = read(run / 'execution.json')
    if execution['returncode'] != 0 or not execution['counts_passed']:
        raise ValueError(f'Incomplete run: {run}')
    graph = read(run / 'map/dsg.json')
    objects = [
        row for row in graph['nodes']
        if row['attributes'].get('type') == 'KhronosObjectAttributes'
    ]
    native_tracks = {}
    for row in objects:
        data = row['attributes']
        stamps = data.get('trajectory_timestamps') or []
        positions = data.get('trajectory_positions') or []
        assert len(stamps) == len(positions)
        if stamps:
            by_time = {}
            for stamp, position in zip(stamps, positions):
                by_time.setdefault(stamp, []).append(position)
            native_tracks[str(row['id'])] = by_time
    samples = []
    for item in reference_samples:
        index = item['frame_index']
        stamp = int(times[index]*1e9)
        pose = poses[index]
        x0, y0, x1, y1 = item['bbox_xyxy']
        projected = []
        for node_id, track in native_tracks.items():
            for position in track.get(stamp, ()):
                camera = pose[:3,:3].T @ (np.asarray(position)-pose[:3,3])
                if camera[2] <= 0:
                    continue
                pixel = k @ (camera/camera[2])
                projected.append({'node_id': node_id, 'pixel_xy': pixel[:2].tolist(),
                                  'in_target_box': bool(x0 <= pixel[0] <= x1 and y0 <= pixel[1] <= y1)})
        samples.append({'frame_index': index, 'projected_track_centers': projected})
    dataset = Path(report['dataset'])
    intrinsics = read(dataset / 'camera_info.json')
    input_times = read(dataset / 'timestamps.json')
    frame_count = report['input_frames']
    return {
        'dataset': str(dataset),
        'input_width': intrinsics['width'],
        'input_height': intrinsics['height'],
        'input_frames': frame_count,
        'native_fused_frames': report['native_fused_inputs'],
        'span_s': input_times[frame_count-1] - input_times[0],
        'consecutive_input_frame_rate_hz': (frame_count-1)/(input_times[frame_count-1] - input_times[0]),
        'process_s': execution['process_wall_s'],
        'steady_frames_per_second': report['frame_loop_timing']['steady_frames_per_second'],
        'semantic_drain_finished': report['semantic_drain'].get('finished', False),
        'mesh': mesh_size(run / 'map/hydra_output/backend/mesh.ply'),
        'object_nodes_by_partition': dict(Counter(str(row['partition']) for row in objects)),
        'native_dynamic_tracks_saved': len(native_tracks),
        'sample_frames_with_track_center_in_box': sum(
            any(p['in_target_box'] for p in item['projected_track_centers']) for item in samples
        ),
        'sample_review': samples,
    }


def main():
    refs = read(BASE / 'source-sample-annotations.json')['frames']
    poses = np.loadtxt(DATA / 'pose/poses.txt').reshape(-1, 4, 4)
    times = read(DATA / 'timestamps.json')
    k = np.asarray(read(DATA / 'camera_info.json')['intrinsics'])
    result = {
        'sample_review_scope': 'Coarse visual boxes on six preselected frames of one white-shirt pedestrian. Exact input timestamp match, no interpolation of saved tracks and no occlusion test.',
        'case_results': {name: summarize(run, refs, poses, times, k) for name, run in CASES.items()},
    }
    (ROOT / 'run-metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
