"""Run prepared first-session RGB-D and camera poses through DAAAM, Hydra and DAM.

Defaults to the historical 9,940-frame dataset and its motion masks.
All Python entry code and configuration are under new-system/first-session/.
Third-party packages, weights, compiled plugins and input data remain external.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
RUNTIME = PROJECT/'daaam-runtime'
SESSION = PROJECT/'data/processed-recordings/20260813_152548'
CODE = ROOT/'first-session'


def bootstrap(gpu):
    """Activate the installed user environment without importing old tool code."""
    home = Path.home()
    python = home/'.venvs/daaam/bin/python'
    workspace = home/'daaam-ws'
    if not python.is_file():
        raise FileNotFoundError(f'DAAAM environment not found: {python}')
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='8', PARK_FIRST_SESSION_ENV='1')
    env['PATH'] = os.pathsep.join([str(python.parent), str(RUNTIME/'env/bin'), env.get('PATH', '')])
    env['LD_LIBRARY_PATH'] = os.pathsep.join([str(workspace/'install/lib'), str(RUNTIME/'env/lib'), env.get('LD_LIBRARY_PATH', '')])
    env['PYTHONPATH'] = os.pathsep.join([str(workspace/'src/hydra/python/src'), str(workspace/'build/hydra/python'),
                                       str(workspace/'src/spark_dsg/python'), env.get('PYTHONPATH', '')])
    if os.environ.get('PARK_FIRST_SESSION_ENV') != '1' or sys.prefix != str(python.parent.parent):
        os.execve(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]], env)
    os.environ.update(env)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_inputs(dataset, limit, *, motion_evidence_dir=SESSION/'mapping-1/motion-evidence'):
    """Check full pose/time coverage and selected RGB-D paths; never invent poses."""
    import numpy as np
    from PIL import Image
    manifest = json.loads((dataset/'manifest.json').read_text())
    timestamps = np.array(json.loads((dataset/'timestamps.json').read_text()))
    poses = np.loadtxt(dataset/'pose/poses.txt').reshape(-1, 4, 4)
    camera = json.loads((dataset/'camera_info.json').read_text())
    total = int(manifest['frames'])
    count = total if limit is None else min(limit, total)
    if count <= 0 or len(timestamps) != total or len(poses) != total:
        raise ValueError('Frame, pose or timestamp count mismatch')
    if not np.isfinite(timestamps).all() or not np.all(np.diff(timestamps) > 0) or not np.isfinite(poses).all():
        raise ValueError('Invalid poses or nonincreasing timestamps')
    if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError('Invalid homogeneous pose matrix')
    rotation = poses[:, :3, :3]
    if not np.allclose(np.transpose(rotation, (0, 2, 1))@rotation, np.eye(3), atol=1e-4) or not np.allclose(np.linalg.det(rotation), 1, atol=1e-4):
        raise ValueError('Invalid camera rotation')
    k = np.array(camera['intrinsics'])
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError('Invalid camera intrinsics')
    for i in range(count):
        for part, suffix in [('rgb', 'png'), ('depth', 'npy')]:
            path = dataset/part/f'{i:06d}.{suffix}'
            if not path.is_file():
                raise FileNotFoundError(path)
        motion = motion_evidence_dir/f'{int(float(timestamps[i])*1e9)}.bin'
        if not motion.is_file() or motion.stat().st_size != camera['width']*camera['height']:
            raise ValueError(f'Missing or invalid saved motion gate: {motion}')
    for i in sorted({0, count//2, count-1}):
        image = Image.open(dataset/'rgb'/f'{i:06d}.png')
        depth = np.load(dataset/'depth'/f'{i:06d}.npy')
        if image.size != (camera['width'], camera['height']) or depth.shape != image.size[::-1] or not np.isfinite(depth).all():
            raise ValueError(f'RGB-D shape/content mismatch at {i}')
    return {'session': manifest.get('session_id', SESSION.name), 'dataset': str(dataset),
            'motion_evidence_dir': str(motion_evidence_dir), 'available_frames': total,
            'selected_frames': count, 'width': camera['width'], 'height': camera['height'],
            'span_s': float(timestamps[count-1]-timestamps[0]), 'nominal_fps': manifest['nominal_fps'],
            'pose_method': manifest['selected_pose_method'], 'pose_sha256': digest(dataset/'pose/poses.txt'),
            'all_selected_rgb_depth_paths_present': True, 'finite_se3_poses_and_monotonic_times': True,
            'saved_motion_masks_checked': count, 'independent_map_accuracy_verified': False,
            'scope': 'Prepared RGB-D, camera poses and motion masks. Raw-bag export and pose estimation are separate stages.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New result folder, required except for --check-only')
    parser.add_argument('--dataset', type=Path, help='Prepared first-session dataset, paired with --motion-evidence-dir')
    parser.add_argument('--motion-evidence-dir', type=Path, help='Motion masks for the supplied dataset, paired with --dataset')
    parser.add_argument('--max-frames', type=int, help='Explicit smoke-test prefix; default runs all prepared frames')
    parser.add_argument('--gpu', type=int, default=4, help='Physical GPU; default 4')
    parser.add_argument('--drain-timeout', type=float, default=1800)
    parser.add_argument('--check-only', action='store_true', help='Check input without loading the mapping models')
    args = parser.parse_args()
    if (args.dataset is None) != (args.motion_evidence_dir is None):
        parser.error('--dataset and --motion-evidence-dir must be supplied together')
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error('--max-frames must be positive')
    if not args.check_only and args.output is None:
        parser.error('--output is required for mapping')
    bootstrap(args.gpu)
    dataset = (args.dataset or SESSION/'droid-dataset').expanduser().resolve()
    motion_evidence_dir = (args.motion_evidence_dir or SESSION/'mapping-1/motion-evidence').expanduser().resolve()
    report = check_inputs(dataset, args.max_frames, motion_evidence_dir=motion_evidence_dir)
    report['input_selection'] = 'historical defaults' if args.dataset is None else 'explicit paths'
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if args.check_only:
        return
    import yaml
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output/'input-check.json').write_text(json.dumps(report, indent=2)+'\n')
    config = yaml.safe_load((CODE/'config/pipeline.yaml').read_text())
    config['grounding'].update(cuda_device=str(args.gpu), cuda_devices=[str(args.gpu)])
    config['segmentation']['model_config_path'] = str(CODE/'config/fastsam-half.yaml')
    config['semantic_config_path'] = str(CODE/'config/labels-8192.yaml')
    config['labelspace_colors_path'] = str(CODE/'config/labels-8192.csv')
    config['dataset']['fps'] = report['nominal_fps']
    (output/'pipeline.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    hydra = yaml.safe_load((CODE/'config/hydra.yaml').read_text())
    hydra['active_window']['motion_detector']['verification_mask_dir'] = str(motion_evidence_dir)
    (output/'hydra.yaml').write_text(yaml.safe_dump(hydra, sort_keys=False))
    # The current validated native build supports the saved motion-gating config.
    # Record its checksum: binary identity with the Nov 7 historical run is not asserted.
    plugin = RUNTIME/'recovery-quality-20261110/native/lib/libkhronos.so'
    proof = json.loads((RUNTIME/'recovery-quality-20261110/native-runtime-validation.json').read_text())
    if digest(plugin) != proof['plugin_sha256']:
        raise ValueError('Native plugin changed since its saved runtime validation')
    env = os.environ.copy()
    env['DAAAM_KHRONOS_PLUGIN_PATH'] = str(plugin)
    cmd = [sys.executable, '-u', str(CODE/'pipeline.py'), '--dataset', str(dataset),
           '--output', str(output/'map'), '--max-frames', str(report['selected_frames']),
           '--scale', '1', '--parallel-hydra', '--overlap-hydra', '--prefetch',
           '--pipeline-config', str(output/'pipeline.yaml'), '--hydra-config', str(output/'hydra.yaml'),
           '--drain-timeout', str(args.drain_timeout)]
    (output/'command.json').write_text(json.dumps({'command': cmd, 'physical_gpu': args.gpu,
        'native_plugin': str(plugin), 'plugin_sha256': digest(plugin),
        'source_entry_sha256': digest(CODE/'pipeline.py'), 'saved_input_provenance': report['scope'],
        'input_selection': report['input_selection'], 'motion_evidence_dir': str(motion_evidence_dir),
        'third_party_source_has_historical_modifications': True}, indent=2)+'\n')
    started = time.monotonic()
    log = output/'mapping.log'
    with log.open('w') as stream:
        process = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
        while process.poll() is None:
            print(f'Mapping running ({time.monotonic()-started:.0f}s); log: {log}', flush=True)
            time.sleep(20)
    if process.returncode:
        raise RuntimeError(f'Mapping exited {process.returncode}; inspect {log}')
    result = json.loads((output/'map/end-to-end-report.json').read_text())
    for key in ['input_frames', 'processed_frames', 'hydra_successful_steps', 'native_fused_inputs']:
        if result.get(key) != report['selected_frames']:
            raise RuntimeError(f'Incomplete {key}: {result.get(key)}')
    result['process_wall_s'] = time.monotonic()-started
    result['limitations'] = [
        'Mapping uses the supplied camera poses and motion masks. Geometry/identity accuracy is not independently verified.',
        'Loop-closure configuration is not established by the input manifest.',
        'This is a prepared-input mapping run; raw-bag export and pose estimation are not regenerated.']
    (output/'result.json').write_text(json.dumps({k: v for k, v in result.items()
        if k not in ['caption_latency_samples', 'final_semantic_accounting']}, indent=2)+'\n')
    print(f'Mapping finished: {output}/result.json', flush=True)


if __name__ == '__main__':
    main()
