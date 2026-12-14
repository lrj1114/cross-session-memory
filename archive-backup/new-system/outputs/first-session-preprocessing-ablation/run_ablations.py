"""Run three single-variable comparisons against the saved 180-frame mask-off map."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
BASE = ROOT.parent / 'first-session-motion-mask-ab'
INPUTS = ROOT / 'inputs'
RUNS = ROOT / 'runs'
BRANCHES = ('baseline-repeat', 'no-rectification', 'full-resolution', 'no-stride')
FRAME_KEYS = ('input_frames', 'processed_frames', 'hydra_successful_steps', 'native_fused_inputs')


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def get_baseline():
    experiment = read_json(BASE / 'experiment.json')
    assert experiment['frames'] == 180
    command = read_json(BASE / 'mask-off/command.json')['command']
    assert digest(Path(command[3])) == experiment['pipeline_source_sha256']
    assert digest(BASE / 'pipeline.yaml') == experiment['shared_pipeline_sha256']
    plugin = read_json(BASE / 'mask-off/map/hydra_output/native-plugin.json')
    plugin_path = Path(plugin['path'])
    assert digest(plugin_path) == plugin['sha256'] == experiment['native_plugin_sha256']
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(experiment['physical_gpu'])
    common = {
        'shared_interval_first_timestamp_s': read_json(Path(experiment['dataset']) / 'timestamps.json')[0],
        'shared_interval_last_timestamp_s': read_json(Path(experiment['dataset']) / 'timestamps.json')[179],
        'baseline_map': str(BASE / 'mask-off/map'),
        'baseline_repeat_map': str(RUNS / 'baseline-repeat/map'),
        'mask_on_map': str(BASE / 'mask-on/map'),
        'baseline_experiment': str(BASE / 'experiment.json'),
        'native_plugin': plugin,
        'physical_gpu': experiment['physical_gpu'],
        'runtime_configs': {
            'pipeline': str(BASE / 'pipeline.yaml'),
            'hydra': str(BASE / 'mask-off/hydra.yaml'),
        },
        'branches': {
            'baseline-repeat': 'Repeat the original 180-frame control with no data or configuration changes.',
            'no-rectification': 'Same 180 frame pairs and poses, original lens distortion retained.',
            'full-resolution': 'Same 180 frame pairs and poses, rectified full sensor image grid.',
            'no-stride': 'Same source time interval, reconstructed with all eligible RGB-D pairs. At added timestamps, evaluate the same DROID pose trajectory by interpolation.',
        },
    }
    return common, command


def run_branch(name, common, base_cmd):
    repeat = name == 'baseline-repeat'
    dataset = Path(base_cmd[base_cmd.index('--dataset') + 1]) if repeat else INPUTS / name
    output = RUNS / name
    output.mkdir(exist_ok=False)
    manifest = read_json(dataset / 'manifest.json')
    frames = 180 if repeat else int(manifest['frames'])
    times = read_json(dataset / 'timestamps.json')[:frames]
    assert len(times) == frames and all(a < b for a, b in zip(times, times[1:]))
    assert times[0] == common['shared_interval_first_timestamp_s']
    assert times[-1] == common['shared_interval_last_timestamp_s']
    if name == 'no-stride':
        assert frames > 180
    else:
        assert frames == 180
    cmd = base_cmd.copy()
    options = {'--dataset': dataset, '--output': output / 'map', '--max-frames': frames,
               '--drain-timeout': 180}
    for flag, value in options.items():
        cmd[cmd.index(flag) + 1] = str(value)
    env = dict(os.environ, DAAAM_KHRONOS_PLUGIN_PATH=common['native_plugin']['path'])
    write_json(output / 'command.json', {'command': cmd, 'physical_gpu': common['physical_gpu'],
                                          'input_frames': frames})
    started = time.monotonic()
    with (output / 'mapping.log').open('x') as log:
        completed = subprocess.run(cmd, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
    result = {'returncode': completed.returncode, 'process_wall_s': time.monotonic() - started}
    filename = output / 'map/end-to-end-report.json'
    if filename.is_file():
        report = read_json(filename)
        result.update({key: report.get(key) for key in FRAME_KEYS})
        result['steady_frames_per_second'] = report['frame_loop_timing'].get('steady_frames_per_second')
        result['semantic_drain'] = report['semantic_drain']
        result['counts_passed'] = all(result[key] == frames for key in FRAME_KEYS)
        plugin = read_json(output / 'map/hydra_output/native-plugin.json')
        result['same_native_plugin'] = plugin == common['native_plugin']
    write_json(output / 'execution.json', result)
    return result


def main():
    RUNS.mkdir(exist_ok=True)
    common, base_cmd = get_baseline()
    write_json(ROOT / 'experiment.json', common)
    status = {'state': 'waiting-for-inputs', 'pid': os.getpid(), 'results': {}, 'active_case': None}
    status_file = ROOT / 'status.json'
    write_json(status_file, status)
    for name in BRANCHES:
        deadline = time.monotonic() + 900
        while name != 'baseline-repeat' and not (INPUTS / name / 'READY').exists():
            if time.monotonic() >= deadline:
                status['state'] = 'input-timeout'
                write_json(status_file, status)
                raise RuntimeError(f'Timed out waiting for {name}')
            time.sleep(4)
        status.update(state='running', active_case=name)
        write_json(status_file, status)
        print(f'Running {name}', flush=True)
        result = run_branch(name, common, base_cmd)
        print(f'{name}: {json.dumps(result)}', flush=True)
        status['results'][name] = result
        write_json(status_file, status)
    status['active_case'] = None
    status['state'] = 'complete' if all(
        result['returncode'] == 0 and result.get('counts_passed') and result.get('same_native_plugin')
        for result in status['results'].values()
    ) else 'incomplete'
    write_json(status_file, status)


if __name__ == '__main__':
    main()
