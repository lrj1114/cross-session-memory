"""Single dispatcher for per-session preprocessing; expensive stages are explicit."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STAGES = {
    'inspect': ('inspect_recording.py', 'Check source files and metadata'),
    'audit': ('audit_streams.py', 'Audit source timestamps and bag indexes'),
    'export': ('export_rgbd.py', 'Native-size consecutive RGB-D, color optical Z in metres'),
    'poses': ('estimate_poses.py', 'Estimate camera poses with external DROID-SLAM'),
    'orient': ('orient_world.py', 'Apply one fixed world coordinate transform'),
    'assemble': ('dataset.py', 'Assemble and validate a prepared dataset'),
    'check': ('dataset.py', 'Check a prepared dataset without running models'),
    'compare-poses': ('compare_poses.py', 'Optional internal candidate ranking'),
    'motion': ('motion_evidence.py', 'Optional CUSTOM motion gate; not an official prerequisite'),
    'legacy-export': ('legacy/export_rgbd.py', 'Historical stride/resize/source-Z reproduction ONLY'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog='After STAGE, use --help for its arguments.')
    parser.add_argument('--python', default=str(Path.home()/'.venvs/daaam/bin/python'),
                        help='Interpreter containing the SDK and DAAAM dependencies')
    parser.add_argument('--gpu', help='Optional CUDA_VISIBLE_DEVICES value, e.g. 4')
    parser.add_argument('stage', choices=STAGES, help='; '.join(f'{k}: {v[1]}' for k, v in STAGES.items()))
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    python = Path(args.python).expanduser()
    if not python.is_file():
        parser.error(f'Interpreter missing: {python}; provide --python before STAGE')
    env = os.environ.copy()
    if args.gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = args.gpu
    project = HERE.parents[1]
    libraries = [Path.home()/'daaam-ws/install/lib', project/'daaam-runtime/env/lib']
    env['LD_LIBRARY_PATH'] = os.pathsep.join([*(str(p) for p in libraries), env.get('LD_LIBRARY_PATH', '')])
    extra = [args.stage] if args.stage in ('assemble', 'check') else []
    return subprocess.call([str(python), str(HERE/STAGES[args.stage][0]), *extra, *args.arguments], env=env)


if __name__ == '__main__':
    sys.exit(main())
