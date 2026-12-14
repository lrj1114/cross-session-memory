"""Build DAAAM's standalone native dependency chain in user-owned prefixes."""
import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path('/home/jialianzheng')
WS = ROOT/'daaam-ws'
ENV = ROOT/'daaam-runtime/env'
PYENV = ROOT/'.venvs/daaam'
parser = argparse.ArgumentParser()
parser.add_argument('--from-package')
args = parser.parse_args()
env = os.environ.copy()
env.update(PATH=f'{PYENV}/bin:{ENV}/bin:'+env['PATH'],
           CC=str(ENV/'bin/x86_64-conda-linux-gnu-cc'),
           CXX=str(ENV/'bin/x86_64-conda-linux-gnu-c++'),
           LD_LIBRARY_PATH=f'{WS}/install/lib:{ENV}/lib',
           PKG_CONFIG_PATH=f'{ENV}/lib/pkgconfig')
packages = [
    ('config_utilities', 'config_utilities/config_utilities', ['-DCONFIG_UTILS_BUILD_DEMOS=OFF']),
    ('spatial_hash', 'spatial_hash', []),
    ('pose_graph_tools', 'pose_graph_tools/pose_graph_tools', []),
    ('spark_dsg', 'spark_dsg', ['-DSPARK_DSG_BUILD_EXAMPLES=OFF', '-DSPARK_DSG_BUILD_PYTHON=ON']),
    ('kimera_rpgo', 'kimera_rpgo', ['-DKIMERA_RPGO_BUILD_PYTHON_BINDINGS=OFF']),
    ('kimera_pgmo', 'kimera_pgmo/kimera_pgmo', ['-DCATKIN_GLOBAL_BIN_DESTINATION=bin']),
    ('teaserpp', 'teaser_plusplus', ['-DBUILD_DOC=OFF', '-DBUILD_PYTHON_BINDINGS=OFF']),
    ('small_gicp', 'small_gicp', []),
    ('hydra', 'hydra', ['-DHYDRA_ENABLE_PYTHON=ON', '-DHYDRA_ENABLE_EVAL=OFF', '-DHYDRA_ENABLE_ROS_INSTALL_LAYOUT=OFF']),
    ('khronos', 'khronos/khronos', []),
]
logs = WS/'logs'
logs.mkdir(parents=True, exist_ok=True)
enabled = args.from_package is None
for name, source, options in packages:
    if name == args.from_package:
        enabled = True
    if not enabled:
        continue
    build = WS/'build'/name
    common = [f'-DCMAKE_INSTALL_PREFIX={WS}/install',
              f'-DCMAKE_PREFIX_PATH={WS}/install;{ENV}',
              '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_TESTING=OFF',
              '-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF',
              '-DCMAKE_INSTALL_LIBDIR=lib',
              f'-DCMAKE_BUILD_RPATH={WS}/install/lib;{ENV}/lib',
              f'-DCMAKE_INSTALL_RPATH={WS}/install/lib;{ENV}/lib',
              f'-DPython_EXECUTABLE={PYENV}/bin/python',
              '-DCMAKE_POLICY_VERSION_MINIMUM=3.5']
    commands = [
        [str(ENV/'bin/cmake'), '-S', str(WS/'src'/source), '-B', str(build), '-G', 'Ninja', *common, *options],
        [str(ENV/'bin/cmake'), '--build', str(build), '-j', '16'],
        [str(ENV/'bin/cmake'), '--install', str(build)],
    ]
    print(f'Building {name}; log: {logs/name}.log', flush=True)
    with (logs/f'{name}.log').open('w') as log:
        for command in commands:
            log.write('COMMAND: '+' '.join(command)+'\n'); log.flush()
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                print((logs/f'{name}.log').read_text()[-7000:], flush=True)
                raise SystemExit(result.returncode)
    print(f'Installed {name}', flush=True)
