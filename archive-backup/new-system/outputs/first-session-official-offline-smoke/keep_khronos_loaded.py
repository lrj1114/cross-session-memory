"""Run the upstream CLI while retaining the native plugin through map save."""
import runpy
import sys
from pathlib import Path

import hydra_python


def keep_registered_until_exit():
    print("Compatibility: retaining Khronos objects through pipeline shutdown", flush=True)


hydra_python.deinit_plugins = keep_registered_until_exit
upstream_script = Path(sys.argv[1]).resolve(strict=True)
sys.argv = [str(upstream_script), *sys.argv[2:]]
runpy.run_path(str(upstream_script), run_name="__main__")
