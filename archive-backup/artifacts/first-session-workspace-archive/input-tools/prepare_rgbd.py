"""Compatibility entry; implementation is in new-system/preprocessing/."""
from pathlib import Path
import runpy

_IMPL = Path(__file__).resolve().parents[1]/"preprocessing"/'export_rgbd.py'
if __name__ == "__main__":
    runpy.run_path(str(_IMPL), run_name="__main__")
else:
    globals().update(runpy.run_path(str(_IMPL)))
