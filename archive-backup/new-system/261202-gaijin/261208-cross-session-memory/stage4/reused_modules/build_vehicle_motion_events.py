"""Compatibility import for the current activity implementation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "realtime"))
from activity import build_vehicle_motion_events as _module

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
