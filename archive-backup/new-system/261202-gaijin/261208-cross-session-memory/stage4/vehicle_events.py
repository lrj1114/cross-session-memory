"""Compatibility import for the current activity implementation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "realtime"))
from activity import vehicle_events as _module

sys.modules[__name__] = _module
