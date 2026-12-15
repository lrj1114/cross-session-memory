"""Compatibility import for the current activity implementation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "realtime"))
from activity import object_quality as _module

sys.modules[__name__] = _module
