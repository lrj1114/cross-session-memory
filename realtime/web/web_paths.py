"""Workspace and runtime locations shared by the viewer and legacy services."""

import os
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
RUNTIME_ROOT = Path(os.environ.get("DAAAM_RUNTIME_ROOT", PROJECT / "daaam-runtime")).expanduser().resolve()
SCENE_ROOT = RUNTIME_ROOT / "multi-session-20261031"


def runtime_artifact(value):
    """Find a recorded artifact using its path inside the runtime tree."""
    path = Path(value)
    if path.is_absolute() and path.is_relative_to(RUNTIME_ROOT):
        return path
    if "daaam-runtime" in path.parts:
        anchor = path.parts.index("daaam-runtime")
        return RUNTIME_ROOT.joinpath(*path.parts[anchor + 1:])
    return RUNTIME_ROOT.parent / path
