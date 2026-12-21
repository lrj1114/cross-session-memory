"""Rebuild /guide/latest.html after a cumulative QA refresh. Safe to retry independently."""

from __future__ import annotations

import filecmp
import shutil
import subprocess
import sys
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from publish_latest_showcase import GUIDE_DIR, link
from workspace_paths import CURRENT_PATROL, HERE


def _install_file(source, destination):
    tmp = destination.with_name(f".new-{uuid4().hex}")
    try:
        shutil.copyfile(source, tmp)
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)


def _digest(index):
    with index.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def install(
    stage, index, expected_hash, *, guide=GUIDE_DIR, target=CURRENT_PATROL / "showcase"
):
    """Publish only new assets, then atomically switch the latest page. Preserve all historical aliases."""
    target.mkdir(parents=True, exist_ok=True)
    guide.mkdir(parents=True, exist_ok=True)
    for alias in (stage / "guide").iterdir():
        if alias.suffix.lower() in {".md", ".html"}:
            continue
        source = alias.resolve(strict=True)
        existing = guide / alias.name
        if existing.is_file():
            if existing.resolve() == source or filecmp.cmp(
                source, existing, shallow=False
            ):
                continue
            raise ValueError(
                f"Existing asset conflicts with the new patrol: {existing}"
            )
        if source.is_relative_to(stage):
            _install_file(source, target / alias.name)
            source = target / alias.name
        link(source, alias.name, guide_dir=guide)
    if _digest(index) != expected_hash:
        raise RuntimeError(
            "QA index changed during map publication. Retry with the latest index."
        )
    page = target / "latest_showcase.html"
    _install_file(stage / "output/latest_showcase.html", page)
    link(page, "latest.html", guide_dir=guide)


def main():
    index = CURRENT_PATROL / "memory.sqlite3"
    expected = _digest(index)
    with TemporaryDirectory(dir=CURRENT_PATROL, prefix="showcase-build-") as temp:
        stage = Path(temp).resolve()
        subprocess.run(
            [
                sys.executable,
                str(HERE / "publish_latest_showcase.py"),
                "--current-index",
                str(index),
                "--run-dir",
                str(HERE / "runs/full-0827-v42/live/instances"),
                "--db",
                str(HERE / "runs/memory-v42.sqlite3"),
                "--stage-dir",
                str(stage),
            ],
            check=True,
        )
        install(stage, index, expected)
    print(f"[publish] {GUIDE_DIR / 'latest.html'} · QA sha256={expected}")


if __name__ == "__main__":
    main()
