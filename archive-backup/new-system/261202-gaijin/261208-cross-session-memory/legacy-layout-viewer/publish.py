#!/usr/bin/env python3
"""Register the new two-period page in the existing local guide."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
GUIDE = PROJECT / "daaam-runtime/multi-session-20261031/technical-guide"
PAGE_NAME = "全期地图-20260813-0827-两期版.html"
ASSET_NAME = re.compile(r"park-memory-two-period-[a-zA-Z0-9_.-]+\.(?:html|svg|png|md|drawio|json|csv|pdf)")


def read_manifest(manifest: Path) -> dict[str, str]:
    document = json.loads(manifest.read_text(encoding="utf-8"))
    assets = document.get("assets")
    if not isinstance(assets, dict):
        raise ValueError("Manifest must contain an assets object")
    for name, source in assets.items():
        if not ASSET_NAME.fullmatch(name):
            raise ValueError(f"Invalid guide asset name: {name!r}")
        if not isinstance(source, str) or Path(source).is_absolute() or ".." in Path(source).parts:
            raise ValueError(f"Expected a project-relative source for {name}")
        source_path = (PROJECT / source).resolve(strict=True)
        if PROJECT not in source_path.parents or not source_path.is_file():
            raise ValueError(f"Expected a workspace file for {name}")
    return assets


def expected_link(source: Path, destination: Path) -> bool:
    return destination.is_symlink() and destination.resolve() == source.resolve()


def plan(guide: Path, page: Path, manifest: Path) -> list[tuple[Path, Path]]:
    if not guide.is_dir():
        raise FileNotFoundError(guide)
    page = page.resolve(strict=True)
    if HERE not in page.parents or not page.is_file() or page.suffix.lower() != ".html":
        raise ValueError(f"Expected the generated HTML in {HERE}")
    links = [(PROJECT / source, guide / name) for name, source in read_manifest(manifest).items()]
    links.append((page, guide / PAGE_NAME))
    for source, destination in links:
        if (destination.exists() or destination.is_symlink()) and not expected_link(source, destination):
            raise FileExistsError(f"Existing guide entry differs: {destination}")
    return links


def publish(links: list[tuple[Path, Path]]) -> int:
    added = []
    try:
        # Show the page after its evidence links exist.
        for source, destination in links:
            if expected_link(source, destination):
                continue
            try:
                destination.symlink_to(os.path.relpath(source, destination.parent))
            except FileExistsError:
                if expected_link(source, destination):
                    continue
                raise
            added.append((source, destination))
    except OSError:
        for source, destination in reversed(added):
            if expected_link(source, destination):
                destination.unlink()
        raise
    return len(added)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", type=Path, default=HERE / PAGE_NAME)
    parser.add_argument("--manifest", type=Path, default=HERE / "publish-manifest.json")
    parser.add_argument("--guide", type=Path, default=GUIDE)
    parser.add_argument("--check", action="store_true", help="Check sources and guide conflicts")
    args = parser.parse_args()
    links = plan(args.guide.resolve(), args.page, args.manifest)
    if args.check:
        print(f"Checked {len(links)} guide links for {PAGE_NAME}")
        return
    created = publish(links)
    print(f"Created {created} of {len(links)} guide links")
    print(f"http://localhost:8766/guide/{quote(PAGE_NAME)}")


if __name__ == "__main__":
    main()
