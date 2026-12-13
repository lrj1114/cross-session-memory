"""Extend the current two-recording publication and keep its evidence URLs."""
from __future__ import annotations

import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "backup" / "legacy-layout-source"
PUBLICATION = HERE.parents[1] / "261208-cross-session-memory/legacy-layout-viewer"
PUBLISHED_PAGE = PUBLICATION / "全期地图-20260813-0827-两期版.html"
PAGE = HERE / "legacy_index.html"
WORKSPACE = HERE.parents[3]
GUIDE = Path("daaam-runtime/multi-session-20261031/technical-guide")
LINKED_PAGES = (
    "全期地图-20260813_152548.html",
    "实体记忆与跨期历史.html",
    "全期地图-20260813_152548-旧调试显示.html",
)
ASSET_NAME = re.compile(r"park-memory-two-period-[a-zA-Z0-9_.-]+\.(?:png|json)")
LINKED_DATA = re.compile(r'''["'](?:/guide/)?((?:map261130|mapgdino|first-session-safety)-[a-zA-Z0-9_.-]+\.json)["']''')


def legacy_assets() -> dict[str, Path]:
    assets = {}
    for root in (SOURCE, PUBLICATION):
        manifest = json.loads((root / "publish-manifest.json").read_text(encoding="utf-8"))
        for name, value in manifest["assets"].items():
            source = Path(value)
            if not ASSET_NAME.fullmatch(name) or source.is_absolute() or ".." in source.parts:
                raise ValueError(f"Invalid legacy asset reference: {name}")
            if name in assets and assets[name] != source:
                raise ValueError(f"Conflicting legacy asset source: {name}")
            assets[name] = source
    for name in LINKED_PAGES:
        assets[name] = GUIDE / name
    extras = SOURCE / "merge_and_dynamic_extras.json"
    assets[extras.name] = extras.relative_to(WORKSPACE)
    for page in (PUBLISHED_PAGE, *(WORKSPACE / GUIDE / name for name in LINKED_PAGES)):
        for name in LINKED_DATA.findall(page.read_text(encoding="utf-8")):
            assets[name] = GUIDE / name
    return assets


def build() -> None:
    source = PUBLISHED_PAGE.read_bytes()
    head = source.index(b"</head>")
    body = source.rindex(b"</body>")
    stylesheet = b'<link rel="stylesheet" href="/legacy_extensions.css">\n'
    script = b'<script src="/legacy_extensions.js"></script>\n'
    output = PAGE.with_suffix(".html.tmp")
    output.write_bytes(source[:head] + stylesheet + source[head:body] + script + source[body:])
    output.replace(PAGE)


if __name__ == "__main__":
    assets = legacy_assets()
    for name, source in assets.items():
        path = (WORKSPACE / source).resolve(strict=True)
        if WORKSPACE not in path.parents or not path.is_file():
            raise ValueError(f"Expected an existing workspace file for {name}")
    build()
    print(f"Built {PAGE.name} and verified {len(assets)} legacy assets")
