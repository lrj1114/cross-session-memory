"""Rebuild every historical thumbnail from the exact image and boxes used by the viewer."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import cv2
import numpy as np

from workspace_paths import CROSS_SESSION, PROJECT


def read_history_map(html: str):
    marker = "const MAP="
    if html.count(marker) != 1:
        raise ValueError("Expected one embedded history map")
    start = html.index(marker) + len(marker)
    data, end = json.JSONDecoder().raw_decode(html, start)
    return data, start, end


def _source(record, assets, sessions):
    url = urlsplit(record["frame_url"])
    if url.scheme or url.netloc:
        raise ValueError("Expected local evidence")
    linked = re.fullmatch(r"/guide/history-frame-([0-9]{8}_[0-9]{6})-([0-9]{6,8})\.png", url.path)
    if url.path == "/frame" or linked:
        query = parse_qs(url.query)
        sid, index = linked.groups() if linked else (query["session"][0], query["index"][0])
        if not re.fullmatch(r"[0-9]{8}_[0-9]{6}", sid) or not re.fullmatch(r"[0-9]{1,8}", index):
            raise ValueError("Invalid session or frame")
        name = f"{int(index):06d}.png"
        source = (sessions / sid / "rgb" / name).resolve(strict=True)
        # The initial recording can live outside the service's /frame dataset tree.
        public = PROJECT / "daaam-runtime/multi-session-20261031/datasets" / sid / "rgb" / name
        if linked or source != public.resolve():
            key = f"history-frame-{sid}-{name}"
            assets[key] = source
            record["frame_url"] = "/guide/" + key
    elif url.path == "/guide/" + Path(url.path).name:
        source = assets[Path(url.path).name]
    else:
        raise ValueError(f"Unsupported frame URL: {url.path}")
    if int(source.stem) != int(record["frame"]):
        raise ValueError(f"Wrong frame for historical evidence {record['frame_url']}")
    return source


def boxed_crop(image, boxes):
    """Transform to thumbnail coordinates before drawing so downscaling preserves thin edges."""
    height, width = image.shape[:2]
    coords = np.asarray(boxes, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 4 or not len(coords) or not np.isfinite(coords).all():
        raise ValueError("Missing or invalid historical box")
    # Match the clamping in the viewer's evidenceBox().
    coords = np.clip(coords, 0, [width, height, width, height])
    if np.any(coords[:, 2:] <= coords[:, :2]):
        raise ValueError("Historical box is empty or outside the frame")
    left, top = np.floor(coords[:, :2].min(axis=0)).astype(int)
    right, bottom = np.ceil(coords[:, 2:].max(axis=0)).astype(int)
    pad = max(18, round(max(right - left, bottom - top) * 0.22))
    left, top = max(0, left - pad), max(0, top - pad)
    right, bottom = min(width, right + pad), min(height, bottom + pad)
    crop = image[top:bottom, left:right].copy()
    scale = min(1., 400 / crop.shape[1], 240 / crop.shape[0])
    if scale < 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = crop.shape[:2]
    offsets = coords.reshape(-1, 2) - [left, top]
    projected = np.rint(offsets * [w / (right - left), h / (bottom - top)]).astype(int)
    stroke = max(2, round(max(w, h) / 120))
    for x, y, r, b in np.minimum(projected, [w - 1, h - 1]).reshape(-1, 4):
        cv2.rectangle(crop, (x, y), (r, b), (14, 20, 33), stroke + 2)
        cv2.rectangle(crop, (x, y), (r, b), (30, 121, 255), stroke)
    ok, jpeg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Could not encode historical crop")
    return jpeg.tobytes(), list(map(int, (left, top, right, bottom)))


def prepare_history_crops(data, run, *, inline_crops=False, manifest=None, sessions=None):
    """Include full-frame links in fresh guide directories, but only request them on demand."""
    manifest = manifest or CROSS_SESSION / "legacy-layout-viewer/publish-manifest.json"
    sessions = sessions or CROSS_SESSION / "sessions"
    assets = {}
    for name, relative in json.loads(manifest.read_text())["assets"].items():
        source = (PROJECT / relative).resolve(strict=True)
        if not source.is_relative_to(PROJECT) or not re.fullmatch(r"park-memory-two-period-[\w.-]+\.(png|json)", name):
            raise ValueError(f"Invalid historical asset {name}")
        assets[name] = source

    by_source = defaultdict(list)
    for record in data["objects"]:
        by_source[_source(record, assets, sessions)].append(record)
        for visit in record.get("history", []):
            if visit.get("frame_url"):
                _source(visit, assets, sessions)
    output = run / "history-crops"
    if not inline_crops:
        output.mkdir(exist_ok=True)

    def render(source):
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read historical frame {source}")
        # Several period records may share a frame, with different target boxes.
        for record in by_source[source]:
            boxes = record.get("group_member_boxes") or [record.get("box")]
            raw, record["crop_region"] = boxed_crop(image, boxes)
            if inline_crops:
                record["crop"] = "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
                continue
            name = "history-v41-" + hashlib.sha256(raw).hexdigest()[:20] + ".jpg"
            path = output / name
            if not path.is_file() or path.read_bytes() != raw:
                temp = output / (".new-" + uuid4().hex)
                temp.write_bytes(raw)
                os.replace(temp, path)
            record["crop"] = "/guide/" + name

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(render, by_source))
    if not inline_crops:
        for record in data["objects"]:
            name = Path(record["crop"]).name
            assets[name] = output / name
    return assets
