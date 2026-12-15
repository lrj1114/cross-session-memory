#!/usr/bin/env python3
"""Screen v4 object crops with the local VLM and save separate review candidates."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.error import URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np
from publish_latest_showcase import CLASS_ZH, P2_DATASET, V4_DIR, make_crop_jpeg

ENDPOINT = "http://127.0.0.1:8799/v1/chat/completions"
MODEL = "Qwen2.5-VL-7B-Instruct-Q4_K_M"
METHOD = "blind-boxed-crop"
VERDICTS = {
    "ok": "实物及类别与框相符",
    "class": "类名或物体认错",
    "empty": "框中缺少可独立记录的物体",
    "part": "主体的一部分",
    "box": "物体存在但框有明显偏移或边界错误",
    "unclear": "证据不足",
}
PERSON_CONTEXT = {"n": "未看到", "o": "框外", "i": "框内或跨框", "u": "看不清"}
UNITS = {"object", "empty", "part", "box", "unclear"}
CLASSES = {*CLASS_ZH, "other", "unknown"}
PROMPT = (
    "以独立审核员视角看园区检测框。每格顶部数字是ID，黄框内是待判区域，周围是上下文。"
    "请独立识别实际目标，别臆测看不清的内容。每格输出四个字段：v=区域类型、c=实际类别代码、s=简短中文所见、p=人位置。"
    "区域类型：object=可独立记录的完整实物；empty=地面/反光/背景等无独立目标；"
    "part=一个更大主体的局部，如门扇局部、车牌、车窗或标牌的单字；"
    "box=确有物体但框明显偏移；unclear=证据太模糊或遮挡。part 的类别填写其所属主体。"
    "类别代码只能选下列英文字串，允许 other=清楚但不在清单（如绿植、人物），unknown=无法确定："
    + "、".join(f"{code}={label}" for code, label in CLASS_ZH.items())
    + "。人位置：n=未见人，o=仅在黄框外，i=在黄框内或跨框，u=无法判断。"
    "返回ID到四字段对象的JSON对象，图片ID有："
)


def save_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def tile_image(batch, output):
    # Preserve the crop aspect ratio and leave its original yellow box intact.
    columns = min(3, len(batch))
    width, height = 348, 270
    sheet = np.full(((len(batch) + columns - 1) // columns * height, columns * width, 3), 245, np.uint8)
    for index, (track, crop) in enumerate(batch):
        x = (index % columns) * width
        y = (index // columns) * height
        label = f"#{track['track_id']}"
        cv2.putText(sheet, label, (x + 8, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (30, 30, 30), 2)
        crop_h, crop_w = crop.shape[:2]
        scale = min((width - 12) / crop_w, (height - 36) / crop_h)
        w, h = max(1, round(crop_w * scale)), max(1, round(crop_h * scale))
        crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        left = x + (width - w) // 2
        top = y + 32 + (height - 36 - h) // 2
        sheet[top : top + h, left : left + w] = crop
    if not cv2.imwrite(str(output), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
        raise OSError(f"Could not save {output}")


def ask_batch(batch, sheet):
    tile_image(batch, sheet)
    tracks = {t["track_id"]: t for t, _ in batch}
    ids = list(map(str, tracks))
    fields = {
        "v": {"enum": sorted(UNITS)},
        "c": {"enum": sorted(CLASSES)},
        "s": {"type": "string", "minLength": 1, "maxLength": 36},
        "p": {"enum": list(PERSON_CONTEXT)},
    }
    item = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    schema = {
        "type": "object", "properties": dict.fromkeys(ids, item),
        "required": ids, "additionalProperties": False,
    }
    encoded = base64.b64encode(sheet.read_bytes()).decode("ascii")
    content = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
        {"type": "text", "text": PROMPT + "、".join(ids)},
    ]
    request = Request(
        ENDPOINT,
        data=json.dumps({
            "model": MODEL, "temperature": 0.0, "max_tokens": 460,
            "messages": [{"role": "user", "content": content}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "review", "schema": schema}},
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=90) as response:
        raw = json.load(response)["choices"][0]["message"]["content"]
    try:
        rows = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}
    if not isinstance(rows, dict):
        return {}
    accepted = {}
    for track_id, track in tracks.items():
        row = rows.get(str(track_id))
        if not isinstance(row, dict) or not fields.keys() <= row.keys():
            continue
        unit, actual, subject, person = (row[field] for field in fields)
        if (
            any(not isinstance(value, str) for value in row)
            or unit not in UNITS or actual not in CLASSES or person not in PERSON_CONTEXT or not subject.strip()
        ):
            continue
        verdict = unit
        if unit == "object":
            verdict = "unclear" if actual == "unknown" else "ok" if actual == track["class_name"] else "class"
        accepted[track_id] = {
            "track_id": track_id,
            "frame": track["best_frame"],
            "detected_class": track["class_name"],
            "visible_class": actual,
            "verdict": verdict,
            "visible_subject_zh": subject,
            "person": person,
        }
    return accepted


def run_review(run, out, *, batch_size, limit):
    session = json.loads((run / "runtime.json").read_text(encoding="utf-8"))["session_id"]
    if session != P2_DATASET.name:
        raise ValueError(f"Expected image session {P2_DATASET.name}, received {session}")
    track_data = (run / "tracks.json").read_bytes()
    manifest = {"track_sha256": hashlib.sha256(track_data).hexdigest(), "model": MODEL, "method": METHOD}
    tracks = sorted(json.loads(track_data), key=lambda row: row["track_id"])
    out.mkdir(parents=True, exist_ok=True)
    state_file = out / "track-results.json"
    if state_file.exists():
        previous = json.loads(state_file.read_text(encoding="utf-8"))
        if previous["input"] != manifest:
            raise ValueError(f"{state_file} is for a different track set or model")
        completed = {row["track_id"]: row for row in previous["rows"]}
    else:
        completed = {}

    pending = [t for t in tracks if t["track_id"] not in completed]
    if limit is not None:
        pending = pending[:limit]

    def checkpoint():
        save_json(state_file, {"input": manifest, "rows": [completed[i] for i in sorted(completed)]})

    start = monotonic()
    calls = 0
    failed = []
    missing = []
    with TemporaryDirectory(prefix="v4-vlm-object-sheet-") as tmp:
        sheet = Path(tmp) / "sheet.jpg"
        for offset in range(0, len(pending), batch_size):
            batch = []
            for t in pending[offset : offset + batch_size]:
                jpg = make_crop_jpeg(t["best_frame"], t["best_box"])
                crop = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR) if jpg else None
                if crop is None:
                    missing.append(t["track_id"])
                    continue
                batch.append((t, crop))
            if not batch:
                continue
            calls += 1
            try:
                result = ask_batch(batch, sheet)
            except (TimeoutError, URLError):
                result = {}
            for t, crop in batch:
                track_id = t["track_id"]
                if track_id not in result and len(batch) > 1:
                    calls += 1
                    try:
                        result.update(ask_batch([(t, crop)], sheet))
                    except (TimeoutError, URLError):
                        pass
                if track_id not in result:
                    failed.append(track_id)
            completed.update(result)
            checkpoint()
            if offset == 0 or (offset // batch_size) % 10 == 9 or offset + batch_size >= len(pending):
                print(f"{len(completed)}/{len(tracks)} reviewed, {len(failed)} without valid model output, {calls} calls", flush=True)

    summary = {
        **manifest,
        "total_tracks": len(tracks),
        "reviewed_tracks": len(completed),
        "not_reviewed_track_ids": [t["track_id"] for t in tracks if t["track_id"] not in completed],
        "verdicts": dict(Counter(row["verdict"] for row in completed.values())),
        "verdict_labels_zh": VERDICTS,
        "person_context": dict(Counter(row["person"] for row in completed.values())),
        "person_context_labels_zh": PERSON_CONTEXT,
        "attempt": {
            "model_calls": calls,
            "elapsed_s": round(monotonic() - start, 2),
            "failed_track_ids": failed,
            "missing_crop_track_ids": missing,
        },
    }
    checkpoint()
    save_json(out / "track-summary.json", summary)
    print(f"Saved {len(completed)}/{len(tracks)} reviews to {state_file} in {summary['attempt']['elapsed_s']} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=V4_DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    run_review(args.run_dir, args.out, batch_size=args.batch_size, limit=args.limit)


if __name__ == "__main__":
    main()
