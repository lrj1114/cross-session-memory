#!/usr/bin/env python3
"""Screen nearby v4 track pairs for duplicate identities using local visual evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from slow_worker import call_qwen_vlm
from workspace_paths import HERE, PROJECT

RUN = HERE / "runs/full-0827-v4-reviewed"
DATASET = PROJECT / "daaam-runtime/multi-session-20261031/datasets/20260827_151638"
ENDPOINT = "http://127.0.0.1:8799/v1/chat/completions"
MODEL = "Qwen2.5-VL-7B-Instruct-Q4_K_M"
PROMPT = (
    "检查左列 A 和右列 B。每列上图是原始场景、下图是同一黄框的放大。只比较黄框中的主体。"
    "请判断两个框是否记录同一个现实中可独立识别的实体。只有可见的独特构造、外观与相对地标"
    "共同支持身份一致时才回答 same。确认是两个实体才回答 different。"
    "相邻、类别相同或外形相似不构成身份依据。框内若只是门、车牌、标牌文字等大物体的一部分，"
    "两个框各自的主体不清楚，或者无法看清同一性，回答 unclear，并说明原因。"
    '输出单个 JSON 对象：{"verdict":"same|different|unclear","confidence":"high|medium|low",'
    '"cue_a":"A 框内具体可见线索","cue_b":"B 框内具体可见线索","reason_zh":"简短判断理由"}。'
    "使用简短中文，不复述人员身份或车牌文字。"
)


def nearby_pairs(tracks, radius_m):
    by_class = defaultdict(list)
    for track in sorted(tracks, key=lambda row: row["track_id"]):
        by_class[track["class_name"]].append(track)
    nearby = []
    for tracks_of_class in by_class.values():
        for a, b in combinations(tracks_of_class, 2):
            distance = math.dist(a["position_m"], b["position_m"])
            if distance <= radius_m:
                nearby.append((distance, a, b))
    return sorted(nearby, key=lambda pair: (pair[0], pair[1]["track_id"], pair[2]["track_id"]))


def select_pairs(nearby, anchors, opening_frames, limit):
    groups = defaultdict(list)
    for distance, a, b in nearby:
        ids = {a["track_id"], b["track_id"]}
        if ids & anchors:
            group = "manual_duplicate_neighborhood"
        elif max(a["first_frame"], b["first_frame"]) < opening_frames:
            group = "opening_neighborhood"
        else:
            group = "other_neighborhoods"
        groups[group].append((distance, a, b))

    selected = []
    track_uses = Counter()
    anchor_count = min(len(groups["manual_duplicate_neighborhood"]), limit)
    opening_count = (limit - anchor_count + 1) // 2
    for group, quota in (
        ("manual_duplicate_neighborhood", anchor_count),
        ("opening_neighborhood", opening_count),
        ("other_neighborhoods", limit),
    ):
        for distance, a, b in groups[group]:
            if len(selected) == limit or quota <= 0:
                break
            ids = (a["track_id"], b["track_id"])
            if group != "manual_duplicate_neighborhood" and max(track_uses[i] for i in ids) >= 2:
                continue
            track_uses.update(ids)
            selected.append((group, distance, a, b))
            quota -= 1
    return selected


def fit(image, width=512, height=288):
    ih, iw = image.shape[:2]
    scale = min(width / iw, height / ih)
    size = (min(width, max(1, round(iw * scale))), min(height, max(1, round(ih * scale))))
    pixels = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    ox, oy = (width - size[0]) // 2, (height - size[1]) // 2
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[oy : oy + size[1], ox : ox + size[0]] = pixels
    return canvas


def evidence_column(dataset, track, label):
    frame = track["best_frame"]
    rgb_path = dataset / "rgb" / f"{frame:06d}.png"
    image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unavailable RGB frame {rgb_path}")
    height, width = image.shape[:2]
    left, top, right, bottom = (round(x) for x in track["best_box"])
    left, right = max(left, 0), min(right, width - 1)
    top, bottom = max(top, 0), min(bottom, height - 1)
    if left >= right or top >= bottom:
        raise ValueError(f"Invalid box for track {track['track_id']}")
    cv2.rectangle(image, (left, top), (right, bottom), (0, 211, 255), 4)
    padx = max(36, (right - left) // 2)
    pady = max(36, (bottom - top) // 2)
    detail = image[max(0, top - pady) : bottom + pady + 1, max(0, left - padx) : right + padx + 1]
    scene = fit(image)
    cv2.rectangle(scene, (0, 0), (38, 34), (0, 0, 0), -1)
    cv2.putText(scene, label, (9, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    return np.vstack((scene, fit(detail)))


def screen_pair(a, b, dataset, image_path):
    image = np.hstack((evidence_column(dataset, a, "A"), evidence_column(dataset, b, "B")))
    if not cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise OSError(f"Could not write {image_path}")
    model = call_qwen_vlm(ENDPOINT, image_path, PROMPT, timeout=18.0)
    verdict = model.get("verdict") if isinstance(model, dict) else None
    valid = verdict in {"same", "different", "unclear"} and all(
        isinstance(model.get(key), str) and model[key].strip() for key in ("cue_a", "cue_b", "reason_zh")
    )
    if not valid or model.get("confidence") not in {"high", "medium"}:
        verdict = "unclear"
    return {"visual_screen": verdict, "model_reply": model}


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_audit(args):
    source = (args.run / "tracks.json").read_bytes()
    tracks = json.loads(source)
    fingerprint = hashlib.sha256(source).hexdigest()
    nearby = nearby_pairs(tracks, args.radius_m)
    selected = select_pairs(nearby, set(args.anchors), args.opening_frames, args.limit)
    args.out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    results = []
    for group, distance, a, b in selected:
        a_id, b_id = a["track_id"], b["track_id"]
        stem = f"{a_id}-{b_id}"
        result_path = args.out / f"{stem}.json"
        image_path = args.out / f"{stem}.jpg"
        row = {
            "tracks_sha256": fingerprint,
            "pair": [a_id, b_id],
            "sample_group": group,
            "class_name": a["class_name"],
            "distance_3d_m": round(distance, 4),
            "distance_xy_m": round(math.dist(a["position_m"][:2], b["position_m"][:2]), 4),
            "common_observation_frames": len(set(a["frames"]).intersection(b["frames"])),
            "evidence_frames": [a["best_frame"], b["best_frame"]],
            "comparison_image": image_path.name,
        }
        existing = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
        if image_path.exists() and existing.get("model_reply") and all(
            existing.get(key) == value for key, value in row.items()
        ):
            results.append(existing)
            continue
        stopwatch = perf_counter()
        try:
            row.update(screen_pair(a, b, args.dataset, image_path))
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            row.update(visual_screen="unavailable", error=f"{type(error).__name__}: {error}")
        row["elapsed_s"] = round(perf_counter() - stopwatch, 3)
        write_json(result_path, row)
        results.append(row)
        print(f"{stem} {row['visual_screen']} {row['elapsed_s']:.2f} s", flush=True)

    summary = {
        "tracks_sha256": fingerprint,
        "model": MODEL,
        "source_tracks": len(tracks),
        "radius_3d_m": args.radius_m,
        "opening_frames": args.opening_frames,
        "manual_duplicate_anchors": args.anchors,
        "nearby_pair_candidates": len(nearby),
        "sampled_pairs": len(results),
        "sample_group_counts": dict(Counter(row["sample_group"] for row in results)),
        "visual_screen_counts": dict(Counter(row["visual_screen"] for row in results)),
        "results": results,
        "elapsed_s": round(perf_counter() - start, 3),
    }
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary["visual_screen_counts"], ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--anchors", type=int, nargs="*", default=[86, 90])
    parser.add_argument("--opening-frames", type=int, default=250)
    parser.add_argument("--radius-m", type=float, default=1.5)
    parser.add_argument("--limit", type=int, default=28)
    args = parser.parse_args()
    if not math.isfinite(args.radius_m) or min(args.radius_m, args.opening_frames, args.limit) <= 0:
        parser.error("Distance, opening frames and sample size must be positive")
    run_audit(args)


if __name__ == "__main__":
    main()
