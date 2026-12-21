"""Replay scene extraction from original PNG frames and frozen localization/detection inputs.

Only the designated output folder receives new files. No reviewed event import or manual labels.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(REPO / "realtime"))
from cart_review import save_cart_tracks
from landmark_diff import save_landmark_and_facility_events, save_zone_events_to_ledger
from scene_zone_events import (
    AsyncSceneZoneWorker,
    clip_footprint_from_traversable_path,
    verify_scene_windows,
)

SESSIONS = {"S19": "20260827_093335", "S26": "20260914_111154"}


def read_records(path):
    with path.open(encoding="utf-8") as src:
        return [json.loads(line) for line in src if line.strip()]


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def replay(args, con, case):
    started = time.monotonic()
    sid = SESSIONS[case]
    live = args.runs_root / sid / "live"
    dataset = (args.data_root / sid).resolve()
    timestamps = json.loads((dataset / "timestamps.json").read_text())
    camera = np.array(json.loads((dataset / "camera_info.json").read_text())["intrinsics"])
    humans = {h["frame_index"]: h["humans"] for h in read_records(live / "activity/humans-detected.jsonl")}
    records = {r["frame_idx"]: r for r in read_records(live / "poses.ndjson")}
    selected = []
    if args.recheck:
        old = json.loads((args.recheck / "report.json").read_text())[case]
        submitted = old["submitted"]
        report = json.loads((args.recheck / f"{case}-reviews.json").read_text())
        events = json.loads((args.recheck / f"{case}-zones.json").read_text())
        verify_scene_windows(events, dataset / "rgb", timestamps, report["reviews"])
        report["stats"]["outcomes"] = dict(Counter(row["outcome"] for row in report["reviews"]))
        report["stats"]["failed_categories"] = sorted({row["category"] for row in report["reviews"]
                                                      if row["outcome"].endswith("_failed")})
        localized = old["localized_frames_in_scope"]
    else:
        worker = AsyncSceneZoneWorker(sid, camera, device=args.device, rgb_dir=dataset / "rgb",
                                      timestamps=timestamps, keyframe_dist_m=4.0, max_interval_s=1.5)
        submitted = 0
        for rec in read_records(live / "poses_live.ndjson"):
            f = rec["frame_idx"]
            if rec["status"] != "localized":
                continue
            if case == "S19" and abs(timestamps[f] - timestamps[0] - 364) > 10:
                continue
            with Image.open(dataset / "rgb" / f"{f:06d}.png") as im:
                rgb = np.array(im.convert("RGB"))
            selected.append(f)
            submitted += int(worker.submit(f, timestamps[f], rgb, np.array(rec["pose"]), people=humans.get(f, ())))
        events = worker.flush()
        path = [(r["pose"][0][3], r["pose"][1][3]) for r in records.values() if r["status"] == "localized"]
        for z in events:
            if len(z.get("footprint_xy", [])) >= 3:
                clipped, area, center = clip_footprint_from_traversable_path(z["footprint_xy"], path)
                z.update(footprint_xy=clipped, area_m2=area)
                if center is not None:
                    z["position"] = [center[0], center[1], z["position"][2]]
        report = worker.review_report()
        localized = len(selected)
    save_json(args.out / f"{case}-reviews.json", report)
    save_json(args.out / f"{case}-zones.json", events)
    result = {"session": sid, "source_frames": len(timestamps), "localized_frames_in_scope": localized,
              "scope": "354–374s" if case == "S19" else "all localized frames", "submitted": submitted,
              "stats": report["stats"]}
    with con:
        if case == "S26":
            con.execute("UPDATE sessions SET metadata_json=json_set(metadata_json,'$.timestamps_path',?,'$.rgb_dir',?) "
                        "WHERE session_id=?", (str(dataset / "timestamps.json"), str(dataset / "rgb"), sid))
            tracks = json.loads((live / "dynamic_tracks.json").read_text())
            result["cart_failures"] = []
            result["cart_inserted"] = save_cart_tracks(con, sid, dataset, tracks, failures=result["cart_failures"])
        result["zones_inserted"] = save_zone_events_to_ledger(con, sid, dataset, events)
        if case == "S26":
            result["landmarks"] = save_landmark_and_facility_events(con, sid, dataset, timestamps, records)
            stats = report["stats"]
            issues = list(stats["failed_categories"])
            if stats["failed"] or stats["dropped"] or not stats["scanned"]:
                issues.append("scene_frames")
            if result["cart_failures"]:
                issues.append("cart_tracks")
            if any(k.endswith("_errors") for k in result["landmarks"]):
                issues.append("landmarks")
            result["review_issues"] = issues
            if issues:
                con.execute("UPDATE sessions SET metadata_json=json_set(metadata_json,'$.scene_review_incomplete',1,"
                            "'$.scene_review_issues',json(?)) WHERE session_id=?", (json.dumps(issues), sid))
    result["elapsed_s"] = round(time.monotonic() - started, 1)
    print(case, result, flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--runs-root", type=Path, default=REPO / "realtime/runs/patrol-08-26")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--recheck", type=Path, help="Apply only the final window checks to a saved automatic replay")
    ap.add_argument("--case", choices=["S19", "S26", "both"], default="both")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "auto26final.sqlite3"
    if target.exists():
        raise FileExistsError(f"Choose a fresh --out folder. Would overwrite {target}")
    source = (args.runs_root / SESSIONS["S26"] / "live/memory.sqlite3").resolve()
    result = {"mode": "recheck" if args.recheck else "replay"}
    with closing(sqlite3.connect(target)) as con:
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as base:
            base.backup(con)
        previous = {r[0] for r in con.execute("SELECT event_id FROM events")}
        result["base_events"] = len(previous)
        for case in SESSIONS:
            if args.case in ("both", case):
                result[case] = replay(args, con, case)
        added = []
        for eid, text, raw in con.execute("SELECT event_id, summary_zh, details_json FROM events ORDER BY event_id"):
            if eid not in previous:
                details = json.loads(raw)
                added.append({"event_id": eid, "summary_zh": text, **{k: details[k] for k in
                              ("frame", "frame_start", "frame_end", "action_kind", "transfer_from", "transfer_to",
                               "transfer_confirmed", "evidence_frames", "review_subject") if k in details}})
        result["added_events"] = added
    save_json(args.out / "report.json", result)
    print(f"Replay output: {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
