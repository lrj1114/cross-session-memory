"""Collect v4 predictions and their historical references for human review."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.parse import urlencode

import cv2
import numpy as np


def comparison_file(run, path):
    """Resolve paths produced both from a project root and from realtime/."""
    name = Path(path)
    for candidate in (run / name, run / "alert_images" / name.name):
        target = candidate.resolve()
        if target.is_relative_to(run.resolve()) and target.is_file():
            return target
    return run / name


def image_url(path: Path, root: Path, assets: dict[str, Path]) -> str:
    path = path.resolve()
    if not path.is_relative_to(root) or path.suffix.lower() not in {
        ".jpg",
        ".jpeg",
        ".png",
    }:
        raise ValueError(f"Unexpected review evidence path: {path}")
    if not path.is_file():
        return ""
    digest = hashlib.sha256(str(path).encode()).hexdigest()[:24]
    name = f"v4-review-{digest}{path.suffix.lower()}"
    assets[name] = path
    return "/guide/" + name


def evidence_images(
    paths: list[str], session_id: str, project: Path, assets: dict[str, Path]
) -> list[dict]:
    evidence = []
    for ref in paths:
        path = project / ref
        url = image_url(path, project, assets)
        if url:
            evidence.append({"url": url, "frame": path.stem, "session_id": session_id})
    return evidence


def change_candidates(
    run: Path,
    stage: str,
    assets: dict[str, Path],
    class_labels: dict[str, str],
) -> list[dict]:
    raw_alerts = (run / "alerts.json").read_bytes()
    run_id = hashlib.sha256(raw_alerts).hexdigest()[:16]
    alerts = json.loads(raw_alerts)
    evaluation = json.loads((run / "evaluation.json").read_text(encoding="utf-8"))
    session_id = evaluation["runtime"]["session_id"]
    audit = {
        row["candidate_seq"]: {
            "event_id": row["gt_event_id"],
            "summary": row["gt_summary_zh"],
            "dist_m": row["candidate_dist_m"],
        }
        for row in evaluation["change_detection"]["gt_change_details"]
        if row["candidate_detected"]
    }
    tier1 = {
        (row["change_type"], row["track_id"], row["detected_frame"])
        for row in alerts["tier1_alerts"]
    }
    confirmed = {row["seq"] for row in alerts["tier2_confirmed"]}
    candidates = sorted(
        alerts["tier2_confirmed"] + alerts["rejected_or_pending"],
        key=lambda row: row["seq"],
    )

    output = []
    for row in candidates:
        seq = row["seq"]
        detected_frame = row.get("detected_frame")
        change_type = row["change_type"]
        track_id = row.get("track_id")
        class_name = row["class_name"]
        verdict = row.get("verdict") or {}
        status = "unconfirmed"
        if seq in confirmed:
            status = "confirmed"
        elif not verdict or verdict.get("skipped") or verdict.get("error"):
            status = "pending"
        current_frame = None
        if isinstance(detected_frame, int) and detected_frame >= 0:
            query = urlencode({"session": session_id, "index": detected_frame})
            current_frame = {
                "url": "/frame?" + query,
                "frame": detected_frame,
                "session_id": session_id,
            }

        comparison_path = row.get("comparison_image")
        output.append(
            {
                "id": f"{stage}:{run_id}:{seq}",
                "stage": stage,
                **{key: row[key] for key in ("review_stage", "submitted_frame", "conflict", "reobserved_frame")
                   if key in row},
                "seq": seq,
                "change_type": change_type,
                "class_name": class_name,
                "class_label": class_labels.get(class_name, class_name),
                "entity_id": row.get("entity_id"),
                "track_id": track_id,
                "position_m": row["position_m"],
                "first_frame": row.get("first_frame"),
                "detected_frame": detected_frame,
                "total_alert_latency_s": row.get("total_alert_latency_s"),
                "vlm_latency_s": row.get("vlm_latency_s"),
                "machine_status": status,
                "tier1": (change_type, track_id, detected_frame) in tier1,
                "comparison": image_url(comparison_file(run, comparison_path), run, assets)
                if comparison_path
                else "",
                "current_frame": current_frame,
                "verdict": verdict,
                "audit": audit.get(seq),
            }
        )
    return output


def historical_events(
    reviewed_db: Path, project: Path, assets: dict[str, Path]
) -> list[dict]:
    uri = reviewed_db.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        events = db.execute(
            """SELECT e.event_id, e.session_id, e.event_type, e.summary_zh, e.human_review,
                      e.position_m, e.event_time_s, e.evidence_paths
               FROM events e JOIN sessions s USING (session_id)
               WHERE e.event_type != 'object_change'
               ORDER BY s.seq_no DESC, e.event_time_s, e.event_id"""
        ).fetchall()

    output = []
    for row in events:
        session_id = row["session_id"]
        output.append(
            {
                "id": row["event_id"],
                "session_id": session_id,
                "event_type": row["event_type"],
                "summary": row["summary_zh"],
                "status": row["human_review"],
                "source": "history",
                "position_m": json.loads(row["position_m"]),
                "event_time_s": row["event_time_s"],
                "evidence": evidence_images(
                    json.loads(row["evidence_paths"]), session_id, project, assets
                ),
            }
        )
    return output


def person_reviews(session_id, run_id):
    """Edits to published evidence apply only to this recording and pose run."""
    path = Path(__file__).with_name("reviews") / "20260827-activity-people.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["session_id"], data["run_id"]) != (session_id, run_id):
        return {}
    return data["events"]


def person_evidence(row, review, dataset, project, output_dir, assets, *, stage_dir=None):
    """Use only boxes tied to the chosen RGB frame. Never substitute a scene mask."""
    frame = row.get("frame")
    boxes = [p["bbox_xyxy"] for p in row.get("boxes", [])
             if p.get("class_name", "person") == "person" and p.get("bbox_xyxy")]
    if review:
        frame, boxes = review["frame"], review["boxes"]
    elif row.get("strict_views"):
        frame = (row.get("vlm") or {}).get("evidence_frame")
        view = next((v for v in row["strict_views"] if v["frame"] == frame), {})
        boxes = [view["focus_bbox_xyxy"]] if view.get("focus_bbox_xyxy") else []
    if not isinstance(frame, int) or not row["frame_start"] <= frame <= row["frame_end"]:
        if review:
            raise ValueError("Reviewed person frame outside event")
        return []
    path = (dataset / "rgb" / f"{frame:06d}.png").resolve()
    if not path.is_file():
        path = next(((project / p).resolve() for p in row.get("evidence_paths", [])
                     if Path(p).stem == f"{frame:06d}"), path)
    original = image_url(path, project, assets)
    if not original:
        return []
    source = {"url": original, "frame": frame, "kind": "original", "label": f"原图 · 第 {frame} 帧"}
    image = cv2.imread(str(path))
    if image is None:
        return []
    h, w = image.shape[:2]
    coords = np.asarray(boxes, dtype=float)
    if (coords.ndim != 2 or coords.shape[1] != 4 or not np.isfinite(coords).all()):
        return [source]
    coords = np.rint(np.clip(coords, 0, [w, h, w, h])).astype(int)
    if not len(coords) or np.any(coords[:, 2:] <= coords[:, :2]):
        return [source]
    x1, y1 = coords[:, :2].min(axis=0)
    x2, y2 = coords[:, 2:].max(axis=0)
    pad = max(26, round(max(x2 - x1, y2 - y1) * 0.25))
    for left, top, right, bottom in coords:
        # Keep the outline outside the person and the original pixels visible.
        start = (max(2, left - 4), max(2, top - 4))
        end = (min(w - 3, right + 4), min(h - 3, bottom + 4))
        cv2.rectangle(image, start, end, (15, 24, 31), 6)
        cv2.rectangle(image, start, end, (0, 193, 255), 3)
    crop = image[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
    evidence = []
    for kind, label, pixels in (("person_crop", "人物局部", crop), ("person_full", "整帧人物框", image)):
        ok, jpeg = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError(f"Could not encode person evidence for {frame}")
        key = hashlib.sha256(jpeg).hexdigest()[:24] + ".jpg"
        # Keep existing URL identities when staging a new HTML snapshot. A
        # missing crop is generated only inside the isolated directory.
        root = output_dir if (output_dir / key).is_file() else stage_dir or output_dir
        name = root / key
        if not name.exists():
            root.mkdir(exist_ok=True)
            name.write_bytes(jpeg.tobytes())
        evidence.append({"url": image_url(name, root, assets), "kind": kind,
                         "frame": frame, "label": f"{label} · 第 {frame} 帧"})
    return [*evidence, source]


def activity_events(
    live_run: Path, project: Path, assets: dict[str, Path], *, output_dir: Path | None = None,
) -> tuple[list[dict], dict | None]:
    activity_dir = live_run / "activity"
    event_path = activity_dir / "events.json"
    if not event_path.is_file():
        return [], None

    result = json.loads(event_path.read_text(encoding="utf-8"))
    session_id = result["session_id"]
    online = result.get("source") == "online"

    def activity_source(name):
        path = activity_dir / name
        if online or not path.is_file():
            return {}
        source = json.loads(path.read_text(encoding="utf-8"))
        if source["session_id"] != session_id or source["dataset"] != result["dataset"]:
            raise ValueError(
                f"Activity review source does not match {event_path}: {path}"
            )
        return source

    human_candidates = result.get("human_candidates")
    if human_candidates is None:
        human_candidates = activity_source("human-review.json").get("candidates", [])
    vehicle_candidates = result.get("vehicle_candidates")
    if vehicle_candidates is None:
        vehicle_candidates = activity_source("vehicle-events.json").get(
            "candidates", []
        )
    mask_dir = activity_dir / "activity-masks"
    mask_index = mask_dir / "index.json"
    masks = (
        json.loads(mask_index.read_text(encoding="utf-8"))["by_event"]
        if not online and mask_index.is_file()
        else {}
    )
    mask_labels = {
        "preview": "掩码叠图",
        "human_mask": "人物掩码",
        "vehicle_mask": "车辆掩码",
        "motion_mask": "运动掩码",
    }
    run_id = hashlib.sha256((live_run / "poses.ndjson").read_bytes()).hexdigest()[:16]
    # The same input poses can produce different people and windows online.
    # Never import frame corrections or masks from a prior activity replay.
    reviews = {} if online else person_reviews(session_id, run_id)
    prefix = f"event:{session_id}:"
    output = []
    shown_ids = set()

    def vehicle_key(row):
        return (
            row.get("class_name"),
            tuple(
                (row.get(f"frame_{part}"), tuple(row.get(f"box_{part}") or ()))
                for part in ("start", "mid", "end")
            ),
        )

    def add_event(event_id, event_type, status, summary, position, event_time, row):
        shown_ids.add(event_id)
        evidence = []
        person = status == "accepted" and event_type in {"human_activity", "human_object_interaction"}
        review = reviews.get(event_id.removeprefix(prefix)) if person else None
        if person:
            evidence = person_evidence(row, review, project / result["dataset"], project,
                                       activity_dir / "person-evidence", assets,
                                       stage_dir=output_dir / "person-evidence" if output_dir else None)
        mask_frames = [] if person else masks.get(event_id, [])
        for frame in mask_frames:
            for kind, label in mask_labels.items():
                if frame.get(kind):
                    url = image_url(mask_dir / frame[kind], mask_dir, assets)
                    if url:
                        evidence.append(
                            {"url": url, "label": f"{label} f{frame['frame']}"}
                        )
        if row.get("preview_path"):
            preview = evidence_images(
                [row["preview_path"]], session_id, project, assets
            )
            for image in preview:
                image["label"] = "三帧对比图"
            evidence.extend(preview)
        originals = evidence_images(row.get("evidence_paths", []), session_id, project, assets)
        seen = {entry["url"] for entry in evidence}
        evidence.extend(entry for entry in originals if entry["url"] not in seen)
        output.append(
            {
                "id": f"v4-activity:{run_id}:{event_id}",
                "session_id": session_id,
                "event_type": event_type,
                "summary": review["summary_zh"] if review and review.get("summary_zh") else summary,
                "model_summary": summary if review and review.get("summary_zh") else None,
                "status": status,
                "source": "v4",
                **({"activity_source": "online"} if online else {}),
                "position_m": position,
                "position_source": row.get("position_source"),
                "interaction_basis": row.get("interaction_basis"),
                "event_time_s": event_time,
                "frame_start": row.get("frame_start"),
                "frame_end": row.get("frame_end"),
                "frame_count": row.get("frame_count"),
                "timestamp_end": row.get("timestamp_end"),
                "duration_s": row.get("duration_s"),
                "nearby_objects": row.get("nearby_objects", []),
                "max_conf": row.get("max_conf"),
                "mask_frames_without_pose_pair": sum(
                    frame.get("motion_pose_pair_available") is False
                    for frame in mask_frames
                ),
                "evidence": evidence,
            }
        )

    emitted = set()
    emitted_vehicles = set()
    for status, events in (
        ("accepted", result["events"]),
        ("pending_interaction", result.get("pending_human_event_candidates", [])),
    ):
        for event in events:
            event_id = event["event_id"]
            emitted.add(event_id)
            metadata = event.get("metadata", {})
            if event["event_type"] == "dynamic_object_motion":
                emitted_vehicles.add(vehicle_key(metadata))
            add_event(
                event_id,
                event["event_type"],
                status,
                event["summary_zh"],
                event["position_m"],
                event["event_time_s"],
                {
                    **metadata,
                    "evidence_paths": event["evidence_paths"],
                },
            )

    for row in human_candidates:
        event_id = prefix + row["id"]
        if event_id in emitted:
            continue
        verdict = row.get("vlm") or {}
        rejected = verdict.get("has_person") is False
        add_event(
            event_id,
            "human_activity",
            "rejected_person" if rejected else "pending_person",
            verdict.get("summary_zh") or "模型未确认片段内有人，保留检测证据供复核。",
            row.get("position"),
            row.get("timestamp"),
            row,
        )

    for row in vehicle_candidates:
        event_id = prefix + f"vehicle:{row['frame_start']:06d}-{row['frame_end']:06d}"
        identity = vehicle_key(row)
        if identity in emitted_vehicles:
            continue
        if event_id in shown_ids:
            digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:12]
            event_id += ":" + digest
            if event_id in shown_ids:
                continue
        verdict = row.get("vlm") or {}
        static = row.get("review_status") == "static"
        add_event(
            event_id,
            "dynamic_object_motion",
            "rejected_static" if static else "pending_motion",
            verdict.get("summary_zh") or "模型未确认物体发生位移，保留轨迹供复核。",
            row.get("position"),
            row.get("timestamp"),
            row,
        )

    output.sort(
        key=lambda row: (
            row["status"] != "accepted",
            row["event_time_s"] or 0,
            row["id"],
        )
    )
    return output, {
        "session_id": session_id,
        **({"source": "online"} if online else {}),
        "events": len(result["events"]),
        "candidates": len(output) - len(result["events"]),
        "masks": len(masks),
    }


def build_review_payload(
    run: Path,
    live_run: Path,
    reviewed_db: Path,
    project: Path,
    class_labels: dict[str, str] | None = None,
    *, output_dir: Path | None = None,
) -> tuple[dict, dict[str, Path]]:
    assets: dict[str, Path] = {}
    class_labels = class_labels or {}
    changes = change_candidates(live_run.resolve(), "live", assets, class_labels)
    changes.extend(change_candidates(run.resolve(), "replay", assets, class_labels))
    project = project.resolve()
    fresh_events, activity = activity_events(live_run.resolve(), project, assets, output_dir=output_dir)
    events = fresh_events + historical_events(reviewed_db, project, assets)
    return {"changes": changes, "events": events, "activity": activity}, assets
