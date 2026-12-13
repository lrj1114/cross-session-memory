"""Project local intake and localization reports into the recording audit table."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re

SESSION_ID = re.compile(r"[0-9]{8}_[0-9]{6}")
ROUTES = {"visual_relocalization", "lidar_then_visual_fallback", "lidar_height_review_then_visual_fallback"}


def load_report(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def lidar_result(report):
    windows = report.get("windows", [])
    residuals = []
    for window in windows:
        if window.get("status") != "candidate_alignment":
            continue
        value = number((window.get("best") or {}).get("held_out_residual_median_m"))
        if value is not None:
            residuals.append(value)
    return {
        "windows": len(windows), "candidate_windows": number(report.get("candidate_windows")),
        "minimum_held_out_median_m": min(residuals, default=None),
        "candidate_residual_median_m": number(report.get("candidate_residual_median_m")),
        "covers_source": report.get("covers_source") is True,
        "window_seconds": number(report.get("window_seconds")),
        "step_seconds": number(report.get("step_seconds")),
        "metric_accuracy_accepted": report.get("metric_accuracy_accepted") is True,
    }


def visual_result(report):
    return {
        "frame_count": number(report.get("frame_count")),
        "localized_count": number(report.get("counts", {}).get("localized", 0)),
        "start_frame": number(report.get("start_frame")), "stride": number(report.get("stride")),
        "covers_source": report.get("covers_source") is True,
        "pnp_depth_residual_median_m": number(report.get("pnp_depth_residual_median_m")),
        "independent_accuracy_accepted": report.get("independent_accuracy_accepted") is True,
    }


def preferred_visual_report(root: Path, session_id: str):
    for prefix in ("visual-full-", "visual-"):
        try:
            report = load_report(root / f"{prefix}{session_id}.json")
        except json.JSONDecodeError:
            continue
        if not isinstance(report, dict) or report.get("session_id") != session_id:
            continue
        if prefix == "visual-full-" and report.get("covers_source") is not True:
            continue
        return visual_result(report)
    return None


def preferred_lidar_report(root: Path, session_id: str, short_report):
    try:
        report = load_report(root / f"lidar-full-{session_id}.json")
    except json.JSONDecodeError:
        report = {}
    if (isinstance(report, dict) and report.get("session_id") == session_id
            and report.get("covers_source") is True and report.get("body_pose_only") is True
            and report.get("method") == "scan_context_gicp"):
        return lidar_result(report)
    return lidar_result(short_report) if short_report else None


def audit_snapshot(root: Path, admitted: set[str]):
    intake = load_report(root / "intake.json")
    lidar = {report["session_id"]: report for report in load_report(root / "lidar-cohort.json").get("reports", [])}
    rows = []
    for record in intake.get("sessions", []):
        session_id = record.get("session_id", "")
        if not SESSION_ID.fullmatch(session_id):
            continue
        trajectory = record.get("trajectory", {})
        rows.append({
            "session_id": session_id, "group": record["group"] if record.get("group") in {"A", "B"} else None,
            "depth_width": number(record.get("depth_width")), "depth_height": number(record.get("depth_height")),
            "sampled_codecs": [codec for codec in ("none", "lz4") if codec in record.get("sampled_chunk_codecs", {})],
            "route": record["route"] if record.get("route") in ROUTES else None,
            "max_speed_m_s": number(trajectory.get("max_speed_m_s")), "height_span_m": number(trajectory.get("z_span_m")),
            "trajectory_candidate_allowed": trajectory.get("candidate_allowed") is True,
            "lidar": preferred_lidar_report(root, session_id, lidar.get(session_id)),
            "visual": preferred_visual_report(root, session_id),
            "admitted": session_id in admitted,
        })
    return {
        "recording_count": len(rows), "groups": dict(Counter(row["group"] for row in rows if row["group"])),
        "admitted_count": len(admitted), "rows": rows,
    }
