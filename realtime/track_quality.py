"""Rank evidence for display without modifying the full candidate ledger."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def select_tracks(rows: list[dict], poses: dict[int, np.ndarray]) -> tuple[list[dict], list[dict]]:
    """Preserve existing assignments, then favor strong, non-redundant observations.

    The score ranks evidence, not the probability that an object exists.
    Nearby tracks compete for the short list, never for identity or deletion.
    """
    scored = []
    for row in rows:
        pose = np.asarray(poses[row["best_frame"]], dtype=float)
        pos = np.asarray(row["position_m"], dtype=float)
        distance = float(np.linalg.norm(pose[:3, 3] - pos))
        action = row.get("association", {}).get("action")
        score = (
            row["best_score"]
            + 0.12 * math.log(min(80, row["num_obs"]))
            + 0.10 * row["mean_conf"]
            + 0.10 * (len(row["sources"]) > 1)
            - 0.015 * max(0.0, distance - 8.0)
        )
        priority = None
        if row.get("matched_entity_id"):
            priority = "已关联实体，保留观测证据"
        elif action == "suspected_replaced":
            priority = "与历史实体占位对应，保留更换候选供复核"
        elif action in {"continued", "member"}:
            priority = "与历史对象或组匹配"
        scored.append((priority, score, distance, row))

    selected, deferred = [], []
    by_class: dict[str, list[dict]] = {}
    for priority, score, distance, row in sorted(scored, key=lambda r: (r[0] is None, -r[1], r[3]["track_id"])):
        record = {**row, "quality_score": round(score, 4), "camera_distance_m": round(distance, 3)}
        kind = row["class_name"]
        neighbors = by_class.setdefault(kind, [])
        reason = None
        if row.get("group_observation"):
            reason = "组的全景证据，查看成员轨迹核对单体"
        elif not priority:
            if row["best_truncated"]:
                reason = "最佳证据框触及图像边界"
            elif row["num_obs"] < 8 or row["max_conf"] < 0.50:
                reason = "独立帧数或检测置信度不足"
            elif score < 1.0:
                reason = "视距和图像质量综合支持偏弱"
            else:
                for other in neighbors:
                    if math.dist(row["position_m"], other["position_m"]) < 1.0:
                        record["nearby_track_id"] = other["track_id"]
                        reason = "一米内已有同类推荐轨迹，实例关系待核"
                        break
        if reason:
            record.update(quality_status="deferred", quality_reason=reason)
            deferred.append(record)
        else:
            record.update(quality_status="selected", quality_reason=priority or "多帧支持且最佳证据完整")
            neighbors.append(row)
            selected.append(record)
    return selected, deferred


def select_run(run_dir: Path | str) -> tuple[list[dict], list[dict]]:
    """Read one v4 run. Never read reference labels, reference poses or evaluation reports."""
    run_dir = Path(run_dir)
    rows = json.loads((run_dir / "tracks.json").read_text(encoding="utf-8"))
    with (run_dir / "poses.ndjson").open(encoding="utf-8") as fh:
        poses = {
            rec["frame_idx"]: np.asarray(rec["pose"]) for rec in map(json.loads, fh) if rec["status"] == "localized"
        }
    return select_tracks(rows, poses)
