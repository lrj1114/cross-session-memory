#!/usr/bin/env python3
"""Step 5b: Quantitative acceptance evaluation for online relocalization & real-time memory update.

Evaluates against audited 20260827_151638 ground truth:
  1. Online relocalization pose accuracy, coverage, relock speed, 0 lost-frame pollution
  2. Per-stage & end-to-end latency (P50/P95) and FPS (single-GPU sequential & pipelined)
  3. Object-level Recall, Precision, Class Accuracy, 3D AABB center error (overall + per-class)
  4. Cross-session change detection recall (4 audited changes) & Tier-1/Tier-2 alert latencies
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from relocalizer import evaluate_against_gt
from workspace_paths import CROSS_SESSION, HERE, PROJECT

COMPATIBLE_PAIRS = {
    frozenset(("sign", "temporary_sign")),
    frozenset(("fire_cabinet", "electrical_box")),
}


def compatible(c1: str, c2: str) -> bool:
    return c1 == c2 or frozenset((c1, c2)) in COMPATIBLE_PAIRS


def load_gt_phase2_objects(reviewed_db: Path) -> list[dict]:
    con = sqlite3.connect(f"file:{reviewed_db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        """SELECT e.entity_id, e.class_name, e.mobility, e.entity_kind,
                  o.position_m AS obs_pos, e.position_m AS ent_pos
           FROM entities e
           JOIN entity_observations o ON e.entity_id = o.entity_id
           WHERE o.session_id = '20260827_151638'
             AND o.observation_kind IN ('seen', 'member')
             AND e.entity_kind = 'object' AND e.status != 'archived'
           GROUP BY e.entity_id"""
    ).fetchall()
    con.close()
    objs = []
    for r in rows:
        pos = json.loads(r["obs_pos"] or r["ent_pos"])
        objs.append(
            {
                "entity_id": r["entity_id"],
                "class_name": r["class_name"],
                "mobility": r["mobility"],
                "pos": np.asarray(pos, dtype=np.float64),
            }
        )
    return objs


def load_gt_changes(reviewed_db: Path) -> list[dict]:
    con = sqlite3.connect(f"file:{reviewed_db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        """SELECT v.event_id,v.change_type,v.entity_id,v.position_m,v.summary_zh,e.class_name
           FROM events v LEFT JOIN entities e USING(entity_id)
           WHERE session_id = '20260827_151638' AND event_type = 'object_change'"""
    ).fetchall()
    con.close()
    return [
        {
            "event_id": r["event_id"],
            "class_name": r["class_name"],
            "change_type": r["change_type"],
            "entity_id": r["entity_id"],
            "pos": np.asarray(json.loads(r["position_m"]), dtype=np.float64),
            "summary_zh": r["summary_zh"],
        }
        for r in rows
    ]


def match_objects(
    gt_objs: list[dict], pred_tracks: list[dict], class_aware: bool = True, gate_m: float = 2.8
):
    if not gt_objs or not pred_tracks:
        return [], set(), set()
    big = 1e6
    cost = np.full((len(gt_objs), len(pred_tracks)), big, dtype=np.float64)
    singles = [(j, p) for j, p in enumerate(pred_tracks) if not p.get("group_observation")]
    for i, g in enumerate(gt_objs):
        for j, p in singles:
            review = p.get("furniture_review")
            if review and g["entity_id"] != review["entity_id"]:
                continue
            if class_aware and not compatible(g["class_name"], p["class_name"]):
                continue
            local_gate = 5.5 if g["class_name"] == "bus" else gate_m
            d_xy = float(np.linalg.norm(g["pos"][:2] - np.asarray(p["position_m"])[:2]))
            if d_xy <= local_gate:
                cost[i, j] = d_xy
    ri, cj = linear_sum_assignment(cost)
    pairs = []
    matched_gt = set()
    matched_pred = set()
    for i, j in zip(ri, cj):
        if cost[i, j] < big * 0.5:
            pairs.append((i, j, float(cost[i, j])))
            matched_gt.add(int(i))
            matched_pred.add(int(j))
    return pairs, matched_gt, matched_pred


def match_changes(truth, alerts):
    """At most one alert per reference. Replacement/departure require the same prior ID."""
    confirmed = alerts["tier2_confirmed"]
    candidates = confirmed + alerts["rejected_or_pending"]
    costs = np.full((len(truth), len(candidates)), 1e8)
    distances = np.zeros_like(costs)
    for i, g in enumerate(truth):
        for j, pred in enumerate(candidates):
            d = float(np.linalg.norm(g["pos"][:2] - np.asarray(pred["position_m"])[:2]))
            distances[i, j] = d
            if (
                d >= 6
                or g["change_type"] != pred["change_type"]
                or not compatible(g["class_name"], pred["class_name"])
            ):
                continue
            if g["change_type"] != "appeared" and g["entity_id"] != pred["entity_id"]:
                continue
            # Maximize cardinality first, then confirmed hits, then minimize distance.
            costs[i, j] = d + (6 * len(truth) + 1 if j >= len(confirmed) else 0)
    match = {int(i): int(j) for i, j in zip(*linear_sum_assignment(costs)) if costs[i, j] < 1e8}
    details = []
    for i, g in enumerate(truth):
        j = match.get(i)
        pred = candidates[j] if j is not None else None
        details.append(
            {
                "gt_event_id": g["event_id"],
                "gt_change_type": g["change_type"],
                "gt_class": g["class_name"],
                "gt_summary_zh": g["summary_zh"],
                "candidate_detected": pred is not None,
                "candidate_dist_m": round(float(distances[i, j]), 2) if pred else None,
                "candidate_type": pred["change_type"] if pred else None,
                "candidate_seq": pred.get("seq") if pred else None,
                "vlm_confirmed": j is not None and j < len(confirmed),
                "alert_latency_s": pred.get("total_alert_latency_s") if pred else None,
            }
        )
    return details, {
        "candidates_hit": int(np.any(distances < 6, axis=1).sum()),
        "vlm_confirmed_hit": int(np.any(distances[:, : len(confirmed)] < 6, axis=1).sum()),
    }


def evaluate_stream(snapshot, timings, timestamps, gt_objs, gt_changes):
    """Score the end of input without consulting any post-stream decisions."""
    elapsed = snapshot["frame_loop_s"]
    frame_ms = [row["wall_ms"] for row in timings]
    if (len(timings) != snapshot["frames"]
            or abs(sum(frame_ms) / 1000 - elapsed) > .001 + len(timings) * .0000005):
        raise ValueError("Frame timings do not match this recording's stream snapshot")
    # Replay uses unpaced reads. Simulate a serial, no-drop consumer using
    # the actual capture intervals. This is not a sensor-to-screen measurement.
    arrivals = [float(timestamps[row["frame_idx"]]) for row in timings]
    delays = []
    finish = arrivals[0]
    for arrival, work in zip(arrivals, frame_ms):
        finish = max(arrival, finish) + work / 1000
        delays.append(finish - arrival)

    held = set(snapshot["pending_group_ids"])
    tracking = set(snapshot.get("tracking_ids", []))
    not_ready = held | tracking
    available = [r for r in snapshot["tracks"]
                 if r["track_id"] not in not_ready and not r.get("group_observation")]
    pairs, _, _ = match_objects(gt_objs, available)
    changes, _ = match_changes(gt_changes, snapshot)
    return {
        "input_span_s": round(arrivals[-1] - arrivals[0], 3),
        "frame_loop_s": elapsed,
        "frame_loop_fps": round(len(timings) / max(.001, elapsed), 2),
        "estimated_no_drop_delay_s": {
            "median": round(float(np.median(delays)), 3),
            "p95": round(float(np.percentile(delays, 95)), 3),
            "max": round(max(delays), 3),
            "last": round(delays[-1], 3),
        },
        "pending_group_tracks": len(held),
        "tracking_tracks": len(tracking),
        "activity_events": snapshot.get("activity_events", 0),
        "online_groups": snapshot.get("online_groups", 0),
        "provisional_departures": sum(bool(a.get("provisional")) for a in snapshot["tier2_confirmed"]),
        "non_pending_tracks": len(available),
        "matched_objects": len(pairs),
        "tier1_alerts": len(snapshot["tier1_alerts"]),
        "submitted": snapshot["submitted_candidates"],
        "model_confirmations": len(snapshot["tier2_confirmed"]),
        "matched_changes": sum(row["vlm_confirmed"] for row in changes),
        "gt_change_details": changes,
    }


def evaluate_incremental(run_dir):
    """Verify every box against its respective detector log, independent of ground truth."""
    from vehicle_passages import VEHICLE_EVENTS
    progress = [json.loads(line) for line in (run_dir / "live_progress.ndjson").read_text().splitlines()]
    state = json.loads((run_dir / "live_map.json").read_text())
    if state["stage"] != "finished" or not progress or progress[-1]["frame"] > state["frame"]:
        raise ValueError("Expected a finished incremental run")
    if any(b["frame"] <= a["frame"] for a, b in zip(progress, progress[1:])):
        raise ValueError("Live progress must be strictly chronological")
    first = {key: next((p["frame"] for p in progress if p.get(key)), None)
             for key in ("settled", "groups", "events", "changes", "zones", "contested_departures")}
    people = {}
    with (run_dir / "activity/humans-detected.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            people[row["frame_index"]] = {tuple(p["bbox_xyxy"]) for p in row["humans"]}
    vehicles = {}
    vehicle_log = run_dir / "activity/vehicles-detected.jsonl"
    if vehicle_log.is_file():
        with vehicle_log.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                vehicles[row["frame_index"]] = {tuple(p["bbox_xyxy"]) for p in row["vehicles"]}
    views = merged = vehicle_views = vehicle_events = 0
    for event in state["events"]:
        m = event["metadata"]
        found = False
        vehicle = event["event_type"] in VEHICLE_EVENTS
        vehicle_events += vehicle
        detections = vehicles if vehicle else people
        merged += not vehicle and len(m["evidence_views"]) > 1
        for view in m["evidence_views"]:
            frame = view["frame"]
            if (not m["frame_start"] <= frame <= m["frame_end"] <= state["frame"]
                    or not view["boxes"]
                    or any(tuple(b["bbox_xyxy"]) not in detections.get(frame, set()) for b in view["boxes"])):
                subject = "vehicle" if vehicle else "person"
                raise ValueError(f"Unverified {subject} evidence in {event['event_id']} at frame {frame}")
            vehicle_views += vehicle
            views += not vehicle
            if frame == m["frame"] and view["boxes"] == m["boxes"] and view["position"] == event["position_m"]:
                found = True
        if not found:
            raise ValueError(f"Representative view differs from event {event['event_id']}")
    return {
        "first_published_frame": first,
        "person_evidence_views": views,
        "merged_activities": merged,
        "activity_types": dict(Counter(e["event_type"] for e in state["events"])),
        "activities": len(state["events"]) - vehicle_events,
        "vehicle_events": vehicle_events,
        "vehicle_evidence_views": vehicle_views,
        "groups": len(state["groups"]),
        "zones": len(state["zones"]),
        "contested_departures": len(state.get("contested_departures", [])),
        "local_confirmations": sum(c.get("review_stage") == "local" for c in state["changes"]),
    }


def evaluate_run(run_dir: Path, reviewed_db: Path, dataset_dir: Path, gt_align_path: Path):
    # 1. Relocalization metrics
    poses_recs = [json.loads(line) for line in (run_dir / "poses.ndjson").open("r", encoding="utf-8")]
    align = json.loads(gt_align_path.read_text())
    mat = np.asarray(align["T_target_from_source"], dtype=np.float64)
    raw_poses = np.loadtxt(dataset_dir / "pose/poses.txt").reshape(-1, 4, 4)
    gt_poses = mat @ raw_poses
    reloc_metrics = evaluate_against_gt(poses_recs, gt_poses)

    # 2. Timing / FPS metrics
    timings = json.loads((run_dir / "timings.json").read_text())
    reloc_t = np.asarray([t["reloc_ms"] for t in timings], dtype=np.float64)
    perc_t = np.asarray(
        [t["perc_ms"] for t in timings if t["status"] == "localized" or t["perc_ms"] > 0], dtype=np.float64
    )
    upd_t = np.asarray(
        [t["upd_ms"] for t in timings if t["status"] == "localized" or t["perc_ms"] > 0], dtype=np.float64
    )
    seq_t = np.asarray([t["seq_total_ms"] for t in timings], dtype=np.float64)
    pipe_t = np.asarray([t["pipe_total_ms"] for t in timings], dtype=np.float64)

    fps_metrics = {
        "total_frames": len(timings),
        "reloc_ms_p50": round(float(np.percentile(reloc_t, 50)), 2),
        "reloc_ms_p95": round(float(np.percentile(reloc_t, 95)), 2),
        "reloc_ms_mean": round(float(np.mean(reloc_t)), 2),
        "perc_ms_p50": round(float(np.percentile(perc_t, 50)), 2) if len(perc_t) else 0.0,
        "perc_ms_p95": round(float(np.percentile(perc_t, 95)), 2) if len(perc_t) else 0.0,
        "perc_ms_mean": round(float(np.mean(perc_t)), 2) if len(perc_t) else 0.0,
        "upd_ms_mean": round(float(np.mean(upd_t)), 2) if len(upd_t) else 0.0,
        "seq_total_ms_p50": round(float(np.percentile(seq_t, 50)), 2),
        "seq_total_ms_p95": round(float(np.percentile(seq_t, 95)), 2),
        "seq_total_ms_mean": round(float(np.mean(seq_t)), 2),
        "seq_fps_mean": round(1000.0 / max(1e-3, float(np.mean(seq_t))), 2),
        "pipelined_ms_mean": round(float(np.mean(pipe_t)), 2),
        "pipelined_fps_mean": round(1000.0 / max(1e-3, float(np.mean(pipe_t))), 2),
        "speedup_vs_old_3_3fps_seq": round((1000.0 / max(1e-3, float(np.mean(seq_t)))) / 3.32, 2),
        "speedup_vs_old_3_3fps_pipe": round((1000.0 / max(1e-3, float(np.mean(pipe_t)))) / 3.32, 2),
    }

    # 3. Object detection Recall / Precision / Class Accuracy / 3D error
    gt_objs = load_gt_phase2_objects(reviewed_db)
    pred_tracks = json.loads((run_dir / "tracks.json").read_text())

    # Class-aware matching (primary)
    pairs_ca, m_gt_ca, m_pr_ca = match_objects(gt_objs, pred_tracks, class_aware=True, gate_m=2.8)
    # Class-agnostic spatial matching (for measuring Class Accuracy)
    pairs_sp, _, _ = match_objects(gt_objs, pred_tracks, class_aware=False, gate_m=2.5)
    exact_cls = sum(1 for i, j, _ in pairs_sp if gt_objs[i]["class_name"] == pred_tracks[j]["class_name"])
    compat_cls = sum(
        1 for i, j, _ in pairs_sp if compatible(gt_objs[i]["class_name"], pred_tracks[j]["class_name"])
    )

    xy_errs = [d for _, _, d in pairs_ca]
    xyz_errs = [
        float(np.linalg.norm(gt_objs[i]["pos"] - np.asarray(pred_tracks[j]["position_m"])))
        for i, j, _ in pairs_ca
    ]

    # Per-class recall & precision
    gt_by_cls: dict[str, int] = defaultdict(int)
    hit_by_cls: dict[str, int] = defaultdict(int)
    pred_by_cls: dict[str, int] = defaultdict(int)
    pred_hit_by_cls: dict[str, int] = defaultdict(int)
    for i, g in enumerate(gt_objs):
        gt_by_cls[g["class_name"]] += 1
        if i in m_gt_ca:
            hit_by_cls[g["class_name"]] += 1
    for j, p in enumerate(pred_tracks):
        if p.get("group_observation"):
            continue
        pred_by_cls[p["class_name"]] += 1
        if j in m_pr_ca:
            pred_hit_by_cls[p["class_name"]] += 1

    per_class = {}
    for cls in sorted(set(gt_by_cls) | set(pred_by_cls), key=lambda c: -gt_by_cls[c]):
        gt_n = gt_by_cls[cls]
        pr_n = pred_by_cls[cls]
        per_class[cls] = {
            "gt": gt_n,
            "matched_gt": hit_by_cls[cls],
            "recall": round(hit_by_cls[cls] / gt_n, 4) if gt_n else None,
            "pred": pr_n,
            "matched_pred": pred_hit_by_cls[cls],
            "precision": round(pred_hit_by_cls[cls] / pr_n, 4) if pr_n else None,
        }

    fixed_gt = [i for i, g in enumerate(gt_objs) if g["mobility"] == "immovable"]
    mov_gt = [i for i, g in enumerate(gt_objs) if g["mobility"] == "movable"]
    pred_singles = sum(pred_by_cls.values())

    obj_metrics = {
        "gt_objects": len(gt_objs),
        "pred_tracks": len(pred_tracks),
        "pred_single_tracks": pred_singles,
        "group_evidence_tracks": len(pred_tracks) - pred_singles,
        "matched_pairs": len(pairs_ca),
        "recall_overall": round(len(m_gt_ca) / max(1, len(gt_objs)), 4),
        "recall_immovable": round(sum(1 for i in fixed_gt if i in m_gt_ca) / max(1, len(fixed_gt)), 4),
        "recall_movable": round(sum(1 for i in mov_gt if i in m_gt_ca) / max(1, len(mov_gt)), 4),
        "precision_vs_gt": round(len(m_pr_ca) / max(1, pred_singles), 4),
        "spatial_matched_pairs": len(pairs_sp),
        "class_accuracy_exact": round(exact_cls / max(1, len(pairs_sp)), 4),
        "class_accuracy_compatible": round(compat_cls / max(1, len(pairs_sp)), 4),
        "xy_err_m_median": round(float(np.median(xy_errs)), 3) if xy_errs else None,
        "xyz_err_m_median": round(float(np.median(xyz_errs)), 3) if xyz_errs else None,
        "per_class": per_class,
    }

    # 4. Cross-session change recall & alert quality
    gt_changes = load_gt_changes(reviewed_db)
    alerts = json.loads((run_dir / "alerts.json").read_text())
    change_hits, proximity = match_changes(gt_changes, alerts)
    runtime = (
        json.loads((run_dir / "runtime.json").read_text()) if (run_dir / "runtime.json").is_file() else {}
    )
    live = run_dir / "poses_live.ndjson"
    live_metrics = (
        evaluate_against_gt([json.loads(line) for line in live.read_text().splitlines()], gt_poses)
        if live.exists()
        else {}
    )
    if runtime and runtime["localized_frames"] != reloc_metrics["localized_frames"]:
        raise ValueError("Final pose count differs from measured runtime")
    vlm_lats = alerts.get("vlm_latencies_s") or []
    change_metrics = {
        "gt_changes_total": len(gt_changes),
        "legacy_proximity_only": proximity,
        "candidates_hit": sum(1 for h in change_hits if h["candidate_detected"]),
        "vlm_confirmed_hit": sum(1 for h in change_hits if h["vlm_confirmed"]),
        "tier1_alerts_total": len(alerts["tier1_alerts"]),
        "tier2_confirmed_total": len(alerts["tier2_confirmed"]),
        "rejected_or_pending_total": len(alerts["rejected_or_pending"]),
        "vlm_calls": alerts["vlm_calls"],
        "vlm_latency_s_median": round(float(np.median(vlm_lats)), 2) if vlm_lats else None,
        "lost_pollution": alerts["lost_pollution"],
        "gt_change_details": change_hits,
    }

    report = {
        "relocalization": reloc_metrics,
        "live_relocalization": live_metrics,
        "runtime": runtime,
        "realtime_fps": fps_metrics,
        "object_detection": obj_metrics,
        "change_detection": change_metrics,
    }
    snapshot_path = run_dir / "stream_snapshot.json"
    if runtime.get("stream_snapshot", snapshot_path.is_file()) and not (run_dir / "replay.json").exists():
        time_source = run_dir if runtime.get("live_input") else dataset_dir
        report["stream"] = evaluate_stream(
            json.loads(snapshot_path.read_text()), timings,
            json.loads((time_source / "timestamps.json").read_text()), gt_objs, gt_changes,
        )
        if runtime.get("incremental"):
            report["incremental"] = evaluate_incremental(run_dir)
    (run_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write concise human-readable Markdown report
    lines = [
        "# 在线重定位与实时处理验收报告（20260827_151638）",
        "",
        "## 1. 在线重定位验收（盲测，不读取第 2 期原位姿与配准矩阵）",
        f"- 定位覆盖率：**{reloc_metrics['localized_frames']}/{reloc_metrics['total_frames']}（{reloc_metrics['localized_ratio'] * 100:.1f}%）**",
        f"- 平移误差（对比审定真值）：中位数 **{reloc_metrics.get('trans_err_m_median')} m**，P75 **{reloc_metrics.get('trans_err_m_p75')} m**，P90 **{reloc_metrics.get('trans_err_m_p90')} m**（≤1 m 占比 {reloc_metrics.get('within_1m_ratio', 0) * 100:.1f}%，≤2 m 占比 {reloc_metrics.get('within_2m_ratio', 0) * 100:.1f}%）",
        f"- 旋转误差：中位数 **{reloc_metrics.get('rot_err_deg_median')}°**，P90 **{reloc_metrics.get('rot_err_deg_p90')}°**",
        f"- 最长连续失锁：**{reloc_metrics['max_lost_streak_frames']} 帧（{reloc_metrics['max_lost_streak_s']} s）**，中位重锁耗时 **{reloc_metrics['median_relock_frames'] / 10:.1f} s**，仍失锁帧进入轨迹数：**{change_metrics['lost_pollution']}**",
        "",
        "## 2. 实时吞吐与耗时验收",
        f"- 快通道（在线重定位）：均值 **{fps_metrics['reloc_ms_mean']} ms**（P50 {fps_metrics['reloc_ms_p50']} ms / P95 {fps_metrics['reloc_ms_p95']} ms）",
        f"- 中通道（混合感知 + AABB 追踪 + 在线更新）：均值 **{fps_metrics['perc_ms_mean'] + fps_metrics['upd_ms_mean']:.2f} ms**（感知 P50 {fps_metrics['perc_ms_p50']} ms / P95 {fps_metrics['perc_ms_p95']} ms）",
        f"- **串行各段耗时之和（不含读盘等额外耗时）**：均值 **{fps_metrics['seq_total_ms_mean']} ms/帧 → {fps_metrics['seq_fps_mean']} FPS**（较旧全量 3.3 FPS 提速 **{fps_metrics['speedup_vs_old_3_3fps_seq']}×**）",
        f"- **假设快/中完全并行的估算上限**：均值 **{fps_metrics['pipelined_ms_mean']} ms/帧 → {fps_metrics['pipelined_fps_mean']} FPS**（提速 **{fps_metrics['speedup_vs_old_3_3fps_pipe']}×**）",
        "",
        "## 3. 物体识别准确率与定位误差（对比 08-27 审定真值）",
        f"- 审定单体：**{obj_metrics['gt_objects']}**，单体轨迹：**{pred_singles}**，组框证据：**{obj_metrics['group_evidence_tracks']}**，类别兼容匹配：**{obj_metrics['matched_pairs']}**",
        f"- 总体召回率（Recall）：**{obj_metrics['recall_overall'] * 100:.1f}%**（固定设施 {obj_metrics['recall_immovable'] * 100:.1f}% / 可移动 {obj_metrics['recall_movable'] * 100:.1f}%）",
        f"- 精确率（Precision vs 审定真值）：**{obj_metrics['precision_vs_gt'] * 100:.1f}%**",
        f"- 空间匹配物体分类正确率：精确 **{obj_metrics['class_accuracy_exact'] * 100:.1f}%**，兼容 **{obj_metrics['class_accuracy_compatible'] * 100:.1f}%**",
        f"- 在线 AABB 3D 中心中位误差：XY **{obj_metrics['xy_err_m_median']} m**，3D **{obj_metrics['xyz_err_m_median']} m**",
        "",
        "### 各类别召回与精确率明细",
        "| 类别 | 真值数 | 命中真值 | 召回率 | 在线输出 | 精确率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cls, s in per_class.items():
        r_str = f"{s['recall'] * 100:.1f}%" if s["recall"] is not None else "-"
        p_str = f"{s['precision'] * 100:.1f}%" if s["precision"] is not None else "-"
        lines.append(f"| `{cls}` | {s['gt']} | {s['matched_gt']} | {r_str} | {s['pred']} | {p_str} |")

    lines += [
        "",
        "## 4. 跨期变化检出与异步 VLM 告警",
        f"- {len(gt_changes)} 条正式变化，按 6 m 内、同变化类型、兼容类别一对一匹配。换新和离开还须原实体 ID 相同。",
        f"- 候选命中 **{change_metrics['candidates_hit']}/{len(gt_changes)}**，VLM 确认命中 **{change_metrics['vlm_confirmed_hit']}/{len(gt_changes)}**",
        f"- 旧版仅看 6 m 邻近的候选 / 确认数为 {proximity['candidates_hit']} / {proximity['vlm_confirmed_hit']}，仅供比较。",
        f"- 一级即时预警数：**{change_metrics['tier1_alerts_total']}**；二级 VLM 确认告警数：**{change_metrics['tier2_confirmed_total']}**；VLM 拦截/待核：**{change_metrics['rejected_or_pending_total']}**（单次 VLM 中位耗时 **{change_metrics['vlm_latency_s_median']} s**）",
        "",
        "| 审定变化真值 | 类型 | 候选检出 | VLM 确认 | 匹配距离 | 告警延迟 |",
        "|---|---|---|---|---:|---:|",
    ]
    for h in change_hits:
        lines.append(
            f"| {h['gt_summary_zh'][:34]}… | `{h['gt_change_type']}` | {'是' if h['candidate_detected'] else '否'} | "
            f"{'是' if h['vlm_confirmed'] else '否'} | {h['candidate_dist_m'] if h['candidate_dist_m'] is not None else '-'} m | "
            f"{h['alert_latency_s'] if h['alert_latency_s'] is not None else '-'} s |"
        )

    if runtime:
        lines += [
            "",
            "## 5. 实际处理与延迟",
            "",
            f"- 输入当帧定位 {runtime['live_localized_frames']}/{runtime['frames']}，回填 {runtime['backfilled_frames']} 帧。最终覆盖率包含回填。",
            f"- 实际 {runtime['wall_s']} s，{runtime['wall_fps']} FPS，单帧 P50 / P95 / 最大值 {runtime['wall_ms_p50']} / {runtime['wall_ms_p95']} / {runtime['wall_ms_max']} ms，超过 100 ms 共 {runtime['over_100ms']} 帧。",
            "- 含本地读盘和回填，不含加载模型、慢队列排空或额外重放。",
        ]
        if runtime.get("source_frames", runtime["frames"]) > runtime["frames"]:
            lines.append(
                f"- 处理原帧区间 [{runtime['first_processed_frame']}, "
                f"{runtime['end_processed_frame_exclusive']})，原录像共 {runtime['source_frames']} 帧。"
                "定位覆盖以保留帧为分母，物体和变化评测沿用整期审定集。"
            )
        if "wall_with_drain_fps" in runtime:
            lines.append(
                f"- 加上流式队列排空共 {runtime['wall_with_drain_s']} s，平均 {runtime['wall_with_drain_fps']} FPS。"
            )
        if not runtime["vlm_enabled"]:
            lines.append("- 流式计时关闭 VLM。")
        if (run_dir / "replay.json").exists():
            replay = json.loads((run_dir / "replay.json").read_text())
            lines.append(
                f"- 本报告的轨迹和变化取自全期对账。输入 {replay['source_tracks']} 条轨迹，重放准备 {replay['preparation_s']} s，复核队列 {replay['review_queue_s']} s。表中告警延迟为首末帧间隔加队列和模型耗时的估算，不能代表现场告警时延。"
            )
        if runtime["reused_poses"]:
            lines.append("- 本轮复用位姿，不可作为完整重定位速度。")
    if "stream" in report:
        stream = report["stream"]
        delay = stream["estimated_no_drop_delay_s"]
        lines += [
            "",
            "## 6. 末帧快照（收尾前）",
            "",
            f"- 输入时间跨度 {stream['input_span_s']} 秒。连续读盘处理 {stream['frame_loop_s']} 秒，"
            f"平均 {stream['frame_loop_fps']} 帧/秒，不含启动和收尾。",
            f"- 按录制时间戳和逐帧实测耗时模拟串行、不丢帧的处理延迟，"
            f"中位 {delay['median']} 秒，P95 为 {delay['p95']} 秒，最大 {delay['max']} 秒。"
            "该估算不含摄像头传输、异步模型和页面刷新。",
            f"- 有 {stream['tracking_tracks']} 条轨迹等待局部融合，{stream['pending_group_tracks']} 条轨迹等待组内匹配。"
            f"已处理的 {stream['non_pending_tracks']} 条单体轨迹与 {len(gt_objs)} 个审定单体一对一匹配，"
            f"命中 {stream['matched_objects']} 个。多条轨迹可能对应同一物体。",
            f"- 在线物体组 {stream['online_groups']} 个，人物事件 {stream['activity_events']} 条。"
            f"可撤销的离开告警 {stream['provisional_departures']} 条计入下方模型确认数。",
            f"- 一级预警 {stream['tier1_alerts']} 条。送审 {stream['submitted']} 条，"
            f"模型已确认 {stream['model_confirmations']} 条，严格命中 {stream['matched_changes']}/{len(gt_changes)} 条审定变化。"
            "上文第 3、4 节含收尾时的组内匹配、离开复核与异步队列排空。",
        ]
    if "incremental" in report:
        inc = report["incremental"]
        first = inc["first_published_frame"]
        worker = runtime["online_activity"]
        lines += [
            "",
            "## 7. 增量地图",
            "",
            "| 首次出现 | 局部融合 | 物体组 | 人物事件 | 模型变化 | 施工区 |",
            "|---|---:|---:|---:|---:|---:|",
            "| 输入帧号 | " + " | ".join(str(first[k]) if first[k] is not None else "—"
                                      for k in ("settled", "groups", "events", "changes", "zones")) + " |",
            "",
            f"- 收尾后有 {inc['groups']} 个物体组、{inc['zones']} 个施工区、{inc['vehicle_events']} 条车辆记录和 {inc['activities']} 条人物事件。"
            f"其中 {inc['merged_activities']} 条合并了多个识别窗口。",
            f"- {inc['person_evidence_views']} 张证据的框均能对应同帧人物检测。"
            "该校验只验证取图和框来源，动作和交互类别仍需复核。",
            f"- 人物识别队列过载跳过 {worker.get('dropped', 0)} 个窗口，调用失败 {worker.get('failed', 0)} 次。"
            f"最终变化中 {inc['local_confirmations']} 条在局部阶段送审。"
            f"另有 {inc['contested_departures']} 处空位存在相反证据，未确认为离开。",
        ]
    (run_dir / "验收报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[eval] Saved {run_dir / 'evaluation.json'} and {run_dir / '验收报告.md'}")
    print("\n".join(lines[:30]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--reviewed-db", type=Path, default=HERE / "backup/master_memory-reviewed.sqlite3")
    p.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT / "daaam-runtime/multi-session-20261031/datasets/20260827_151638",
    )
    p.add_argument(
        "--gt-align",
        type=Path,
        default=CROSS_SESSION.parent / "verification/phase1-gdino-sam2/align-0827-to-0813.json",
    )
    args = p.parse_args()
    evaluate_run(args.run_dir, args.reviewed_db, args.dataset, args.gt_align)


if __name__ == "__main__":
    main()
