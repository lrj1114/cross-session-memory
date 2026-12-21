#!/usr/bin/env python3
"""Collinear traffic-cone row deduplication, straightening, unified grouping, and 2D box completion.

General physical-geometry pass (no hardcoded entity IDs):
1. Clusters traffic_cone entities by 2D proximity (<= 4.5 m connected components).
2. Fits a 2D PCA line to clusters with >= 4 cones; when collinear
   (std_lat <= 0.60 m and span_s / max(span_lat, 0.5) >= 4.0):
   - Deduplicates double-counted cones caused by multi-pass / far-vs-near depth jitter
     (adjacent along-line spacing ds < min(1.15, 0.65 * typical_ds) with opposite lateral shift).
   - Projects surviving cones onto the fitted line to remove lateral depth zigzag.
   - Merges fragmented IN_GROUP sub-groups along the same row into one unified group so
     spatial place clustering never splits a continuous cone row.
3. Completes truncated 2D cone bounding boxes (e.g. partial SAM2 stripe masks) using
   yolo11n_park_p1.pt on the observation's original RGB frame.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from workspace_paths import HERE, PROJECT

DEFAULT_YOLO = HERE / "models/yolo11n_park_p1.pt"


def _box_area(b: list[float]) -> float:
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


def _box_inter(a: list[float], b: list[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _fit_line_2d(pts_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = pts_xy.mean(axis=0)
    centered = pts_xy - mean
    _, _, vt = np.linalg.svd(centered)
    axis = vt[0]
    if axis[0] < 0 or (abs(axis[0]) < 1e-6 and axis[1] < 0):
        axis = -axis
    perp = np.array([-axis[1], axis[0]])
    proj = centered @ axis
    lat = centered @ perp
    return mean, axis, perp, proj, lat


def _complete_cone_boxes(
    db: sqlite3.Connection,
    session_id: str,
    yolo_weights: Path,
) -> dict[str, dict[str, Any]]:
    """Use yolo11n_park to complete truncated traffic_cone 2D bounding boxes."""
    if not yolo_weights.is_file():
        return {}
    from ultralytics import YOLO

    rows = db.execute(
        """
        SELECT eo.obs_id, eo.entity_id, eo.source_frame_path, eo.bbox_2d, eo.evidence_json
        FROM entity_observations eo
        JOIN entities e USING(entity_id)
        WHERE e.class_name='traffic_cone' AND e.entity_kind='object'
          AND eo.session_id=? AND eo.observation_kind='seen'
          AND eo.source_frame_path IS NOT NULL AND eo.bbox_2d IS NOT NULL
        """,
        (session_id,),
    ).fetchall()
    if not rows:
        return {}

    model = YOLO(str(yolo_weights))
    frame_cache: dict[str, list[tuple[float, list[int]]]] = {}
    updated: dict[str, dict[str, Any]] = {}

    for r in rows:
        fp_str = r["source_frame_path"]
        fp = Path(fp_str)
        if not fp.is_absolute():
            fp = PROJECT / fp
        if not fp.is_file():
            continue
        old_box = json.loads(r["bbox_2d"])
        if len(old_box) != 4:
            continue
        old_w = max(1.0, float(old_box[2]) - float(old_box[0]))
        old_h = max(1.0, float(old_box[3]) - float(old_box[1]))
        old_area = old_w * old_h

        key = str(fp)
        if key not in frame_cache:
            res = model.predict(key, conf=0.35, verbose=False)[0]
            dets = []
            for b in res.boxes:
                cls_name = model.names[int(b.cls[0])]
                if cls_name == "traffic_cone":
                    dets.append((float(b.conf[0]), [int(round(v)) for v in b.xyxy[0].tolist()]))
            frame_cache[key] = dets

        best_score = -1.0
        best_box = None
        best_conf = 0.0
        for conf, cand in frame_cache[key]:
            if conf < 0.45:
                continue
            cw = max(1.0, float(cand[2]) - float(cand[0]))
            ch = max(1.0, float(cand[3]) - float(cand[1]))
            ar = ch / cw
            if not (0.95 <= ar <= 2.45):
                continue
            if cw > 2.2 * old_w:
                continue
            inter = _box_inter(old_box, cand)
            cover = inter / old_area
            if cover < 0.65:
                continue
            if ch < old_h * 1.12:
                continue
            # Prefer a box that expands upward/downward tightly around the cone
            score = conf * cover * min(1.5, ch / old_h)
            if score > best_score:
                best_score = score
                best_box = cand
                best_conf = conf

        if best_box is not None:
            ev = json.loads(r["evidence_json"] or "{}")
            ev.setdefault("orig_bbox_2d", old_box)
            ev["yolo_box_completed"] = {"conf": round(best_conf, 3), "new_box": best_box}
            db.execute(
                "UPDATE entity_observations SET bbox_2d=?, evidence_json=? WHERE obs_id=?",
                (json.dumps(best_box, separators=(",", ":")), json.dumps(ev, ensure_ascii=False), r["obs_id"]),
            )
            updated[r["entity_id"]] = {
                "obs_id": r["obs_id"],
                "old_box": old_box,
                "new_box": best_box,
                "conf": round(best_conf, 3),
                "frame": fp.name,
            }
    return updated


def regularize_cone_rows(
    ledger_path: Path,
    session_id: str = "20260813_152548",
    yolo_weights: Path = DEFAULT_YOLO,
    connect_radius_m: float = 4.5,
    dry_run: bool = False,
) -> dict[str, Any]:
    db = sqlite3.connect(str(ledger_path))
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=OFF")

    rows = db.execute(
        """
        SELECT e.entity_id, e.position_m, e.desc_zh,
               eo.obs_id, eo.source_frame_path, eo.bbox_2d, eo.position_m AS obs_pos
        FROM entities e
        JOIN entity_observations eo ON eo.entity_id = e.entity_id
        WHERE e.class_name='traffic_cone' AND e.entity_kind='object'
          AND eo.session_id=? AND eo.observation_kind='seen'
        """,
        (session_id,),
    ).fetchall()

    # Deduplicate by entity_id (keep observation with largest 2D box)
    by_eid: dict[str, dict[str, Any]] = {}
    for r in rows:
        eid = r["entity_id"]
        box = json.loads(r["bbox_2d"]) if r["bbox_2d"] else [0, 0, 1, 1]
        area = _box_area(box)
        if eid not in by_eid or area > by_eid[eid]["area"]:
            pos = json.loads(r["position_m"])
            by_eid[eid] = {
                "entity_id": eid,
                "pos": [float(pos[0]), float(pos[1]), float(pos[2])],
                "obs_id": r["obs_id"],
                "box": box,
                "area": area,
                "frame": Path(r["source_frame_path"]).name if r["source_frame_path"] else "",
            }

    eids = sorted(by_eid.keys())
    n = len(eids)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        pi = by_eid[eids[i]]["pos"]
        for j in range(i + 1, n):
            pj = by_eid[eids[j]]["pos"]
            if math.hypot(pi[0] - pj[0], pi[1] - pj[1]) <= connect_radius_m:
                parent[find(i)] = find(j)

    comps: dict[int, list[str]] = {}
    for i, eid in enumerate(eids):
        comps.setdefault(find(i), []).append(eid)

    # Current IN_GROUP memberships
    grp_of: dict[str, str] = {}
    for g in db.execute(
        "SELECT src_id, dst_id FROM graph_edges WHERE edge_type='IN_GROUP' AND session_id=?",
        (session_id,),
    ):
        grp_of[g["src_id"]] = g["dst_id"]

    report: dict[str, Any] = {
        "session_id": session_id,
        "merged_aliases": {},  # removed_eid -> kept_eid
        "updated_positions": {},  # eid -> [x, y, z]
        "unified_groups": [],  # list of {group_id, old_group_ids, member_ids, center}
        "completed_boxes": {},  # eid -> {old_box, new_box, ...}
    }

    for _, comp_eids in sorted(comps.items(), key=lambda kv: -len(kv[1])):
        if len(comp_eids) < 4:
            continue
        pts_xy = np.array([by_eid[e]["pos"][:2] for e in comp_eids], dtype=float)
        mean, axis, perp, proj, lat = _fit_line_2d(pts_xy)
        span_s = float(proj.max() - proj.min())
        span_l = float(lat.max() - lat.min())
        std_l = float(np.std(lat))
        if not (std_l <= 0.60 and span_s / max(span_l, 0.5) >= 4.0):
            continue

        order = np.argsort(proj)
        ordered = [
            {
                **by_eid[comp_eids[idx]],
                "s": float(proj[idx]),
                "lat": float(lat[idx]),
            }
            for idx in order
        ]

        # Estimate typical physical cone spacing from non-duplicate intervals (>= 1.25 m)
        gaps = [ordered[k + 1]["s"] - ordered[k]["s"] for k in range(len(ordered) - 1)]
        normal_gaps = [g for g in gaps if g >= 1.25]
        typical_ds = float(np.median(normal_gaps)) if normal_gaps else 2.0
        ds_thresh = min(1.15, 0.65 * typical_ds)

        # Iteratively merge adjacent duplicate detections (opposite lateral jitter / small ds)
        survivors: list[dict[str, Any]] = []
        i = 0
        while i < len(ordered):
            cur = ordered[i]
            if i + 1 < len(ordered):
                nxt = ordered[i + 1]
                ds = nxt["s"] - cur["s"]
                d2 = math.hypot(cur["pos"][0] - nxt["pos"][0], cur["pos"][1] - nxt["pos"][1])
                dlat = abs(cur["lat"] - nxt["lat"])
                if ds < ds_thresh and d2 <= 1.55 and dlat >= 0.45:
                    # Merge cur & nxt -> keep the one with larger 2D box area (closer / clearer view)
                    if cur["area"] >= nxt["area"]:
                        keep, drop = cur, nxt
                    else:
                        keep, drop = nxt, cur
                    w1 = max(10.0, math.sqrt(keep["area"]))
                    w2 = max(10.0, math.sqrt(drop["area"]))
                    keep = dict(keep)
                    keep["s"] = (keep["s"] * w1 + drop["s"] * w2) / (w1 + w2)
                    keep["pos"] = [
                        (keep["pos"][0] * w1 + drop["pos"][0] * w2) / (w1 + w2),
                        (keep["pos"][1] * w1 + drop["pos"][1] * w2) / (w1 + w2),
                        (keep["pos"][2] * w1 + drop["pos"][2] * w2) / (w1 + w2),
                    ]
                    report["merged_aliases"][drop["entity_id"]] = keep["entity_id"]
                    survivors.append(keep)
                    i += 2
                    continue
            survivors.append(cur)
            i += 1

        # Refit line on surviving cones and project onto straight line
        surv_xy = np.array([c["pos"][:2] for c in survivors], dtype=float)
        mean2, axis2, _, proj2, _ = _fit_line_2d(surv_xy)
        med_z = float(np.median([c["pos"][2] for c in survivors]))
        surv_ids = []
        for idx, c in enumerate(survivors):
            xy_new = mean2 + proj2[idx] * axis2
            pos_new = [round(float(xy_new[0]), 4), round(float(xy_new[1]), 4), round(med_z, 4)]
            c["pos"] = pos_new
            report["updated_positions"][c["entity_id"]] = pos_new
            surv_ids.append(c["entity_id"])

        # Unify fragmented IN_GROUP groups along this row into 1 group
        old_gids = sorted({grp_of[e] for e in comp_eids if e in grp_of})
        if old_gids:
            canonical_gid = old_gids[0]
        else:
            canonical_gid = f"group:{session_id}:traffic_cone:{surv_ids[0].split(':')[-1]}"
        center = [
            round(float(np.mean([c["pos"][0] for c in survivors])), 4),
            round(float(np.mean([c["pos"][1] for c in survivors])), 4),
            round(med_z, 4),
        ]
        report["unified_groups"].append(
            {
                "group_id": canonical_gid,
                "old_group_ids": old_gids,
                "member_ids": surv_ids,
                "center": center,
                "count_before": len(comp_eids),
                "count_after": len(surv_ids),
            }
        )

    if not dry_run:
        # Temporarily lift append-only triggers on derived ledger copy, then restore
        saved_triggers = db.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='trigger' AND tbl_name='entity_observations'"
        ).fetchall()
        for tname, _ in saved_triggers:
            db.execute(f"DROP TRIGGER IF EXISTS {tname}")

        # 1. Apply merged aliases: remove duplicate entities & remap edges
        for drop_id, keep_id in report["merged_aliases"].items():
            db.execute("UPDATE OR IGNORE graph_edges SET src_id=? WHERE src_id=?", (keep_id, drop_id))
            db.execute("UPDATE OR IGNORE graph_edges SET dst_id=? WHERE dst_id=?", (keep_id, drop_id))
            db.execute("DELETE FROM graph_edges WHERE src_id=? OR dst_id=?", (drop_id, drop_id))
            db.execute("DELETE FROM entity_observations WHERE entity_id=?", (drop_id,))
            db.execute("DELETE FROM entities WHERE entity_id=?", (drop_id,))
            db.execute(
                "INSERT OR REPLACE INTO physical_aliases(old_id, entity_id) VALUES (?, ?)",
                (drop_id, keep_id),
            )

        # 2. Apply straightened positions
        for eid, pos_new in report["updated_positions"].items():
            pos_json = json.dumps(pos_new, separators=(",", ":"))
            db.execute("UPDATE entities SET position_m=? WHERE entity_id=?", (pos_json, eid))
            db.execute(
                "UPDATE entity_observations SET position_m=? WHERE entity_id=? AND session_id=?",
                (pos_json, eid, session_id),
            )

        # 3. Apply unified groups
        for ug in report["unified_groups"]:
            gid = ug["group_id"]
            center_json = json.dumps(ug["center"], separators=(",", ":"))
            desc = f"路锥组，共 {ug['count_after']} 个成排直线路锥。"
            # Ensure canonical group exists & update center/description
            exists = db.execute("SELECT 1 FROM entities WHERE entity_id=?", (gid,)).fetchone()
            if exists:
                db.execute(
                    "UPDATE entities SET position_m=?, desc_zh=? WHERE entity_id=?",
                    (center_json, desc, gid),
                )
                db.execute(
                    "UPDATE entity_observations SET position_m=? WHERE entity_id=? AND session_id=?",
                    (center_json, gid, session_id),
                )
            # Remove redundant fragmented groups & remap edges
            for old_gid in ug["old_group_ids"]:
                if old_gid != gid:
                    db.execute(
                        "UPDATE OR IGNORE graph_edges SET dst_id=? WHERE dst_id=? AND edge_type='IN_GROUP'",
                        (gid, old_gid),
                    )
                    db.execute("DELETE FROM graph_edges WHERE src_id=? OR dst_id=?", (old_gid, old_gid))
                    db.execute("DELETE FROM entity_observations WHERE entity_id=?", (old_gid,))
                    db.execute("DELETE FROM entities WHERE entity_id=?", (old_gid,))
            # Deduplicate IN_GROUP edges and ensure every member is linked
            db.execute(
                "DELETE FROM graph_edges WHERE dst_id=? AND edge_type='IN_GROUP' AND session_id=?",
                (gid, session_id),
            )
            for mid in ug["member_ids"]:
                db.execute(
                    "INSERT INTO graph_edges(src_id, dst_id, edge_type, session_id, weight) VALUES (?, ?, 'IN_GROUP', ?, 1.0)",
                    (mid, gid, session_id),
                )

        # 4. Complete truncated 2D cone bounding boxes via YOLO
        report["completed_boxes"] = _complete_cone_boxes(db, session_id, yolo_weights)

        for _, tsql in saved_triggers:
            db.execute(tsql)
        db.commit()
    db.close()

    # Save report & refresh ledger_sha256 if ledger.json exists alongside ledger.sqlite3
    if not dry_run:
        rep_path = ledger_path.parent / "cone_row_report.json"
        rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        meta_path = ledger_path.parent / "ledger.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["ledger_sha256"] = hashlib.sha256(ledger_path.read_bytes()).hexdigest()
            with sqlite3.connect(str(ledger_path)) as cdb:
                meta["aliases"] = dict(cdb.execute("SELECT old_id, entity_id FROM physical_aliases").fetchall())
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=HERE / "runs/history-v42/ledger.sqlite3")
    parser.add_argument("--session", default="20260813_152548")
    parser.add_argument("--yolo", type=Path, default=DEFAULT_YOLO)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rep = regularize_cone_rows(args.ledger, args.session, args.yolo, dry_run=args.dry_run)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
