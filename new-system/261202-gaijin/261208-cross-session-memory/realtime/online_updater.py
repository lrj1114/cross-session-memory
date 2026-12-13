#!/usr/bin/env python3
"""Step 3b: Online incremental SQLite updater + real-time change detection.

Operates on an isolated copy of the Phase-1-only ledger so the reviewed master DB
is never touched. Detects:
  - continued: existing entity observed again (milliseconds SQLite update)
  - suspected_appeared: unmatched track with clear Phase-1 historical visibility
  - suspected_replaced: matched movable entity with strong visual appearance change
  - suspected_departed: active frustum empty-slot check across >=2 independent views
"""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import time

import cv2
import numpy as np

from perception_tracker import OnlineTrack

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PROJECT = BASE.parents[2]

GROUP_CLASSES = {"traffic_cone", "temporary_sign", "barrier"}
HIGH_RISK_CLASSES = {"bus", "fire_cabinet", "electrical_box", "barrier", "temporary_sign"}
COMPATIBLE_PAIRS = {
    frozenset(("sign", "temporary_sign")),
    frozenset(("fire_cabinet", "electrical_box")),
}


def compatible(c1: str, c2: str) -> bool:
    return c1 == c2 or frozenset((c1, c2)) in COMPATIBLE_PAIRS


def init_phase1_only_db(source_reviewed_db: Path, target_db: Path, session_id: str, captured_at: str) -> sqlite3.Connection:
    """Create a clean isolated SQLite ledger seeded ONLY with Phase 1 (seq_no=1)."""
    target_db.parent.mkdir(parents=True, exist_ok=True)
    if target_db.exists():
        target_db.unlink()

    schema_sql = (BASE / "schema.sql").read_text(encoding="utf-8")
    dst = sqlite3.connect(str(target_db), check_same_thread=False)
    dst.row_factory = sqlite3.Row
    dst.executescript(schema_sql)

    src = sqlite3.connect(f"file:{source_reviewed_db}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row

    # Copy Phase 1 session
    for row in src.execute("SELECT * FROM sessions WHERE seq_no = 1"):
        cols = list(row.keys())
        dst.execute(
            f"INSERT INTO sessions ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            [row[c] for c in cols],
        )

    # Copy Phase 1 entities (reset last_seen_seq=1 and status='live' if it was replaced in Phase 2)
    p1_entity_ids = set()
    for row in src.execute("SELECT * FROM entities WHERE first_seen_seq = 1"):
        p1_entity_ids.add(row["entity_id"])
        status = "live" if row["status"] in ("live", "replaced", "departed") else row["status"]
        dst.execute(
            """INSERT INTO entities (entity_id, class_name, mobility, status, position_m,
               first_seen_seq, last_seen_seq, desc_zh, entity_kind)
               VALUES (?, ?, ?, ?, ?, 1, 1, ?, ?)""",
            (
                row["entity_id"],
                row["class_name"],
                row["mobility"],
                status,
                row["position_m"],
                row["desc_zh"],
                row["entity_kind"],
            ),
        )

    # Copy Phase 1 observations
    for row in src.execute("SELECT * FROM entity_observations WHERE session_id = '20260813_152548'"):
        if row["entity_id"] not in p1_entity_ids:
            continue
        cols = list(row.keys())
        dst.execute(
            f"INSERT INTO entity_observations ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            [row[c] for c in cols],
        )

    # Copy Phase 1 events
    for row in src.execute("SELECT * FROM events WHERE session_id = '20260813_152548'"):
        cols = list(row.keys())
        dst.execute(
            f"INSERT INTO events ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            [row[c] for c in cols],
        )

    # Copy Phase 1 graph_edges
    for row in src.execute("SELECT * FROM graph_edges WHERE session_id = '20260813_152548'"):
        if row["dst_id"] not in p1_entity_ids:
            continue
        cols = list(row.keys())
        dst.execute(
            f"INSERT INTO graph_edges ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            [row[c] for c in cols],
        )

    src.close()

    # Register new online session (seq_no = 2, identity transform because poses are already online in map_v1)
    dst.execute(
        """INSERT INTO sessions (session_id, seq_no, captured_at, map_version,
           T_master_from_session, icp_median_err, metadata_json)
           VALUES (?, 2, ?, 'map_v1', ?, 0.0, ?)""",
        (
            session_id,
            captured_at,
            json.dumps(np.eye(4).tolist()),
            json.dumps({"mode": "online_relocalized_realtime"}),
        ),
    )
    dst.commit()
    return dst


def hsv_hist_distance(img1: np.ndarray | None, box1: list[int] | None, img2: np.ndarray | None, box2: list[int] | None) -> float:
    """Fast appearance dissimilarity in [0, 1] using HSV color histogram correlation."""
    if img1 is None or img2 is None or not box1 or not box2:
        return 0.0

    def crop_hist(img, box):
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 12 or y2 - y1 < 12:
            return None
        crop = img[y1:y2, x1:x2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        return hist

    h1 = crop_hist(img1, box1)
    h2 = crop_hist(img2, box2)
    if h1 is None or h2 is None:
        return 0.0
    corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
    return float(np.clip((1.0 - corr) * 0.5, 0.0, 1.0))


def check_depth_visibility(
    pos_map: np.ndarray,
    pose: np.ndarray,
    k: np.ndarray,
    depth: np.ndarray,
    img_w: int,
    img_h: int,
    margin: int = 40,
    min_dist: float = 1.8,
    max_dist: float = 16.0,
) -> tuple[bool, float, float, tuple[int, int]] | None:
    """Check if pos_map is cleanly visible in frame without near-foreground occlusion."""
    p_cam = pose[:3, :3].T @ (pos_map - pose[:3, 3])
    z_exp = float(p_cam[2])
    if z_exp < min_dist or z_exp > max_dist:
        return None
    u = float(k[0, 0] * p_cam[0] / z_exp + k[0, 2])
    v = float(k[1, 1] * p_cam[1] / z_exp + k[1, 2])
    if u < margin or u >= img_w - margin or v < margin or v >= img_h - margin:
        return None

    # ~0.4 m window projected to pixels
    rad = int(np.clip(round(0.35 * k[0, 0] / z_exp), 8, 45))
    x0, x1 = max(0, int(round(u)) - rad), min(img_w, int(round(u)) + rad + 1)
    y0, y1 = max(0, int(round(v)) - rad), min(img_h, int(round(v)) + rad + 1)
    patch = depth[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    valid = np.isfinite(patch) & (patch > 0.3) & (patch < 30.0)
    valid_ratio = float(valid.mean())
    if valid_ratio < 0.60:
        return (False, valid_ratio, 1.0, (int(round(u)), int(round(v))))
    near_occ = float((patch[valid] < (z_exp - 0.60)).mean())
    clear = near_occ <= 0.15
    return (clear, valid_ratio, near_occ, (int(round(u)), int(round(v))))


class OnlineMemoryUpdater:
    def __init__(
        self,
        con: sqlite3.Connection,
        session_id: str,
        query_dataset: Path,
        phase1_dataset: Path,
        camera_k: np.ndarray,
        img_w: int,
        img_h: int,
        slow_queue=None,
    ):
        self.con = con
        self.session_id = session_id
        self.query_dataset = query_dataset
        self.phase1_dataset = phase1_dataset
        self.k = np.asarray(camera_k, dtype=np.float64)
        self.w = img_w
        self.h = img_h
        self.slow_queue = slow_queue

        # Load Phase 1 poses for fast historical visibility checks
        self.p1_poses = np.loadtxt(phase1_dataset / "pose/poses.txt").reshape(-1, 4, 4)
        self.p1_origins = self.p1_poses[:, :3, 3]
        self.p1_dirs = self.p1_poses[:, :3, 2]

        # Load Phase 1 live entities + reference frame/box
        self.entities: dict[str, dict] = {}
        self._load_baseline_entities()

        # Tracking state for online updates
        self.seen_entities: set[str] = set()
        self.empty_views: dict[str, list[tuple[int, np.ndarray, tuple[int, int]]]] = {}
        self.emitted_changes: set[tuple[str, str]] = set()
        self.tier1_alerts: list[dict] = []
        self.obs_counter = 0

    def _load_baseline_entities(self):
        rows = self.con.execute(
            """SELECT e.entity_id, e.class_name, e.mobility, e.status, e.position_m, e.desc_zh, e.entity_kind
               FROM entities e WHERE e.status = 'live'"""
        ).fetchall()
        for r in rows:
            eid = r["entity_id"]
            obs = self.con.execute(
                """SELECT source_frame_path, bbox_2d FROM entity_observations
                   WHERE entity_id = ? AND observation_kind IN ('seen', 'member')
                   ORDER BY CASE WHEN bbox_2d IS NOT NULL THEN 0 ELSE 1 END, rowid DESC LIMIT 1""",
                (eid,),
            ).fetchone()
            self.entities[eid] = {
                "entity_id": eid,
                "class_name": r["class_name"],
                "mobility": r["mobility"],
                "entity_kind": r["entity_kind"],
                "pos": np.asarray(json.loads(r["position_m"]), dtype=np.float64),
                "desc_zh": r["desc_zh"],
                "ref_frame_path": obs["source_frame_path"] if obs else None,
                "ref_box": json.loads(obs["bbox_2d"]) if (obs and obs["bbox_2d"]) else None,
            }

    def _find_phase1_clear_views(self, pos_map: np.ndarray, max_views: int = 2) -> list[dict]:
        """Find independent Phase-1 frames that clearly saw pos_map without occlusion."""
        vecs = pos_map - self.p1_origins
        dists = np.linalg.norm(vecs, axis=1)
        valid_d = (dists >= 2.2) & (dists <= 15.0)
        if not np.any(valid_d):
            return []
        idxs = np.where(valid_d)[0]
        # Subsample every 10th frame for speed
        idxs = idxs[idxs % 10 == 0]
        if len(idxs) == 0:
            return []
        cos_ang = np.einsum("ij,ij->i", vecs[idxs] / dists[idxs, None], self.p1_dirs[idxs])
        good = idxs[cos_ang > 0.72]
        if len(good) == 0:
            return []
        # Sort by closeness to ideal 6m viewing distance
        order = good[np.argsort(np.abs(dists[good] - 6.0))]

        views = []
        for fidx in order[:25]:
            if any(np.linalg.norm(self.p1_origins[fidx] - self.p1_origins[v["frame_idx"]]) < 0.8 for v in views):
                continue
            dpath = self.phase1_dataset / "depth" / f"{int(fidx):06d}.npy"
            if not dpath.is_file():
                continue
            depth = np.load(dpath)
            vis = check_depth_visibility(pos_map, self.p1_poses[fidx], self.k, depth, self.w, self.h)
            if vis is not None and vis[0]:
                views.append(
                    {
                        "frame_idx": int(fidx),
                        "rgb_path": str(self.phase1_dataset / "rgb" / f"{int(fidx):06d}.png"),
                        "proj_uv": list(vis[3]),
                        "valid_ratio": round(vis[1], 3),
                        "near_occ": round(vis[2], 3),
                    }
                )
                if len(views) >= max_views:
                    break
        return views

    def _match_entity(self, track: OnlineTrack) -> tuple[str | None, float]:
        best_eid = None
        gate = 5.0 if track.cls == "bus" else 3.5
        best_d = gate
        for eid, ent in self.entities.items():
            if not compatible(ent["class_name"], track.cls):
                continue
            local_gate = 8.0 if (ent["entity_kind"] == "group" and track.cls in GROUP_CLASSES) else gate
            d = float(np.linalg.norm(ent["pos"][:2] - track.center[:2]))
            if d < min(best_d, local_gate):
                best_d = d
                best_eid = eid
        return best_eid, best_d

    def _rel_path(self, p: Path) -> str:
        try:
            return str(p.relative_to(PROJECT))
        except ValueError:
            return str(p)

    def _record_continued(self, eid: str, track: OnlineTrack):
        self.obs_counter += 1
        obs_id = f"obs:rt:{self.session_id}:{self.obs_counter:06d}"
        rgb_path = self.query_dataset / "rgb" / f"{track.best_frame:06d}.png"
        evidence = {
            "mode": "online_realtime",
            "track_id": track.track_id,
            "sources": sorted(track.sources),
            "frames_sampled": track.frames[:20],
            "dimensions_m": [round(float(x), 3) for x in track.dimensions],
        }
        self.con.execute(
            """INSERT INTO entity_observations (obs_id, entity_id, session_id, valid_interval,
               source_frame_path, bbox_2d, native_dsg_id, vlm_verdict, position_m,
               observation_kind, status_after, evidence_json)
               VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?, 'seen', 'live', ?)""",
            (
                obs_id,
                eid,
                self.session_id,
                json.dumps([track.first_frame, track.last_frame]),
                self._rel_path(rgb_path),
                json.dumps(track.best_box),
                json.dumps([round(float(x), 4) for x in track.center]),
                json.dumps(evidence, ensure_ascii=False),
            ),
        )
        self.con.execute("UPDATE entities SET last_seen_seq = 2 WHERE entity_id = ?", (eid,))
        self.seen_entities.add(eid)

    def update_from_track(self, track: OnlineTrack, current_frame: int) -> dict:
        t0 = time.perf_counter()
        track.committed = True
        eid, dist = self._match_entity(track)
        query_rgb_path = self.query_dataset / "rgb" / f"{track.best_frame:06d}.png"

        if eid is not None:
            track.matched_entity_id = eid
            ent = self.entities[eid]
            self._record_continued(eid, track)

            # For movable objects (especially cars), check appearance dissimilarity -> suspected_replaced
            if ent["mobility"] == "movable" and ent["class_name"] in ("car", "bus") and ent["ref_frame_path"]:
                ref_full = PROJECT / ent["ref_frame_path"]
                if ref_full.is_file() and query_rgb_path.is_file():
                    im1 = cv2.imread(str(ref_full))
                    im2 = cv2.imread(str(query_rgb_path))
                    app_dist = hsv_hist_distance(im1, ent["ref_box"], im2, track.best_box)
                    if app_dist >= 0.28 and ("replaced", eid) not in self.emitted_changes:
                        self.emitted_changes.add(("replaced", eid))
                        cand = {
                            "change_type": "replaced",
                            "priority": 1 if ent["class_name"] == "bus" else 2,
                            "entity_id": eid,
                            "class_name": track.cls,
                            "track_id": track.track_id,
                            "position_m": [round(float(x), 4) for x in track.center],
                            "dimensions_m": [round(float(x), 3) for x in track.dimensions],
                            "detected_frame": current_frame,
                            "first_frame": track.first_frame,
                            "best_frame": track.best_frame,
                            "best_box": track.best_box,
                            "query_rgb_path": str(query_rgb_path),
                            "history_views": [
                                {
                                    "rgb_path": str(ref_full),
                                    "box": ent["ref_box"],
                                }
                            ],
                            "appearance_dist": round(app_dist, 3),
                            "old_desc_zh": ent["desc_zh"],
                            "enqueued_at": time.perf_counter(),
                        }
                        if self.slow_queue is not None:
                            self.slow_queue.put(cand)
                        return {"action": "suspected_replaced", "entity_id": eid, "ms": round((time.perf_counter() - t0) * 1000, 2)}

            return {"action": "continued", "entity_id": eid, "ms": round((time.perf_counter() - t0) * 1000, 2)}

        # Unmatched track -> check if movable or high-risk for suspected_appeared
        if track.mobility == "movable" or track.cls in HIGH_RISK_CLASSES:
            key = ("appeared", f"{track.cls}:{int(track.center[0]//3)}:{int(track.center[1]//3)}")
            if key not in self.emitted_changes:
                hist_views = self._find_phase1_clear_views(track.center, max_views=2)
                if hist_views:
                    self.emitted_changes.add(key)
                    is_high = track.cls in HIGH_RISK_CLASSES
                    cand = {
                        "change_type": "appeared",
                        "priority": 1 if is_high else 2,
                        "entity_id": None,
                        "class_name": track.cls,
                        "track_id": track.track_id,
                        "position_m": [round(float(x), 4) for x in track.center],
                        "dimensions_m": [round(float(x), 3) for x in track.dimensions],
                        "detected_frame": current_frame,
                        "first_frame": track.first_frame,
                        "best_frame": track.best_frame,
                        "best_box": track.best_box,
                        "query_rgb_path": str(query_rgb_path),
                        "history_views": hist_views,
                        "enqueued_at": time.perf_counter(),
                    }
                    if is_high:
                        self.tier1_alerts.append(
                            {
                                "tier": 1,
                                "change_type": "appeared",
                                "class_name": track.cls,
                                "track_id": track.track_id,
                                "detected_frame": current_frame,
                                "latency_frames": current_frame - track.first_frame,
                                "latency_s": round((current_frame - track.first_frame) / 10.0, 2),
                                "position_m": cand["position_m"],
                            }
                        )
                    if self.slow_queue is not None:
                        self.slow_queue.put(cand)
                    return {"action": "suspected_appeared", "track_id": track.track_id, "ms": round((time.perf_counter() - t0) * 1000, 2)}

        return {"action": "unmatched_ignored", "track_id": track.track_id, "ms": round((time.perf_counter() - t0) * 1000, 2)}

    def active_frustum_check(self, frame_idx: int, pose: np.ndarray, depth: np.ndarray, frame_obs: list[dict]) -> list[dict]:
        """Online active frustum empty-slot check for departed movable objects."""
        emitted = []
        cam_pos = pose[:3, 3]
        for eid, ent in self.entities.items():
            if ent["mobility"] != "movable" or ent["entity_kind"] != "object":
                continue
            if eid in self.seen_entities or ("departed", eid) in self.emitted_changes:
                continue
            if float(np.linalg.norm(ent["pos"][:2] - cam_pos[:2])) > 14.0:
                continue

            # Skip if a compatible object was detected nearby in this frame
            if any(
                compatible(ent["class_name"], o["cls"]) and float(np.linalg.norm(ent["pos"][:2] - o["pos"][:2])) <= 3.5
                for o in frame_obs
            ):
                continue

            vis = check_depth_visibility(ent["pos"], pose, self.k, depth, self.w, self.h, margin=80, min_dist=2.2, max_dist=13.0)
            if vis is None or not vis[0]:
                continue

            views = self.empty_views.setdefault(eid, [])
            if any(np.linalg.norm(cam_pos - prev_p) < 0.9 for _, prev_p, _ in views):
                continue
            views.append((frame_idx, cam_pos.copy(), vis[3]))

            if len(views) >= 2:
                self.emitted_changes.add(("departed", eid))
                cand = {
                    "change_type": "departed",
                    "priority": 2,
                    "entity_id": eid,
                    "class_name": ent["class_name"],
                    "position_m": [round(float(x), 4) for x in ent["pos"]],
                    "detected_frame": frame_idx,
                    "first_frame": views[0][0],
                    "query_views": [
                        {
                            "frame_idx": int(f),
                            "rgb_path": str(self.query_dataset / "rgb" / f"{int(f):06d}.png"),
                            "proj_uv": list(uv),
                        }
                        for f, _, uv in views[:2]
                    ],
                    "history_views": [
                        {
                            "rgb_path": str(PROJECT / ent["ref_frame_path"]) if ent["ref_frame_path"] else None,
                            "box": ent["ref_box"],
                        }
                    ],
                    "old_desc_zh": ent["desc_zh"],
                    "enqueued_at": time.perf_counter(),
                }
                if self.slow_queue is not None:
                    self.slow_queue.put(cand)
                emitted.append(cand)
        return emitted
