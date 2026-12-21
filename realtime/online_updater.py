"""Step 3b: Online incremental SQLite updater + real-time change detection.

Operates on an isolated copy of the Phase-1-only ledger so the reviewed master DB
is never touched. Detects:
  - continued: existing entity observed again (milliseconds SQLite update)
  - suspected_appeared: unmatched track with clear Phase-1 historical visibility
  - suspected_replaced: matched movable entity with strong visual appearance change
  - suspected_departed: active frustum empty-slot check across >=2 independent views
"""

from __future__ import annotations

import itertools
import json
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from object_groups import (
    GROUP_CLASSES,
    compact_groups,
    group_class,
    group_overview,
    known_groups,
    member_overview,
    nearby_groups,
)
from perception_tracker import OnlineTrack
from current_state import anchor_seeded_objects
from physical_memory import describe_layout, reserve_arrays, resolve_layouts
from workspace_paths import HERE, PROJECT

LEDGER_SCHEMA = HERE / "backup/schema.sql"

HIGH_RISK_CLASSES = {"bus", "fire_cabinet", "electrical_box", "barrier", "temporary_sign"}
COMPATIBLE_PAIRS = {frozenset(("sign", "temporary_sign"))}


def furniture_type(description):
    text = (description or "").lower()
    chair = any(name in text for name in ("椅", "chair"))
    table = any(name in text for name in ("桌", "table", "desk"))
    if chair == table:
        return None
    return "chair" if chair else "table"


def compatible(c1: str, c2: str) -> bool:
    return c1 == c2 or frozenset((c1, c2)) in COMPATIBLE_PAIRS


def init_phase1_only_db(
    source_reviewed_db: Path, target_db: Path, session_id: str, captured_at: str
) -> sqlite3.Connection:
    """Create a clean isolated SQLite ledger seeded ONLY with Phase 1 (seq_no=1)."""
    if source_reviewed_db.resolve() == target_db.resolve():
        raise ValueError("Online runs must use a different file from the reviewed database")
    if not source_reviewed_db.is_file():
        raise FileNotFoundError(source_reviewed_db)
    target_db.parent.mkdir(parents=True, exist_ok=True)
    if target_db.exists():
        target_db.unlink()

    schema_sql = LEDGER_SCHEMA.read_text(encoding="utf-8")
    dst = sqlite3.connect(str(target_db), check_same_thread=False)
    dst.row_factory = sqlite3.Row
    dst.executescript(schema_sql)

    src = sqlite3.connect(source_reviewed_db.resolve().as_uri() + "?mode=ro", uri=True)
    src.row_factory = sqlite3.Row

    # Copy Phase 1 session
    first_id = src.execute("SELECT session_id FROM sessions WHERE seq_no = 1").fetchone()[0]
    for row in src.execute("SELECT * FROM sessions WHERE seq_no = 1"):
        cols = list(row.keys())
        dst.execute(
            f"INSERT INTO sessions ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            [row[c] for c in cols],
        )

    # The entities projection is mutable. Even first_seen_seq=1 rows may contain
    # later averaged locations or replacement status. Reconstruct the snapshot
    # from phase one's append-only observations, including its archive decisions.
    p1_entity_ids = set()
    for row in src.execute(
        """SELECT e.entity_id, e.class_name, e.mobility, e.entity_kind, e.desc_zh,
                  o.position_m, o.evidence_json, latest.status_after
             FROM entities e JOIN entity_observations o ON o.rowid = (
                 SELECT MAX(rowid) FROM entity_observations
                 WHERE entity_id=e.entity_id AND session_id=? AND observation_kind='seen')
             JOIN entity_observations latest ON latest.rowid = (
                 SELECT MAX(rowid) FROM entity_observations
                 WHERE entity_id=e.entity_id AND session_id=?)
             WHERE e.first_seen_seq=1""",
        (first_id, first_id),
    ):
        p1_entity_ids.add(row["entity_id"])
        evidence = json.loads(row["evidence_json"])
        dst.execute(
            """INSERT INTO entities (entity_id, class_name, mobility, status, position_m,
               first_seen_seq, last_seen_seq, desc_zh, entity_kind)
               VALUES (?, ?, ?, ?, ?, 1, 1, ?, ?)""",
            (
                row["entity_id"],
                row["class_name"],
                row["mobility"],
                row["status_after"],
                row["position_m"],
                evidence.get("desc_zh") or row["desc_zh"],
                row["entity_kind"],
            ),
        )

    # Copy Phase 1 observations
    for row in src.execute("SELECT * FROM entity_observations WHERE session_id = ?", (first_id,)):
        if row["entity_id"] not in p1_entity_ids:
            continue
        cols = list(row.keys())
        dst.execute(
            f"INSERT INTO entity_observations ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            [row[c] for c in cols],
        )

    # Copy Phase 1 events
    for row in src.execute("SELECT * FROM events WHERE session_id = ?", (first_id,)):
        cols = list(row.keys())
        dst.execute(
            f"INSERT INTO events ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            [row[c] for c in cols],
        )

    # Copy Phase 1 graph_edges
    for row in src.execute("SELECT * FROM graph_edges WHERE session_id = ?", (first_id,)):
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


def init_memory_db(source: Path, target: Path, session_id: str, captured_at: str, prior_seq: int = 1):
    """Seed an isolated ledger through a selected completed recording."""
    if prior_seq == 1:
        return init_phase1_only_db(source, target, session_id, captured_at)
    if prior_seq < 1:
        raise ValueError("Prior recording sequence must be positive")
    if source.resolve() == target.resolve():
        raise ValueError("Online runs must use a different file from the reviewed database")
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(prefix=".memory-", suffix=".sqlite3", dir=target.parent)
    os.close(fd)
    try:
        with closing(sqlite3.connect(path, uri=True)) as db:
            db.executescript(LEDGER_SCHEMA.read_text(encoding="utf-8"))
            db.execute("ATTACH DATABASE ? AS history", (source.resolve().as_uri() + "?mode=ro",))
            if db.execute("SELECT count(*) FROM history.sessions WHERE seq_no<=?", (prior_seq,)).fetchone()[0] != prior_seq:
                raise ValueError(f"Ledger has an incomplete history through sequence {prior_seq}")
            db.execute("INSERT INTO sessions SELECT * FROM history.sessions WHERE seq_no<=?", (prior_seq,))
            if db.execute("SELECT 1 FROM history.sqlite_master WHERE type='table' AND name='session_poses'").fetchone():
                db.execute("""INSERT INTO session_poses SELECT p.* FROM history.session_poses p
                              JOIN sessions s USING(session_id)""")
            if db.execute("SELECT 1 FROM sessions WHERE session_id=?", (session_id,)).fetchone():
                raise ValueError(f"Recording {session_id} already exists in the selected history")
            db.execute(
                """WITH timeline AS (
                       SELECT o.*,s.seq_no,
                           row_number() OVER (PARTITION BY o.entity_id ORDER BY s.seq_no DESC,o.rowid DESC) AS newest
                       FROM history.entity_observations o JOIN sessions s ON s.session_id=o.session_id
                   ), sightings AS (
                       SELECT *,row_number() OVER (PARTITION BY entity_id ORDER BY seq_no DESC,newest) AS latest_seen
                       FROM timeline WHERE observation_kind='seen'
                   )
                   INSERT INTO entities
                   SELECT e.entity_id,e.class_name,e.mobility,state.status_after,seen.position_m,e.first_seen_seq,
                       seen.seq_no,COALESCE(json_extract(seen.evidence_json,'$.desc_zh'),e.desc_zh),e.entity_kind
                   FROM history.entities e JOIN sightings seen USING(entity_id) JOIN timeline state USING(entity_id)
                   WHERE seen.latest_seen=1 AND state.newest=1"""
            )
            db.execute("""INSERT INTO entity_observations SELECT o.* FROM history.entity_observations o
                          JOIN sessions s ON s.session_id=o.session_id JOIN entities e ON e.entity_id=o.entity_id""")
            anchor_seeded_objects(db)
            db.execute("""INSERT INTO events SELECT r.* FROM history.events r JOIN sessions s ON s.session_id=r.session_id
                          WHERE (r.entity_id IS NULL OR r.entity_id IN (SELECT entity_id FROM entities))
                            AND (r.related_entity_id IS NULL OR r.related_entity_id IN (SELECT entity_id FROM entities))""")
            db.execute("""INSERT INTO graph_edges SELECT g.* FROM history.graph_edges g
                          JOIN sessions s ON s.session_id=g.session_id JOIN entities e ON e.entity_id=g.dst_id
                          WHERE g.edge_type<>'IN_GROUP' OR g.src_id IN (SELECT entity_id FROM entities)""")
            db.execute("""INSERT INTO sessions VALUES (?, ?, ?, 'map_v1', ?, 0.0, ?)""",
                       (session_id, prior_seq + 1, captured_at, json.dumps(np.eye(4).tolist()),
                        json.dumps({"mode": "online_relocalized_realtime", "prior_seq": prior_seq})))
            db.commit()
        os.replace(path, target)
    finally:
        Path(path).unlink(missing_ok=True)
    db = sqlite3.connect(str(target), check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    return db


def hsv_hist_distance(
    img1: np.ndarray | None, box1: list[int] | None, img2: np.ndarray | None, box2: list[int] | None
) -> float:
    """Fast appearance dissimilarity in [0, 1] using HSV color histogram correlation."""
    if img1 is None or img2 is None or not box1 or not box2:
        return 0.0

    def crop_hist(img, box):
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [round(v) for v in box]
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


def red_white_post(img: np.ndarray | None, box: list[int]) -> bool:
    """Recognize a slim red/white striped post, even when classified as a fixed sign."""
    if img is None or len(box) != 4:
        return False
    x1, y1, x2, y2 = map(int, box)
    crop = img[max(0, y1) : y2, max(0, x1) : x2]
    h, w = crop.shape[:2]
    if h < 32 or w < 6 or h < 1.8 * w:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    red = ((hue < 12) | (hue >= 165)) & (sat >= 105) & (val >= 85)
    white = (sat < 70) & (val >= 150)
    # Require two red bands separated by bright neutral pixels in the same
    # vertical strip. A red border, tail light or one solid panel is insufficient.
    strip = max(3, w // 5)
    min_height = max(2, int(h * 0.035))
    for x in range(0, w - strip + 1, max(1, strip // 2)):
        red_rows = np.mean(red[:, x : x + strip], axis=1) >= 0.5
        white_rows = np.mean(white[:, x : x + strip], axis=1) >= 0.5
        edges = np.flatnonzero(np.diff(np.r_[0, red_rows, 0])).reshape(-1, 2)
        bands = [(a, b) for a, b in edges if b - a >= min_height]
        for (_, b), (c, _) in itertools.pairwise(bands):
            if white_rows[b:c].sum() >= min_height:
                return True
    return False


def vehicle_appearance_distance(img1, box1, img2, box2) -> float:
    """Color change cue, including brightness for low-saturation body paint."""

    def profile(img, box):
        if img is None or not box:
            return None
        x1, y1, x2, y2 = map(int, box)
        dx, dy = int((x2 - x1) * 0.1), int((y2 - y1) * 0.15)
        crop = img[max(0, y1 + dy) : y2 - dy, max(0, x1 + dx) : x2 - dx]
        if min(crop.shape[:2]) < 16:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [1, 2], None, [6, 8], [0, 256, 0, 256])
        return hist

    a, b = profile(img1, box1), profile(img2, box2)
    if a is None or b is None:
        return 0.0
    sv_dist = cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)
    hs_dist = hsv_hist_distance(img1, box1, img2, box2)
    return float(0.65 * sv_dist + 0.35 * hs_dist)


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
    x0, x1 = max(0, round(u) - rad), min(img_w, round(u) + rad + 1)
    y0, y1 = max(0, round(v) - rad), min(img_h, round(v) + rad + 1)
    patch = depth[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    valid = np.isfinite(patch) & (patch > 0.3) & (patch < 30.0)
    valid_ratio = float(valid.mean())
    if valid_ratio < 0.60:
        return (False, valid_ratio, 1.0, (round(u), round(v)))
    near_occ = float((patch[valid] < (z_exp - 0.60)).mean())
    clear = near_occ <= 0.15
    return (clear, valid_ratio, near_occ, (round(u), round(v)))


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
        self.groups = known_groups(con, self.entities)
        self.group_members = {eid for ids in self.groups.values() for eid in ids}
        self.group_overviews = {}
        self._compact_overviews = {}
        self.group_track_ids = {}
        self.held_group_tracks = {}
        self._settled_group_frames: dict[int, int] = {}
        self.layouts = []
        self.require_current_layout = False
        self.change_candidate_track_ids = set()

        # Tracking state for online updates
        self.seen_entities: set[str] = set()
        self.empty_views: dict[str, list[tuple[int, np.ndarray, tuple[int, int]]]] = {}
        self.emitted_changes: set[tuple[str, str]] = set()
        self.tier1_alerts: list[dict] = []
        self.obs_counter = 0
        self.session_seq = self.con.execute(
            "SELECT seq_no FROM sessions WHERE session_id=?", (session_id,)
        ).fetchone()[0]
        self.corrected_posts: dict[int, str] = {}
        self.assignments: dict[int, tuple[str | None, float]] = {}
        self.appearance_positions: dict[str, list[np.ndarray]] = {}
        self.query_poses: dict[int, np.ndarray] = {}
        self.phase1_k, self.phase1_w, self.phase1_h = self.k, self.w, self.h
        if (phase1_dataset / "camera_info.json").is_file():
            cam = json.loads((phase1_dataset / "camera_info.json").read_text())
            self.phase1_k = np.asarray(cam["intrinsics"], dtype=float)
            self.phase1_w, self.phase1_h = int(cam["width"]), int(cam["height"])
        self.departure_candidates: list[dict] = []
        self._held_departures: dict[str, dict] = {}
        self._local_departures: dict[str, dict] = {}
        self._possible_slots: dict[int, list[tuple[float, str, float]]] = {}
        self.contested_departures: list[dict] = []

    def _load_baseline_entities(self):
        rows = self.con.execute(
            """SELECT e.entity_id, e.class_name, e.mobility, e.status, e.position_m, e.desc_zh, e.entity_kind
               FROM entities e WHERE e.status = 'live'"""
        ).fetchall()
        for r in rows:
            eid = r["entity_id"]
            obs = self.con.execute(
                """SELECT source_frame_path, bbox_2d, evidence_json FROM entity_observations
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
                "facade_geometry": json.loads(obs["evidence_json"]).get("facade_geometry") if obs else None,
                "subtype": json.loads(obs["evidence_json"]).get("subtype") if obs else None,
                "instance_type": ((json.loads(obs["evidence_json"]).get("instance_type") if obs else None)
                                  or furniture_type(r["desc_zh"])) if r["class_name"]=="furniture" else None,
                "ref_frame_path": obs["source_frame_path"] if obs else None,
                "ref_box": json.loads(obs["bbox_2d"]) if (obs and obs["bbox_2d"]) else None,
            }

    def _find_phase1_clear_views(self, pos_map: np.ndarray, max_views: int = 2, query_pose=None) -> list[dict]:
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
        # Favor a similar vantage point when finalized online poses are
        # available. No query-session reference trajectory is used.
        cost = np.abs(dists[good] - 6.0) + 3.0 * (1.0 - cos_ang[cos_ang > 0.72])
        if query_pose is not None:
            cost += np.linalg.norm(self.p1_origins[good] - query_pose[:3, 3], axis=1)
            cost += 4.0 * (1.0 - self.p1_dirs[good] @ query_pose[:3, 2])
        order = good[np.argsort(cost)]

        views = []
        for fidx in order[:25]:
            if any(np.linalg.norm(self.p1_origins[fidx] - self.p1_origins[v["frame_idx"]]) < 0.8 for v in views):
                continue
            dpath = self.phase1_dataset / "depth" / f"{int(fidx):06d}.npy"
            if not dpath.is_file():
                continue
            depth = np.load(dpath, mmap_mode="r")
            vis = check_depth_visibility(
                pos_map, self.p1_poses[fidx], self.phase1_k, depth, self.phase1_w, self.phase1_h
            )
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

    def _correct_post(self, track: OnlineTrack):
        if getattr(track, "subtype", None):
            return
        if (
            track.cls not in {"sign", "temporary_sign", "traffic_cone", "pillar", "barrier"}
            or len(track.best_box) != 4
        ):
            return
        x1, y1, x2, y2 = track.best_box
        if y2 - y1 < max(1.8 * (x2 - x1), 32):
            return
        rgb = self.query_dataset / "rgb" / f"{track.best_frame:06d}.png"
        if rgb.is_file() and red_white_post(cv2.imread(str(rgb)), track.best_box):
            self.corrected_posts.setdefault(track.track_id, track.cls)
            track.cls = "temporary_sign"
            track.mobility = "movable"

    def _matches(self, track: OnlineTrack) -> list[tuple[float, str, float]]:
        pos = track.center
        gate = {"car": 3.5, "bus": 5.0, "traffic_cone": 1.6, "drain_grate": 2.0, "temporary_sign": 2.2}.get(
            track.cls, 2.7
        )
        candidates = []
        groups = []
        for eid, ent in self.entities.items():
            cls = ent["class_name"]
            if (self.require_current_layout and eid in self.group_members
                    and ent.get("subtype") == "parking_a_frame"
                    and getattr(track, "subtype", None) != "parking_a_frame"):
                continue
            if not compatible(cls, track.cls):
                continue
            if track.track_id in self.corrected_posts and cls != track.cls:
                continue
            subtype = getattr(track, "subtype", None)
            if subtype and ent.get("subtype") and ent["subtype"] != subtype:
                continue
            if cls == "furniture" and track.instance_type:
                previous_type = ent.get("instance_type") or furniture_type(ent["desc_zh"])
                if previous_type and previous_type != track.instance_type:
                    continue
            delta = ent["pos"] - pos
            d = float(np.hypot(delta[0], delta[1]))
            dz = abs(float(delta[2]))
            if dz > (2.0 if cls in {"lamp_post", "building", "tree", "bus"} else 1.25):
                continue
            if ent["entity_kind"] == "group":
                # Group fallback never consumes an individual identity and
                # applies only to actual member classes, not every generic sign.
                if cls in GROUP_CLASSES and cls == track.cls and d <= 4.0 and eid not in self.groups and not getattr(track,"subtype",None):
                    groups.append((d + 0.5 * dz, eid, d))
                continue
            if ent.get("facade_geometry") and getattr(track,"facade_geometry",None):
                earlier = ent["facade_geometry"]
                axis = np.asarray(earlier["axis"])
                if abs(np.dot(axis,track.facade_geometry["axis"])) < .965:
                    continue
                across = abs(np.dot([-axis[1],axis[0]],delta[:2]))
                along = abs(np.dot(axis,delta[:2]))
                if across > 1.25 or along > .5*min(earlier["extent_m"],track.facade_geometry["extent_m"]):
                    continue
                candidates.append((across + .10*along + .25*dz,eid,d))
                continue
            if d <= gate:
                penalty = 0.55 if cls != track.cls else 0.0
                candidates.append((d + 0.5 * dz + penalty, eid, d))
        return sorted(candidates or groups)

    @staticmethod
    def _match_penalty(track: OnlineTrack) -> float:
        # When two fragments compete for an identity prefer the better crop,
        # without allowing a far-away track to win solely by observation count.
        if not track.best_box:
            return 0.8
        x1, y1, x2, y2 = track.best_box
        scale = max(1.0, (x2 - x1) * (y2 - y1)) ** 0.5
        if track.cls in {"car", "bus"}:
            return 1.7 * max(0.0, 1.0 - scale / 320.0) + 0.6 * track.best_truncated
        return 0.35 * max(0.0, 1.0 - scale / 90.0) + 0.25 * track.best_truncated

    def assign_tracks(self, tracks: list[OnlineTrack], *, exclude_seen=False) -> None:
        """Resolve competing finished tracks within one segment or full replay."""
        from scipy.optimize import linear_sum_assignment

        self.assignments.clear()
        if not tracks:
            return
        track_ids = {tr.track_id for tr in tracks}
        layouts = [row for row in self.layouts if track_ids.issuperset(row["track_ids"])]
        reserved = {} if self.require_current_layout else reserve_arrays(self, tracks, layouts)
        for tr in tracks:
            anchor = getattr(tr, "anchor_entity_id", None)
            if not anchor or anchor in self.seen_entities or anchor not in self.entities:
                continue
            old = self.entities[anchor]
            if (old["entity_kind"] != "object" or not compatible(old["class_name"], tr.cls)
                    or any(anchor == eid for eid, _ in reserved.values())):
                continue
            reserved[tr.track_id] = (anchor, float(np.linalg.norm(tr.center[:2]-old["pos"][:2])))
        if exclude_seen:
            # A row reservation is a single hypothesis. Do not reuse a slot
            # assigned by an earlier segment, or retain half of the mapping.
            for row in layouts:
                if any(tid in reserved and reserved[tid][0] in self.seen_entities for tid in row["track_ids"]):
                    for tid in row["track_ids"]:
                        reserved.pop(tid, None)
        # Only uniquely identified, independently supported cabinet views
        # may reserve a historical slot. A nearby electrical box cannot take it.
        for tr in tracks:
            asset = getattr(tr, "asset_evidence", None)
            if tr.cls != "fire_cabinet" or not asset or len(asset["frames"]) < 3:
                continue
            eid = asset["entity_id"]
            if eid in self.seen_entities or eid not in self.entities:
                continue
            if self.entities[eid]["class_name"] != tr.cls or any(eid == r[0] for r in reserved.values()):
                raise ValueError("Ambiguous historical cabinet reservation")
            reserved[tr.track_id] = (eid, float(np.linalg.norm(tr.center[:2]-self.entities[eid]["pos"][:2])))
        self.assignments.update(reserved)
        occupied = {eid for eid,_ in reserved.values()}
        ids = sorted(eid for eid, e in self.entities.items() if eid not in occupied
                     if e["entity_kind"] == "object" and (not exclude_seen or eid not in self.seen_entities))
        index = {eid: j for j, eid in enumerate(ids)}
        cost = np.full((len(tracks), len(ids) + len(tracks)), 1e6)
        # A dummy column per track allows an arbitrary number of unmatched rows.
        for i, tr in enumerate(tracks):
            cost[i, len(ids) + i] = 7.0
            if tr.track_id in reserved:
                continue
            self._correct_post(tr)
            overview = group_overview(tr, nearby_groups(tr, self.groups, self.entities), self.groups,
                                      self.entities, self.query_poses, self.k)
            if overview and not self.require_current_layout and not getattr(tr,"subtype",None):
                self.group_overviews[tr.track_id] = overview
                continue
            choices = self._matches(tr)
            if not choices:
                continue
            best, eid, d = choices[0]
            if self.entities[eid]["entity_kind"] == "group":
                self.assignments[tr.track_id] = (eid, d)
                continue
            self.assignments[tr.track_id] = (None, d)
            if exclude_seen and eid in self.seen_entities:
                # A repeat view of an assigned object cannot claim its neighbour.
                continue
            for score, eid, _ in choices:
                if eid in index and score <= best + (1.35 if getattr(tr,"subtype",None) else .45):
                    cost[i, index[eid]] = score + self._match_penalty(tr)
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            if j < len(ids):
                tr = tracks[i]
                eid = ids[j]
                d = np.linalg.norm(tr.center[:2] - self.entities[eid]["pos"][:2])
                self.assignments[tr.track_id] = (eid, float(d))

    def _match_entity(self, track: OnlineTrack) -> tuple[str | None, float]:
        if track.track_id in self.assignments:
            return self.assignments[track.track_id]
        self._correct_post(track)
        choices = self._matches(track)
        if not choices:
            return None, float("inf")
        score, eid, d = choices[0]
        if self.entities[eid]["entity_kind"] == "object" and (
            eid in self.seen_entities or (len(choices) > 1 and choices[1][0] - score < 0.15)
        ):
            return None, d
        return eid, d

    def _rel_path(self, p: Path) -> str:
        try:
            return str(p.relative_to(PROJECT))
        except ValueError:
            return str(p)

    def _write_track_observation(self, eid: str, track: OnlineTrack, kind: str, evidence: dict):
        self.obs_counter += 1
        obs_id = f"obs:rt:{self.session_id}:{self.obs_counter:06d}"
        rgb_path = self.query_dataset / "rgb" / f"{track.best_frame:06d}.png"
        self.con.execute(
            """INSERT INTO entity_observations (obs_id, entity_id, session_id, valid_interval,
               source_frame_path, bbox_2d, native_dsg_id, vlm_verdict, position_m,
               observation_kind, status_after, evidence_json)
               VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, 'live', ?)""",
            (
                obs_id,
                eid,
                self.session_id,
                json.dumps([track.first_frame, track.last_frame]),
                self._rel_path(rgb_path),
                json.dumps(track.best_box),
                json.dumps([round(float(x), 4) for x in track.center]),
                kind,
                json.dumps(evidence, ensure_ascii=False),
            ),
        )
        self.con.execute("UPDATE entities SET last_seen_seq = ? WHERE entity_id = ?", (self.session_seq, eid))

    def _track_evidence(self, track: OnlineTrack) -> dict:
        evidence = {
            "track_id": track.track_id,
            "sources": sorted(track.sources),
            "frames_sampled": track.frames[:20],
            "instance_type": track.instance_type,
            "subtype": getattr(track, "subtype", None),
            "facade_geometry": getattr(track, "facade_geometry", None),
            "dimensions_m": [round(float(x), 3) for x in track.dimensions],
        }
        if getattr(track, "appearance", None):
            evidence["appearance"] = track.appearance
        if track.cls == "fire_cabinet" and track.best_frame in self.query_poses:
            evidence.update(camera_k=self.k.tolist(), camera_pose=self.query_poses[track.best_frame].tolist(),
                            asset_evidence=getattr(track, "asset_evidence", None))
        return evidence

    def _mark_seen(self, eid: str, frame: int):
        self.seen_entities.add(eid)
        if eid in self._local_departures:
            self.slow_queue.cancel_departure(eid, frame)
            self._local_departures.pop(eid)

    def _record_continued(self, eid: str, track: OnlineTrack):
        kind = "member" if self.entities[eid]["entity_kind"] == "group" else "seen"
        self._write_track_observation(eid, track, kind, {"mode": "online_realtime"} | self._track_evidence(track))

    def record_reviewed_furniture(self, records):
        """Write explicitly reviewed instance identities together in the replay ledger."""
        if not records:
            return {}
        validated = {}
        for row, track in records:
            review = row["furniture_review"]
            eid, name, action = review["entity_id"], review["name"], review["link_kind"]
            instance_type = row["instance_type"]
            views = row["instance_views"]
            if (
                track.cls != "furniture"
                or instance_type not in {"chair", "table"}
                or not isinstance(eid, str) or not eid.strip()
                or not isinstance(name, str) or not name.strip()
                or len(views) < 2
                or eid in validated
                or eid in self.seen_entities
            ):
                raise ValueError(f"Invalid reviewed furniture identity for track {track.track_id}")
            existing = self.entities.get(eid)
            if action == "continued":
                if existing is None or existing["class_name"] != track.cls or existing["entity_kind"] != "object":
                    raise ValueError(f"Reviewed furniture has no matching historical entity: {eid}")
            elif action == "coverage_completion":
                if self.con.execute("SELECT 1 FROM entities WHERE entity_id=?", (eid,)).fetchone():
                    raise ValueError(f"Reviewed furniture entity already exists: {eid}")
            else:
                raise ValueError(f"Unsupported reviewed furniture link: {action}")
            validated[eid] = (track, review, instance_type, views, existing)

        self.con.execute("SAVEPOINT reviewed_furniture")
        first_counter = self.obs_counter
        timings = {}
        try:
            for eid, (track, review, instance_type, views, existing) in validated.items():
                started = time.perf_counter()
                position = json.dumps(np.round(track.center, 4).tolist())
                if existing is None:
                    self.con.execute(
                        """INSERT INTO entities (entity_id,class_name,mobility,status,position_m,
                           first_seen_seq,last_seen_seq,desc_zh,entity_kind)
                           VALUES (?,?,?,'live',?,?,?,?,'object')""",
                        (eid, track.cls, track.mobility, position, self.session_seq, self.session_seq, review["name"]),
                    )
                else:
                    self.con.execute("UPDATE entities SET position_m=? WHERE entity_id=?", (position, eid))
                self._write_track_observation(eid, track, "seen", self._track_evidence(track) | {
                    "mode": "reviewed_furniture_instance",
                    "frames_sampled": [view["frame_idx"] for view in views],
                    "instance_type": instance_type,
                    "instance_views": views,
                    "furniture_review": review,
                })
                timings[eid] = round((time.perf_counter() - started) * 1000, 2)
            self.con.execute("RELEASE reviewed_furniture")
        except Exception:
            self.con.execute("ROLLBACK TO reviewed_furniture")
            self.con.execute("RELEASE reviewed_furniture")
            self.obs_counter = first_counter
            raise

        associations = {}
        for eid, (track, review, _, _, existing) in validated.items():
            distance = None
            if existing is not None:
                distance = round(float(np.linalg.norm(track.center[:2] - existing["pos"][:2])), 3)
                existing["pos"] = track.center
            track.committed = True
            track.matched_entity_id = eid
            self._mark_seen(eid, track.last_frame)
            associations[track.track_id] = {
                "action": review["link_kind"], "entity_id": eid, "track_id": track.track_id,
                "distance_m": distance, "ms": timings[eid],
            }
            if existing is None:
                self.entities[eid] = {
                    "entity_id": eid, "class_name": track.cls, "mobility": track.mobility, "entity_kind": "object",
                    "pos": track.center, "desc_zh": review["name"],
                    "ref_frame_path": self._rel_path(self.query_dataset / "rgb" / f"{track.best_frame:06d}.png"),
                    "ref_box": track.best_box,
                }
        return associations

    def update_from_track(
        self, track: OnlineTrack, current_frame: int, *, defer_groups=False, review_stage=None
    ) -> dict:
        t0 = time.perf_counter()
        track.committed = True
        track.matched_entity_id = None
        if defer_groups and nearby_groups(track, self.groups, self.entities):
            # A stable early crop can later widen to cover adjacent members.
            # Hold this site's identity decision until those views are available.
            self.held_group_tracks[track.track_id] = track
            return {"action": "group_pending", "track_id": track.track_id}
        overview = self.group_overviews.get(track.track_id)
        if overview:
            return {"action": "group_observation", "entity_id": overview["group_entity_id"],
                    "track_id": track.track_id, "distance_m": None,
                    "ms": round((time.perf_counter() - t0) * 1000, 2)}
        eid, dist = self._match_entity(track)
        rgb = self.query_dataset / "rgb" / f"{track.best_frame:06d}.png"

        def result(action):
            return {
                "action": action,
                "entity_id": eid,
                "track_id": track.track_id,
                "distance_m": round(dist, 3) if np.isfinite(dist) else None,
                "ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        def submit(change_type, views, **details):
            self.change_candidate_track_ids.add(track.track_id)
            cand = {
                "change_type": change_type,
                "priority": 1 if track.cls in HIGH_RISK_CLASSES or eid else 2,
                "entity_id": eid,
                "class_name": track.cls,
                "mobility": track.mobility,
                "track_id": track.track_id,
                "position_m": np.round(track.center, 4).tolist(),
                "dimensions_m": np.round(track.dimensions, 3).tolist(),
                "detected_frame": current_frame,
                "first_frame": track.first_frame,
                "last_frame": track.last_frame,
                "best_frame": track.best_frame,
                "best_box": track.best_box,
                "query_rgb_path": str(rgb),
                "history_views": views,
                "enqueued_at": time.perf_counter(),
                **({"review_stage": review_stage} if review_stage else {}),
                **details,
            }
            if self.slow_queue is not None:
                self.slow_queue.put(cand)
            if change_type == "appeared" and track.cls in HIGH_RISK_CLASSES:
                self.tier1_alerts.append(
                    {
                        "tier": 1,
                        "change_type": change_type,
                        "class_name": track.cls,
                        "track_id": track.track_id,
                        "detected_frame": current_frame,
                        "latency_frames": current_frame - track.first_frame,
                        "latency_s": round((current_frame - track.first_frame) / 10.0, 2),
                        "position_m": cand["position_m"],
                        **({"review_stage": review_stage} if review_stage else {}),
                    }
                )
            return result("suspected_" + change_type)

        if eid is not None:
            ent = self.entities[eid]
            # Reserve the slot but do not write "seen" on a potentially
            # replaced vehicle. The review transaction decides the identity.
            self._mark_seen(eid, current_frame)
            if ent["class_name"] in ("car", "bus") and ent["ref_frame_path"]:
                ref = PROJECT / ent["ref_frame_path"]
                if ref.is_file() and rgb.is_file():
                    appearance = vehicle_appearance_distance(
                        cv2.imread(str(ref)), ent["ref_box"], cv2.imread(str(rgb)), track.best_box
                    )
                    if appearance >= 0.40:
                        return submit(
                            "replaced",
                            [{"rgb_path": str(ref), "box": ent["ref_box"]}],
                            appearance_dist=round(appearance, 3),
                            old_desc_zh=ent["desc_zh"],
                        )
            self._record_continued(eid, track)
            track.matched_entity_id = eid
            return result("member" if ent["entity_kind"] == "group" else "continued")

        # A fragment losing a one-to-one assignment is not a new object.
        if np.isfinite(dist):
            return result("ambiguous")
        if track.mobility == "movable" or track.cls in HIGH_RISK_CLASSES:
            prior = self.appearance_positions.setdefault(track.cls, [])
            radius = {"bus": 5.0, "car": 2.5, "traffic_cone": 0.9}.get(track.cls, 1.4)
            if any(np.linalg.norm(p[:2] - track.center[:2]) <= radius for p in prior):
                return result("duplicate_candidate")
            if track.best_truncated and track.track_id not in self.corrected_posts:
                return result("truncated_candidate")
            views = self._find_phase1_clear_views(track.center, query_pose=self.query_poses.get(track.best_frame))
            if len(views) >= 2:
                prior.append(track.center)
                kind = "红白相间反光立柱" if track.track_id in self.corrected_posts else track.cls
                return submit("appeared", views, target_hint=kind)
            return result("insufficient_history")

        return result("unmatched_ignored")

    def finalize_group_matching(self, track_ids=None, *, current_frame=None) -> int:
        """Resolve completed groups together. The no-argument call drains the remaining groups."""
        pending = self.held_group_tracks
        if track_ids is None:
            tracks = list(pending.values())
        else:
            # Different members may settle on successive polls. A renewed
            # observation invalidates the corresponding earlier settle signal.
            ready = self._settled_group_frames
            for tid in track_ids:
                if tid in pending:
                    ready[tid] = pending[tid].last_frame
            if not ready:
                return 0
            sites = {tid: set(nearby_groups(tr, self.groups, self.entities)) for tid, tr in pending.items()}
            blocked = {tid for tid, tr in pending.items() if ready.get(tid) != tr.last_frame}
            # A track can overlap two sites. Defer its whole connected set so
            # that assignments never depend on the order in which views ended.
            while True:
                active = {gid for tid in blocked for gid in sites[tid]}
                more = {tid for tid, groups in sites.items() if groups & active} - blocked
                if not more:
                    break
                blocked.update(more)
            tracks = [tr for tid, tr in pending.items() if tid not in blocked]
        if not tracks:
            return 0
        self.assign_tracks(tracks, exclude_seen=True)
        for track in sorted(tracks, key=lambda tr: tr.last_frame):
            self.update_from_track(
                track, current_frame if current_frame is not None else track.last_frame,
                review_stage="local" if track_ids is not None else None,
            )
            pending.pop(track.track_id)
            self._settled_group_frames.pop(track.track_id, None)
            self.assignments.pop(track.track_id, None)
        return len(tracks)

    def group_metadata(self, track_id):
        overview = self.group_overviews.get(track_id) or self._compact_overviews.get(track_id)
        if overview:
            return {"group_entity_id": overview["group_entity_id"], "group_observation": overview}
        if track_id in self.group_track_ids:
            return {"group_entity_id": self.group_track_ids[track_id]}
        return {}

    def record_groups(self, tracks, *, provisional=False):
        """Refresh a full group snapshot. Only the final call writes append-only observations."""
        self.group_track_ids.clear()
        self._compact_overviews.clear()
        live = {eid: (cls, mobility) for eid, cls, mobility in self.con.execute(
            "SELECT entity_id,class_name,mobility FROM entities WHERE entity_kind='object' AND status='live'"
        )}
        observed = {}
        ordered = sorted((t for t in tracks if t.track_id not in self.held_group_tracks),
                         key=lambda t: (t.best_truncated, -len(t.frames), t.track_id))
        for tr in ordered:
            eid = tr.matched_entity_id
            if eid in live and tr.track_id not in self.group_overviews:
                observed.setdefault(eid, tr)
        parents, layouts = resolve_layouts(self.groups,self.layouts,observed)
        if self.require_current_layout:
            # A historical parent can be fragmented or stale. Its old
            # members are not evidence of a current row.
            parents = {gid: [eid for eid in ids if eid in observed
                             and observed[eid].track_id in layouts[gid]["track_ids"]]
                       for gid, ids in parents.items() if gid in layouts}
            parents = {gid: ids for gid, ids in parents.items() if len(ids) == len(layouts[gid]["track_ids"])}
        members = {eid for ids in parents.values() for eid in ids}
        new = {} if self.require_current_layout else compact_groups({eid: tr for eid, tr in observed.items() if eid not in members
                              and tr.cls == live[eid][0] and tr.cls in GROUP_CLASSES
                              and not getattr(tr, "subtype", None)
                              and live[eid][1] == "movable"})
        if new:
            anchors = {eid: {"pos": observed[eid].center} for ids in new.values() for eid in ids}
            anchors.update({gid: {"class_name": group_class(observed[ids[0]].cls)} for gid, ids in new.items()})
            for tr in ordered:
                if (tr.matched_entity_id or tr.track_id in self.group_overviews
                        or tr.track_id in self.change_candidate_track_ids):
                    continue
                overview = group_overview(tr, nearby_groups(tr, new, anchors), new, anchors,
                                          self.query_poses, self.k)
                if overview:
                    self._compact_overviews[tr.track_id] = overview
        groups = []
        summaries = {}
        for tr in ordered:
            tid = tr.track_id
            overview = self.group_overviews.get(tid) or self._compact_overviews.get(tid)
            if overview:
                summaries.setdefault(overview["group_entity_id"], []).append((tid, overview))
        for gid, ids in sorted((parents | new).items()):
            matched = {eid: observed[eid] for eid in ids if eid in observed}
            overviews = summaries.get(gid, [])
            if len(matched) < 2 and not overviews:
                continue
            ent = self.entities.get(gid)
            if ent is None and not matched:
                continue
            for tr in matched.values():
                self.group_track_ids[tr.track_id] = gid
            frame, box, reference_boxes = member_overview(matched, independent=gid in new)
            member_frame = frame
            overview_track_id = None
            if overviews:
                overview_track_id, overview = max(overviews, key=lambda pair: (
                    len(pair[1]["covered_member_ids"]), len(pair[1]["supported_frames"]), -pair[0]))
                frame, box = overview["overview_frame"], overview["overview_box"]
            cls = ent["class_name"] if ent else group_class(next(iter(matched.values())).cls)
            name = ent["desc_zh"].split(" · ")[0].split("，")[0] if ent else {
                "temporary_sign": "临时标牌组", "traffic_cone": "路锥组", "barrier": "围挡组",
            }[cls]
            center = (np.mean([tr.center for tr in matched.values()], axis=0) if ent is None or len(matched) == len(ids)
                      else ent["pos"])
            source_frames = sorted({f for tr in matched.values() for f in tr.frames}
                                   | {f for _, o in overviews for f in o["supported_frames"]})
            info = {"group_entity_id": gid, "name": name, "class_name": cls,
                    "position_m": np.round(center, 4).tolist(), "member_entity_ids": ids,
                    "observed_member_ids": sorted(matched), "member_track_ids": [tr.track_id for tr in matched.values()],
                    "pending_member_ids": sorted(set(ids) - matched.keys()), "overview_track_id": overview_track_id,
                    "overview_track_ids": sorted(tid for tid, _ in overviews), "overview_frame": frame,
                    "overview_box": box, "member_reference_frame": member_frame,
                    "member_reference_boxes": reference_boxes}
            describe_layout(info,matched,layouts.get(gid))
            groups.append(info)
            if provisional:
                continue
            frame, box = info["overview_frame"], info["overview_box"]
            self.con.execute(
                """INSERT INTO entities VALUES (?,?, 'movable','live',?,?,?,?, 'group')
                   ON CONFLICT(entity_id) DO UPDATE SET last_seen_seq=excluded.last_seen_seq,
                   position_m=excluded.position_m WHERE excluded.last_seen_seq >= entities.last_seen_seq""",
                (gid, cls, json.dumps(info["position_m"]), self.session_seq, self.session_seq, name),
            )
            self.con.executemany("INSERT OR IGNORE INTO graph_edges VALUES (?,?,'IN_GROUP',?,1)",
                                 [(eid, gid, self.session_id) for eid in matched])
            path = self._rel_path(self.query_dataset / "rgb" / f"{frame:06d}.png") if frame is not None else None
            self.con.execute(
                """INSERT INTO entity_observations VALUES (?,?,?,?,?,?,NULL,NULL,?,'seen','live',?)
                   ON CONFLICT(obs_id) DO NOTHING""",
                (f"obs:rt:group:{self.session_id}:{gid}", gid, self.session_id,
                 json.dumps([source_frames[0], source_frames[-1]]), path, json.dumps(box) if box else None,
                 json.dumps(info["position_m"]), json.dumps({"decision": "online_group_evidence", "group": info,
                     "frames_sampled": source_frames, "desc_zh": name}, ensure_ascii=False)),
            )
        return groups

    def active_frustum_check(
        self, frame_idx: int, pose: np.ndarray, depth: np.ndarray, frame_obs: list[dict]
    ) -> list[dict]:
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
            radius = .65 if eid in self.group_members else 3.5
            if any(
                compatible(ent["class_name"], o["cls"])
                and float(np.linalg.norm(ent["pos"][:2] - o["pos"][:2])) <= radius
                for o in frame_obs
            ):
                continue

            vis = check_depth_visibility(
                ent["pos"], pose, self.k, depth, self.w, self.h, margin=80, min_dist=2.2, max_dist=13.0
            )
            if vis is None or not vis[0]:
                continue
            # An unobstructed surface at the expected depth is evidence for
            # occupancy, not absence. Require rays *through* the old location.
            u, v = vis[3]
            z_expected = (ent["pos"] - cam_pos) @ pose[:3, 2]
            rad = int(np.clip(round(0.25 * self.k[0, 0] / z_expected), 6, 32))
            patch = depth[v - rad : v + rad + 1, u - rad : u + rad + 1]
            if not patch.size or np.mean((patch > z_expected + 0.5) & (patch < 30)) < 0.65:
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
                            "subtype": ent.get("subtype"),
                        }
                    ],
                    "old_desc_zh": ent["desc_zh"],
                    "enqueued_at": time.perf_counter(),
                }
                self._held_departures[eid] = cand
                self.departure_candidates.append(cand)
                emitted.append(cand)
        return emitted

    def _check_unresolved_slots(self, settled_tracks, current_frame):
        """An unassigned object can veto a departure without claiming the old ID."""
        probes = self._held_departures | self._local_departures
        unresolved = probes.keys() - self.seen_entities
        if not unresolved:
            return
        for tr in settled_tracks:
            tid = tr.track_id
            if tid in self.held_group_tracks or tid in self.group_overviews or tid in self._compact_overviews:
                continue
            # An old row may have two IDs for the same occupied footprint.
            # Even after a one-to-one assignment, the other ID is not proof
            # of an empty site. A measured cone or a multi-view temporary
            # sign may veto a second slot without claiming it.
            footprint = 0.
            if self.require_current_layout:
                if tr.cls == "traffic_cone" and getattr(tr, "subtype", None) == "striped_cone":
                    footprint = .85
                elif tr.cls == "temporary_sign" and len(tr.frames) >= 5:
                    footprint = .65
            if tr.matched_entity_id or tid in self.change_candidate_track_ids:
                if not footprint:
                    continue
                choices = []
                for eid in sorted(unresolved):
                    ent = self.entities[eid]
                    if ent["class_name"] != tr.cls or abs(float(tr.center[2] - ent["pos"][2])) > .45:
                        continue
                    distance = float(np.linalg.norm(tr.center[:2] - ent["pos"][:2]))
                    if distance <= footprint:
                        choices.append((0, eid, distance))
                reason = "occupied_cone_footprint" if tr.cls == "traffic_cone" else "occupied_sign_footprint"
            else:
                # Cache all compatible slots, including those whose
                # empty-view probes may arrive in a later window.
                if tid not in self._possible_slots:
                    self._possible_slots[tid] = self._matches(tr)
                choices = self._possible_slots[tid]
                reason = "unresolved_compatible_track"
            for _, eid, distance in choices:
                if eid not in unresolved:
                    continue
                probe = probes[eid]
                conflict = {
                    "entity_id": eid, "class_name": probe["class_name"],
                    "reason": reason, "track_id": tid,
                    "distance_m": round(distance, 3),
                    "height_delta_m": round(abs(float(tr.center[2] - self.entities[eid]["pos"][2])), 3),
                    "detected_frame": probe["detected_frame"], "last_frame": tr.last_frame,
                    "submitted": eid in self._local_departures,
                }
                self.contested_departures.append(conflict)
                if eid in self._local_departures:
                    self.slow_queue.cancel_departure(eid, current_frame, contested=conflict)
                    self._local_departures.pop(eid)
                else:
                    self._held_departures.pop(eid)
                unresolved.remove(eid)
                if not unresolved:
                    return

    def finalize_departures(self, *, current_frame=None, cam_xy=None, pending_tracks=(), settled_tracks=()) -> int:
        """Review a passed site early, or submit all remaining probes at end of stream.

        active_frustum_check requires two clear, independent through-depth
        observations. Wait beyond that check's 14 m search radius and allow
        at least the usual 25-frame track settlement window before reviewing.
        """
        local = current_frame is not None
        if local != (cam_xy is not None):
            raise ValueError("Local departure review requires both current_frame and cam_xy")
        if self._held_departures or self._local_departures:
            self._check_unresolved_slots(settled_tracks, current_frame)
        if not self._held_departures or self.slow_queue is None:
            return 0
        if local:
            if not np.isfinite(cam_xy).all() or not hasattr(self.slow_queue, "cancel_departure"):
                return 0
            pending = [*self.held_group_tracks.values(), *pending_tracks]
        submitted = 0
        for eid, cand in list(self._held_departures.items()):
            if eid in self.seen_entities:
                self._held_departures.pop(eid)
                continue
            queued = dict(cand)
            if local:
                if current_frame - cand["detected_frame"] < 25:
                    continue
                ent = self.entities[eid]
                if np.linalg.norm(ent["pos"][:2] - cam_xy) <= 14.0:
                    continue
                if not ent["ref_frame_path"] or not ent["ref_box"] or len(cand["query_views"]) < 2:
                    continue
                if any(compatible(tr.cls, ent["class_name"]) and
                       np.linalg.norm(tr.center[:2] - ent["pos"][:2]) <= 5.0 for tr in pending):
                    continue
                # Keep the original probes untouched for offline replay.
                queued.update(review_stage="local", submitted_frame=int(current_frame))
                self._local_departures[eid] = queued
            self.slow_queue.put({**queued, "enqueued_at": time.perf_counter()})
            self._held_departures.pop(eid)
            submitted += 1
        return submitted
