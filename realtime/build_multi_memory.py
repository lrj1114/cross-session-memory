#!/usr/bin/env python3
"""Build an isolated multi-session QA retrieval index from one chained incremental memory.sqlite3.

Guarantees:
- Strictly one record per video session (1 baseline slow-map + 2..N incremental realtime).
- 100% compatible with retrieval_schema.sql and retrieval.py (P01-P11).
- Enriches the 11 reference places with configurable park landmark aliases.
- Never modifies the source ledger or the live 8766 database.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import tempfile
from contextlib import closing, suppress
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from build_memory import LABEL, edge, finish, pack
from history_physical import ground_description
from places import ANCHORS, PlaceIndex
from workspace_paths import HERE, PROJECT

DEFAULT_ALIASES = HERE / "park_place_aliases.json"
DEFAULT_OUT = HERE / "runs/memory-multi-dev.sqlite3"
NVME_DATASETS = Path("/nvme/jialianzheng/park-memory/patrol-08-26")
LOCAL_DATASETS = PROJECT / "data/processed-recordings"


def _find_timestamps(sid: str, meta: dict) -> tuple[list[float] | None, Path | None]:
    """Keep the RGB directory paired with the chosen sensor clock."""
    candidates = []
    if meta.get("timestamps_path"):
        candidates.append(PROJECT / meta["timestamps_path"])
    candidates.extend([
        NVME_DATASETS / sid / "timestamps.json",
        NVME_DATASETS.parent / "patrol-03-07" / sid / "timestamps.json",
        NVME_DATASETS.parent / "phase2-0814-5PbeUA" / sid / "timestamps.json",
        HERE / "runs/patrol-08-26" / sid / "live/timestamps.json",
    ])
    candidates.append(LOCAL_DATASETS / sid / "timestamps.json")
    for p in candidates:
        if p.is_file():
            with suppress(OSError, ValueError):
                data = json.loads(p.read_text())
                if isinstance(data, list) and data:
                    rgb_dir = PROJECT / meta["rgb_dir"] if meta.get("rgb_dir") else p.parent / "rgb"
                    return data, rgb_dir.resolve()
    return None, None


def _text(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid {field}")
    return value


def _finite(value) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _evidence_file(value) -> Path:
    path = (PROJECT / _text(value, "evidence path")).resolve()
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty evidence file: {value}")
    return path


def _extract_event_frame_boxes(event_type: str, ev_paths: list[str], details: dict) -> list[list[dict]]:
    """Align person/vehicle bounding boxes with evidence_paths for frontend overlay."""
    n = len(ev_paths)
    if n == 0:
        return []
    is_vehicle = event_type in ("vehicle_sighting", "dynamic_object_motion")
    default_kind = "vehicle" if is_vehicle else "person"
    default_label = details.get("vehicle_class") or ("车辆" if is_vehicle else "人物")

    def _norm_box(b, kind=default_kind, label=default_label):
        if isinstance(b, dict):
            coords = b.get("bbox_xyxy") or b.get("bbox") or b.get("box")
            cls = b.get("class_name") or b.get("label") or label
            k = "vehicle" if cls in ("bus", "car", "truck", "van", "motorcycle", "bicycle") or is_vehicle else kind
            if isinstance(coords, (list, tuple)) and len(coords) == 4:
                return {"bbox": [round(float(v), 1) for v in coords], "kind": k, "label": str(cls)}
        elif isinstance(b, (list, tuple)) and len(b) == 4:
            return {"bbox": [round(float(v), 1) for v in b], "kind": kind, "label": str(label)}
        return None

    frame_boxes: list[list[dict]] = [[] for _ in range(n)]
    if details.get("box_start") or details.get("box_end"):
        b0 = _norm_box(details.get("box_start"))
        b1 = _norm_box(details.get("box_end"))
        if b0:
            frame_boxes[0].append(b0)
        if b1:
            frame_boxes[-1].append(b1)
        return frame_boxes

    raw_boxes = details.get("boxes")
    if isinstance(raw_boxes, list) and raw_boxes:
        if is_vehicle and details.get("max_visible") is not None:
            # vehicle_passages stores all boxes of its representative view
            # together. Review indices refer to this frame, not successive frames.
            frame_boxes[0] = [box for b in raw_boxes if (box := _norm_box(b))]
        elif len(raw_boxes) == n:
            for i, b in enumerate(raw_boxes):
                nb = _norm_box(b)
                if nb:
                    frame_boxes[i].append(nb)
        else:
            # Map available boxes sequentially up to n (or attach single box to best/first frame)
            for i, b in enumerate(raw_boxes):
                nb = _norm_box(b)
                if nb:
                    frame_boxes[min(i, n - 1)].append(nb)
    return frame_boxes if any(frame_boxes) else []


def _iso_to_unix(iso_str: str) -> float:
    return datetime.fromisoformat(iso_str).timestamp()


class MultiSessionBuilder:
    def __init__(self, db: sqlite3.Connection, index: PlaceIndex, alias_map: dict[str, list[str]]):
        self.db = db
        self.index = index
        self.alias_map = alias_map
        self.times: dict[str, list[float] | None] = {}
        self.rgb_dirs: dict[str, Path | None] = {}
        self.captured_unix: dict[str, float] = {}
        self.replays: dict[str, dict] = {}

    def add(
        self,
        ref: str,
        kind: str,
        pos: list[float],
        text: str,
        evidence: list[str],
        sid: str | None = None,
        cls: str | None = None,
        status: str | None = None,
        entity: str | None = None,
        start: float | None = None,
        end: float | None = None,
        yaw: float | None = None,
        **attrs,
    ):
        if len(pos) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pos):
            raise ValueError(f"{ref}: invalid map coordinates {pos}")
        if start is not None and end is not None and end < start:
            end = start
        place = None
        if kind != "Place":
            info = self.index.locate(pos)
            place = info["place_id"]
            if not place and attrs.get("adjacent_place_id"):
                # Reviewed roadside landmarks are searchable by the adjoining
                # section. Keep true XY and containment for strict spatial queries.
                place = attrs["adjacent_place_id"]
                info = dict(info, basis="reviewed_adjacent", adjacent_place_id=place)
            attrs["location"] = info
        if sid in self.replays and kind in ("Episode", "Observation") and cls != "new_area":
            if kind == "Episode" or not attrs.get("position_source"):
                attrs["position_source"] = self.replays[sid]["observation_source"]
        self.db.execute(
            "INSERT INTO nodes VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                ref,
                kind,
                sid,
                place,
                cls,
                status,
                entity,
                float(pos[0]),
                float(pos[1]),
                float(pos[2]),
                yaw,
                start,
                end,
                text,
                pack(evidence),
                pack(attrs),
            ),
        )
        if place:
            edge(self.db, ref, place, "AT_PLACE", sid)

    def interval(self, sid: str, first: int | None, last: int | None) -> tuple[float | None, float | None]:
        if first is None:
            return None, None
        if last is None or last < first:
            last = first
        ts = self.times.get(sid)
        if ts and 0 <= first < len(ts):
            clamped_last = min(last, len(ts) - 1)
            t0, t1 = float(ts[first]), float(ts[clamped_last])
            return t0, max(t0, t1)
        base = self.captured_unix[sid]
        # Fallback: 10 Hz synced stream
        return base + first / 10.0, base + last / 10.0

    def ingest_route(self, src: sqlite3.Connection, sid: str, replay: dict):
        """Use all final poses for zone coverage. Keep segment endpoints and 2 Hz map views."""
        route = []
        for r in src.execute("SELECT * FROM session_poses WHERE session_id=? ORDER BY frame_idx", (sid,)):
            row = dict(r)
            if row["frame_idx"] != len(route):
                raise ValueError(f"Missing pose row for {sid} frame {len(route)}")
            if row["pose"]:
                row["pose"] = json.loads(row["pose"])
            route.append(row)
        if len(route) != replay["frames"]:
            raise ValueError(f"Pose count mismatch for {sid}")
        self.times[sid] = [r["timestamp_s"] for r in route]
        for pid, stats in self.index.coverage(route).items():
            self.db.execute(
                "INSERT INTO coverage VALUES(?,?,?,?,?,?,?)",
                (pid, sid, stats["frames"], stats["first_frame"], stats["last_frame"],
                 stats["anchor_frames"], "session_poses"),
            )
        for idx, row in enumerate(route):
            mat = row["pose"]
            if mat is None:
                continue
            # Use the same acquisition boundary as OnlineRelocalizer. Even
            # fully recovered segments cannot establish motion across a cut.
            first = (not idx or route[idx - 1]["pose"] is None or
                     row["timestamp_s"] - route[idx - 1]["timestamp_s"] > 0.5)
            last = (idx + 1 == len(route) or route[idx + 1]["pose"] is None or
                    route[idx + 1]["timestamp_s"] - row["timestamp_s"] > 0.5)
            if idx % 5 and not (first or last or row["method"] in ANCHORS):
                continue
            self.add(
                f"view:{sid}:{idx:06d}", "View", [axis[3] for axis in mat[:3]],
                f"巡逻轨迹 {sid} 第 {idx} 帧",
                [str(Path(replay["dataset"]) / "rgb" / f"{idx:06d}.png")],
                sid, status="localized", start=row["timestamp_s"], end=row["timestamp_s"],
                yaw=math.degrees(math.atan2(mat[1][2], mat[0][2])),
                frame_idx=idx, source="session_poses", method=row["method"], segment_start=first,
            )

    def ingest_ledger(self, src: sqlite3.Connection):
        sessions = list(src.execute("SELECT * FROM sessions ORDER BY seq_no"))
        if not sessions:
            raise ValueError("Source ledger has no sessions")

        seen_sids: set[str] = set()
        seen_seqs: set[int] = set()
        rejected: set[str] = set()
        for row in sessions:
            sid = row["session_id"]
            seq = int(row["seq_no"])
            if sid in seen_sids or seq in seen_seqs:
                raise ValueError(f"Duplicate session detected: {sid} (seq={seq})")
            seen_sids.add(sid)
            seen_seqs.add(seq)
            meta = json.loads(row["metadata_json"])
            if meta.get("scene_review_incomplete"):
                self.db.execute("INSERT INTO metadata VALUES(?,?)",
                                ("scene_review_incomplete:" + sid, pack(meta.get("scene_review_issues", []))))
            rejected.update(meta.get("rejected_background_entities", {}))
            self.db.execute(
                "INSERT INTO recordings VALUES(?,?,?,?)",
                (sid, seq, row["captured_at"], row["map_version"]),
            )
            self.captured_unix[sid] = _iso_to_unix(row["captured_at"])
            if meta.get("localization_replay"):
                self.replays[sid] = meta["localization_replay"]
                self.rgb_dirs[sid] = (PROJECT / self.replays[sid]["dataset"] / "rgb").resolve()
            else:
                self.times[sid], self.rgb_dirs[sid] = _find_timestamps(sid, meta)

        # Register 11 places with enriched aliases
        for p in self.index.places:
            p_copy = dict(p)
            extra = self.alias_map.get(p["place_id"], [])
            merged_aliases = list(dict.fromkeys([*p.get("aliases", []), *extra]))
            p_copy["aliases"] = merged_aliases
            alias_text = " ".join(extra)
            text = f"{p_copy['name']} {p_copy['summary_zh']} {alias_text}".strip()
            self.add(
                p_copy["place_id"],
                "Place",
                p_copy["position_m"],
                text,
                p_copy["evidence_refs"],
                place=p_copy,
            )

        for sid, replay in self.replays.items():
            self.ingest_route(src, sid, replay)

        entities = {r["entity_id"]: r for r in src.execute("SELECT * FROM entities")}
        obs_rows = list(
            src.execute("SELECT * FROM entity_observations WHERE observation_kind='seen' ORDER BY session_id, obs_id")
        )

        # Keep every view. Identity and display counts are projected separately.
        retired = {}
        selected = []
        entity_paths: dict[str, list[str]] = {}
        for row in obs_rows:
            eid, sid = row["entity_id"], row["session_id"]
            if eid in rejected or eid not in entities or entities[eid]["status"] == "archived":
                continue
            info = json.loads(row["evidence_json"])
            review = info.get("identity_review", {})
            if review.get("retired"):
                retired[review["original_entity"]] = eid
            path = row["source_frame_path"]
            box = json.loads(row["bbox_2d"]) if row["bbox_2d"] else None
            selected.append((row, info, path, box))
            if path:
                entity_paths.setdefault(eid, []).append(path)

        if retired:
            self.db.execute("INSERT INTO metadata VALUES(?,?)", ("history_physical", pack({"aliases": retired})))

        # Coverage comes from the sensor clock, not the first and last detection.
        for sid, times in self.times.items():
            if times and times[0] > 1e9:
                self.db.execute("INSERT INTO metadata VALUES(?,?)",
                                ("capture_bounds:" + sid, pack([times[0], times[-1]])))

        measured = {
            row["entity_id"]: caption
            for row, info, _, _ in selected
            if (caption := ground_description(info.get("physical_decision")))
        }
        for eid, e in entities.items():
            if eid in rejected:
                continue
            status = e["status"] if eid in entity_paths else "excluded"
            self.add(
                eid,
                "Entity",
                json.loads(e["position_m"]),
                measured.get(eid, e["desc_zh"]),
                entity_paths.get(eid, [])[:8],
                cls=e["class_name"],
                status=status,
                entity_kind=e["entity_kind"],
                mobility=e["mobility"],
                first_seen_seq=e["first_seen_seq"],
                last_seen_seq=e["last_seen_seq"],
            )

        for row, info, path, box in selected:
            oid, sid, eid = row["obs_id"], row["session_id"], row["entity_id"]
            e = entities[eid]
            first, last = json.loads(row["valid_interval"]) if row["valid_interval"] else (None, None)
            start, end = self.interval(sid, first, last)
            decision = info.get("decision")
            name = LABEL.get(e["class_name"], e["class_name"]) + ("组" if e["entity_kind"] == "group" else "")
            desc = info.get("desc_zh") or e["desc_zh"] or ""
            desc = ground_description(info.get("physical_decision")) or desc
            self.add(
                oid,
                "Observation",
                json.loads(row["position_m"]),
                f"{name} {desc}".strip(),
                [path] if path else [],
                sid,
                e["class_name"],
                "pending" if decision == "pending_identity" else "observed",
                eid,
                start,
                end,
                name=name,
                decision=decision,
                bbox_2d=box,
                track_id=info.get("track_id"),
                reviewed_frame=info.get("mode") == "reviewed_frame",
                position_source=("reviewed_reprojection" if "position_review" in info
                                 else "reviewed_frame" if info.get("mode") == "reviewed_frame" else None),
                adjacent_place_id=info.get("adjacent_place_id"),
                first_frame=first,
                last_frame=last,
                entity_kind=e["entity_kind"],
                mobility=e["mobility"],
                observed_member_ids=(info.get("group") or {}).get("observed_member_ids", []),
            )
            edge(self.db, oid, eid, "OBSERVES", sid)

        raw_events = list(src.execute("SELECT * FROM events ORDER BY session_id, event_time_s, event_id"))
        valid_node_ids = {r[0] for r in self.db.execute("SELECT id FROM nodes")}
        for r in raw_events:
            sid, ref = r["session_id"], r["event_id"]
            details = json.loads(r["details_json"])
            start = r["event_time_s"]
            end = details.get("timestamp_end")
            if start is None or float(start) < 1e9:
                f0 = details.get("frame_start")
                if f0 is None:
                    f0 = details.get("frame")
                f1 = details.get("frame_end")
                if f0 is not None:
                    t0, t1 = self.interval(sid, int(f0), int(f1) if f1 is not None else int(f0))
                    start = t0 if t0 is not None else (self.captured_unix[sid] + float(start or 0.0))
                    if end is None or float(end) < 1e9:
                        end = t1 if t1 is not None else start
                else:
                    start = self.captured_unix[sid] + float(start or 0.0)
            if end is None or float(end) < 1e9:
                end = self.captured_unix[sid] + float(end) if end is not None else start
            if float(end) < float(start):
                end = start
            eid = r["entity_id"] if r["entity_id"] in valid_node_ids else None
            rel_eid = r["related_entity_id"] if r["related_entity_id"] in valid_node_ids else None
            extra = {}
            if r["event_type"] == "new_area":
                # A nearby reference keyframe provides geographic context without
                # assigning the extension to a polygon that does not contain it.
                xy = json.loads(r["position_m"])[:2]
                nearest = min(self.index.reference_poses,
                              key=lambda rec: math.dist(xy, [axis[3] for axis in rec["pose"][:2]]))
                reference_pos = [axis[3] for axis in nearest["pose"][:3]]
                extra.update(
                    area_id=details["area_id"], area_status=details["status"],
                    parent_revision=details.get("parent_revision"), map_revision=details["map_revision"],
                    confirmed_at_frame=details["confirmed_at_frame"],
                    frame_idx=details["frame_idx"], nearest_reference_frame=nearest["frame_idx"],
                    nearest_reference_place_id=self.index.assign(reference_pos),
                    reference_route_distance_m=round(math.dist(xy, reference_pos[:2]), 2),
                    max_distance_to_map_m=details.get("max_distance_to_map_m"),
                    position_source="aligned_exploration",
                )
            for k in (
                "footprint_xy",
                "area_m2",
                "frame",
                "frame_start",
                "frame_end",
                "duration_s",
                "displacement_m",
                "position_end",
                "actor_count",
                "cart_count",
                "vehicle_class",
                "vehicle_type",
                "max_visible",
                "person_track_id",
                "anomaly_category",
                "landmark",
                "sculpture_state",
                "sub_event_type",
                "count_estimate",
                "action_kind",
                "motion_segments",
                "review_subject", "review_crop", "review_reason", "transfer_confirmed", "transfer_from", "transfer_to",
                "encounter_id", "evidence_frames", "position_source", "state", "vehicle_color",
            ):
                if details.get(k) is not None:
                    extra[k] = details[k]
            ev_paths = json.loads(r["evidence_paths"])
            frame_boxes = _extract_event_frame_boxes(r["event_type"], ev_paths, details)
            if frame_boxes:
                extra["frame_boxes"] = frame_boxes
            self.add(
                ref,
                "Episode",
                json.loads(r["position_m"]),
                r["summary_zh"],
                ev_paths,
                sid,
                "scene_review" if details.get("sub_event_type") == "scene_review" else r["event_type"],
                r["human_review"],
                eid,
                float(start),
                float(end),
                change_type=None if details.get("observation_only") else r["change_type"],
                related_entity_id=rel_eid,
                confidence=r["confidence"],
                activity_tag=details.get("activity_tag"),
                **extra,
            )
            valid_node_ids.add(ref)
            if eid:
                edge(self.db, ref, eid, "INVOLVES", sid)
            if rel_eid:
                edge(self.db, ref, rel_eid, "RESULTS_IN", sid)

        for r in src.execute("SELECT * FROM graph_edges"):
            if r["src_id"] in valid_node_ids and r["dst_id"] in valid_node_ids:
                try:
                    edge(self.db, r["src_id"], r["dst_id"], r["edge_type"], r["session_id"], r["weight"])
                except sqlite3.IntegrityError:
                    pass

        # Reference views from session 1 so place evidence_refs and P10 scene retrieval resolve cleanly
        ref_sid = json.loads((HERE / "map_index/manifest.json").read_text())["source_session"]
        if ref_sid in seen_sids and ref_sid not in self.replays:
            for pid, stats in self.index.coverage(self.index.reference_poses).items():
                self.db.execute(
                    "INSERT OR REPLACE INTO coverage VALUES(?,?,?,?,?,?,?)",
                    (
                        pid,
                        ref_sid,
                        stats["frames"],
                        stats["first_frame"],
                        stats["last_frame"],
                        stats["anchor_frames"],
                        "reference",
                    ),
                )
            for rec in self.index.reference_poses:
                if rec.get("status") != "localized":
                    continue
                idx, mat = rec["frame_idx"], rec["pose"]
                pos = [row[3] for row in mat[:3]]
                yaw = math.degrees(math.atan2(mat[1][2], mat[0][2]))
                t0, t1 = self.interval(ref_sid, idx, idx)
                rgb = f"new-system/261130/dataset-1280x720/rgb/{idx:06d}.png"
                self.add(
                    f"view:{ref_sid}:{idx:06d}",
                    "View",
                    pos,
                    f"reference view {ref_sid} frame {idx}",
                    [rgb],
                    ref_sid,
                    status="localized",
                    start=t0,
                    end=t1,
                    yaw=yaw,
                    frame_idx=idx,
                    source="reference",
                )

    def apply_reviews(self, reviews):
        """Correct only the identified ledger episode in this derivative index."""
        seen = set()
        for review in reviews:
            ref = review["event_id"]
            row = self.db.execute(
                "SELECT session_id, attributes, text, evidence_refs FROM nodes WHERE kind='Episode' AND id=?",
                (ref,),
            ).fetchone()
            if ref in seen or row is None or row[0] != review["session_id"]:
                raise ValueError(f"Duplicate or unmatched episode review: {ref}")
            seen.add(ref)
            attrs, text = json.loads(row[1]), row[2]
            if "frame" in review and (type(review["frame"]) is not int or review["frame"] != attrs.get("frame")):
                raise ValueError(f"{ref}: review frame does not match the ledger")
            if "evidence_path" in review:
                path = _evidence_file(review["evidence_path"])
                if path not in {(PROJECT / p).resolve() for p in json.loads(row[3])} or (
                    "frame" in review and path.stem != f"{review['frame']:06d}"
                ):
                    raise ValueError(f"{ref}: review evidence does not match the ledger")
            attrs["source_text"] = text
            attrs["review_reason"] = _text(review.get("review_reason"), f"{ref}.review_reason")
            if {"exclude_from_bus", "visible_bus_count", "rejected_box_indices"} & review.keys():
                visible = review.get("visible_bus_count")
                rejected = review.get("rejected_box_indices", [])
                boxes = attrs.get("frame_boxes", [])
                count = sum(b.get("label") == "bus" for group in boxes for b in group)
                if (type(visible) is not int or visible < 0 or review.get("exclude_from_bus") is not (visible == 0)
                        or (visible and attrs.get("vehicle_type") != "bus")
                        or not isinstance(rejected, list)
                        or any(type(i) is not int or not 0 <= i < count for i in rejected)
                        or len(set(rejected)) != len(rejected) or visible != count - len(rejected)):
                    raise ValueError(f"{ref}: inconsistent bus review or box indices")
                attrs["exclude_from_bus"] = review["exclude_from_bus"]
                if attrs.get("vehicle_type") == "bus":
                    attrs["max_visible"] = visible
                    if visible:
                        text = f"复核同框可见 {visible} 辆大巴，已排除误检或重复框。"
                    else:
                        text = review["review_reason"]
                        attrs.pop("vehicle_type", None)
                        attrs.pop("activity_tag", None)
                    indices = iter(range(count))
                    for group in boxes:
                        group[:] = [b for b in group if b.get("label") != "bus" or next(indices) not in rejected]
            if "corrected_text" in review:
                text = _text(review["corrected_text"], f"{ref}.corrected_text")
                attrs["activity_tag"] = review.get("activity_tag")
            self.db.execute("UPDATE nodes SET attributes=?, text=? WHERE id=?", (pack(attrs), text, ref))

    def _extra_interval(self, item, attrs):
        sid = item["session_id"]
        times = self.times.get(sid)
        for key in ("frame", "frame_start", "frame_end"):
            if key in item and attrs.setdefault(key, item[key]) != item[key]:
                raise ValueError(f"conflicting {key}")
            if key in attrs:
                f = attrs[key]
                if type(f) is not int or f < 0 or (times and f >= len(times)):
                    raise ValueError(f"out-of-range {key}={f}")
        first = attrs.get("frame_start", attrs.get("frame"))
        last = attrs.get("frame_end", first)
        if ((first is None and last is not None)
                or (first is not None and not first <= attrs.get("frame", first) <= last)):
            raise ValueError("invalid frame interval")
        t0, t1 = self.interval(sid, first, last)
        start = item.get("start_s", t0)
        end = item.get("end_s", t1 if t1 is not None else start)
        if not _finite(start) or not _finite(end) or start > end:
            raise ValueError("missing, non-finite or reversed event interval")
        if times and times[0] > 1e9:
            # Audit files can store clock values rounded to milliseconds.
            if start < times[0] - .001 or end > times[-1] + .001:
                raise ValueError("event outside recording")
            if first is not None and (abs(t0 - start) > .001 or abs(t1 - end) > .001):
                raise ValueError("event times disagree with frame timestamps")
        elif start < self.captured_unix[sid]:
            raise ValueError("event precedes recording")
        return start, end

    def _extra_evidence(self, item, attrs, start, end):
        sid = item["session_id"]
        paths = item.get("evidence_paths")
        if not isinstance(paths, list) or not paths:
            raise ValueError("expected non-empty evidence_paths")
        # A comparison may attach previous-session images. Require that session
        # to be declared, and at least one frame of the current observation.
        allowed = [sid]
        for field in ("prev_session", "prior_session_id"):
            other = attrs.get(field)
            if other is not None:
                if (not isinstance(other, str) or other not in self.captured_unix
                        or self.captured_unix[other] >= self.captured_unix[sid]):
                    raise ValueError(f"invalid {field}")
                allowed.append(other)
        frames = []
        current = set()
        for value in paths:
            path = _evidence_file(value)
            source = next((s for s in allowed if self.rgb_dirs.get(s) == path.parent), None)
            if source is None or path.suffix.lower() != ".png" or not path.stem.isdecimal():
                raise ValueError(f"unexpected RGB evidence for {sid}: {path}")
            frame = int(path.stem)
            frames.append(frame)
            if self.times.get(source) and frame >= len(self.times[source]):
                raise ValueError(f"evidence frame outside recording: {path}")
            if source == sid:
                current.add(frame)
                if self.times.get(sid) and not start - .001 <= self.times[sid][frame] <= end + .001:
                    raise ValueError(f"evidence frame outside event: {path}")
        if not current or attrs.get("evidence_frames", frames) != frames:
            raise ValueError("missing current evidence or mismatched evidence_frames")
        if "source_samples" in attrs:
            samples = attrs["source_samples"]
            if not isinstance(samples, list) or len(samples) != len(frames):
                raise ValueError("source_samples do not match evidence")
            for sample, frame in zip(samples, frames, strict=True):
                if (not isinstance(sample, dict) or sample.get("frame") != frame or frame not in current
                        or not _finite(sample.get("mp4_offset_s")) or sample["mp4_offset_s"] < 0):
                    raise ValueError("invalid source sample")
                captured = _iso_to_unix(_text(sample.get("captured_at"), "captured_at"))
                if abs(captured - self.times[sid][frame]) > .001:
                    raise ValueError("source sample disagrees with frame timestamp")
        if "source_video" in attrs:
            video = _evidence_file(attrs["source_video"])
            if video != (PROJECT / "data/original-recordings" / sid / "realsense.mp4").resolve():
                raise ValueError("source_video does not match recording")
        if "track_source" in attrs:
            track = _evidence_file(attrs["track_source"])
            if sid not in track.parts or track.name != "dynamic_tracks.json":
                raise ValueError("track_source does not match recording")
        return paths

    def _insert_extra_event(self, item):
        sid, ref = item["session_id"], item["event_id"]
        if self.db.execute("SELECT 1 FROM nodes WHERE id=?", (ref,)).fetchone():
            raise ValueError("event_id already exists")
        attrs = item.get("attributes", {})
        pos = item.get("position_m")
        if not isinstance(pos, list) or len(pos) != 3 or not all(map(_finite, pos)):
            raise ValueError("invalid position_m")
        place = self.index.assign(pos)
        if (not place or item.get("place_id", place) != place
                or not self.db.execute("SELECT 1 FROM nodes WHERE id=? AND kind='Place'", (place,)).fetchone()):
            raise ValueError(f"invalid place for coordinates: {item.get('place_id')}")
        entity = item.get("entity_id")
        if entity is not None and not self.db.execute(
            "SELECT 1 FROM nodes WHERE id=? AND kind='Entity'", (entity,)
        ).fetchone():
            raise ValueError(f"invalid entity_id: {entity}")
        start, end = self._extra_interval(item, attrs)
        paths = self._extra_evidence(item, attrs, start, end)
        cls = _text(item.get("event_type", "scene_anomaly"), "event_type")
        status = _text(item.get("status", "verified"), "status")
        summary = _text(item.get("summary_zh"), "summary_zh")
        if attrs.get("transfer_confirmed") is True:
            src, dst = attrs.get("transfer_from"), attrs.get("transfer_to")
            if not src or not dst or src == dst or len(set(paths)) < 3:
                raise ValueError("Transfer needs distinct endpoints and at least three evidence frames")
            if status == "verified" and attrs.get("source_video"):
                # A replay can rediscover a transfer already checked in the original video.
                # Only supersede an automatic window contained in the review, at the same
                # camera location and with the same direction. Keep the raw event intact.
                self.db.execute(
                    """UPDATE nodes SET attributes=json_set(attributes,'$.superseded_by',?)
                       WHERE kind='Episode' AND session_id=? AND place_id=?
                         AND start_s>=?-0.001 AND end_s<=?+0.001
                         AND (x-?)*(x-?)+(y-?)*(y-?)<=1.0
                         AND json_extract(attributes,'$.sub_event_type')='unloading_activity'
                         AND json_extract(attributes,'$.transfer_confirmed')=1
                         AND json_extract(attributes,'$.transfer_from')=?
                         AND json_extract(attributes,'$.transfer_to')=?
                         AND json_extract(attributes,'$.superseded_by') IS NULL""",
                    (ref, sid, place, start, end, pos[0], pos[0], pos[1], pos[1], src, dst),
                )
        self.db.execute(
            "INSERT INTO nodes VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ref, "Episode", sid, place, cls, status, entity, *pos, None,
             start, end, summary, pack(paths), pack(attrs)),
        )
        edge(self.db, ref, place, "AT_PLACE", sid)

    def ingest_extra_events(self, events_path: Path | bytes):
        """Atomically import a legacy events list or a {reviews, events} audit bundle."""
        raw = events_path if isinstance(events_path, bytes) else events_path.read_bytes()
        data = json.loads(raw)
        if isinstance(data, dict):
            if not data or data.keys() - {"reviews", "events"}:
                raise ValueError("Expected a bundle of reviews and events")
            reviews, events = data.get("reviews", []), data.get("events", [])
        else:
            reviews, events = [], data
        for key, rows in (("reviews", reviews), ("events", events)):
            if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                raise ValueError(f"Expected {key} array of objects")
            for i, row in enumerate(rows):
                ref = _text(row.get("event_id"), f"{key}[{i}].event_id")
                sid = _text(row.get("session_id"), f"{ref}.session_id")
                if sid not in self.captured_unix:
                    raise ValueError(f"{ref}: unknown session {sid}")

        self.db.execute("SAVEPOINT supplemental")
        try:
            self.apply_reviews(reviews)
            # Resolve replacements before any inserts. Each original must exist
            # in the ledger, belong to the same session and be replaced once.
            for item in events:
                ref = item["event_id"]
                attrs = item.get("attributes", {})
                if (not isinstance(attrs, dict) or not isinstance(attrs.get("supersedes", []), list)
                        or "superseded_by" in attrs):
                    raise ValueError(f"{ref}: expected attributes object and supersedes list")
                for original in attrs.get("supersedes", []):
                    updated = self.db.execute(
                        """UPDATE nodes SET attributes=json_set(attributes,'$.superseded_by',?)
                           WHERE id=? AND session_id=? AND kind='Episode'
                           AND json_extract(attributes,'$.superseded_by') IS NULL""",
                        (ref, _text(original, "superseded ID"), item["session_id"]),
                    )
                    if updated.rowcount != 1:
                        raise ValueError(f"{ref}: invalid or repeated replacement of {original}")
            for item in events:
                try:
                    self._insert_extra_event(item)
                except ValueError as exc:
                    raise ValueError(f"{item['event_id']}: {exc}") from exc
            self.db.execute("INSERT INTO metadata VALUES(?,?)", ("extra_events_sha256", sha256(raw).hexdigest()))
            # The next cumulative ledger only contains camera-generated events.
            # Keep the exact review input, not a copy of already projected nodes.
            self.db.execute("INSERT INTO metadata VALUES(?,?)", ("extra_events_json", raw.decode("utf-8")))
        except Exception:
            self.db.execute("ROLLBACK TO supplemental")
            raise
        finally:
            self.db.execute("RELEASE supplemental")
        return len(events)


def _previous_reviews(previous: Path, db: sqlite3.Connection, replacement: Path | None):
    with closing(sqlite3.connect(previous.resolve().as_uri() + "?mode=ro", uri=True)) as prior:
        sessions = list(prior.execute("SELECT * FROM recordings ORDER BY seq_no"))
        current = list(db.execute("SELECT * FROM recordings ORDER BY seq_no"))
        if not sessions or sessions != current[:len(sessions)]:
            raise ValueError("New ledger does not extend the previous recording history")
        meta = dict(prior.execute("SELECT key,value FROM metadata WHERE key LIKE 'extra_events_%'"))
        if replacement or "extra_events_sha256" not in meta:
            return replacement
        raw = meta.get("extra_events_json", "").encode("utf-8")
        if sha256(raw).hexdigest() != meta["extra_events_sha256"]:
            raise ValueError("Missing or damaged review bundle in previous QA index. Supply --extra-events.")
        return raw


def build_multi(
    ledger: Path,
    out: Path,
    aliases_path: Path = DEFAULT_ALIASES,
    visual: str | None = None,
    extra_events: Path | None = None,
    previous_index: Path | None = None,
):
    if out.is_symlink() or out.resolve() in {p.resolve() for p in (ledger, aliases_path, extra_events) if p}:
        raise ValueError("Refusing to overwrite a build input or symlink")
    # When publishing to an existing index, guard against a stale update
    # silently dropping reviewed evidence or a whole recording.
    if previous_index is None and out.is_file() and out.stat().st_size:
        previous_index = out
    def snapshot():
        if out.exists():
            info = out.stat()
            return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns
        return None
    original = snapshot()
    alias_map = json.loads(aliases_path.read_text()) if aliases_path.is_file() else {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".sqlite3", delete=False) as tmp:
        target = Path(tmp.name)
    try:
        with (
            closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as src,
            closing(sqlite3.connect(target)) as db,
        ):
            src.row_factory = sqlite3.Row
            db.executescript((HERE / "retrieval_schema.sql").read_text())
            db.execute("INSERT INTO metadata VALUES(?,?)", ("source_ledger", str(ledger.resolve())))
            db.execute(
                "INSERT INTO metadata VALUES(?,?)",
                ("ledger_sha256", sha256(ledger.read_bytes()).hexdigest()),
            )
            idx = PlaceIndex.build()
            builder = MultiSessionBuilder(db, idx, alias_map)
            builder.ingest_ledger(src)
            from two_wheeler_parking import index_parking
            index_parking(builder, src)
            from current_state import index_state
            index_state(db)
            bundle = _previous_reviews(previous_index, db, extra_events) if previous_index else extra_events
            extra_cnt = builder.ingest_extra_events(bundle) if bundle else 0
            from patrol_patterns import build_patterns
            build_patterns(db)
            if visual:
                from memory_visual import build_visual

                build_visual(db, PROJECT, visual)
            finish(db)
            counts = dict(db.execute("SELECT kind, count(*) FROM nodes GROUP BY kind").fetchall())
            recs = db.execute("SELECT count(*) FROM recordings").fetchone()[0]
            edges_cnt = db.execute("SELECT count(*) FROM edges").fetchone()[0]
            print(json.dumps({"recordings": recs, "nodes": counts, "edges": edges_cnt, "extra_events": extra_cnt}, ensure_ascii=False))
        if snapshot() != original:
            raise RuntimeError("QA output changed during build. Retry with the latest ledger.")
        os.replace(target, out)
    finally:
        target.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True, help="Path to chained incremental live/memory.sqlite3")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--aliases", type=Path, default=DEFAULT_ALIASES)
    parser.add_argument("--visual", metavar="DEVICE", help="Optional CLIP visual index device, e.g. cuda:5 or cpu")
    parser.add_argument("--extra-events", type=Path, help="Supplemental JSON event list or {reviews, events} bundle")
    parser.add_argument("--previous-index", type=Path, help="Carry reviews into a new cumulative QA index")
    args = parser.parse_args()
    build_multi(args.ledger, args.out, args.aliases, args.visual, args.extra_events, args.previous_index)


if __name__ == "__main__":
    main()
