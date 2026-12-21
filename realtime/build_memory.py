#!/usr/bin/env python3
"""Publish a disposable, versioned graph index from the reviewed multi-session ledger."""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import tempfile
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from history_events import project_history_events
from history_physical import ground_description
from workspace_paths import HERE, PROJECT, history_ledger

DEFAULT_DB = HERE / "runs/memory-v4.sqlite3"
DEFAULT_READ_DB = HERE / "runs/memory-v41.sqlite3"
if not DEFAULT_READ_DB.is_file():
    DEFAULT_READ_DB = DEFAULT_DB
LEDGER = HERE / "backup/master_memory-reviewed.sqlite3"
P2 = "20260827_151638"
LABEL = {
    "barrier": "围挡",
    "bench": "长椅",
    "bicycle": "自行车",
    "motorcycle": "摩托车",
    "two_wheeler_parking": "两轮车停车区",
    "fire_hydrant": "消防栓",
    "building": "建筑",
    "bus": "大巴",
    "car": "汽车",
    "cart": "手推车",
    "drain_grate": "排水格栅/井盖",
    "electrical_box": "配电箱",
    "fire_cabinet": "消防柜",
    "furniture": "家具",
    "lamp_post": "路灯",
    "pillar": "立柱",
    "railing": "护栏",
    "shelf": "货架",
    "sign": "标牌",
    "temporary_sign": "临时警示牌",
    "traffic_cone": "路锥",
    "trash_can": "垃圾桶",
    "tree": "树木",
    "door": "门",
    "charging_station": "充电桩",
    "unclassified": "未分类",
}


def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def edge(db, src, dst, relation, session, weight=None):
    edge_id = "edge:" + sha256(pack([src, relation, dst, session]).encode()).hexdigest()[:32]
    db.execute("INSERT INTO edges VALUES(?,?,?,?,?,?)", (edge_id, src, dst, relation, session, weight))


def run_fingerprint(run):
    fingerprint = sha256()
    for file in ("poses.ndjson", "alerts.json", "tracks.json", "groups.json"):
        path = run / file
        if file != "groups.json" or path.is_file():
            fingerprint.update(path.read_bytes())
    return fingerprint.hexdigest()


class Builder:
    def __init__(self, db, index):
        self.db = db
        self.index = index
        self.times = {}
        self.datasets = {}
        self.physical_aliases = {}

    def add(
        self,
        ref,
        kind,
        pos,
        text,
        evidence,
        sid=None,
        cls=None,
        status=None,
        entity=None,
        start=None,
        end=None,
        yaw=None,
        **attrs,
    ):
        if len(pos) != 3 or not all(map(math.isfinite, pos)):
            raise ValueError(f"{ref}: invalid map coordinates")
        place = None
        if kind != "Place":
            info = self.index.locate(pos)
            place = info["place_id"]
            attrs["location"] = info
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
                *pos,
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

    def reviewed_furniture(self, sid, run):
        tracks = [
            t for t in json.loads((run / "tracks.json").read_text())
            if t.get("furniture_reconstructed") and t.get("furniture_review")
        ]
        if not tracks:
            return []
        path = (run / "memory.sqlite3").resolve()
        result = []
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as replay:
            replay.row_factory = sqlite3.Row
            replay.execute("BEGIN")
            for track in tracks:
                review = track["furniture_review"]
                eid = review["entity_id"]
                entity = replay.execute("SELECT * FROM entities WHERE entity_id=?", (eid,)).fetchone()
                observations = replay.execute(
                    """SELECT * FROM entity_observations WHERE entity_id=? AND session_id=?
                       AND observation_kind='seen' AND json_extract(evidence_json,'$.mode')='reviewed_furniture_instance'
                       AND json_extract(evidence_json,'$.track_id')=?""",
                    (eid, sid, track["track_id"]),
                ).fetchall()
                if (
                    track.get("matched_entity_id") != eid
                    or track.get("association", {}).get("action") != review["link_kind"]
                    or entity is None or len(observations) != 1
                    or entity["class_name"] != "furniture" or entity["entity_kind"] != "object"
                    or entity["status"] != "live"
                ):
                    raise ValueError(f"{sid}: incomplete reviewed furniture record {eid}")
                obs = dict(observations[0])
                info = json.loads(obs["evidence_json"])
                frame = track["best_frame"]
                expected = PROJECT / self.datasets[sid] / "rgb" / f"{frame:06d}.png"
                if (
                    info.get("furniture_review") != review
                    or info.get("instance_type") != track["instance_type"]
                    or info.get("instance_views") != track["instance_views"]
                    or obs["status_after"] != "live"
                    or json.loads(obs["bbox_2d"] or "null") != track["best_box"]
                    or json.loads(obs["valid_interval"] or "null") != [track["first_frame"], track["last_frame"]]
                    or json.loads(obs["position_m"]) != track["position_m"]
                    or json.loads(entity["position_m"]) != track["position_m"]
                    or not obs["source_frame_path"]
                    or (PROJECT / obs["source_frame_path"]).resolve() != expected.resolve()
                    or not expected.is_file()
                ):
                    raise ValueError(f"{sid}: reviewed furniture geometry or evidence differs from track {track['track_id']}")
                info.update(replay_obs_id=obs["obs_id"], best_frame=frame)
                digest = sha256(pack([sid, eid]).encode()).hexdigest()[:32]
                obs.update(obs_id=f"obs:furniture_review:{digest}", evidence_json=pack(info))
                result.append((dict(entity), obs))
        return result

    def ledger(self, src, runs=None):
        if src.execute("SELECT 1 FROM sqlite_master WHERE name='physical_aliases'").fetchone():
            self.physical_aliases = dict(src.execute("SELECT old_id,entity_id FROM physical_aliases"))
        rejected = set()
        for row in src.execute("SELECT * FROM sessions ORDER BY seq_no"):
            sid = row["session_id"]
            if row["map_version"] != self.index.places[0]["map_version"]:
                raise ValueError(f"{sid} needs alignment before indexing")
            meta = json.loads(row["metadata_json"])
            rejected.update(meta.get("rejected_background_entities", {}))
            self.db.execute(
                "INSERT INTO recordings VALUES(?,?,?,?)",
                (sid, row["seq_no"], row["captured_at"], row["map_version"]),
            )
            self.datasets[sid] = Path(meta["dataset_path"])
            self.times[sid] = json.loads((PROJECT / meta["timestamps_path"]).read_text())
        for p in self.index.places:
            self.add(
                p["place_id"],
                "Place",
                p["position_m"],
                p["name"] + " " + p["summary_zh"],
                p["evidence_refs"],
                place=p,
            )

        reviews = {}
        if src.execute("SELECT 1 FROM sqlite_master WHERE name='observation_box_reviews'").fetchone():
            for row in src.execute("SELECT * FROM observation_box_reviews"):
                reviews[row["obs_id"]] = (
                    row["source_frame_path"],
                    row["bbox_2d"],
                    json.loads(row["details_json"]),
                )
        entities = {r["entity_id"]: r for r in src.execute("SELECT * FROM entities")}
        obs = list(
            src.execute("SELECT * FROM entity_observations WHERE observation_kind='seen' ORDER BY obs_id")
        )
        reviewed_pairs = set()
        for sid, run in (runs or {}).items():
            if sid not in self.times:
                raise ValueError(f"{sid}: register the recording in the ledger first")
            seq = self.db.execute("SELECT seq_no FROM recordings WHERE session_id=?", (sid,)).fetchone()[0]
            for entity, observation in self.reviewed_furniture(sid, run):
                eid = entity["entity_id"]
                pair = (eid, sid)
                if pair in reviewed_pairs:
                    raise ValueError(f"{sid}: more than one reviewed instance for furniture {eid}")
                reviewed_pairs.add(pair)
                baseline = entities.get(eid)
                action = json.loads(observation["evidence_json"])["furniture_review"]["link_kind"]
                if baseline is None:
                    if action != "coverage_completion":
                        raise ValueError(f"{sid}: reviewed furniture missing history for {eid}")
                    entities[eid] = dict(entity, first_seen_seq=seq, last_seen_seq=seq)
                elif baseline["class_name"] != "furniture" or baseline["entity_kind"] != "object":
                    raise ValueError(f"{sid}: reviewed furniture conflicts with historical type for {eid}")
                elif seq >= baseline["last_seen_seq"]:
                    entities[eid] = dict(baseline, position_m=entity["position_m"], last_seen_seq=seq)
                obs.append(observation)
        corrected = {
            (r["entity_id"], r["session_id"])
            for r in obs
            if json.loads(r["evidence_json"]).get("sign_review", {}).get("role")
            in ("door", "group", "member")
        }
        paths = {}
        selected = []
        for row in obs:
            eid, sid, oid = row["entity_id"], row["session_id"], row["obs_id"]
            source = json.loads(row["evidence_json"])
            path, box, review = reviews.get(oid, (row["source_frame_path"], row["bbox_2d"], {}))
            if (
                eid in rejected
                or entities[eid]["status"] == "archived"
                or review.get("status", "verified") != "verified"
                or ((eid, sid) in reviewed_pairs and source.get("mode") != "reviewed_furniture_instance")
                or ((eid, sid) in corrected and not source.get("sign_review"))
                or (
                    source.get("reviewed_same_entity")
                    and row["native_dsg_id"] != source.get("review_preferred_native_id")
                )
            ):
                continue
            selected.append((row, source, path, json.loads(box) if box else None))
            if path:
                paths.setdefault(eid, []).append(path)

        measured = {
            row["entity_id"]: caption for row, source, _, _ in selected
            if (caption := ground_description(source.get("physical_decision")))
        }
        for eid, e in entities.items():
            status = e["status"] if eid in paths else "excluded"
            self.add(
                eid,
                "Entity",
                json.loads(e["position_m"]),
                measured.get(eid, e["desc_zh"]),
                paths.get(eid, []),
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
            # Do not copy a later entity description into an earlier observation.
            desc = info.get("desc_zh") or (e["desc_zh"] if e["first_seen_seq"] == e["last_seen_seq"] else "")
            desc = ground_description(info.get("physical_decision")) or desc
            furniture = {}
            if info.get("mode") == "reviewed_furniture_instance":
                name = info["furniture_review"]["name"]
                desc = ""
                furniture = {key: info[key] for key in (
                    "instance_type", "instance_views", "furniture_review", "replay_obs_id", "best_frame", "track_id",
                ) if key in info}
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
                first_frame=first,
                last_frame=last,
                entity_kind=e["entity_kind"],
                mobility=e["mobility"],
                **furniture,
            )
            edge(self.db, oid, eid, "OBSERVES", sid)
        # Project the same evidence into the graph and the viewer without
        # rewriting the reviewed ledger. Keep retired QA numbers reserved.
        raw_events = list(src.execute("SELECT * FROM events ORDER BY session_id,event_time_s,event_id"))
        events, event_aliases = project_history_events(raw_events)
        if event_aliases:
            self.db.execute("INSERT INTO metadata VALUES(?,?)", ("event_projection", pack({
                "slots": [row["event_id"] for row in raw_events], "aliases": event_aliases,
            })))
        for r in events:
            sid, ref = r["session_id"], r["event_id"]
            details = json.loads(r["details_json"])
            start = r["event_time_s"]
            end = details.get("timestamp_end") or start
            extra_ep = {}
            for k in ("footprint_xy", "area_m2", "frame", "frame_start", "frame_end", "merged_event_ids"):
                if details.get(k) is not None:
                    extra_ep[k] = details[k]
            if len(details.get("merged_event_ids") or []) > 1:
                for k in ("frame_count", "duration_s", "displacement_m", "position_end",
                          "actor_count", "cart_count", "evidence_frames"):
                    if k in details:
                        extra_ep[k] = details[k]
            self.add(
                ref,
                "Episode",
                json.loads(r["position_m"]),
                r["summary_zh"],
                json.loads(r["evidence_paths"]),
                sid,
                r["event_type"],
                r["human_review"],
                r["entity_id"],
                start,
                end,
                change_type=r["change_type"],
                related_entity_id=r["related_entity_id"],
                confidence=r["confidence"],
                activity_tag=details.get("activity_tag"),
                **extra_ep,
            )
            for field, relation in [("entity_id", "INVOLVES"), ("related_entity_id", "RESULTS_IN")]:
                if r[field]:
                    edge(self.db, ref, r[field], relation, sid)
        projected_edges = {}
        for r in src.execute("SELECT * FROM graph_edges"):
            key = (event_aliases.get(r["src_id"], r["src_id"]), event_aliases.get(r["dst_id"], r["dst_id"]),
                   r["edge_type"], r["session_id"])
            if key not in projected_edges or (r["weight"] or 0) > (projected_edges[key] or 0):
                projected_edges[key] = r["weight"]
        for key, weight in projected_edges.items():
            edge(self.db, *key, weight)

    def interval(self, sid, first, last):
        if first is None:
            return None, None
        ts = self.times[sid]
        if not 0 <= first <= last < len(ts):
            raise ValueError((sid, first, last))
        return ts[first], ts[last]

    def views(self, sid, poses, source):
        for pid, stats in self.index.coverage(poses).items():
            self.db.execute(
                "INSERT INTO coverage VALUES(?,?,?,?,?,?,?)",
                (
                    pid,
                    sid,
                    stats["frames"],
                    stats["first_frame"],
                    stats["last_frame"],
                    stats["anchor_frames"],
                    source,
                ),
            )
        previous = None
        for rec in poses:
            if rec["status"] != "localized":
                continue
            idx, mat = rec["frame_idx"], rec["pose"]
            pos = [row[3] for row in mat[:3]]
            yaw = math.degrees(math.atan2(mat[1][2], mat[0][2]))
            if (
                source != "reference"
                and previous
                and math.dist(pos, previous[0]) < 1.5
                and abs((yaw - previous[1] + 180) % 360 - 180) < 25
            ):
                continue
            previous = pos, yaw
            t = self.times[sid][idx]
            self.add(
                f"view:{sid}:{idx:06d}",
                "View",
                pos,
                f"{sid} f{idx}",
                [str(self.datasets[sid] / "rgb" / f"{idx:06d}.png")],
                sid,
                status=source,
                start=t,
                end=t,
                yaw=yaw,
                pose=mat,
                frame_idx=idx,
                method=rec.get("method"),
            )

    def online(self, sid, run):
        if sid not in self.times:
            raise ValueError(f"{sid}: register the recording in the ledger first")
        if (run / "runtime.json").exists():
            runtime = json.loads((run / "runtime.json").read_text())
            if runtime["session_id"] != sid:
                raise ValueError("run session mismatch")
        self.db.execute("INSERT INTO metadata VALUES(?,?)", ("run_sha256:" + sid, run_fingerprint(run)))
        poses = [json.loads(line) for line in (run / "poses.ndjson").read_text().splitlines()]
        self.views(sid, poses, "localized")
        tracks = json.loads((run / "tracks.json").read_text())
        if tracks and all("best_score" in t and "mean_conf" in t for t in tracks):
            from track_quality import select_tracks

            selected, deferred = select_tracks(
                tracks, {row["frame_idx"]: row["pose"] for row in poses if row["status"] == "localized"}
            )
            tracks = selected + deferred
        for t in tracks:
            cls, tid = t["class_name"], t["track_id"]
            path = self.datasets[sid] / "rgb" / f"{t['best_frame']:06d}.png"
            start, end = self.interval(sid, t["first_frame"], t["last_frame"])
            ref = f"track:{sid}:{tid}"
            furniture = t.get("furniture_review") or t.get("furniture_auto")
            self.add(
                ref,
                "Track",
                t["position_m"],
                furniture["name"] if furniture else (t.get("appearance") or {}).get("description") or LABEL.get(cls, cls),
                [str(path)],
                sid,
                cls,
                "prediction",
                start=start,
                end=end,
                track_id=tid,
                bbox_2d=t["best_box"],
                num_obs=t["num_obs"],
                **{
                    k: t[k]
                    for k in (
                        "quality_status",
                        "quality_reason",
                        "quality_score",
                        "camera_distance_m",
                        "nearby_track_id",
                        "merged_track_ids",
                        "class_correction",
                        "appearance",
                        "asset_evidence",
                        "furniture_reconstructed",
                        "instance_type",
                        "instance_views",
                        "furniture_review",
                        "furniture_auto",
                        "row_instance",
                        "subtype",
                        "structure_family",
                        "facade_geometry",
                        "part_track_ids",
                        "group_entity_id",
                        "group_observation",
                    )
                    if k in t
                },
            )
            match = t.get("matched_entity_id")
            match = self.physical_aliases.get(match, match)
            if (
                match
                and self.db.execute("SELECT 1 FROM nodes WHERE kind='Entity' AND id=?", (match,)).fetchone()
            ):
                edge(self.db, ref, match, "POSSIBLE_MATCH", sid)
        group_path = run / "groups.json"
        if group_path.is_file():
            self.online_groups(sid, json.loads(group_path.read_text()))
        alerts = json.loads((run / "alerts.json").read_text())
        for key, status in [
            ("tier2_confirmed", "vlm_confirmed"),
            ("rejected_or_pending", "rejected_or_pending"),
        ]:
            for item in alerts[key]:
                verdict = item.get("verdict") or {}
                idx = item["detected_frame"]
                t = self.times[sid][idx]
                self.add(
                    f"alert:{sid}:{item['seq']}",
                    "Alert",
                    item["position_m"],
                    verdict.get("summary_zh") or verdict.get("desc_zh") or item["change_type"],
                    [item["comparison_image"]] if item.get("comparison_image") else [],
                    sid,
                    item["class_name"],
                    status,
                    start=t,
                    end=t,
                    change_type=item["change_type"],
                    entity_id=self.physical_aliases.get(item.get("entity_id"), item.get("entity_id")),
                    track_id=item.get("track_id"),
                    verdict=verdict,
                )
                if item.get("track_id") is not None:
                    tid = f"track:{sid}:{item['track_id']}"
                    if self.db.execute("SELECT 1 FROM nodes WHERE id=?", (tid,)).fetchone():
                        edge(self.db, f"alert:{sid}:{item['seq']}", tid, "FROM_TRACK", sid)


    def online_groups(self, sid, groups):
        for g in groups:
            gid = g["group_entity_id"]
            ref = f"group-observation:{sid}:{gid}"
            entity = self.db.execute("SELECT id FROM nodes WHERE kind='Entity' AND id=?", (gid,)).fetchone()
            frame = g["overview_frame"]
            evidence = [] if frame is None else [str(self.datasets[sid] / "rgb" / f"{frame:06d}.png")]
            start, end = self.interval(sid, frame, frame)
            self.add(
                ref, "GroupObservation", g["position_m"],
                g["name"], evidence, sid, g["class_name"], "prediction", entity[0] if entity else None,
                start, end, bbox_2d=g["overview_box"], group_entity_id=gid, group=g,
            )
            if entity:
                edge(self.db, ref, gid, "OBSERVES_GROUP", sid)
            for role, ids in (("HAS_MEMBER_TRACK", g["member_track_ids"]), ("HAS_OVERVIEW_TRACK", g["overview_track_ids"])):
                for tid in sorted(set(ids)):
                    edge(self.db, ref, f"track:{sid}:{tid}", role, sid)


def finish(db):
    rows = db.execute("SELECT rowid, x, y, attributes FROM nodes").fetchall()
    spatial_rows = []
    for rowid, x, y, attrs_raw in rows:
        min_x = max_x = x
        min_y = max_y = y
        if attrs_raw and ("footprint_xy" in attrs_raw or "polygon_xy" in attrs_raw):
            attrs = json.loads(attrs_raw)
            poly = attrs.get("footprint_xy") or attrs.get("polygon_xy")
            if isinstance(poly, list) and len(poly) >= 3:
                xs = [float(p[0]) for p in poly if isinstance(p, (list, tuple)) and len(p) >= 2]
                ys = [float(p[1]) for p in poly if isinstance(p, (list, tuple)) and len(p) >= 2]
                if xs and ys:
                    min_x, max_x = min(xs), max(xs)
                    min_y, max_y = min(ys), max(ys)
        spatial_rows.append((rowid, min_x, max_x, min_y, max_y))
    db.executemany("INSERT INTO spatial VALUES(?,?,?,?,?)", spatial_rows)
    db.execute("INSERT INTO words(words) VALUES('rebuild')")
    db.execute("ANALYZE")
    db.commit()
    if (
        db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
        or db.execute("PRAGMA foreign_key_check").fetchone()
    ):
        raise RuntimeError("graph integrity check failed")


def build(ledger, runs, out, visual=None, reviewed_runs=None):
    from places import PlaceIndex

    if out.resolve() == ledger.resolve() or out.is_symlink():
        raise ValueError("Refusing to overwrite ledger or symlink")
    if out.exists():
        with closing(sqlite3.connect(out.resolve().as_uri() + "?mode=ro", uri=True)) as old:
            if not old.execute("SELECT 1 FROM sqlite_master WHERE name='recordings'").fetchone():
                raise ValueError("Output is not a retrieval index")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".sqlite3", delete=False) as tmp:
        target = Path(tmp.name)
    try:
        with (
            closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as src,
            closing(sqlite3.connect(target)) as db,
        ):
            src.row_factory = sqlite3.Row
            src.execute("BEGIN")
            db.executescript((HERE / "retrieval_schema.sql").read_text())
            db.execute(
                "INSERT INTO metadata VALUES(?,?)", ("ledger_sha256", sha256(src.serialize()).hexdigest())
            )
            idx = PlaceIndex.build(reviewed=ledger)
            builder = Builder(db, idx)
            # Previously approved observations are an independent read-only layer.
            # A rerun must neither erase them nor label its predictions as reviewed.
            if reviewed_runs and not reviewed_runs.keys() <= runs.keys():
                raise ValueError("A reviewed observation source needs a matching recording")
            for sid, prior in (reviewed_runs or {}).items():
                if json.loads((prior / "runtime.json").read_text())["session_id"] != sid:
                    raise ValueError("Reviewed observations belong to another recording")
                db.execute("INSERT INTO metadata VALUES(?,?)", ("review_source_sha256:"+sid,run_fingerprint(prior)))
            builder.ledger(src, {**runs, **(reviewed_runs or {})})
            if src.execute("SELECT 1 FROM sqlite_master WHERE name='physical_aliases'").fetchone():
                audit = json.loads(ledger.with_suffix(".json").read_bytes())
                if (audit["ledger_sha256"] != sha256(src.serialize()).hexdigest()
                        or audit["aliases"] != builder.physical_aliases):
                    raise ValueError("Projection report does not match ledger")
                db.execute("INSERT INTO metadata VALUES(?,?)", ("history_physical", json.dumps(audit)))
            ref_sid = json.loads((HERE / "map_index/manifest.json").read_text())["source_session"]
            builder.views(ref_sid, idx.reference_poses, "reference")
            for sid, run in runs.items():
                builder.online(sid, run)
            unresolved = db.execute("""SELECT n.id,ref.value FROM nodes n,json_each(n.evidence_refs) ref
                WHERE n.kind='Place' AND NOT EXISTS(SELECT 1 FROM nodes v WHERE v.id=ref.value)""").fetchall()
            if unresolved:
                raise ValueError(f"Unresolvable place evidence: {unresolved}")
            if visual:
                from memory_visual import build_visual

                build_visual(db, PROJECT, visual)
            finish(db)
            print(dict(db.execute("SELECT kind,count(*) FROM nodes GROUP BY kind")))
            print(
                {
                    t: db.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                    for t in ("edges", "visual", "coverage")
                }
            )
        os.replace(target, out)
    finally:
        target.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ledger", type=Path)
    p.add_argument("--run", action="append", default=[], metavar="SESSION=DIR")
    p.add_argument("--reviewed-run", action="append", default=[], metavar="SESSION=DIR",
                   help="Retain previously reviewed furniture in the history layer only")
    p.add_argument("--out", type=Path, default=DEFAULT_DB)
    p.add_argument("--visual", metavar="DEVICE", help="also build local CLIP index, e.g. cpu or cuda:0")
    args = p.parse_args()
    build(
        args.ledger or history_ledger(),
        {s: Path(d) for s, d in (value.split("=", 1) for value in args.run)},
        args.out.absolute(),
        args.visual,
        {s: Path(d) for s, d in (value.split("=", 1) for value in args.reviewed_run)},
    )
