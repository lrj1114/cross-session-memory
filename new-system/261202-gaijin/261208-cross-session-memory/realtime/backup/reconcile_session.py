#!/usr/bin/env python3
"""Incremental object and event memory in the read-only map_v1 coordinate frame."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

import numpy as np

from memory_inputs import (HERE, Dataset, Item, alignment, canonical_class, compatible, fixed_near,
                           grate_review_status, json_text, match, path_ref, project_path, read_json, same_fixed_footprint,
                           snapshot, split_groups, xy)
from sign_group_memory import apply_group, load_sites, route_sign_candidate
from object_evidence import validate_image_box
from visual_review import Reviewer, ready

EVENT_KINDS = {"human_object_interaction", "human_activity", "dynamic_object_motion"}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def connect(path):
    con = sqlite3.connect(path, timeout=60)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript((HERE / "schema.sql").read_text())
    return con


def position(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError(f"Expected a finite three dimensional position, got {value!r}")
    return value.tolist()


def register(con, config, dataset, matrix, residual, details, map_version):
    meta = {
        **config,
        "poses_path": path_ref(dataset.root / "pose/poses.txt"),
        "timestamps_path": path_ref(dataset.root / "timestamps.json"),
        "frames": len(dataset.timestamps),
        "trajectory_length_m": dataset.path_length,
        "alignment": details,
    }
    con.execute(
        "INSERT INTO sessions VALUES (?,?,?,?,?,?,?)",
        (dataset.session_id, config["seq_no"],
         config.get("captured_at") or datetime.fromtimestamp(dataset.timestamps[0], timezone.utc).isoformat(),
         map_version, json_text(matrix.tolist()), residual, json_text(meta)),
    )


def insert_entity(con, item, seq, entity_id=None):
    entity_id = entity_id or item.key
    con.execute("INSERT INTO entities VALUES (?,?,?,?,?,?,?,?,?)",
                (entity_id, item.cls, item.mobility, "live", json_text(position(item.p)),
                 seq, seq, item.desc, "group" if item.group else "object"))
    return entity_id


def add_obs(con, item, dataset, entity, decision, *, kind="seen", purpose=None, review=None):
    views = (review or {}).get("views", [])
    own_views = [v for v in views if v["session_id"] == dataset.session_id and v.get("box")]
    frame = own_views[0]["frame"] if own_views else item.box_frame
    if frame is None:
        frame = item.frames[len(item.frames) // 2]
    box = own_views[0]["box"] if own_views else item.box
    obs_id = f"{kind}:{dataset.session_id}:{entity}:{item.native_id}"
    if item.group and kind == "seen":
        members = [member for member in item.group if member.box_frame is not None and member.box
                   and validate_image_box(dataset.rgb(member.box_frame), member.box)]
        representative = max(members, key=lambda member: (member.box[2] - member.box[0]) *
                             (member.box[3] - member.box[1]), default=None)
        box = representative.box if representative else None
        if representative:
            frame = representative.box_frame
    info = {
        "item_key": item.key, "decision": decision, "source_paths": item.sources,
        "native_ids": item.native_ids, "source_class": item.cls, "source_mobility": item.mobility,
        "frames_sampled": item.frames, "purpose": purpose, "box_source": (
            "review" if own_views and box else "snapshot" if box else None
        ), "review_views": views, "desc_zh": item.desc,
    }
    if item.group:
        info["group_size"] = len(item.group)
        if kind == "seen" and box:
            info.update(box_source="group_representative", representative_native_id=representative.native_id)
    if item.semantic_review is not None:
        info["semantic_review"] = item.semantic_review
    con.execute("INSERT INTO entity_observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
        obs_id, entity, dataset.session_id, json_text(item.interval), path_ref(dataset.rgb(frame)),
        json_text(box) if box else None, item.native_id if item.native_ids and not item.group else None,
        json_text(review) if review else None, json_text(position(item.p)), kind, "live", json_text(info),
    ))


def transition(con, entity, dataset, new_status, reason, review=None):
    con.execute("UPDATE entities SET status=? WHERE entity_id=?", (new_status, entity["entity_id"]))
    views = (review or {}).get("views", [])
    current = next((v for v in views if v["session_id"] == dataset.session_id), {})
    con.execute("INSERT INTO entity_observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
        f"state:{dataset.session_id}:{entity['entity_id']}:{new_status}", entity["entity_id"], dataset.session_id,
        None, current.get("path"), None, None, json_text(review) if review else None, entity["position_m"],
        "state", new_status, json_text({"decision": reason, "review_views": views}),
    ))


def edge(con, src, dst, kind, sid, weight=1.0):
    con.execute("INSERT INTO graph_edges VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING", (src, dst, kind, sid, weight))


def insert_event(con, sid, event_id, typ, *, change=None, p, summary, paths, confidence=None,
                 human_review="pending", entity=None, related=None, timestamp=None, details=None):
    parameters = (
        event_id, sid, typ, change, json_text(position(p)), summary, json_text(list(dict.fromkeys(paths))),
        confidence, human_review, entity, related, timestamp, json_text(details or {}),
    )
    existing = con.execute("SELECT * FROM events WHERE event_id=?", (event_id,)).fetchone()
    if existing:
        if tuple(existing) != parameters:
            raise ValueError(f"Append-only event {event_id} already exists with different data")
        return False
    con.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", parameters)
    return True


def add_change(con, dataset, item, decision, old_id, new_id, review):
    sid = dataset.session_id
    eid = f"change:{sid}:{decision}:{new_id or old_id}"
    p = item.p.tolist()
    views = review.get("views", [])
    paths = [v["path"] for v in views]
    curr = [v["frame"] for v in views if v["session_id"] == sid]
    timestamp = dataset.timestamps[curr[0]] if curr else None
    summary = review.get("summary_zh") or review.get("vlm", {}).get("summary_zh") or ""
    if decision == "appeared":
        prefix = f"本期在此前空出的位置看到{item.label}。"
    elif decision == "departed":
        prefix = f"此前记录的{item.label}本期已离开原位置。"
    else:
        prefix = f"同一位置的{item.label}本期发生更换。"
    insert_event(con, sid, eid, "object_change", change=decision, p=p,
                 summary=prefix + summary, paths=paths, entity=old_id or new_id,
                 related=new_id if old_id else None, timestamp=timestamp,
                 human_review=review.get("human_review", "pending"), details=review)
    return eid


def entity_exists(con, entity):
    return bool(entity and con.execute("SELECT 1 FROM entities WHERE entity_id=?", (entity,)).fetchone())


def baseline_events(con, dataset, config):
    n = 0
    fixed_aliases = {row["native_dsg_id"]: row["entity_id"] for row in con.execute("""
        SELECT native_dsg_id,entity_id FROM entity_observations
        WHERE session_id=? AND json_extract(evidence_json,'$.decision')='fixed_supplement'
    """, (dataset.session_id,))}
    for path in config["baseline_event_paths"]:
        for e in read_json(project_path(path))["events"]:
            if e.get("session_id", dataset.session_id) != dataset.session_id:
                continue
            e = {**e, "legacy_event_path": path}
            entity = None
            candidates = []
            if e["event_type"] == "human_object_interaction":
                native_id = str(e.get("native_node_id"))
                for nearby in e.get("nearby_objects", []):
                    raw_id = nearby["entity_id"]
                    resolved = fixed_aliases.get(raw_id.rsplit(":", 1)[-1], raw_id)
                    if entity_exists(con, resolved):
                        candidates.append(resolved)
                        if raw_id.endswith(":" + native_id):
                            entity = resolved
            paths = [path_ref(dataset.rgb(f)) for f in e.get("evidence_frames", [e["frame"]])]
            n += insert_event(con, dataset.session_id, e["id"], e["event_type"], p=e["position"],
                              summary=e["summary_zh"], paths=paths, confidence=e.get("max_conf"),
                              entity=entity, timestamp=e.get("timestamp"), details=e, human_review="legacy_import")
            if entity:
                edge(con, e["id"], entity, "INTERACTED_WITH", dataset.session_id)
            elif candidates:
                edge(con, e["id"], candidates[0], "NEAR", dataset.session_id)
    if "expected_events" in config and n != config["expected_events"]:
        raise ValueError(f"Expected {config['expected_events']} baseline events, found {n}")
    return n


def seed(con, dataset, config, matrix, residual, details, map_version, items):
    register(con, config, dataset, matrix, residual, details, map_version)
    _, groups = split_groups(items)
    for item in items:
        entity_id = insert_entity(con, item, 1)
        add_obs(con, item, dataset, entity_id, "baseline")
        for duplicate in item.duplicates:
            add_obs(con, duplicate, dataset, entity_id, "fixed_supplement", purpose="single_visit_dedup")
    for group in groups:
        entity = insert_entity(con, group, 1)
        add_obs(con, group, dataset, entity, "baseline_group")
        for member in group.group:
            edge(con, member.key, entity, "IN_GROUP", dataset.session_id)
    count = baseline_events(con, dataset, config)
    return {"native_snapshot_count": len(items), "auxiliary_groups": len(groups), "baseline_events": count}


def identity_rows(con):
    return con.execute("""
        SELECT e.*, o.evidence_json, o.session_id AS observation_session_id, o.obs_id AS last_obs_id
        FROM entities e JOIN entity_observations o ON o.obs_id = (
            SELECT oo.obs_id
            FROM entity_observations oo JOIN sessions s USING (session_id)
            WHERE oo.entity_id=e.entity_id AND oo.observation_kind='seen'
            ORDER BY s.seq_no DESC,
                     (json_extract(oo.evidence_json,'$.decision') IS NOT 'fixed_supplement') DESC,
                     COALESCE(oo.native_dsg_id = json_extract(oo.evidence_json,'$.review_preferred_native_id'),0) DESC,
                     oo.obs_id DESC LIMIT 1
        )
        WHERE e.status IN ('live','archived')
          AND NOT EXISTS (
            SELECT 1 FROM sessions s, json_each(s.metadata_json,'$.rejected_background_entities') rejected
            WHERE rejected.key=e.entity_id
          )
          AND NOT EXISTS (
            SELECT 1 FROM graph_edges g WHERE g.src_id=e.entity_id AND g.edge_type='IN_GROUP'
          )
          AND NOT EXISTS (
            SELECT 1 FROM entity_observations so WHERE so.entity_id=e.entity_id
            AND json_extract(so.evidence_json,'$.sign_review.role') IN ('group','member','alias')
          )
        ORDER BY e.entity_id
    """).fetchall()


def last_identity_pool(con, catalogs):
    pool = {}
    for entity in identity_rows(con):
        stored_key = json.loads(entity["evidence_json"])["item_key"]
        # A recovering raw detection can be reconstructed from its own append-only observation.
        if stored_key not in catalogs:
            details = con.execute("SELECT * FROM entity_observations WHERE obs_id=?", (entity["last_obs_id"],)).fetchone()
            evidence = json.loads(details["evidence_json"])
            frames = evidence["frames_sampled"]
            frame = int(Path(details["source_frame_path"]).stem)
            catalogs[stored_key] = Item(
                details["native_dsg_id"] or stored_key.rsplit(":", 1)[-1], stored_key,
                details["session_id"], canonical_class(evidence["source_class"]), evidence["source_mobility"],
                np.array(json.loads(details["position_m"])), entity["desc_zh"], {},
                json.loads(details["valid_interval"]), frames, evidence["source_paths"],
                json.loads(details["bbox_2d"]) if details["bbox_2d"] else None, frame,
            )
        pool[entity["entity_id"]] = (entity, catalogs[stored_key])
    return pool


def group_absence(reviewer, item, dataset, action):
    return [reviewer.absence(member, dataset, action) for member in item.group]


def decide_group_absence(futures, action):
    members = [f.result() for f in futures]
    verdict = action if all(row["verdict"] == action for row in members) else "insufficient"
    if action == "appeared" and verdict == "insufficient" and all(
        row["verdict"] in {"appeared", "review_appeared"} for row in members
    ):
        verdict = "review_appeared"
    return {"kind": "group_" + action, "verdict": verdict, "members": members,
            "views": [v for row in members for v in row.get("views", [])]}


def archive_missed(con, dataset, seq, audit, complete):
    if not complete:
        return
    for entity in con.execute("""SELECT * FROM entities e WHERE status='live' AND NOT EXISTS (
          SELECT 1 FROM entity_observations so WHERE so.entity_id=e.entity_id
          AND json_extract(so.evidence_json,'$.sign_review.role') IN ('group','member','alias')
    )""").fetchall():
        missed = con.execute("""
            SELECT count(*) FROM sessions
            WHERE seq_no > ? AND seq_no <= ? AND json_extract(metadata_json,'$.complete_patrol') = 1
        """, (entity["last_seen_seq"], seq)).fetchone()[0]
        if missed >= 10:
            transition(con, entity, dataset, "archived", "ten_complete_patrols_unseen")
            audit.append({"entity_id": entity["entity_id"], "class_name": entity["class_name"], "decision": "archived"})


def update(con, config, dataset, matrix, residual, details, map_version,
           items, reviewer, catalogs, previous, adjudications):
    seq = config["seq_no"]
    sid = dataset.session_id
    register(con, config, dataset, matrix, residual, details, map_version)
    pool = last_identity_pool(con, catalogs)
    singles, groups = split_groups(items)
    reserved = set()
    paired_keys = set()
    todo = []
    fixed_supplements = []
    audited = []
    overrides = {(a.get("old_id"), a.get("new_key")): a for a in adjudications}
    preferred = {pair: a for pair, a in overrides.items() if all(pair)}
    item_by_key = {i.key: i for i in singles + groups}

    def current_task(new, old_id, evidence, review, group=False):
        if new.key in paired_keys or old_id in reserved:
            raise ValueError(f"Duplicate association for {old_id} / {new.key}")
        paired_keys.add(new.key)
        if old_id:
            reserved.add(old_id)
        todo.append((old_id, new, evidence, review, group))

    for (old_id, new_key), a in preferred.items():
        if not a.get("force_pair"):
            continue
        if old_id not in pool or new_key not in item_by_key:
            raise ValueError(f"Adjudicated association is missing a source: {old_id} / {new_key}")
        old_entity, old = pool[old_id]
        new = item_by_key[new_key]
        delta = xy(json.loads(old_entity["position_m"]), new.p)
        identity_exception = (
            a.get("reviewed_outside_gate") and a["review"]["verdict"] == "same" and
            old.mobility == new.mobility == "movable"
        )
        if old.group or new.group or not compatible(old.cls, new.cls) or (delta > 3.5 and not identity_exception):
            raise ValueError(f"Adjudicated pair violates matching gate: {old_id} -> {new_key}, {delta}")
        current_task(new, old_id, {"xy_m": delta, "adjudicated": True,
                                   "reviewed_outside_gate": bool(identity_exception)}, ready(a["review"]))
    fixed_keys = {row[1].key for row in todo}
    for is_group, current in [(False, singles), (True, groups)]:
        current = [item for item in current if item.key not in fixed_keys]
        associations = {}
        for status in ("live", "archived"):
            ids = [k for k, (entity, item) in pool.items()
                   if bool(item.group) == is_group and entity["status"] == status and k not in reserved]
            old_items = [pool[k][1] for k in ids]
            positions = {id(pool[k][1]): np.array(json.loads(pool[k][0]["position_m"])) for k in ids}
            indexes = [j for j in range(len(current)) if j not in associations]
            result = match(old_items, [current[j] for j in indexes], groups=is_group,
                           position=lambda item: positions[id(item)],
                           exclude={(id(pool[k][1]), b) for (k, b), a in preferred.items()
                                    if a.get("exclude_pair") and k in pool})
            for j, (i, criteria) in result.items():
                associations[indexes[j]] = (ids[i], criteria)
        for j, new in enumerate(current):
            if j not in associations:
                if not is_group:
                    near = [(j2, pair[0]) for j2, pair in associations.items() if fixed_near(new, current[j2])]
                    same = [(j2, old_id) for j2, old_id in near if same_fixed_footprint(dataset, new, current[j2])
                            and pool[old_id][0]["status"] == "live" and pool[old_id][1].mobility == "immovable"
                            and pool[old_id][1].cls == new.cls and (old_id, new.key) not in preferred]
                    if len(same) == 1:
                        j2, old_id = same[0]
                        fixed_supplements.append((new, old_id, current[j2]))
                        continue
                exact = overrides.get((None, new.key), {}).get("review")
                future = (ready(exact) if exact else group_absence(reviewer, new, previous, "appeared")
                          if is_group else reviewer.absence(new, previous, "appeared"))
                current_task(new, None, {}, future, is_group)
                continue
            old_id, criteria = associations[j]
            entity, old = pool[old_id]
            override = preferred.get((old_id, new.key))
            if override and not override.get("force_pair"):
                future = ready(override["review"])
            elif is_group:
                future = reviewer.group(old, new)
            elif entity["status"] == "live" and old.mobility == new.mobility == "immovable":
                future = ready({"verdict": "same", "reason": "compatible_fixed_facility"})
            else:
                future = reviewer.identity(old, new, criteria)
            current_task(new, old_id, criteria, future, is_group)
    missings = []
    for old_id, (entity, old) in pool.items():
        if old_id in reserved or entity["status"] != "live":
            continue
        exact = overrides.get((old_id, None), {}).get("review")
        if old.mobility == "immovable" or not config.get("complete_patrol"):
            future = ready({"verdict": "retained", "reason": "fixed_facility_or_incomplete_patrol"})
        elif exact:
            future = ready(exact)
        elif old.group:
            future = group_absence(reviewer, old, dataset, "departed")
        else:
            future = reviewer.absence(old, dataset, "departed")
        missings.append((old_id, entity, old, future))

    def observe(entity_id, new, decision, review):
        add_obs(con, new, dataset, entity_id, decision, review=review)
        for duplicate in new.duplicates:
            add_obs(con, duplicate, dataset, entity_id, "fixed_supplement", purpose="single_visit_dedup")
        for member in new.group:
            add_obs(con, member, dataset, entity_id, "group_member", kind="member", purpose=decision)

    for old_id, new, criteria, future, is_group in todo:
        review = decide_group_absence(future, "appeared") if isinstance(future, list) else future.result()
        verdict = review["verdict"]
        entity, old = pool[old_id] if old_id else (None, None)
        if old and not compatible(old.cls, new.cls):
            raise AssertionError((old.key, new.key))
        event_id = None
        if entity and (
            verdict in {"same", "group_same"}
            or (is_group and verdict == "group_unresolved" and entity["status"] == "live")
        ):
            decision = ("reactivated" if entity["status"] == "archived" else
                        "group_location_continued" if verdict == "group_unresolved" else "continued")
            p = new.p
            if not is_group and old.mobility == new.mobility == "immovable":
                n = con.execute("SELECT count(*) FROM entity_observations WHERE entity_id=? AND observation_kind='seen'",
                                (old_id,)).fetchone()[0]
                p = (n * np.array(json.loads(entity["position_m"])) + p) / (n + 1)
            con.execute("UPDATE entities SET status='live',position_m=?,last_seen_seq=? WHERE entity_id=?",
                        (json_text(position(p)), seq, old_id))
            target_id = old_id
            if decision == "reactivated":
                transition(con, entity, dataset, "live", decision, review)
        elif entity and entity["status"] == "live" and verdict == "replaced":
            target_id = insert_entity(con, new, seq)
            transition(con, entity, dataset, "replaced", "visually_verified_same_slot_replacement", review)
            edge(con, old_id, target_id, "REPLACED_BY", sid)
            decision = "replaced"
            event_id = add_change(con, dataset, new, decision, old_id, target_id, review)
        else:
            target_id = insert_entity(con, new, seq)
            decision = "pending_identity" if old_id else {
                "appeared": "appeared", "review_appeared": "review_appeared",
            }.get(verdict, "coverage_completion")
            if decision == "appeared":
                event_id = add_change(con, dataset, new, decision, None, target_id, review)
        observe(target_id, new, decision, review)
        audited.append({"class_name": new.cls, "entity_id": target_id, "old_entity_id": old_id,
                        "old_class_name": old.cls if old else None, "input_key": new.key,
                        "native_ids": new.native_ids, "members": [m.key for m in new.group],
                        "position_m": position(new.p), "decision": decision, "group": is_group, "event_id": event_id,
                        "match": criteria, "review": review})
    for new, old_id, anchor in fixed_supplements:
        add_obs(con, new, dataset, old_id, "fixed_supplement", purpose="after_hungarian")
        for duplicate in new.duplicates:
            add_obs(con, duplicate, dataset, old_id, "fixed_supplement", purpose="single_visit_dedup")
        audited.append({"class_name": new.cls, "entity_id": old_id, "old_entity_id": old_id,
                        "old_class_name": pool[old_id][1].cls, "input_key": new.key,
                        "native_ids": new.native_ids, "position_m": position(new.p), "decision": "fixed_supplement",
                        "match": {"xy_m": xy(new.p, anchor.p)}, "review": {"reason": "same_fixed_footprint"}})
    for old_id, entity, old, future in missings:
        review = decide_group_absence(future, "departed") if isinstance(future, list) else future.result()
        decision = "departed" if review["verdict"] == "departed" else "retained_unseen"
        event_id = None
        if decision == "departed":
            transition(con, entity, dataset, "departed", "visually_verified_clear_and_empty", review)
            event_id = add_change(con, dataset, old, decision, old_id, None, review)
        audited.append({"class_name": old.cls, "entity_id": old_id, "old_entity_id": old_id,
                        "group": bool(old.group), "position_m": position(old.p), "decision": decision,
                        "event_id": event_id, "review": review})
    archive_missed(con, dataset, seq, audited, config.get("complete_patrol", False))
    return audited


def load_adjudications(config, datasets):
    if not config.get("adjudications_path"):
        return [], []
    payload = read_json(project_path(config["adjudications_path"]))
    decisions, recovered = payload["decisions"], []
    for item in payload.get("recovered_observations", []):
        d = datasets[item["session_id"]]
        frame = item["frame"]
        recovered.append(Item(
            item["observation_id"], item["key"], item["session_id"], item["class_name"], item["mobility"],
            np.array(item["position_master_m"]), item["desc_zh"], {}, item.get("interval", [frame, frame]),
            item.get("frames", [frame]), [path_ref(d.rgb(f)) for f in item.get("frames", [frame])], item["box"], frame,
        ))
    return decisions, recovered


def import_events(con, source, sid):
    data = read_json(source)
    if data["session_id"] != sid:
        raise ValueError("Event file session_id does not match")
    session = con.execute("SELECT metadata_json,T_master_from_session FROM sessions WHERE session_id=?", (sid,)).fetchone()
    if not session:
        raise ValueError(f"Unknown session {sid}")
    meta = json.loads(session["metadata_json"])
    if "T_master_from_session" in data and not np.allclose(
        data["T_master_from_session"], json.loads(session["T_master_from_session"]), atol=1e-8, rtol=0
    ):
        raise ValueError("Event transform differs from the committed session transform")
    if data.get("dataset") and project_path(data["dataset"]).resolve() != project_path(meta["dataset_path"]).resolve():
        raise ValueError("Event dataset differs from the committed session dataset")
    n = 0
    for raw in data["events"]:
        event = dict(raw)
        event_id = event.get("event_id") or event.get("id")
        if event.get("session_id", sid) != sid or event["event_type"] not in EVENT_KINDS or not event_id:
            raise ValueError(f"Invalid event {event_id}")
        related = list(dict.fromkeys(event.get("related_entity_ids") or ([event["entity_id"]] if event.get("entity_id") else [])))
        if any(not entity_exists(con, i) for i in related):
            raise ValueError(f"Unknown event entity {related!r} in {event_id}")
        n += insert_event(con, sid, event_id, event["event_type"], p=event["position_m"],
                          summary=event["summary_zh"], paths=[path_ref(project_path(p)) for p in event["evidence_paths"]],
                          confidence=event.get("confidence"), human_review=event.get("human_review") or "pending",
                          entity=related[0] if related else None, timestamp=event.get("event_time_s") or event.get("timestamp"),
                          details=event.get("details_json") or event.get("metadata"))
        if event["event_type"] == "human_object_interaction":
            for i in related:
                edge(con, event_id, i, "INTERACTED_WITH", sid)
    meta["stage4"] = {"source_path": path_ref(source), "sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                      "event_counts": dict(Counter(e["event_type"] for e in data["events"])),
                      "run_metadata": data.get("summary") or data.get("counts") or {}}
    con.execute("UPDATE sessions SET metadata_json=? WHERE session_id=?", (json_text(meta), sid))
    return n


def run_stage4(args, con):
    row = con.execute("SELECT seq_no,metadata_json FROM sessions WHERE session_id=?", (args.session,)).fetchone()
    if row["seq_no"] == 1:
        return 0
    config = json.loads(row["metadata_json"])
    if args.reuse_stage4:
        source = HERE / "stage4" / "results" / args.session / "events.json"
        if not source.is_file():
            raise FileNotFoundError(source)
    elif not config.get("stage4"):
        output = args.out.resolve() / "within-session" / args.session
        source = output / "events.json"
        entry = HERE / "stage4" / "build_session_events.py"
        base = [sys.executable, "-B", str(entry)]
        common = ["--session-id", args.session, "--ledger", str(args.db.resolve()), "--output", str(output)]
        raw = ["--dataset", str(project_path(config["dataset_path"]))]
        vlm = ["--vlm-url", args.vlm_url] if args.vlm_url else []
        updates = []
        for key, flag in [("legacy_episodes_path", "--episodes"), ("stage4_evidence_reviews_path", "--evidence-reviews")]:
            if config.get(key):
                updates.extend([flag, str(project_path(config[key]))])
        subprocess.run(base + ["human-review", *common, *raw, *vlm,
                               "--humans-log", str(project_path(config["humans_path"]))], check=True)
        subprocess.run(base + ["humans", *common, *raw, *updates], check=True)
        subprocess.run(base + ["vehicles", *common, *raw, *vlm, "--device", args.device], check=True)
        subprocess.run(base + ["combine", *common], check=True)
    else:
        print(f"{args.session} within-session events already committed.")
        return 0
    with con:
        con.execute("BEGIN IMMEDIATE")
        return import_events(con, source, args.session)


def session_run(con, args):
    start = time.monotonic()
    doc = read_json(args.inputs)
    config_by_id = {s["session_id"]: s for s in doc["sessions"]}
    config = config_by_id[args.session]
    baseline = min(config_by_id.values(), key=lambda c: c["seq_no"])
    sid, seq = config["session_id"], config["seq_no"]
    with con:
        con.execute("BEGIN IMMEDIATE")
        if con.execute("SELECT 1 FROM sessions WHERE session_id=?", (sid,)).fetchone():
            print(f"{sid} already committed. No ledger rows appended.")
            return
        existing = con.execute("SELECT * FROM sessions ORDER BY seq_no").fetchall()
        if len(existing) + 1 != seq:
            raise ValueError(f"Expected next session sequence {len(existing) + 1}, got {seq}")
        if any(row["map_version"] != doc["map_version"] for row in existing):
            raise ValueError("This update requires the existing master coordinate frame")
        matrix, residual, details = alignment(config, baseline)
        if not args.legacy_snapshot:
            configured = config.get("snapshot_quality_path")
            packaged = project_path(config["snapshot_db"]).with_name("snapshot-quality.json")
            previous_quality = HERE / "snapshot-quality" / f"{sid}.json"
            generated = Path(args.out).resolve() / "snapshot-quality" / f"{sid}.json"
            candidates = ([project_path(configured)] if configured else []) + [packaged, generated, previous_quality]
            quality = next((path for path in candidates if path.is_file() and
                            grate_review_status(config, read_json(path))), None)
            if quality is None:
                quality = generated
                prior = next((path for path in candidates if path != generated and path.is_file()), None)
                mode = ["--grates-only", "--quality-base", str(prior)] if prior else ([] if seq > 1 else ["--grates-only"])
                subprocess.run([sys.executable, "-B", str(HERE / "snapshot_quality.py"), sid,
                                "--inputs", str(args.inputs), "--out", str(quality.parent), *mode], check=True)
            config = {**config, "snapshot_quality_path": path_ref(quality), "require_grate_review": True}
        dataset, items = snapshot(config, matrix)
        native_snapshot_count = len(items)
        print(f"{sid}: {len(items)} native objects; alignment median {residual:.3f} m", flush=True)
        if seq == 1:
            summary = seed(con, dataset, config, matrix, residual, details, doc["map_version"], items)
            audited = []
        else:
            sign_reviews = {}
            sign_site_paths = doc.get("entrance_sign_sites", [])
            if not sign_site_paths and doc.get("entrance_sign_site"):
                sign_site_paths = [doc["entrance_sign_site"]]
            if seq > 2 and sign_site_paths:
                from sign_group_detection import recover_sign_groups
                sites = load_sites(map(project_path, sign_site_paths))
                sign_reviews = recover_sign_groups(dataset, sites, device=args.device)
                ordinary = []
                for item in items:
                    route = route_sign_candidate(item.cls, item.mobility, item.p, sites, sign_reviews)
                    if route is None:
                        ordinary.append(item)
                        continue
                    site_id, confirmed = route
                    if not confirmed:
                        sign_reviews[site_id].setdefault("ordinary_candidates", []).append({
                            "item_key": item.key, "class_name": item.cls, "position_m": position(item.p),
                            "frame": item.box_frame, "bbox": item.box, "source_paths": item.sources,
                        })
                items = ordinary
            datasets = {sid: dataset}
            catalogs = {}
            prior_ids = {r["observation_session_id"] for r in identity_rows(con)}
            previous_row = next((row for row in reversed(existing)
                                 if json.loads(row["metadata_json"]).get("complete_patrol")), existing[-1])
            prior_ids.add(previous_row["session_id"])
            for row in existing:
                if row["session_id"] not in prior_ids:
                    continue
                prior = json.loads(row["metadata_json"])
                earlier, raw = snapshot(prior, np.array(json.loads(row["T_master_from_session"])))
                datasets[earlier.session_id] = earlier
                _, groups = split_groups(raw)
                catalogs.update({item.key: item for item in raw + groups})
            previous = datasets[previous_row["session_id"]]
            evidence = read_json(project_path(config["evidence_hints_path"])) if config.get("evidence_hints_path") else {}
            adjudications, recovered = load_adjudications(config, datasets)
            if config.get("snapshot_quality_path") and sid == "20260827_151638":
                adjudications += read_json(HERE / "snapshot-quality" / "0813-0827-reviewed-sign.json")
                reviewed_change = HERE / "appearance-review" / "confirmed-0827.json"
                if reviewed_change.is_file():
                    adjudications += read_json(reviewed_change)
            reviewer = Reviewer(datasets, Path(args.out) / "vlm-cache", args.device, args.vlm_url, evidence)
            try:
                audited = update(con, config, dataset, matrix, residual, details, doc["map_version"],
                                 items + recovered, reviewer, catalogs, previous, adjudications)
            finally:
                reviewer.close()
            summary = {
                "native_snapshot_count": native_snapshot_count, "supplemental_observations": len(recovered),
                "decisions": dict(Counter(r["decision"] for r in audited)),
                "incompatible_pairs": sum(not compatible(r["class_name"], r["old_class_name"])
                                          for r in audited if r.get("old_class_name")),
                "explicit_cross_class_pairs": sum(r["class_name"] != r["old_class_name"]
                                                 for r in audited if r.get("old_class_name")),
                "visual_review": reviewer.stats,
            }
            if sign_reviews:
                summary["entrance_sign_reviews"] = {
                    site_id: apply_group(con, sid, seq, dataset.root, sites[site_id], review)
                    for site_id, review in sign_reviews.items()
                }
                summary["entrance_sign_unresolved_candidates"] = {
                    site_id: len(review.get("ordinary_candidates", []))
                    for site_id, review in sign_reviews.items()
                }
        if config.get("require_grate_review"):
            grate_rows = read_json(project_path(config["snapshot_quality_path"]))["grate_review"]
            summary["grate_review"] = dict(Counter(r["verdict"] for r in grate_rows.values()))
            summary["grate_review_path"] = config["snapshot_quality_path"]
        if seq > 2:
            missing = []
            for row in con.execute("""
                SELECT obs_id, source_frame_path, bbox_2d
                FROM entity_observations WHERE session_id=? AND observation_kind IN ('seen','member')
            """, (sid,)):
                path = project_path(row["source_frame_path"]) if row["source_frame_path"] else None
                box = json.loads(row["bbox_2d"]) if row["bbox_2d"] else None
                if not path or not validate_image_box(path, box):
                    missing.append(row["obs_id"])
            path = Path(args.out) / f"object-evidence-pending-{sid}.json"
            if missing or path.exists():
                write_json(path, {"session_id": sid, "missing_object_evidence": missing})
            if missing:
                raise ValueError(f"{sid}: {len(missing)} positive observations lack framed RGB evidence. See {path}")
        report = {"session_id": sid, "seq_no": seq, "alignment": details, "summary": summary,
                  "elapsed_s": round(time.monotonic() - start, 2), "decisions": audited}
        # Preserve the trace before the transaction commits. The filename is session specific.
        write_json(Path(args.out) / f"audit-{sid}.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "decisions"}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    reviewed = HERE / "master_memory-reviewed.sqlite3"
    parser.add_argument("--db", type=Path, default=reviewed if reviewed.exists() else HERE / "master_memory.sqlite3")
    parser.add_argument("--out", type=Path, default=HERE / "audit")
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, help_text in [
        ("update", "Atomically ingest one session of objects"),
        ("run", "Update objects, extract within-session events, and append them"),
    ]:
        run = modes.add_parser(mode, help=help_text)
        run.add_argument("session")
        run.add_argument("--inputs", type=Path, default=HERE / "session_inputs.json")
        run.add_argument("--device", default="cuda:0")
        run.add_argument("--vlm-url")
        run.add_argument("--legacy-snapshot", action="store_true", help="Replay the original pre-quality snapshot")
        if mode == "run":
            run.add_argument("--reuse-stage4", action="store_true", help="Import the saved within-session result")
    events = modes.add_parser("import-events", help="Append completed within-session VLM event results")
    events.add_argument("session")
    events.add_argument("source", type=Path)
    args = parser.parse_args()
    con = connect(args.db)
    try:
        if args.mode in {"update", "run"}:
            session_run(con, args)
            if args.mode == "run":
                n = run_stage4(args, con)
                print(f"{args.session}: appended {n} within-session events")
        else:
            with con:
                con.execute("BEGIN IMMEDIATE")
                n = import_events(con, args.source, args.session)
            print(f"{args.session}: appended {n} within-session events")
    finally:
        con.close()


if __name__ == "__main__":
    main()
