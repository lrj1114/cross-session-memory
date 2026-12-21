"""Reconstruct identities from same-session evidence, keeping native observations immutable.

The isolated baseline and multi-session projection are separate artifacts.
Only the former can seed an evaluation against a later recording.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from workspace_paths import HERE, PROJECT, CROSS_SESSION

SOURCE = HERE / "backup/master_memory-reviewed.sqlite3"
NAMES = {
    "fire_cabinet": "灭火器箱",
    "trash_can": "垃圾桶",
    "sign": "标牌",
    "drain_grate": "排水格栅",
    "unclassified": "竖直结构（待复核）",
}
MOBILITY = {"fire_cabinet": "immovable", "trash_can": "movable", "unclassified": "immovable"}


def ground_description(reason):
    """Describe only properties measured on the consolidated object."""
    return {
        "continuous_slots": "排水格栅。多个视角的地面投影重合，可见连续排列的槽纹。",
        "round_cover": "圆形井盖。多个视角的地面投影重合，俯视校正后可见圆形边缘。",
        "same_footprint": "井盖或格栅。多帧观测落在同一片地面，具体形状待复核。",
    }.get(reason)


def pack(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def read_source(ledger):
    db = sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def vertical_conflict(row):
    """Reject an implausible ground label without inventing a door instance."""
    if row["original"] != "drain_grate" or not row["views"]:
        return False
    for view in row["views"]:
        context = view.get("context", {})
        if not (
            view.get("valid_ratio", 0) >= 0.60
            and (view.get("spread_m") or 0) >= 0.75
            and (view.get("height_box_m") or 0) >= 1.20
            and context
            and max(context, key=context.get) in {"door", "glass", "wall", "window"}
        ):
            return False
    return True


def plan(db, ground, category, sessions):
    """Assign identity only after independent within-session proof.

    If historical links would collapse objects seen separately in any other
    session, leave that proposed merge pending. Do not chain through a shared ID.
    """
    ids = {
        r["entity_id"]: dict(r)
        for r in db.execute("SELECT * FROM entities WHERE first_seen_seq<=?", (len(sessions),))
    }
    presence = defaultdict(set)
    for sid, eid in db.execute(
        "SELECT session_id,entity_id FROM entity_observations WHERE observation_kind='seen'"
    ):
        if sid in sessions:
            presence[sid].add(eid)
    groups = [dict(m, session_id=sid) for sid, review in ground.items() for m in review["merges"]]
    groups.extend(category["merges"])
    # A reviewed pair chooses the representative even if a later scan also
    # proposes that pair. Keep the same class and cross-session checks below.
    for review in json.loads((HERE / "reviews/object-merges.json").read_bytes()):
        sid, members = review["session_id"], set(review["members"])
        if not members <= presence.get(sid, set()):
            continue
        groups = [g for g in groups if g["session_id"] != sid or set(g["members"]) != members]
        groups.append(review)
    groups.sort(key=lambda g: sessions[g["session_id"]]["seq_no"])
    aliases, changes, pending = {}, {}, []
    accepted = []
    for g in groups:
        sid, primary = g["session_id"], g["primary"]
        members = set(g["members"])
        if primary not in members or len(members) < 2 or not members <= presence[sid]:
            raise ValueError("Missing original observation in proposed merge")
        if any(
            category["corrections"].get(e, {}).get("target", ids[e]["class_name"]) != g["target"]
            for e in members
        ):
            raise ValueError("Inconsistent target classes")
        # A+B and B+C on different days cannot prove A+C. Require a joint
        # observation covering the entire linked family before growing it.
        roots = {aliases.get(e, e) for e in members}
        linked = roots | {e for e, root in aliases.items() if root in roots}
        if len(roots) > 1 and not linked <= members:
            pending.append(g)
            continue
        # Do not let evidence from another day create a within-session join.
        if any(
            len(seen & members) > 1
            and not any(p["session_id"] == day and (seen & members) <= set(p["members"]) for p in groups)
            for day, seen in presence.items()
        ):
            pending.append(g)
            continue
        winner = min(roots, key=lambda e: (ids[e]["first_seen_seq"], e != aliases.get(primary, primary), e))
        if any(root != winner and root in aliases.values() for root in roots):
            pending.append(g)
            continue
        for e in sorted(members - {winner}):
            aliases[e] = winner
        if ids[winner]["class_name"] != g["target"]:
            changes[winner] = g["target"]
        accepted.append(dict(g, entity_id=winner))
    # An invalid depth fit alone (e.g. missing pixels) never changes a label.
    # Keep any entity with a credible ground observation, even on another visit.
    by_entity = defaultdict(list)
    for row in category.get("rows", []):
        if row["session_id"] in sessions:
            by_entity[row["entity_id"]].append(row)
    held = {}
    for eid, rows in by_entity.items():
        if eid in aliases or eid in aliases.values() or ids[eid]["class_name"] != "drain_grate":
            continue
        if all(
            row["obs_id"] in ground[row["session_id"]].get("invalid", []) and vertical_conflict(row)
            for row in rows
        ):
            changes[eid] = "unclassified"
            held[eid] = dict(reason="vertical_ground_conflict", observations=[row["obs_id"] for row in rows])
    return dict(
        aliases=aliases,
        groups=accepted,
        changes=changes,
        held=held,
        pending=pending,
        sessions=list(sessions),
        category_summary=category["summary"],
        conflicts=category["conflicts"],
        ground=ground,
    )


def insert(db, table, record):
    names = ",".join(record)
    db.execute(f"INSERT INTO {table} ({names}) VALUES ({','.join('?' * len(record))})", list(record.values()))


def project(src, dst, sessions, report):
    dst.executescript((HERE / "backup/schema.sql").read_text())
    dst.executescript("""
      CREATE TABLE physical_aliases(old_id TEXT PRIMARY KEY,entity_id TEXT NOT NULL REFERENCES entities);
      CREATE TABLE physical_sources(obs_id TEXT PRIMARY KEY, canonical_obs_id TEXT NOT NULL REFERENCES entity_observations,
                                    original_json TEXT NOT NULL);
    """)
    for row in sessions.values():
        insert(dst, "sessions", row)
    aliases = report["aliases"]
    groups = {(g["session_id"], g["entity_id"]): g for g in report["groups"]}
    catalog = {
        r["entity_id"]: dict(r)
        for r in src.execute("SELECT * FROM entities WHERE first_seen_seq<=?", (len(sessions),))
    }
    events = [dict(r) for r in src.execute("SELECT * FROM events") if r["session_id"] in sessions]
    inputs = defaultdict(list)
    for rec in src.execute("SELECT * FROM entity_observations ORDER BY rowid"):
        if rec["session_id"] not in sessions:
            continue
        eid = rec["entity_id"]
        inputs[rec["session_id"], aliases.get(eid, eid)].append(dict(rec))
    observations = []
    originals = {}
    has_reviews = src.execute("SELECT 1 FROM sqlite_master WHERE name='observation_box_reviews'").fetchone()
    reviewed = (
        {r[0] for r in src.execute("SELECT obs_id FROM observation_box_reviews")} if has_reviews else set()
    )
    for (sid, eid), rows in inputs.items():
        g = groups.get((sid, eid))
        if not g:
            for row in rows:
                if eid in report["held"] and row["observation_kind"] == "seen":
                    originals[row["obs_id"]] = [row.copy()]
                    desc = json.loads(row["evidence_json"])
                    desc.update(
                        desc_zh=NAMES["unclassified"],
                        source_class="unclassified",
                        physical_decision=report["held"][eid]["reason"],
                    )
                    row["evidence_json"] = pack(desc)
                row["entity_id"] = eid
                observations.append(row)
            continue
        seen = [r for r in rows if r["observation_kind"] == "seen"]
        if any(r["observation_kind"] != "seen" for r in rows):
            raise ValueError("Cannot consolidate a state transition or group member")
        # Preserve the primary's stable observation key and original provenance.
        main = max(
            seen,
            key=lambda r: (
                r["obs_id"] in reviewed,
                r["obs_id"] == g.get("preferred_obs_id"),
                r["entity_id"] == eid,
                r["entity_id"] == g["primary"],
                r["source_frame_path"] is not None,
            ),
        )
        g["selected_obs_id"] = main["obs_id"]
        row = dict(main, entity_id=eid)
        originals[row["obs_id"]] = seen
        desc = json.loads(row["evidence_json"])
        desc.update(physical_sources=[r["obs_id"] for r in seen], physical_decision=g["reason"])
        if "frame" in g and row["obs_id"] not in reviewed:
            frame = g["frame"]
            source = Path(json.loads(sessions[sid]["metadata_json"])["dataset_path"]) / f"rgb/{frame:06d}.png"
            if not (PROJECT / source).is_file():
                raise FileNotFoundError(source)
            row.update(
                source_frame_path=str(source), bbox_2d=pack(g["box"]), position_m=pack(g["position_m"])
            )
            intervals = [json.loads(r["valid_interval"]) for r in seen if r["valid_interval"]]
            row["valid_interval"] = pack(
                [min([frame] + [i[0] for i in intervals]), max([frame] + [i[1] for i in intervals])]
            )
            desc.update(
                box_source="physical_cover", frames_sampled=sorted(set(g["support_frames"]) | {frame})
            )
        elif row["obs_id"] in reviewed:
            ref = src.execute(
                "SELECT * FROM observation_box_reviews WHERE obs_id=?", (row["obs_id"],)
            ).fetchone()
            row.update(source_frame_path=ref["source_frame_path"], bbox_2d=ref["bbox_2d"])
            desc.update(box_source="reviewed")
        if eid in report["changes"]:
            desc.update(desc_zh=NAMES[g["target"]], source_class=g["target"])
        g.update(
            frame=int(Path(row["source_frame_path"]).stem),
            box=json.loads(row["bbox_2d"]),
            position_m=json.loads(row["position_m"]),
        )
        row["evidence_json"] = pack(desc)
        observations.append(row)
    history = defaultdict(list)
    for row in observations:
        history[row["entity_id"]].append(row)
    for eid, item in catalog.items():
        if eid in aliases:
            continue
        timeline = sorted(history[eid], key=lambda r: sessions[r["session_id"]]["seq_no"])
        seen = [r for r in timeline if r["observation_kind"] == "seen"]
        if seen and (eid in aliases.values() or len(sessions) == 1):
            item.update(
                position_m=seen[-1]["position_m"],
                last_seen_seq=sessions[seen[-1]["session_id"]]["seq_no"],
                status=timeline[-1]["status_after"],
            )
        if eid in report["changes"]:
            cls = report["changes"][eid]
            item.update(class_name=cls, desc_zh=NAMES[cls], mobility=MOBILITY.get(cls, item["mobility"]))
        insert(dst, "entities", item)
    dst.executemany("INSERT INTO physical_aliases VALUES(?,?)", aliases.items())
    for obs in observations:
        insert(dst, "entity_observations", obs)
        for initial in originals.get(obs["obs_id"], []):
            dst.execute(
                "INSERT INTO physical_sources VALUES(?,?,?)",
                (initial["obs_id"], obs["obs_id"], pack(initial)),
            )
    for event in events:
        for field in ("entity_id", "related_entity_id"):
            event[field] = aliases.get(event[field], event[field])
        insert(dst, "events", event)
    for edge in src.execute("SELECT * FROM graph_edges"):
        if edge["session_id"] not in sessions:
            continue
        a, b = (aliases.get(k, k) for k in (edge["src_id"], edge["dst_id"]))
        if a != b:
            dst.execute(
                """INSERT INTO graph_edges VALUES(?,?,?,?,?)
             ON CONFLICT(src_id,dst_id,edge_type,session_id) DO UPDATE SET weight=max(weight,excluded.weight)""",
                (a, b, edge["edge_type"], edge["session_id"], edge["weight"]),
            )
    schema = src.execute("SELECT sql FROM sqlite_master WHERE name='observation_box_reviews'").fetchone()
    if schema:
        dst.execute(schema[0])
        keep = {r["obs_id"] for r in observations}
        for review in src.execute("SELECT * FROM observation_box_reviews"):
            if review["obs_id"] in keep:
                insert(dst, "observation_box_reviews", dict(review))
    if (
        dst.execute("PRAGMA foreign_key_check").fetchall()
        or dst.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
    ):
        raise ValueError("Invalid physical ledger")
    dst.commit()


def build(
    ledger,
    out,
    *,
    phase1=False,
    category=None,
    device="cuda:0",
    root=CROSS_SESSION / "sessions",
    proposals=None,
):
    from history_ground import Camera, detections, ground_rows, review

    out.mkdir(parents=True, exist_ok=True)
    name = "phase1" if phase1 else "ledger"
    path = out / (name + ".sqlite3")
    if path.resolve() == ledger.resolve():
        raise ValueError("Use an independent history projection")
    with closing(read_source(ledger)) as src:
        sessions = {
            r["session_id"]: dict(r)
            for r in src.execute("SELECT * FROM sessions ORDER BY seq_no")
            if not phase1 or r["seq_no"] == 1
        }
        if category is None:
            from phase1_category_review import extract, report

            category = report(
                extract(ledger, device=device, session_id=next(iter(sessions)) if phase1 else None), ledger
            )
        if set(category["summary"]) != set(sessions):
            raise ValueError("Category scan does not match the selected sessions")
        ground = {}
        for sid, r in sessions.items():
            native = PROJECT / Path(json.loads(r["metadata_json"])["dataset_path"])
            folder = root / sid if (root / sid / "camera_info.json").is_file() else native
            cam = Camera(folder, json.loads(r["T_master_from_session"]))
            rows = ground_rows(src, sid)
            boxes = (
                json.loads((proposals / (sid + ".json")).read_bytes())
                if proposals
                else detections(cam, rows, device)
            )
            ground[sid] = review(cam, rows, boxes)
        audit = plan(src, ground, category, sessions)
        audit["source_sha256"] = sha256(ledger.read_bytes()).hexdigest()
        with TemporaryDirectory(dir=out) as tmp:
            staged = Path(tmp) / path.name
            with closing(sqlite3.connect(staged)) as dst:
                project(src, dst, sessions, audit)
            audit["ledger_sha256"] = sha256(staged.read_bytes()).hexdigest()
            staged.replace(path)
    (out / (name + ".json")).write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    (out / (name + "-categories.json")).write_text(json.dumps(category, ensure_ascii=False, indent=2))
    return audit


def _select_evidence(record, proof):
    frame = proof["frame"]
    url = f"/frame?session={proof['session_id']}&index={frame}"
    position = proof["position_m"]
    if "box" in record:
        # The mesh wireframe is in master coordinates, independently of the image crop.
        if record.get("box_segments"):
            delta = [a - b for a, b in zip(position, record["position"], strict=True)]
            record["box_segments"] = [
                [None if x is None else x + d for x, d in zip(segment, delta, strict=True)]
                for segment in record["box_segments"]
            ]
        record.update(box=proof["box"], thumbnail_kind="physical_evidence")
    else:
        record.update(bbox=proof["box"])
    record.update(frame=frame, frame_url=url, position=position)


def apply_history_map(data, run, *, report=None):
    """Consolidate each view independently. Published indices and old links stay stable."""
    if report is None:
        path = run / "history-physical.json"
        if not path.is_file():
            return
        report = json.loads(path.read_bytes())
    if report["source_sha256"] != sha256(SOURCE.read_bytes()).hexdigest():
        raise ValueError("Historical map and projection have different sources")
    views = data["session_views"]
    if set(report["sessions"]) != set(views) - {"all"}:
        raise ValueError("Historical views do not cover the projected sessions")
    objects = {o["id"]: o for o in data["objects"]}
    aliases = report["aliases"]
    affected = set(aliases.values()) | set(report["changes"])
    proofs = {(g["session_id"], g["entity_id"]): g for g in report["groups"]}
    retired = {}
    timelines = defaultdict(dict)
    # A consolidated object may have an unmerged observation on another day.
    # Select the native primary first and preserve any such singleton visit.
    for oid in sorted(views["all"]["object_ids"], key=lambda k: objects[k]["memory_entity_id"] in aliases):
        obj = objects[oid]
        eid = obj["memory_entity_id"]
        root = aliases.get(eid, eid)
        if root not in affected:
            continue
        for visit in obj.get("history", []):
            sid = visit["session_id"]
            if sid in timelines[root]:
                continue
            item = deepcopy(visit)
            if proof := proofs.get((sid, root)):
                _select_evidence(item, proof)
            timelines[root][sid] = item
    for period, view in views.items():
        groups = defaultdict(list)
        for key in view["object_ids"]:
            obj = objects[key]
            eid = obj["memory_entity_id"]
            root = aliases.get(eid, eid)
            if root in affected:
                groups[root].append(obj)
        for root, rows in groups.items():
            keep = next((o for o in rows if o["memory_entity_id"] == root), rows[0])
            sid = period if period != "all" else report["sessions"][keep["observed_phase"] - 1]
            proof = proofs.get((sid, root))
            if period != "all" and len(rows) > 1 and not proof:
                raise ValueError(f"No independent evidence for {root} in {sid}")
            if proof:
                _select_evidence(keep, proof)
                if note := proof.get("review_note_zh"):
                    keep["safety"] = {**(keep.get("safety") or {}), "review_note_zh": note}
                if caption := ground_description(proof["reason"]):
                    # The old caption could describe only one fragment.
                    keep["description"] = caption
                    keep["safety"] = {
                        **(keep.get("safety") or {}),
                        "description_zh": caption,
                        "review_note_zh": f"同一块设施有 {len(proof['support_frames'])} 帧整框支持",
                    }
            keep.update(
                memory_entity_id=root,
                entity_subject=root,
                history=[
                    deepcopy(timelines[root][day]) for day in report["sessions"] if day in timelines[root]
                ],
            )
            if root in report["changes"]:
                cls = report["changes"][root]
                title = NAMES[cls]
                note = "高度与地面不符，保留原图待复核" if cls == "unclassified" else "多角度复核"
                keep.update(
                    class_name=cls,
                    class_zh=title,
                    description=title,
                    mobility=MOBILITY[cls],
                    key_facility=cls == "fire_cabinet",
                    mobility_method="physical_review",
                    mobility_reason=note,
                    safety=dict(
                        name_en=cls,
                        name_zh=title,
                        category_zh=title,
                        description_zh=title,
                        review_note_zh=note,
                    ),
                )
            native = list(dict.fromkeys(k for o in rows for k in o.get("merged_native_ids", [])))
            if native:
                keep.update(merged_native_ids=native, merged_native_count=len(native))
            retired.update({o["id"]: keep["id"] for o in rows if o is not keep})
        view["object_ids"] = [k for k in view["object_ids"] if k not in retired]
        count = len(view["object_ids"])
        if period == "all":
            singles = sum(objects[k].get("entity_kind") == "object" for k in view["object_ids"])
            view["note"] = (
                f"主账本 · {singles} 个在库单体和 {count - singles} 个密集组 · {len(view['event_ids'])} 条事件"
            )
        else:
            # Earlier passes may already have consolidated groups in this view.
            view["note"] = re.sub(r"^\d+ 个物体", f"{count} 个物体", view["note"])
    data["objects"] = [o for o in data["objects"] if o["id"] not in retired]
    data["object_aliases"] = {k: retired.get(v, v) for k, v in data["object_aliases"].items()} | retired
    data["entity_aliases"] = aliases
    data["meta"]["objects_count"] = len(views["all"]["object_ids"])
    # Build per-session lookup from surviving id / entity_id / short_id / merged_native_ids -> surviving object
    surviving_by_id = {o["id"]: o for o in data["objects"]}
    session_lookups = {}
    for period, view in views.items():
        lookup = {}
        for oid in view["object_ids"]:
            obj = surviving_by_id.get(oid)
            if not obj:
                continue
            eid = obj.get("memory_entity_id") or ""
            for key in (oid, eid, eid[-6:] if eid else ""):
                if key:
                    lookup.setdefault(str(key), obj)
            for nid in obj.get("merged_native_ids") or []:
                s = str(nid)
                lookup.setdefault(s, obj)
                if len(s) >= 6:
                    lookup.setdefault(s[-6:], obj)
        session_lookups[period] = lookup

    for event in data["events"] + data.get("recheck_events", []):
        if not isinstance(event, dict):
            continue
        for field in ("entity_id", "related_entity_id"):
            if event.get(field) in aliases:
                event[field] = aliases[event[field]]
        raw_nearby = event.get("nearby_objects")
        if not raw_nearby:
            continue
        ev_sid = event.get("session_id")
        lookup = session_lookups.get(ev_sid) or session_lookups.get("all") or {}
        all_lookup = session_lookups.get("all") or {}
        ev_pos = event.get("position")
        nearby = {}
        changed = False
        for ref in raw_nearby:
            old = ref.get("entity_id") or ""
            root = aliases.get(old, old)
            oid = ref.get("object_id")
            mapped_oid = data["object_aliases"].get(oid, oid) if oid else None
            short = ref.get("short_id") or (root[-6:] if root else "")
            target = (
                (lookup.get(str(mapped_oid)) if mapped_oid else None)
                or (lookup.get(str(root)) if root else None)
                or (lookup.get(str(old)) if old else None)
                or (lookup.get(str(short)) if short else None)
                or (all_lookup.get(str(mapped_oid)) if mapped_oid else None)
                or (all_lookup.get(str(root)) if root else None)
            )
            if target is None:
                # Referenced object was removed/filtered during consolidation; drop stale ghost link
                changed = True
                continue
            t_eid = target.get("memory_entity_id") or root
            t_oid = target["id"]
            t_short = t_eid[-6:] if t_eid else short
            t_pos = target.get("position") or ref.get("position")
            t_cls = target.get("class_name") or ref.get("class_name")
            t_name = target.get("class_zh") or ref.get("name_zh")
            t_mob = target.get("mobility") or ref.get("mobility")
            if (
                t_eid != ref.get("entity_id")
                or t_oid != ref.get("object_id")
                or t_pos != ref.get("position")
                or t_name != ref.get("name_zh")
            ):
                changed = True
            updated = dict(
                ref,
                entity_id=t_eid,
                object_id=t_oid,
                short_id=t_short,
                class_name=t_cls,
                name_zh=t_name,
                mobility=t_mob,
                position=t_pos,
            )
            if ev_pos and t_pos and len(ev_pos) >= 2 and len(t_pos) >= 2:
                dist = ((ev_pos[0] - t_pos[0]) ** 2 + (ev_pos[1] - t_pos[1]) ** 2) ** 0.5
                updated["distance_m"] = round(dist, 2)
            if t_oid in nearby:
                changed = True
                continue
            nearby[t_oid] = updated
        if changed:
            event["nearby_objects"] = list(nearby.values())
            event["nearby_summary"] = "、".join(f"{x['name_zh']} (#{x['short_id']})" for x in nearby.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase1", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--root", type=Path, default=CROSS_SESSION / "sessions")
    args = parser.parse_args()
    audit = build(**vars(args))
    print("Consolidated", len(audit["groups"]), "groups, retired", len(audit["aliases"]), "aliases")


if __name__ == "__main__":
    main()
