"""Commit multi-view A-frame sign evidence without editing older observations."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
SITE_PATH = HERE / "sign-review" / "site.json"
SITE_PATHS = (SITE_PATH, SITE_PATH.with_name("entrance-left-site.json"))
HISTORICAL_REVIEW = HERE / "sign-review" / "entrance-a-frame.json"
SIGN_CLASSES = {"temporary_sign", "sign"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_sites(paths=SITE_PATHS):
    sites = {}
    for path in paths:
        site = read_json(path)
        if site["id"] in sites:
            raise ValueError(f"Duplicate sign survey site: {site['id']}")
        sites[site["id"]] = site
    return sites


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def frame_ref(root, frame):
    if type(frame) is not int or frame < 0:
        raise ValueError("Expected a non-negative source frame")
    rgb = root / "rgb"
    for suffix in (".png", ".jpg"):
        path = rgb / f"{frame:06d}{suffix}"
        if path.is_file():
            return path.relative_to(PROJECT).as_posix()
    raise FileNotFoundError(f"Sign evidence frame {frame} is missing from {root}")


def valid_box(value, width, height):
    return (isinstance(value, list) and len(value) == 4 and
            all(isinstance(x, (int, float)) and math.isfinite(x) for x in value) and
            0 <= value[0] < value[2] <= width and 0 <= value[1] < value[3] <= height)


def store_observation(db, sid, eid, observation_key, kind, status, point, evidence, *,
                      path=None, box=None, frames=None, native=None):
    oid = f"{kind}:{sid}:{eid}:sign-review:{observation_key}"
    values = (oid, eid, sid, json_text(frames) if frames is not None else None, path,
              json_text(box) if box is not None else None, native, None, json_text(point),
              kind, status, json_text(evidence))
    existing = db.execute("SELECT * FROM entity_observations WHERE obs_id=?", (oid,)).fetchone()
    if existing:
        if tuple(existing) != values:
            raise ValueError(f"Conflicting sign evidence for {oid}")
        return
    db.execute("INSERT INTO entity_observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", values)


def store_entity(db, eid, seq, point, description, kind):
    db.execute("""INSERT INTO entities(entity_id,class_name,mobility,status,position_m,
                  first_seen_seq,last_seen_seq,desc_zh,entity_kind)
                  VALUES (?,'temporary_sign','movable','live',?,?,?,?,?)
                  ON CONFLICT(entity_id) DO UPDATE SET status='live', position_m=excluded.position_m,
                      last_seen_seq=excluded.last_seen_seq, desc_zh=excluded.desc_zh
                  WHERE excluded.last_seen_seq >= entities.last_seen_seq""",
               (eid, json_text(point), seq, seq, description, kind))


def sign_marker(site, role, **details):
    return {"site_id": site["id"], "role": role, **details}


def scope_entities(db):
    """Keep reviewed sign groups, their members and superseded nodes out of broad matching."""
    return {row[0] for row in db.execute("""SELECT DISTINCT entity_id FROM entity_observations
         WHERE json_extract(evidence_json,'$.sign_review.role') IN ('group','member','alias')""")}


def sign_site_contains(site, point):
    x, y, z = (a - b for a, b in zip(point, site["center_m"]))
    ax, ay = site["axis_xy"]
    length = math.hypot(ax, ay)
    return (
        abs(x * ax + y * ay) <= length * site["half_length_m"]
        and abs(y * ax - x * ay) <= length * site["half_width_m"]
        and math.hypot(x, y) <= site.get("radius_m", math.inf)
        and abs(z) <= .75
    )


def route_sign_candidate(class_name, mobility, point, sites, reviews):
    """Route a generic track to its dedicated entrance review, if applicable."""
    if mobility != "movable" or class_name not in SIGN_CLASSES:
        return None
    for site_id, review in reviews.items():
        confirmed = review.get("status") == "verified" and any(
            math.dist(point[:2], member["position_m"][:2]) <= .60
            for member in review.get("members", []) if len(member.get("observations", [])) >= 2
        )
        if confirmed or sign_site_contains(sites[site_id], point):
            return site_id, confirmed
    return None


def member_ids(db, group, sid, members):
    rows = db.execute("""SELECT DISTINCT e.entity_id,e.position_m FROM graph_edges g
                        JOIN entities e ON e.entity_id=g.src_id
                        WHERE g.dst_id=? AND g.edge_type='IN_GROUP' ORDER BY e.entity_id""", (group,))
    prior = [(row[0], json.loads(row[1])) for row in rows]
    candidates = [[(math.dist(m["position_m"][:2], p[:2]), eid) for eid, p in prior] for m in members]
    assigned = {}
    used = set()
    for index, options in sorted(enumerate(candidates), key=lambda pair: min(pair[1], default=(math.inf, ""))):
        nearby = sorted((d, eid) for d, eid in options if d <= .90 and eid not in used)
        if nearby and (len(nearby) == 1 or nearby[1][0] - nearby[0][0] > .25):
            assigned[index] = nearby[0][1]
            used.add(nearby[0][1])
    ids = [assigned.get(i, f"{group}:member:{sid}:{i + 1}") for i in range(len(members))]
    return ids, sorted({eid for eid, _ in prior} - set(ids))


def apply_group(db, sid, seq, root, site, review, *, historical=False):
    group = "group:" + site["id"]
    if review.get("site_id", site["id"]) != site["id"]:
        raise ValueError("Sign report belongs to a different site")
    status = review.get("status", "verified" if historical else None)
    if status not in {"verified", "partial", "unobserved", "pending"}:
        raise ValueError(f"Unexpected sign review status {status!r}")
    if status != "verified":
        entity = db.execute("SELECT position_m,status,last_seen_seq FROM entities WHERE entity_id=?", (group,)).fetchone()
        if entity and seq > entity["last_seen_seq"]:
            info = sign_marker(site, "pending", result=status, diagnostics=review.get("diagnostics"),
                               candidates=review.get("members", []))
            if review.get("ordinary_candidates"):
                info["ordinary_candidates"] = review["ordinary_candidates"]
            store_observation(db, sid, group, "pending", "state", entity["status"],
                              json.loads(entity["position_m"]),
                              {"decision": "sign_review_pending", "sign_review": info})
        return status

    members = review["members"]
    overview = review["thumbnail"]
    camera = read_json(root / "camera_info.json")
    width, height = camera["width"], camera["height"]
    if not members or not overview or not valid_box(overview["bbox"], width, height):
        raise ValueError("A verified sign group needs an overview and members")
    overview_path = frame_ref(root, overview["frame"])
    keys = [m["member_key"] for m in members]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate sign member key")
    for member in members:
        point = member["position_m"]
        views = member["observations"]
        if len(point) != 3 or not all(math.isfinite(x) for x in point) or len({v["frame"] for v in views}) < 2:
            raise ValueError("Each sign member needs a finite position and at least two source frames")
        if math.dist(point[:2], site["center_m"][:2]) > site["radius_m"]:
            raise ValueError("Sign member is outside its reviewed site")
        if not valid_box(member["bbox"], width, height) or any(
                not valid_box(v["bbox"], width, height) for v in views):
            raise ValueError("Invalid sign member evidence box")
        if not any(v["frame"] == member["frame"] and v["bbox"] == member["bbox"] for v in views):
            raise ValueError("Sign thumbnail must be one of the reviewed observations")
    if any(math.dist(a["position_m"][:2], b["position_m"][:2]) < .45
           for i, a in enumerate(members) for b in members[i + 1:]):
        raise ValueError("Verified sign members must have independent ground positions")
    if historical:
        ids = [f"{group}:member:{key}" for key in keys]
        pending = []
    else:
        ids, pending = member_ids(db, group, sid, members)
    paths = [overview_path]
    boxes = []
    frames = {overview["frame"]}
    labels = {"near": "近", "middle": "中", "far": "远"}
    for eid, member in zip(ids, members):
        key = member["member_key"]
        desc = f"A 字停车标牌 · {labels.get(key, key)}" if historical else "可移动 A 字停车标牌"
        store_entity(db, eid, seq, member["position_m"], desc, "object")
        refs = [{"session_id": sid, **v, "box": v["bbox"], "path": frame_ref(root, v["frame"])}
                for v in member["observations"]]
        member_frames = sorted({v["frame"] for v in refs})
        frames.update(member_frames)
        paths.extend(v["path"] for v in refs)
        native_ids = review.get("aliases", {}).get(key, [])
        source = {"item_key": eid, "decision": "sign_group_member_verified", "source_class": "temporary_sign",
                  "source_mobility": "movable", "native_ids": native_ids, "frames_sampled": member_frames,
                  "source_paths": list(dict.fromkeys(v["path"] for v in refs)), "desc_zh": desc,
                  "review_views": refs, "sign_review": sign_marker(site, "member", member_key=key,
                                                                   group_entity_id=group)}
        store_observation(db, sid, eid, "verified", "seen", "live", member["position_m"], source,
                          path=frame_ref(root, member["frame"]), box=member["bbox"],
                          frames=[member_frames[0], member_frames[-1]])
        boxes.extend({"entity_id": eid, "bbox": v["bbox"]} for v in refs if v["frame"] == overview["frame"])

    center = [sum(m["position_m"][i] for m in members) / len(members) for i in range(3)]
    label = site["name_zh"]
    desc = f"{label} · 本次确认 {len(members)} 块"
    display_names = {key: site[key] for key in ("name_zh", "name_en")} if "name_en" in site else {}
    store_entity(db, group, seq, center, desc, "group")
    for eid in ids:
        db.execute("INSERT INTO graph_edges VALUES (?,?,'IN_GROUP',?,1) ON CONFLICT DO NOTHING", (eid, group, sid))
    source = {"item_key": group, "decision": "sign_group_verified", "source_class": "temporary_sign",
              "source_mobility": "movable", "group_size": len(ids), "source_paths": list(dict.fromkeys(paths)),
              "frames_sampled": sorted(frames), "desc_zh": desc,
              "sign_review": sign_marker(site, "group", member_entity_ids=ids, pending_member_ids=pending,
                                         reference_boxes=boxes, diagnostics=review.get("diagnostics"),
                                         **display_names)}
    if review.get("ordinary_candidates"):
        source["sign_review"]["ordinary_candidates"] = review["ordinary_candidates"]
    store_observation(db, sid, group, "verified", "seen", "live", center, source,
                      path=overview_path, box=overview["bbox"], frames=[min(frames), max(frames)])
    if historical:
        retired = retire_aliases(db, sid, site, review.get("aliases", {}), dict(zip(keys, ids)))
        for old_group in review.get("superseded_groups", []):
            retire_group(db, sid, site, old_group, group, retired)
        if review.get("door"):
            correct_door(db, sid, root, site, review["door"], width, height)
    return status


def retire_aliases(db, sid, site, aliases, targets):
    retired = set()
    for key, native_ids in aliases.items():
        for native in native_ids:
            rows = db.execute("""SELECT DISTINCT e.entity_id,e.position_m FROM entity_observations o
                JOIN entities e ON e.entity_id=o.entity_id
                WHERE o.session_id=? AND o.native_dsg_id=? AND o.observation_kind='seen'
                  AND e.class_name IN ('sign','temporary_sign') AND e.mobility='movable'""", (sid, native)).fetchall()
            if len(rows) != 1:
                raise ValueError(f"Expected one original sign candidate for {sid}/{native}")
            row, = rows
            old = row["entity_id"]
            db.execute("UPDATE entities SET status='archived' WHERE entity_id=?", (old,))
            retired.add(old)
            info = sign_marker(site, "alias", replacement_entity_id=targets[key], native_dsg_id=native)
            store_observation(db, sid, old, native, "state", "archived", json.loads(row["position_m"]),
                              {"decision": "superseded_by_independent_sign_review", "sign_review": info})
    return retired


def retire_group(db, sid, site, old_group, replacement, retired):
    row = db.execute("""SELECT e.position_m, e.last_seen_seq, s.seq_no FROM entities e
                        JOIN sessions s ON s.session_id=?
                        WHERE e.entity_id=? AND e.entity_kind='group' AND e.class_name='temporary_sign'""",
                     (sid, old_group)).fetchone()
    members = {r[0] for r in db.execute(
        "SELECT src_id FROM graph_edges WHERE dst_id=? AND edge_type='IN_GROUP'", (old_group,))}
    if not row or row["last_seen_seq"] > row["seq_no"] or not members or members - retired:
        raise ValueError(f"Old sign group {old_group} has members or visits outside this correction")
    db.execute("UPDATE entities SET status='archived' WHERE entity_id=?", (old_group,))
    info = sign_marker(site, "alias", replacement_entity_id=replacement)
    store_observation(db, sid, old_group, "group", "state", "archived", json.loads(row["position_m"]),
                      {"decision": "superseded_by_independent_sign_review", "sign_review": info})


def correct_door(db, sid, root, site, door, width, height):
    eid = door["entity_id"]
    row = db.execute("SELECT * FROM entities WHERE entity_id=? AND class_name='door'", (eid,)).fetchone()
    if not row or not valid_box(door["bbox"], width, height):
        raise ValueError("Door review requires a confirmed door node and a valid evidence frame")
    frame = door["frame"]
    path = frame_ref(root, frame)
    point = door.get("position_m", json.loads(row["position_m"]))
    views = [{"session_id": sid, **view, "box": view["bbox"], "path": frame_ref(root, view["frame"])}
             for view in door.get("observations", [])]
    frames = sorted({frame, *(view["frame"] for view in views)})
    if len(point) != 3 or not all(math.isfinite(x) for x in point):
        raise ValueError("Invalid reviewed door position")
    if "position_m" in door and (len(frames) < 2 or any(
            not valid_box(v["bbox"], width, height) for v in views)):
        raise ValueError("A changed door position requires two reviewed source frames")
    source = {"item_key": f"review:{eid}", "decision": "door_evidence_corrected", "source_class": "door",
              "source_mobility": "immovable", "frames_sampled": frames, "review_views": views,
              "source_paths": list(dict.fromkeys([path, *(view["path"] for view in views)])),
              "desc_zh": row["desc_zh"], "sign_review": sign_marker(site, "door")}
    db.execute("""UPDATE entities SET position_m=? WHERE entity_id=?
                  AND last_seen_seq <= (SELECT seq_no FROM sessions WHERE session_id=?)""",
               (json_text(point), eid, sid))
    store_observation(db, sid, eid, "door", "seen", "live", point, source,
                      path=path, box=door["bbox"], frames=[frames[0], frames[-1]],
                      native=eid.rsplit(":", 1)[-1])


def apply_historical(database, site, document):
    from memory_inputs import Dataset
    from sign_group_detection import verify_reviewed_group
    import numpy as np

    if document["site_id"] != site["id"]:
        raise ValueError("Historical review and configured site disagree")
    with closing(sqlite3.connect(Path(database).resolve().as_uri() + "?mode=rw", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        with db:
            db.execute("BEGIN IMMEDIATE")
            for sid, review in sorted(document["sessions"].items()):
                session = db.execute("SELECT * FROM sessions WHERE session_id=?", (sid,)).fetchone()
                if not session:
                    raise ValueError(f"Historical recording {sid} is missing from {database}")
                config = json.loads(session["metadata_json"])
                dataset = Dataset(config, np.asarray(json.loads(session["T_master_from_session"])))
                metrics = verify_reviewed_group(dataset, site, review)
                verified = {**review, "diagnostics": {**review.get("diagnostics", {}), **metrics}}
                apply_group(db, sid, session["seq_no"], dataset.root, site, verified, historical=True)
            if db.execute("PRAGMA foreign_key_check").fetchone():
                raise RuntimeError("The sign correction violates ledger references")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", nargs="+", type=Path)
    parser.add_argument("--review", default=HISTORICAL_REVIEW, type=Path)
    args = parser.parse_args()
    review = read_json(args.review)
    site = load_sites()[review["site_id"]]
    for path in args.database:
        apply_historical(path, site, review)
        print(f"{path}: verified sign evidence for {', '.join(sorted(review['sessions']))}")


if __name__ == "__main__":
    main()
