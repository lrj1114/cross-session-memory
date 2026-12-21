"""One live object per physical identity. Keep the dated observations and event graph intact."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from workspace_paths import PROJECT

# Some older baselines inferred immovability from repeated sightings of a portable item.
PORTABLE = {
    "traffic_cone",
    "temporary_sign",
    "cart",
    "car",
    "bus",
    "bicycle",
    "motorcycle",
}


def fixed_anchor(visits):
    """Return a patrol number. Each visit has one vote even with many crops."""
    verified = [seq for seq, (_, reviewed) in visits.items() if reviewed]
    if verified:
        return max(verified)
    if len(visits) < 3:
        return max(visits)
    center = [median(xyz[i] for xyz, _ in visits.values()) for i in range(3)]
    return min(
        visits,
        key=lambda seq: (
            sum((a - b) ** 2 for a, b in zip(visits[seq][0], center)),
            -seq,
        ),
    )


def anchor_seeded_objects(db):
    """Use only the already copied history, never a later mutable entity position."""
    visits = defaultdict(dict)
    for eid, category, seq, xyz, mode in db.execute(
        """SELECT e.entity_id,e.class_name,s.seq_no,o.position_m,json_extract(o.evidence_json,'$.mode')
           FROM entities e JOIN entity_observations o USING(entity_id) JOIN sessions s USING(session_id)
           WHERE e.status='live' AND e.entity_kind='object' AND e.mobility='immovable'
           AND o.observation_kind='seen' AND o.source_frame_path IS NOT NULL
           AND json_extract(o.evidence_json,'$.decision') IS NOT 'pending_identity'
           ORDER BY s.seq_no,json_extract(o.valid_interval,'$[1]'),json_extract(o.valid_interval,'$[0]'),o.obs_id"""
    ):
        if category not in PORTABLE:
            visits[eid][seq] = (json.loads(xyz), mode == "reviewed_frame")
    db.executemany(
        "UPDATE entities SET position_m=? WHERE entity_id=?",
        [(json.dumps(v[fixed_anchor(v)][0]), eid) for eid, v in visits.items()],
    )


def state_rows(db):
    """Use a real, central observation for fixed geometry and the most recent frame for proof."""
    last = db.execute("SELECT max(seq_no) FROM recordings").fetchone()[0]
    rows = db.execute(
        """SELECT e.id, e.class_name, json_extract(e.attributes,'$.mobility'), o.id,
                  r.seq_no,o.x,o.y,o.z,o.place_id,o.status,o.evidence_refs,json_extract(o.attributes,'$.reviewed_frame')
           FROM nodes AS e JOIN nodes AS o ON o.entity_id=e.id
           JOIN recordings AS r ON r.session_id=o.session_id
           WHERE e.kind='Entity' AND o.kind='Observation' AND e.status='live'
           AND json_extract(e.attributes,'$.entity_kind')='object'
           AND e.class_name!='unclassified'
           ORDER BY e.id,r.seq_no,o.end_s,o.start_s,o.id"""
    )
    histories = defaultdict(list)
    for row in rows:
        histories[row[0]].append(row)
    for eid, observations in histories.items():
        latest = observations[-1]
        fixed = latest[2] == "immovable" and latest[1] not in PORTABLE
        if not fixed and latest[4] != last:
            continue  # whereabouts unknown, not a departure
        if latest[9] != "observed" or not json.loads(latest[10]):
            continue
        visits = {
            o[4]: o for o in observations if o[9] == "observed" and json.loads(o[10])
        }
        anchor = latest
        if fixed:
            vote = fixed_anchor({n: (o[5:8], o[11]) for n, o in visits.items()})
            anchor = visits[vote]
        yield (
            eid,
            latest[3],
            anchor[3],
            anchor[8],
            *anchor[5:8],
            int(fixed),
            min(visits),
            latest[4],
            len(visits),
        )


def index_state(db):
    """Build the display/count projection as part of the same atomic QA snapshot."""
    db.execute("""CREATE TABLE current_objects(
        entity_id TEXT PRIMARY KEY REFERENCES nodes(id),
        observation_id TEXT UNIQUE NOT NULL REFERENCES nodes(id),
        anchor_id TEXT NOT NULL REFERENCES nodes(id),
        place_id TEXT REFERENCES nodes(id), x REAL, y REAL, z REAL,
        fixed INTEGER NOT NULL, first_seq INTEGER, last_seq INTEGER, visit_count INTEGER)""")
    db.executemany(
        "INSERT INTO current_objects VALUES(?,?,?,?,?,?,?,?,?,?,?)", state_rows(db)
    )


def has_state(db):
    return (
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='current_objects'"
        ).fetchone()
        is not None
    )


def current_inventory(index: Path) -> list[dict]:
    """Private publisher input. Raw image paths are never sent to the QA map."""
    from park_qa import _Question
    from retrieval import Memory

    with Memory(index) as mem:
        db = mem.db
        codes = _Question(mem, {}).codes
        states = (
            db.execute("SELECT * FROM current_objects ORDER BY entity_id")
            if has_state(db)
            else state_rows(db)
        )
        objects = {}
        for eid, obs_id, anchor_id, place_id, x, y, z, fixed, first, last, n in states:
            objects[eid] = {
                "entity_id": eid,
                "code": codes[eid],
                "position": [x, y, z],
                "place_id": place_id,
                "mobility": "immovable" if fixed else "movable",
                "first_seen_seq": first,
                "last_seen_seq": last,
                "visit_count": n,
                "observation_id": obs_id,
                "anchor_id": anchor_id,
                "observations": [],
            }
        for row in db.execute("""SELECT o.*,r.seq_no FROM nodes o JOIN recordings r USING(session_id)
                              WHERE o.kind='Observation' AND o.status='observed'
                              ORDER BY r.seq_no,o.end_s,o.start_s,o.id"""):
            obj = objects.get(row["entity_id"])
            if obj is None:
                continue
            attrs = json.loads(row["attributes"])
            refs = json.loads(row["evidence_refs"])
            path = (PROJECT / refs[0]).resolve() if refs else None
            obj.update(
                adjacent=(attrs.get("location") or {}).get("basis")
                == "reviewed_adjacent",
                name=attrs.get("name", row["class_name"]),
                class_name=row["class_name"],
            )
            obj["observations"].append(
                {
                    "id": row["id"],
                    "session_id": row["session_id"],
                    "seq_no": row["seq_no"],
                    "frame": int(path.stem)
                    if path and path.stem.isdigit()
                    else attrs.get("first_frame"),
                    "box": attrs.get("bbox_2d"),
                    "path": str(path) if path else None,
                    "track_id": attrs.get("track_id"),
                    "position": [row["x"], row["y"], row["z"]],
                }
            )
        return list(objects.values())
