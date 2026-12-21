"""Read a single QA index as map geometry, dated observations and historical events."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from current_state import has_state
from park_qa import RELATIONS, STATUS, _name, _Question, _title
from retrieval import Memory

PARK_TIME = timezone(timedelta(hours=8))


def _sessions(db):
    sessions = {}
    for row in db.execute("SELECT * FROM recordings ORDER BY seq_no"):
        when = datetime.fromisoformat(row["captured_at"]).astimezone(PARK_TIME)
        sessions[row["session_id"]] = {
            "session_id": row["session_id"],
            "seq_no": row["seq_no"],
            "date": when.date().isoformat(),
            "time": when.strftime("%H:%M:%S"),
            "route": [],
            "route_breaks": [],
        }
    for sid, x, y, first in db.execute(
        """SELECT session_id, x, y, json_extract(attributes, '$.segment_start')
           FROM nodes WHERE kind='View' ORDER BY session_id, start_s, id"""
    ):
        if first and sessions[sid]["route"]:
            sessions[sid]["route_breaks"].append(len(sessions[sid]["route"]))
        sessions[sid]["route"].append([x, y])
    return sessions


def _relations(db):
    links = defaultdict(dict)
    members = defaultdict(list)
    # Follow the same priority as _Question.graph. A second NEAR edge does
    # not downgrade an explicitly recorded interaction with the same object.
    for relation in RELATIONS:
        for src, dst in db.execute(
            "SELECT src, dst FROM edges WHERE relation=? ORDER BY src,dst", (relation,)
        ):
            links[src].setdefault(dst, relation)
    for sid, src, dst in db.execute(
        "SELECT session_id, src, dst FROM edges WHERE relation='IN_GROUP' ORDER BY src"
    ):
        members[sid, dst].append(src)
    return links, members


def _record(row, session):
    item = dict(row)
    attrs = json.loads(item.pop("attributes"))
    item["seq_no"] = session["seq_no"]
    item["status_label"] = STATUS.get(row["status"], row["status"])
    item["position_source"] = attrs.get("position_source")
    for field, prefix in (("start_s", ""), ("end_s", "end_")):
        instant = datetime.fromtimestamp(row[field], PARK_TIME) if row[field] is not None else None
        item[prefix + "date"] = instant.date().isoformat() if instant else None
        item[prefix + "time"] = instant.strftime("%H:%M:%S") if instant else None
    return item, attrs


def build_map(db_path, snapshot):
    """Return all map records from the same read-only graph as /api/qa/ask."""
    with Memory(db_path) as memory:
        db = memory.db
        db.execute("BEGIN")
        # The QA engine reserves retired object numbers and resolves aliases.
        # Use its own handles so event/observation IDs match every citation.
        question = _Question(memory, {})
        sessions = _sessions(db)
        links, members = _relations(db)
        places = [
            {
                "id": ref,
                "code": question.codes[ref],
                "name": p["name"],
                "aliases": p.get("aliases", []),
                "summary_zh": p.get("summary_zh", ""),
                "x": p["position_m"][0],
                "y": p["position_m"][1],
                "polygon_xy": p.get("polygon_xy", []),
            }
            for ref, p in question.places.items()
        ]
        observations, groups, events = [], [], []
        # No raw file references or video paths are included in map data.
        for row in db.execute(
            """SELECT id, kind, text, class_name, entity_id, place_id, session_id,
                      x, y, z, status, start_s, end_s, attributes
               FROM nodes WHERE kind IN ('Episode', 'Observation', 'GroupObservation')
               ORDER BY start_s, id"""
        ):
            item, attrs = _record(row, sessions[row["session_id"]])
            node = dict(item, attributes=attrs)
            if row["kind"] == "Episode":
                change = attrs.get("change_type")
                item.update(
                    code=question.codes[row["id"]],
                    name=_title(node),
                    change_type=change,
                    footprint_xy=attrs.get("footprint_xy") or [],
                    links=[],
                )
                if row["class_name"] == "new_area":
                    item.update(area_id=attrs["area_id"], map_revision=attrs["map_revision"],
                                area_status=attrs["area_status"])
                for entity, rel in links[row["id"]].items():
                    label = "替换前物体" if change == "replaced" and rel == "INVOLVES" else RELATIONS[rel]
                    item["links"].append({"entity_id": entity, "relation": rel, "label": label})
                events.append(item)
            elif row["kind"] == "Observation":
                item.update(
                    code=question.codes.get(row["entity_id"]),
                    name=_name(node),
                    track_id=attrs.get("track_id"),
                    reviewed_frame=bool(attrs.get("reviewed_frame")),
                    adjacent=(attrs.get("location") or {}).get("basis")=="reviewed_adjacent",
                    entity_kind=attrs.get("entity_kind", "object"),
                    member_ids=members[row["session_id"], row["entity_id"]],
                )
                if row["status"] == "pending":
                    item["status_label"] = "身份待核"
                observations.append(item)
            else:
                # Keep detector group proposals separate from reviewed group
                # observations. Not every proposal has an Entity or QA handle.
                group = attrs.get("group", {})
                item.update(
                    code=None,
                    name=group.get("name") or row["text"],
                    entity_kind="group",
                    member_ids=group.get("observed_member_ids", []),
                )
                if row["status"] == "prediction":
                    item["status_label"] = "预测组"
                groups.append(item)
        current = None
        if has_state(db):
            by_id = {row["id"]: row for row in observations}
            current = [
                dict(by_id[state["observation_id"]], **dict(state))
                for state in db.execute("SELECT * FROM current_objects ORDER BY entity_id")
            ]
        return {
            "current_objects": current,
            "current_parking": [
                row for row in observations
                if row["class_name"] == "two_wheeler_parking"
                and row["session_id"] == next(reversed(sessions))
            ],
            "snapshot": snapshot,
            "sessions": list(sessions.values()),
            "places": places,
            "observations": observations,
            "groups": groups,
            "events": events,
        }
