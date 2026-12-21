#!/usr/bin/env python3
"""Typed P01–P11 retrieval tools. Use as Python API or pass a JSON request/list to stdin."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path
from uuid import uuid4

from build_memory import DEFAULT_READ_DB as DEFAULT_DB
from build_memory import pack

KINDS = {
    "episodes": "Episode",
    "entities": "Entity",
    "observations": "Observation",
    "places": "Place",
    "views": "View",
    "tracks": "Track",
    "group_observations": "GroupObservation",
    "alerts": "Alert",
    "relations": "Relation",
}
NAMES = {v: k for k, v in KINDS.items()}
TOOLS = {
    "P01": "read_records",
    "P02": "search_field",
    "P03": "search_radius",
    "P04": "search_geometry",
    "P05": "search_pose",
    "P06": "search_time",
    "P07": "search_text",
    "P08": "search_semantic",
    "P09": "search_object_image",
    "P10": "search_scene_image",
    "P11": "search_relation",
}
FIELDS = {
    "id",
    "kind",
    "session_id",
    "place_id",
    "entity_id",
    "class_name",
    "status",
    "x",
    "y",
    "z",
    "start_s",
    "end_s",
    "text",
    "yaw_deg",
}
ATTRS = {
    "area_id",
    "area_status",
    "map_revision",
    "position_source",
    "entity_kind",
    "mobility",
    "change_type",
    "decision",
    "activity_tag",
    "track_id",
    "group_entity_id",
    "instance_type",
    "first_seen_seq",
    "last_seen_seq",
    "confidence",
    "num_obs",
    "method",
    "quality_status",
    "quality_score",
    "camera_distance_m",
}
EDGE_FIELDS = {"id", "src", "dst", "session_id", "relation", "weight"}
OPS = {"eq": "=", "ne": "!=", "gt": ">", "gte": ">=", "lt": "<", "lte": "<=", "in": "IN"}


def number(x):
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x):
        raise ValueError("expected finite number")
    return x


def refs(value):
    if not isinstance(value, list) or any(not isinstance(i, str) for i in value):
        raise ValueError("expected list of IDs")
    return pack(value)


def polygon_contains(point, polygon):
    x, y = point
    inside = False
    a, b = polygon[-1]
    for c, d in polygon:
        if (
            min(a, c) <= x <= max(a, c)
            and min(b, d) <= y <= max(b, d)
            and abs((c - a) * (y - b) - (d - b) * (x - a)) < 1e-8
        ):
            return True
        if (b > y) != (d > y) and x < (c - a) * (y - b) / (d - b) + a:
            inside = not inside
        a, b = c, d
    return inside


def decode(row):
    r = dict(row)
    if "attributes" in r:
        r["attributes"] = json.loads(r["attributes"])
        r["evidence_refs"] = json.loads(r["evidence_refs"])
        r["position_m"] = [r["x"], r["y"], r["z"]]
    else:
        r.update(kind="Relation", evidence_refs=[r["src"], r["dst"]])
    return r


class Memory:
    def __init__(self, path=DEFAULT_DB, device="cpu"):
        self.db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA query_only=ON")
        self.sets = {}
        self.device = device
        self.encoder = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.db.close()

    def scope(self, scope):
        if set(scope) == {"collection"} and scope["collection"] in KINDS:
            return KINDS[scope["collection"]], None
        if set(scope) == {"result_set_id"} and scope["result_set_id"] in self.sets:
            return self.sets[scope["result_set_id"]]
        if set(scope) == {"record_refs", "record_type"} and scope["record_type"] in NAMES:
            ids = refs(scope["record_refs"])
            kind = scope["record_type"]
            if kind == "Relation":
                count = self.db.execute(
                    "SELECT count(*) FROM edges WHERE id IN (SELECT value FROM json_each(?))", (ids,)
                ).fetchone()[0]
            else:
                count = self.db.execute(
                    "SELECT count(*) FROM nodes WHERE kind=? AND id IN (SELECT value FROM json_each(?))",
                    (kind, ids),
                ).fetchone()[0]
            if count != len(set(scope["record_refs"])):
                raise ValueError("missing or mixed-type record_refs")
            return kind, ids
        raise ValueError("unknown or ambiguous scope")

    def call(self, tool, query, scope, output_format=None):
        tool = TOOLS.get(tool, tool)
        if tool not in TOOLS.values():
            raise ValueError("unknown tool")
        kind, ids = self.scope(scope)
        q = query
        keys = {
            "read_records": {"ids"},
            "search_field": {"field", "op", "value"},
            "search_time": {"start_s", "end_s", "relation"},
            "search_radius": {"center", "radius_m"},
            "search_geometry": {"polygon_xy", "z_range"},
            "search_pose": {"center", "radius_m", "yaw_deg", "tolerance_deg"},
            "search_relation": {"start_refs", "relation", "direction"},
            "search_text": {"text"},
            "search_semantic": {"text", "threshold"},
            "search_object_image": {"path", "bbox_2d", "threshold"},
            "search_scene_image": {"path", "threshold"},
        }
        if not isinstance(q, dict) or set(q) - keys[tool]:
            raise ValueError("unsupported query parameters")
        out = output_format or {}
        if set(out) - {"mode", "limit", "offset", "sort", "direction", "fields"}:
            raise ValueError("unsupported output format")
        mode, limit, offset = out.get("mode", "focused"), out.get("limit", 10), out.get("offset", 0)
        if (
            mode not in ("focused", "collection")
            or type(limit) != int
            or not 1 <= limit <= 500
            or type(offset) != int
            or offset < 0
        ):
            raise ValueError("invalid mode or pagination")
        where, params = [], []

        def add(expr, *args):
            where.append(expr)
            params.extend(args)

        table = "edges" if kind == "Relation" else "nodes"
        valid = EDGE_FIELDS if table == "edges" else FIELDS
        if table == "nodes":
            add("r.kind=?", kind)
        elif tool not in ("read_records", "search_field", "search_relation"):
            raise ValueError("tool needs a node collection")
        if ids is not None:
            add("r.id IN (SELECT value FROM json_each(?))", ids)
        score = None
        similarities = {}
        order = "id"
        basis = {"tool": tool}
        if tool == "read_records":
            if "ids" in q:
                add("r.id IN (SELECT value FROM json_each(?))", refs(q["ids"]))
        elif tool == "search_field":
            field, op = q["field"], q.get("op", "eq")
            if op not in OPS or not (field in valid or (table == "nodes" and field in ATTRS)):
                raise ValueError("unsupported field or comparison")
            expr = f"r.{field}" if field in valid else f"json_extract(r.attributes,'$.{field}')"
            value = q["value"]
            if op == "in":
                if not isinstance(value, list):
                    raise ValueError("in requires a list")
                add(expr + " IN (SELECT value FROM json_each(?))", pack(value))
            elif value is None and op in ("eq", "ne"):
                add(expr + (" IS NULL" if op == "eq" else " IS NOT NULL"))
            else:
                add(expr + " " + OPS[op] + " ?", value)
            basis.update(field=field, op=op)
        elif tool == "search_time":
            a, b = number(q["start_s"]), number(q["end_s"])
            relation = q.get("relation", "overlap")
            if a > b or relation not in ("overlap", "within", "contains"):
                raise ValueError("invalid interval")
            if relation == "overlap":
                add("r.start_s<=? AND r.end_s>=?", b, a)
            elif relation == "within":
                add("r.start_s>=? AND r.end_s<=?", a, b)
            else:
                add("r.start_s<=? AND r.end_s>=?", a, b)
            order = "start_s"
            basis.update(relation=relation, units="unix_s")
        elif tool == "search_text":
            text = q["text"].strip()
            if not text:
                raise ValueError("empty text")
            if len(text) >= 3:
                add(
                    "r.rowid IN (SELECT rowid FROM words WHERE words MATCH ?)",
                    '"' + text.replace('"', '""') + '"',
                )
            add("instr(lower(r.text),lower(?))>0", text)
            basis.update(match="substring")
        elif tool in ("search_radius", "search_geometry", "search_pose"):
            if tool == "search_geometry":
                poly = [(number(x), number(y)) for x, y in q["polygon_xy"]]
                if len(set(poly)) < 3:
                    raise ValueError("expected polygon")
                xs, ys = zip(*poly)
                box = min(xs), max(xs), min(ys), max(ys)
                self.db.create_function("inside_polygon", 2, lambda x, y: polygon_contains((x, y), poly))
                add("inside_polygon(r.x,r.y)")
                if "z_range" in q:
                    lo, hi = map(number, q["z_range"])
                    if lo > hi:
                        raise ValueError("invalid z range")
                    add("r.z BETWEEN ? AND ?", lo, hi)
                basis.update(match="center inside polygon, including boundary")
            else:
                center = [number(v) for v in q["center"]]
                radius = number(q["radius_m"])
                if len(center) not in (2, 3) or radius < 0:
                    raise ValueError("invalid center/radius")
                x, y = center[:2]
                box = x - radius, x + radius, y - radius, y + radius
                score = "distance_m"
                self.db.create_function("dist", 3, lambda *pos: math.dist(pos[: len(center)], center))
                add("dist(r.x,r.y,r.z)<=?", radius)
                order = score
                basis.update(distance="xy" if len(center) == 2 else "xyz")
                if tool == "search_pose":
                    if kind != "View":
                        raise ValueError("search_pose requires views")
                    yaw, tol = number(q["yaw_deg"]), number(q["tolerance_deg"])
                    if not 0 <= tol <= 180:
                        raise ValueError("invalid angle tolerance")
                    self.db.create_function("angle", 1, lambda v: abs((v - yaw + 180) % 360 - 180))
                    add("angle(r.yaw_deg)<=?", tol)
                    basis.update(orientation="yaw_deg")
            add(
                "r.rowid IN (SELECT node FROM spatial WHERE max_x>=? AND min_x<=? AND max_y>=? AND min_y<=?)",
                *box,
            )
        elif tool == "search_relation":
            if kind != "Relation":
                raise ValueError("search_relation requires relations")
            starts = refs(q["start_refs"])
            direction = q.get("direction", "out")
            if direction not in ("in", "out", "both"):
                raise ValueError("invalid direction")
            term = " IN (SELECT value FROM json_each(?))"
            if direction == "both":
                add("(r.src" + term + " OR r.dst" + term + ")", starts, starts)
            else:
                add(("r.dst" if direction == "in" else "r.src") + term, starts)
            add("r.relation=?", q["relation"])
            basis.update(relation=q["relation"], direction=direction)
        else:
            import numpy as np

            from memory_visual import MODEL, Clip, prompt

            allowed = {
                "search_object_image": ("Observation",),
                "search_scene_image": ("View",),
                "search_semantic": ("Observation", "View", "Episode"),
            }
            if kind not in allowed[tool]:
                raise ValueError("unsupported type for visual search")
            add("visual.model=?", MODEL)
            if not self.db.execute("SELECT 1 FROM visual LIMIT 1").fetchone():
                raise ValueError("missing visual index, rebuild with --visual")
            if self.encoder is None:
                self.encoder = Clip(self.device)
            if tool == "search_semantic":
                if not q["text"].strip():
                    raise ValueError("empty text")
                basis.update(prompt=prompt(q["text"]))
                vec = self.encoder.encode(text=q["text"])[0]
            else:
                vec = self.encoder.encode([self.encoder.image(q["path"], q.get("bbox_2d"))])[0]
            # Decode each FP16 embedding only once, restricted to the requested scope.
            features = self.db.execute(
                "SELECT r.rowid,visual.feature FROM nodes r JOIN visual ON visual.node_id=r.id WHERE "
                + " AND ".join(where),
                params,
            ).fetchall()
            if features:
                matrix = (
                    np.frombuffer(b"".join(blob for _, blob in features), dtype="<f2")
                    .reshape(len(features), -1)
                    .astype(np.float32)
                )
                scores = np.einsum("ij,j->i", matrix, vec) / np.maximum(np.linalg.norm(matrix, axis=1), 1e-12)
                similarities = {row[0]: float(val) for row, val in zip(features, scores.clip(-1, 1))}
            self.db.create_function("cosine", 1, similarities.get)
            add("cosine(r.rowid)>=?", number(q.get("threshold", -1.0)))
            score = order = "similarity"
            basis.update(model=MODEL, score="cosine, not probability")

        order = out.get("sort", order)
        if order not in valid and not (score and order == score):
            raise ValueError("unsupported sort field")
        direction = out.get("direction", "desc" if order == "similarity" else "asc")
        if direction not in ("asc", "desc"):
            raise ValueError("invalid sort direction")
        extra = {
            None: "",
            "distance_m": ",dist(r.x,r.y,r.z) AS distance_m",
            "similarity": ",cosine(r.rowid) AS similarity",
        }[score]
        source = "nodes r JOIN visual ON visual.node_id=r.id" if score == "similarity" else table + " r"
        tail = f" FROM {source} WHERE {' AND '.join(where) or '1'}"
        sort = f" ORDER BY {order if order == score else 'r.' + order} {direction},r.id"
        if mode == "collection":
            matched = [r[0] for r in self.db.execute("SELECT r.id" + extra + tail + sort, params)]
            count = len(matched)
        else:
            count = self.db.execute("SELECT count(*)" + tail, params).fetchone()[0]
        rows = [
            decode(row)
            for row in self.db.execute(
                "SELECT r.*" + extra + tail + sort + " LIMIT ? OFFSET ?", params + [limit, offset]
            )
        ]
        evidence = list(dict.fromkeys(path for row in rows for path in row["evidence_refs"]))
        if "fields" in out:
            fields = out["fields"]
            if not isinstance(fields, list) or not set(fields) <= valid | {
                "attributes",
                "position_m",
                "evidence_refs",
            } | ({score} if score else set()):
                raise ValueError("invalid fields")
            rows = [{k: r[k] for k in ["id", *fields] if k in r} for r in rows]
        result = {
            "record_type": kind,
            "matched_count": count,
            "records": rows,
            "match_basis": basis,
            "evidence_refs": evidence,
        }
        if mode == "collection":
            key = uuid4().hex
            self.sets[key] = (kind, pack(matched))
            result["result_set_id"] = key
        return result

    def place_history(self, place, session_id=None, include_online=False):
        """Resolve a point, name, alias or ID, enumerate uncertainty instead of silently picking a place."""
        places = [
            decode(r)["attributes"]["place"]
            for r in self.db.execute("SELECT * FROM nodes WHERE kind='Place' ORDER BY id")
        ]
        if isinstance(place, (list, tuple)):
            from places import PlaceIndex

            info = PlaceIndex(places).locate(place)
            ids = [info["place_id"]] + (info["alternative_ids"] if info["ambiguous"] else [])
            candidates = [p for p in places if p["place_id"] in ids]
        else:
            key = place.strip()
            candidates = [p for p in places if key in (p["place_id"], p["name"])]
            if not candidates and key:
                candidates = [p for p in places if any(key in v for v in [p["name"], *p["aliases"]])]
        if len(candidates) != 1:
            return {"status": "ambiguous" if candidates else "unknown", "places": candidates, "history": []}
        p = candidates[0]
        pid = p["place_id"]
        history = []
        for (sid,) in self.db.execute("SELECT session_id FROM recordings ORDER BY seq_no"):
            if session_id and session_id != sid:
                continue
            cov = self.db.execute(
                "SELECT * FROM coverage WHERE place_id=? AND session_id=?", (pid, sid)
            ).fetchone()
            row = {"session_id": sid, "coverage": dict(cov) if cov else None, "objects": [], "episodes": []}
            objects = {}
            kinds = (
                ("Observation", "Episode", "Track", "GroupObservation", "Alert")
                if include_online else ("Observation", "Episode")
            )
            for r in self.db.execute(
                f"SELECT * FROM nodes WHERE place_id=? AND session_id=? AND kind IN ({','.join('?' * len(kinds))}) ORDER BY start_s,id",
                (pid, sid, *kinds),
            ):
                rec = decode(r)
                if r["kind"] == "Observation":
                    obj = objects.setdefault(r["entity_id"], rec)
                    if obj is not rec:
                        obj["evidence_refs"] = list(
                            dict.fromkeys(obj["evidence_refs"] + rec["evidence_refs"])
                        )
                elif r["kind"] == "Episode" or include_online:
                    row.setdefault(NAMES[r["kind"]], []).append(rec)
            row["objects"] = list(objects.values())
            history.append(row)
        if not history:
            raise ValueError("unknown recording")
        return {
            "status": "ok",
            "place": p,
            "history": history,
            "caveat": "按录制分期展示观测，未见不代表消失。待核事件、身份及实时预测需查证原图。",
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--device", default="cpu")
    p.add_argument("--place")
    p.add_argument("--session")
    p.add_argument("--online", action="store_true")
    args = p.parse_args()
    with Memory(args.db, args.device) as mem:
        if args.place:
            result = mem.place_history(args.place, args.session, args.online)
        else:
            req = json.load(sys.stdin)
            if isinstance(req, list):
                result = []
                for step in req:
                    if step["scope"] == {"result_set_id": "$previous"}:
                        step["scope"]["result_set_id"] = result[-1]["result_set_id"]
                    result.append(mem.call(**step))
            else:
                result = mem.call(**req)
        print(json.dumps(result, ensure_ascii=False, indent=2))
