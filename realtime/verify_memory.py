#!/usr/bin/env python3
"""Check the published two-session graph, including its local image and text encoders."""

import argparse
import hashlib
import json

from build_memory import DEFAULT_READ_DB as DEFAULT_DB
from build_memory import P2, PROJECT
from retrieval import Memory


def verify(db, device):
    report = {"sha256": hashlib.sha256(db.read_bytes()).hexdigest()}
    with Memory(db, device) as memory:
        assert memory.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not memory.db.execute("PRAGMA foreign_key_check").fetchall()
        assert memory.place_history("长椅")["status"] == "ambiguous"
        entrance = memory.place_history("玻璃门入口")["history"]
        report["entrance"] = [(len(r["objects"]), len(r["episodes"])) for r in entrance]
        projection = memory.db.execute("SELECT value FROM metadata WHERE key='history_physical'").fetchone()
        aliases = json.loads(projection[0])["aliases"] if projection else {}
        # The two entrance sign observations used to contribute one object each.
        first = {o["entity_id"] for o in entrance[0]["objects"]}
        sign = "entity:20260813_152548:dsg:7998392938210001910"
        merged_sign = sign in aliases
        if merged_sign:
            assert aliases[sign] in first and sign not in first
        for old, canonical in aliases.items():
            assert not memory.db.execute("SELECT 1 FROM nodes WHERE id=? OR entity_id=?", (old, old)).fetchone()
            assert memory.db.execute("SELECT 1 FROM nodes WHERE id=? AND kind='Entity'", (canonical,)).fetchone()
        assert report["entrance"] == [
            (objects + sum("furniture_review" in obj["attributes"] for obj in row["objects"]), episodes)
            for row, (objects, episodes) in zip(entrance, [(16 - merged_sign, 7), (23, 5)], strict=True)
        ]
        furniture = [
            (row["id"], row["entity_id"], json.loads(row["attributes"]))
            for row in memory.db.execute(
                """SELECT id, entity_id, attributes FROM nodes WHERE kind='Observation' AND session_id=?
                   AND json_type(attributes, '$.furniture_review') IS NOT NULL""",
                (P2,),
            )
        ]
        reviewed_tracks = memory.db.execute(
            """SELECT count(*) FROM nodes WHERE kind='Track' AND session_id=?
               AND json_type(attributes, '$.furniture_review') IS NOT NULL""",
            (P2,),
        ).fetchone()[0]
        if reviewed_tracks:
            assert reviewed_tracks == len(furniture) == 2
            assert {attrs["instance_type"] for _, _, attrs in furniture} == {"chair", "table"}
            assert len({eid for _, eid, _ in furniture}) == 2
            report["reviewed_furniture"] = {}
            for oid, eid, attrs in furniture:
                review = attrs["furniture_review"]
                assert review["entity_id"] == eid and review["name"] == attrs["name"]
                assert len(attrs["instance_views"]) >= 2
                track_ref = f"track:{P2}:{attrs['track_id']}"
                assert memory.db.execute(
                    "SELECT count(*) FROM edges WHERE src=? AND dst=? AND relation='OBSERVES'", (oid, eid)
                ).fetchone()[0] == 1
                assert memory.db.execute(
                    "SELECT count(*) FROM edges WHERE src=? AND dst=? AND relation='POSSIBLE_MATCH'", (track_ref, eid)
                ).fetchone()[0] == 1
                older = memory.db.execute(
                    "SELECT count(*) FROM nodes WHERE kind='Observation' AND entity_id=? AND session_id!=?",
                    (eid, P2),
                ).fetchone()[0]
                assert bool(older) == (attrs["instance_type"] == "chair")
                if attrs["instance_type"] == "table":
                    assert not memory.db.execute("SELECT 1 FROM nodes WHERE kind='Episode' AND entity_id=?", (eid,)).fetchone()
                report["reviewed_furniture"][attrs["instance_type"]] = {
                    "entity_id": eid, "observation_id": oid, "track_id": attrs["track_id"], "name": attrs["name"],
                }
        auto = list(memory.db.execute("""SELECT attributes FROM nodes WHERE kind='Track' AND session_id=?
            AND json_type(attributes, '$.furniture_auto')='object'""",(P2,)))
        if auto:
            report["auto_furniture"] = [json.loads(row[0])["furniture_auto"] for row in auto]
            assert len(auto)==2 and {json.loads(row[0])["instance_type"] for row in auto}=={"chair","table"}
            if memory.db.execute("SELECT 1 FROM metadata WHERE key=?", ("review_source_sha256:"+P2,)).fetchone():
                assert len(furniture)==2
        bus = memory.place_history("区域12", P2)["history"][0]
        assert any(r["class_name"] == "bus" for r in bus["objects"])
        assert any("大巴" in e["text"] and e["status"] != "pending" for e in bus["episodes"])
        assert not {"tracks", "alerts"} & bus.keys()
        for kind in ("selected", "deferred"):
            result = memory.call("P02", {"field": "quality_status", "value": kind}, {"collection": "tracks"})
            report[kind] = result["matched_count"]
        assert report["selected"] and report["deferred"]
        assert (
            report["selected"] + report["deferred"]
            == memory.call("P01", {}, {"collection": "tracks"})["matched_count"]
        )
        groups = memory.call("P02", {"field": "group_entity_id", "value": "group:entrance-a-frame"},
                             {"collection": "group_observations"})["records"]
        if groups:
            group = groups[0]["attributes"]["group"]
            assert len(group["observed_member_ids"]) == 3 and len(set(group["member_track_ids"])) == 3
            for tid in group["member_track_ids"]:
                assert memory.db.execute("SELECT count(*) FROM edges WHERE src=? AND dst=? AND relation='HAS_MEMBER_TRACK'",
                    (groups[0]["id"],f"track:{P2}:{tid}")).fetchone()[0] == 1
            group_edges = memory.db.execute("SELECT relation, count(*) FROM edges WHERE src=? GROUP BY relation",
                                            (groups[0]["id"],)).fetchall()
            assert dict(group_edges)["HAS_MEMBER_TRACK"] == 3
            assert dict(group_edges).get("HAS_OVERVIEW_TRACK",0) == len(group["overview_track_ids"])
            report["entrance_group"] = {"members": group["member_track_ids"], "overview": group["overview_track_id"]}
        for tool, collection in (("P08", "observations"), ("P09", "observations"), ("P10", "views")):
            scope = {"collection": collection}
            query = {"text": "蓝白大巴"}
            if tool != "P08":
                target = memory.call("P01", {}, scope, {"limit": 1})["records"][0]
                query = {"path": str(PROJECT / target["evidence_refs"][0])}
                if tool == "P09":
                    query["bbox_2d"] = target["attributes"]["bbox_2d"]
            result = memory.call(tool, query, scope, {"limit": 1})
            top = result["records"][0]
            report[tool] = {k: top[k] for k in ("id", "class_name", "similarity")}
            if tool == "P08":
                assert top["class_name"] == "bus"
            else:
                assert top["id"] == target["id"] and top["similarity"] > 0.999
    return report


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(verify(args.db, args.device), ensure_ascii=False, indent=2))
