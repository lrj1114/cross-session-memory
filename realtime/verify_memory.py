#!/usr/bin/env python3
"""Check the published two-session graph, including its local image and text encoders."""

import argparse
import hashlib
import json

from build_memory import DEFAULT_DB, P2, PROJECT
from retrieval import Memory


def verify(db, device):
    report = {"sha256": hashlib.sha256(db.read_bytes()).hexdigest()}
    with Memory(db, device) as memory:
        assert memory.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not memory.db.execute("PRAGMA foreign_key_check").fetchall()
        assert memory.place_history("长椅")["status"] == "ambiguous"
        entrance = memory.place_history("玻璃门入口")["history"]
        report["entrance"] = [(len(r["objects"]), len(r["episodes"])) for r in entrance]
        assert report["entrance"] == [(16, 7), (23, 5)]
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
