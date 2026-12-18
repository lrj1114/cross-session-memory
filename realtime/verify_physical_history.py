"""Read-only regression for two captures, separate from production inference."""

import argparse
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path


def verify(first, next_run):
    samples = []
    all_tracks = []
    for run in (first, next_run):

        def load(name, run=run):
            return json.loads((run / name).read_bytes())

        rt = load("runtime.json")
        tracks = load("tracks.json")
        groups = load("groups.json")
        if (
            load("trim.json")["processed_frames"] != rt["source_frames"]
            or rt["lost_pollution"]
        ):
            raise ValueError("Incomplete or unlocalized observations")
        byid = {r["track_id"]: r for r in tracks}
        all_tracks.append(byid)
        for group in groups:
            if not group.get("layout"):
                continue
            shown = set()
            for ref in group["references"]:
                for item in ref["boxes"]:
                    row = byid[item["track_id"]]
                    assert (
                        group["member_track_ids"][item["member_number"] - 1]
                        == row["track_id"]
                    )
                    assert any(
                        o["frame_idx"] == ref["frame"] and o["box"] == item["bbox"]
                        for o in row["observations"]
                    )
                    shown.add(row["track_id"])
            assert shown == set(group["member_track_ids"])
        samples.append(
            {
                "session": rt["session_id"],
                "fps": rt["wall_fps"],
                "counts": dict(
                    Counter(r.get("subtype") for r in tracks if r.get("row_instance"))
                ),
                "layouts": sorted(
                    (g["class_name"], g["layout"], len(g["members"]))
                    for g in groups
                    if g.get("layout")
                ),
            }
        )
    assert samples[0]["layouts"] == [("temporary_sign", "line", 3)] * 2 + [
        ("traffic_cone", "line", 5),
        ("traffic_cone", "line", 6),
        ("traffic_cone", "perimeter", 4),
    ]
    assert samples[0]["counts"] == {
        "parking_a_frame": 6,
        "reflective_post": 4,
        "striped_cone": 16,
        "warning_cone": 1,
    }
    assert samples[1]["counts"]["striped_cone"] == 18
    assert samples[1]["layouts"] == [("traffic_cone", "line", 6)] * 2 + [
        ("traffic_cone", "perimeter", 4)
    ]
    pairs = []
    with closing(
        sqlite3.connect(
            (next_run / "memory.sqlite3").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        for a, b in [
            (1446, 1399),
            (1474, 1408),
            (1339, 1260),
            (1272, 1182),
            (742, 678),
            (824, 732),
        ]:
            x, y = all_tracks[0][a], all_tracks[1][b]
            eid = x["matched_entity_id"]
            assert (
                eid
                and eid == y["matched_entity_id"]
                and x["class_name"] == y["class_name"]
            ), (a, b, eid, y["matched_entity_id"])
            assert y["association"]["action"] == "continued"
            assert x.get("instance_type") == y.get("instance_type")
            seen = {
                sid
                for (sid,) in db.execute(
                    "SELECT session_id FROM entity_observations WHERE entity_id=? AND observation_kind='seen'",
                    (eid,),
                )
            }
            assert all(s["session"] in seen for s in samples)
            pairs.append(
                {
                    "first": a,
                    "second": b,
                    "label": x.get("instance_type") or x["class_name"],
                    "entity": eid,
                    "distance_xy_m": round(
                        math.dist(x["position_m"][:2], y["position_m"][:2]), 3
                    ),
                }
            )
    return {"samples": samples, "checked": pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("next_run", type=Path)
    print(json.dumps(verify(**vars(parser.parse_args())), indent=2, ensure_ascii=False))
