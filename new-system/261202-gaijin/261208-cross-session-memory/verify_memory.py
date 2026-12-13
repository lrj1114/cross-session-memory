#!/usr/bin/env python3
"""Verify the two-period result plus synthetic archive, reactivation and future ICP."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import sqlite3

import numpy as np

from memory_inputs import HERE, Item, compatible, fit_trajectory, json_text, match, project_path, read_json
from reconcile_session import archive_missed, connect, import_events, update
from visual_review import ready

P1, P2 = "20260813_152548", "20260827_151638"


def read_only(db):
    con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def verify_release(db, audit_file):
    con = read_only(db)
    assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert not con.execute("PRAGMA foreign_key_check").fetchall()
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert tables == {"sessions", "entities", "entity_observations", "events", "graph_edges"}
    sessions = con.execute("SELECT * FROM sessions ORDER BY seq_no").fetchall()
    assert [(s["session_id"], s["map_version"]) for s in sessions] == [(P1, "map_v1"), (P2, "map_v1")]
    assert abs(sessions[1]["icp_median_err"] - 0.81) < 0.001

    event_counts = Counter()
    for e in con.execute("SELECT * FROM events"):
        event_counts[e["session_id"], e["event_type"]] += 1
        refs = json.loads(e["evidence_paths"])
        assert refs and all(project_path(path).is_file() for path in refs), e["event_id"]
        assert len(json.loads(e["position_m"])) == 3
    assert event_counts == {
        (P1, "human_object_interaction"): 30, (P1, "human_activity"): 9, (P1, "dynamic_object_motion"): 2,
        (P2, "human_object_interaction"): 15, (P2, "human_activity"): 7, (P2, "object_change"): 3,
    }

    for (sid, expected) in [(P1, 185), (P2, 155)]:
        manifest = read_json(HERE / "sessions" / sid / "manifest.json")
        with (HERE / "sessions" / sid / "mesh.ply").open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == manifest["mesh_sha256"]
        for kind in ("clip.npy", "t5.npy"):
            array = np.load(HERE / "sessions" / sid / kind, allow_pickle=False)
            assert array.shape == (expected, 768)
        raw_ids = con.execute("""
            SELECT native_dsg_id, count(*) FROM entity_observations
            WHERE session_id=? AND native_dsg_id IS NOT NULL AND observation_kind IN ('seen','member')
            GROUP BY native_dsg_id
        """, (sid,)).fetchall()
        assert len(raw_ids) == expected and all(n == 1 for _, n in raw_ids)

    changes = con.execute("SELECT * FROM events WHERE event_type='object_change'").fetchall()
    assert Counter(e["change_type"] for e in changes) == {"appeared": 1, "replaced": 2}
    assert len([e for e in changes if e["change_type"] == "appeared" and "大巴" in e["summary_zh"]]) == 1
    for change in changes:
        assert len({v["session_id"] for v in json.loads(change["details_json"])["views"]}) == 2
        if change["change_type"] == "replaced":
            status = con.execute("SELECT status FROM entities WHERE entity_id=?", (change["entity_id"],)).fetchone()[0]
            assert status == "replaced"
            assert con.execute("""
                SELECT 1 FROM graph_edges WHERE src_id=? AND dst_id=? AND edge_type='REPLACED_BY'
            """, (change["entity_id"], change["related_entity_id"])).fetchone()
    for native in ("5692549928996307186", "5692549928996307026"):
        e = con.execute("SELECT status,last_seen_seq FROM entities WHERE entity_id=?", (f"entity:{P1}:dsg:{native}",)).fetchone()
        assert tuple(e) == ("live", 2)

    audit = read_json(audit_file)
    assert all(compatible(x["old_class_name"], x["class_name"]) for x in audit["decisions"] if x.get("old_class_name"))
    assert audit["summary"]["incompatible_pairs"] == 0
    for row in audit["decisions"]:
        current_match = row.get("match", {})
        if row.get("old_class_name") and not row.get("group") and not current_match.get("reviewed_outside_gate"):
            assert current_match["xy_m"] <= 3.5

    scratch = sqlite3.connect(":memory:")
    scratch.row_factory = sqlite3.Row
    con.backup(scratch)
    source = HERE / "stage4" / "results" / P2 / "events.json"
    assert import_events(scratch, source, P2) == 0
    assert scratch.execute("SELECT count(*) FROM events").fetchone()[0] == 66
    try:
        scratch.execute("UPDATE entity_observations SET status_after='live'")
    except sqlite3.IntegrityError:
        pass
    else:
        raise AssertionError("Observation history could be overwritten")
    scratch.close()
    entity_counts = [tuple(r) for r in con.execute("""
        SELECT entity_kind, status, count(*) FROM entities GROUP BY entity_kind,status ORDER BY 1,2
    """)]
    print("Release", "tables=5", "integrity=ok", "events=66", "native coverage=185+155",
          "APPEND-ONLY=pass", "stage4 replay=0", "incompatible pairs=0", entity_counts)
    con.close()


def synthetic_lifecycle():
    con = connect(":memory:")
    ident = np.eye(4)
    unit = json_text(ident.tolist())
    root = HERE / "sessions" / P1
    for seq in range(1, 13):
        metadata = json_text({"complete_patrol": seq != 3})
        con.execute("INSERT INTO sessions VALUES (?,?,?,?,?,?,?)",
                    (f"test-{seq}", seq, "2026-01-01", "map_v1", unit, 0, metadata))
    p = np.array([1.0, 0.0, 0.0])
    old = Item("one", "test-object", "test-1", "bench", "immovable", p, "长椅",
               {}, [0, 0], [0], [], native_ids=["one"])
    from reconcile_session import insert_entity, add_obs
    stage = SimpleNamespace(session_id="test-1", rgb=lambda _: root / "rgb/000000.png")
    insert_entity(con, old, seq=1)
    add_obs(con, old, stage, old.key, "baseline")
    audit = []
    stage.session_id = "test-11"
    archive_missed(con, stage, 11, audit, True)
    assert not audit
    stage.session_id = "test-12"
    archive_missed(con, stage, 12, audit, True)
    assert audit[0]["decision"] == "archived"
    new = Item("two", "test-later", "test-13", "bench", "immovable", p + [.3, 0, 0],
               "长椅", {}, [0, 0], [0], [], native_ids=["two"])
    stage.session_id = "test-13"
    stage.root, stage.timestamps, stage.path_length = root, [0.0], 0.0
    reviewer = SimpleNamespace(identity=lambda *args: ready({"verdict": "same"}))
    returned = update(con, {"seq_no": 13, "complete_patrol": True}, stage, ident, 0.0, {}, "map_v1",
                      [new], reviewer, {old.key: old}, None, [])
    assert returned[0]["decision"] == "reactivated" and returned[0]["entity_id"] == old.key
    assert tuple(con.execute("SELECT status,last_seen_seq FROM entities").fetchone()) == ("live", 13)
    assert con.execute("SELECT count(*) FROM events").fetchone()[0] == 0
    wrong_class = Item("three", "test-other", "test-13", "traffic_cone", "movable", p, "", {}, [0, 0], [0], [])
    assert match([old], [wrong_class]) == {}
    near = match([old], [new])
    assert near and near[0][1]["xy_m"] < 3.5

    car = Item("car", "test-car", "test-13", "car", "movable", p, "汽车", {}, [0, 0], [0], [], native_ids=["car"])
    insert_entity(con, car, seq=13)
    add_obs(con, car, stage, car.key, "baseline")
    stage.session_id = "test-14"
    reviewer.absence = lambda *args: ready({
        "verdict": "departed", "views": [{"session_id": "test-14", "frame": 0, "path": str(stage.rgb(0))}],
    })
    cases = update(con, {"seq_no": 14, "complete_patrol": True}, stage, ident, 0.0, {}, "map_v1",
                   [], reviewer, {new.key: new, car.key: car}, None, [])
    assert {r["entity_id"]: r["decision"] for r in cases} == {old.key: "retained_unseen", car.key: "departed"}
    assert tuple(con.execute("SELECT event_type,change_type FROM events").fetchone()) == ("object_change", "departed")
    con.close()
    print("Synthetic lifecycle incomplete patrol excluded, tenth complete miss archives, VLM continuity reactivates, verified vacant slot departs")


def synthetic_icp():
    t = np.linspace(0, 1, 200)
    target = np.column_stack((42 * t + 5 * np.sin(12 * t), 23 * np.sin(6 * t) + 6 * t, 3 * t + np.sin(4 * t)))
    a = np.deg2rad(37)
    rotation = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    source = (target - [11, -7, 2]) @ rotation
    matrix, median, details = fit_trajectory(source, target)
    assert np.allclose(matrix[:3, :3], rotation, atol=.03)
    assert median < .05 and details["method"] == "360_yaw_then_40_trimmed_se3_icp"
    print(f"Synthetic trajectory 360° coarse search + 40 SE(3) ICP iterations, median {median:.6f} m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=HERE / "master_memory.sqlite3")
    parser.add_argument("--audit", type=Path, default=HERE / "audit" / f"audit-{P2}.json")
    args = parser.parse_args()
    verify_release(args.db, args.audit)
    synthetic_lifecycle()
    synthetic_icp()


if __name__ == "__main__":
    main()
