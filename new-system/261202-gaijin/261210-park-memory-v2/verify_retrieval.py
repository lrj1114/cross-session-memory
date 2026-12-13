"""Verify the reviewed ledger, retrieval funnels, permission gate and optional cold writes."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile

import numpy as np

from retrieval import Retrieval
from skills import MemorySkills

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = "20260813_152548"
LATER = "20260827_151638"


def verify_live():
    r = Retrieval(HERE / "master_memory.sqlite3", HERE / "sessions", ROOT)
    two_sessions = {"session_ids": [BASE, LATER]}
    changes = r.call("P02", {"record_type": "events", "fields": {
        "change_subtype": ["appeared", "replaced"], "session_id": LATER,
    }}, output_format="collection")
    assert changes["matched_count"] == 4 and not changes["items"]
    funnel = {"result_set_id": changes["result_set_id"]}
    counts = r.call("P12", {"group_by": "change_subtype"}, funnel)
    assert counts["aggregation"]["groups"] == [{"value": "appeared", "count": 2}, {"value": "replaced", "count": 2}]
    event = next(item for item in counts["items"] if item["change_subtype"] == "replaced")
    read = r.call("P01", {"record_type": "events", "ids": [event["event_id"], "missing"]})
    assert read["matched_count"] == 1 and len(read["evidence_refs"]) >= 2
    relation = r.call("P11", {"ids": [event["entity_id"]], "edge_type": "REPLACED_BY", "direction": "out"})
    assert relation["matched_count"] == 1 and relation["items"][0]["dst_id"] == event["related_entity_id"]
    center = event["position_m"]
    spatial = r.call("P03", {"center_m": center, "radius_m": 0.01}, funnel)
    assert spatial["items"][0]["event_id"] == event["event_id"] and spatial["items"][0]["distance_m"] == 0
    x, y = center[:2]
    polygon = r.call("P04", {"polygon_m": [[x-1, y-1], [x+1, y-1], [x+1, y+1], [x-1, y+1]]}, funnel)
    assert event["event_id"] in {item["event_id"] for item in polygon["items"]}
    corridor = r.call("P04", {"trajectory_session_id": BASE, "buffer_m": 2},
                      {"record_type": "events", "session_ids": [BASE]})
    pose = r.call("P05", {"reference": {"session_id": BASE, "frame": 0}, "radius_m": 1, "top_k": 3},
                  {"session_ids": [BASE]})
    assert pose["matched_count"] > 0 and all(item["frame"] != 0 and item["distance_m"] < 1 for item in pose["items"])
    timeline = r.call("P06", {"record_type": "entity_observations", "session_id": BASE, "valid_interval": [80, 130]})
    assert timeline["matched_count"] > 0 and all(item["session_id"] == BASE for item in timeline["items"])
    text = r.call("P07", {"record_type": "events", "text": "蓝白大巴"}, funnel)
    assert text["matched_count"] == 1 and len({ref["session_id"] for ref in text["evidence_refs"]}) == 2
    anchored = r.call("P11", {"ids": [event["entity_id"]]}, {"ids": ["different"]})
    assert anchored["matched_count"] == 0 and anchored["status"] == "ok"
    qa = MemorySkills(r)
    diff = qa.answer("第1期和第2期有哪些变化")
    assert diff["matched_count"] == 4 and len(diff["map_points"]) == 4 and len(diff["evidence_refs"]) == 11
    evolved = qa.run("retrieve-object-evolution", {"entity_id": event["entity_id"]})
    assert evolved["matched_count"] >= 1
    nearby = qa.run("retrieve-place-history", {"center_m": center, "radius_m": 2,
                                             "session_ids": two_sessions["session_ids"]})
    assert nearby["matched_count"] > 0
    assert qa.run("retrieve-person-trace", {"entity_id": "person:p_test"})["status"] == "unavailable"
    assert qa.answer("第99期有哪些变化")["status"] == "needs_context"
    return {
        "P01_evidence": len(read["evidence_refs"]), "P02_collection": changes["matched_count"],
        "P03_hits": spatial["matched_count"], "P04_polygon": polygon["matched_count"],
        "P04_trajectory": corridor["matched_count"], "P05_frames": pose["matched_count"],
        "P06_observations": timeline["matched_count"], "P07_phrase": text["matched_count"],
        "P11_replacement_edges": relation["matched_count"], "P12_groups": counts["aggregation"]["groups"],
        "skills": {"session_diff": diff["matched_count"], "object_evolution": evolved["matched_count"],
                   "place_history": nearby["matched_count"], "person_trace_default": "unavailable"},
    }


def verify_cold(db, cold, real_index):
    with closing(sqlite3.connect((HERE / "master_memory.sqlite3").as_uri() + "?mode=ro", uri=True)) as original:
        with closing(sqlite3.connect(db)) as copy:
            original.backup(copy)
    folder = cold / LATER
    folder.mkdir(parents=True)
    vector = np.zeros(512, dtype=np.float32)
    vector[7] = 1
    np.save(folder / "face_emb.npy", vector.reshape(1, -1), allow_pickle=False)
    entity = "person:p_test"
    with closing(sqlite3.connect(db)) as con, con:
        # The temporary fixture replaces this session's cold face array with one synthetic sample.
        con.execute("DELETE FROM face_samples WHERE session_id = ?", (LATER,))
        con.execute("INSERT INTO entities VALUES(?, 'person', 'movable', 'live', '[0,0,0]',2,2,'','person')", (entity,))
        con.execute("INSERT INTO face_samples VALUES(?, ?, ?, 'test-track', 0, 'test_model', '{}')", ("s1", entity, LATER))
        if real_index:
            con.execute("""CREATE TEMP TABLE review_check AS
                           SELECT o.*, e.event_id FROM entity_observations o JOIN events e
                           ON o.entity_id=e.entity_id
                           WHERE e.change_subtype='appeared' AND o.session_id=? AND o.bbox_2d IS NOT NULL
                               AND o.source_frame_path LIKE '%003570.png'
                           LIMIT 1""", (LATER,))
            old = con.execute("SELECT * FROM review_check")
            column = [description[0] for description in old.description]
            record = dict(zip(column, old.fetchone()))
            review = "test-vector-real-bus"
            evidence = json.loads(record["evidence_json"])
            evidence["review_id"] = review
            approved_entity = "object:test-reviewed-bus"
            con.execute("""INSERT INTO entities
                SELECT ?,class_name,mobility,status,position_m,first_seen_seq,last_seen_seq,desc_zh,entity_kind
                FROM entities WHERE entity_id=?""", (approved_entity, record["entity_id"]))
            con.execute("""INSERT INTO entity_observations
                SELECT 'test:reviewed:bus',?,session_id,valid_interval,source_frame_path,bbox_2d,
                    NULL,vlm_verdict,position_m,observation_kind,status_after,?
                FROM review_check""", (approved_entity, json.dumps({**evidence, "item_key": approved_entity})))
            con.execute("""INSERT INTO review_queue(review_id, session_id, change_subtype, entity_id, proposal_json, state, decision_json)
                           VALUES(?, ?, 'appeared', ?, '{}', 'accepted','{"verdict":"accept"}')""",
                        (review, LATER, approved_entity))
            con.execute("UPDATE events SET entity_id=?,details_json=json_set(details_json,'$.review_id',?) WHERE event_id=?",
                        (approved_entity, review, record["event_id"]))
    off = Retrieval(db, cold, ROOT)
    on = Retrieval(db, cold, ROOT, allow_person_search=True)
    assert off.call("P01", {"ids": [entity]})["matched_count"] == 0
    assert off.call("P09", {"image_kind": "face", "model_id": "test_model", "vector": vector.tolist()})["status"] == "unavailable"
    face = on.call("P09", {"image_kind": "face", "model_id": "test_model", "vector": vector.tolist()})
    assert face["items"][0]["entity_id"] == entity and face["items"][0]["score"] == 1
    assert on.call("P09", {"image_kind": "face", "model_id": "different", "vector": vector.tolist()})["matched_count"] == 0
    result = {"face_synthetic": {"score": face["items"][0]["score"], "permission_gate": True, "encoder_gate": True}}
    if real_index:
        from index_confirmed import index_session

        origin = HERE / "sessions" / LATER
        for name in ("manifest.json", "clip.npy", "t5.npy"):
            shutil.copy2(origin / name, folder / name)
        prior = json.loads((folder / "manifest.json").read_text())
        first = index_session(db, cold, ROOT, LATER, on.providers)
        new = json.loads((folder / "manifest.json").read_text())
        repeat = index_session(db, cold, ROOT, LATER, on.providers)
        assert len(first["indexed"]) == 1 and repeat["already_indexed"] == first["indexed"] and not repeat["indexed"]
        assert all((folder / name).is_file() and len(new["vector_rows"][name]["rows"]) == len(prior["vector_rows"][name]["rows"]) + 1
                   for name in ("clip.npy", "t5.npy"))
        query = on.call("P08", {"text": "a large blue and white bus", "top_k": 1},
                        {"session_ids": [LATER], "ids": [approved_entity]})
        assert query["status"] == "ok" and query["items"][0]["entity_id"] == approved_entity
        result["cold_index"] = {"copied_db": True, "source_frame": record["source_frame_path"],
                                "first": first, "repeat": repeat, "live_query_status": query["status"],
                                "after_shapes": {name: entry["shape"] for name, entry in new["vector_rows"].items()}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-index", action="store_true", help="Encode one approved real frame in a temporary ledger")
    args = parser.parse_args()
    result = verify_live()
    with tempfile.TemporaryDirectory(prefix="park-memory-v2-retrieval-") as sandbox:
        folder = Path(sandbox)
        result.update(verify_cold(folder / "ledger.sqlite3", folder / "sessions", args.real_index))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
