"""Publish a reviewed ledger from the frozen release, preserving raw observations."""
from contextlib import closing
from pathlib import Path
import json
import sqlite3

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "master_memory.sqlite3"
REVIEWED = HERE.parent / "master_memory-reviewed.sqlite3"
SESSION = "20260827_151638"
QUALITY = HERE.parent / "snapshot-quality" / f"{SESSION}.json"
KEEP = "entity:20260813_152548:dsg:5692549928996307105"
PREFERRED = "7998392938210001476"
DATASET = f"daaam-runtime/multi-session-20261031/datasets/{SESSION}"


def ensure_unlinked(connection, entity):
    if connection.execute(
        "SELECT 1 FROM events WHERE entity_id=? OR related_entity_id=? UNION ALL "
        "SELECT 1 FROM graph_edges WHERE src_id=? OR dst_id=?", (entity,) * 4,
    ).fetchone():
        raise ValueError(f"Removed alias has linked events or edges: {entity}")


def merge_aliases(connection, aliases, observations):
    for duplicate, preferred in aliases.items():
        old, new = observations[duplicate], observations[preferred]
        target = KEEP if preferred == PREFERRED else new["entity_id"]
        for record in (old, new):
            entity = record["entity_id"]
            evidence = json.loads(record["evidence_json"])
            evidence.update(decision="continued", reviewed_same_entity=True, original_entity_id=entity,
                            review_preferred_native_id=preferred)
            connection.execute("UPDATE entity_observations SET entity_id=?,evidence_json=? WHERE obs_id=?",
                               (target, json.dumps(evidence, ensure_ascii=False), record["obs_id"]))
            if entity != target:
                ensure_unlinked(connection, entity)
                connection.execute("DELETE FROM entities WHERE entity_id=?", (entity,))
        connection.execute("UPDATE entities SET last_seen_seq=2 WHERE entity_id=?", (target,))


def enrich(connection, quality):
    rows = connection.execute("SELECT * FROM entity_observations WHERE session_id=? AND native_dsg_id IS NOT NULL",
                              (SESSION,)).fetchall()
    for row in rows:
        update = quality.get(row["native_dsg_id"], {})
        info = json.loads(row["evidence_json"])
        if update.get("desc_zh"):
            info["desc_zh"] = update["desc_zh"]
        cls = update.get("class_name")
        if cls:
            ensure_unlinked(connection, row["entity_id"])
            info.update(source_class=cls, source_mobility=update["mobility"])
            connection.execute("UPDATE entities SET class_name=?,mobility=? WHERE entity_id=?",
                               (cls, update["mobility"], row["entity_id"]))
        if update.get("desc_zh") and row["observation_kind"] == "seen" and row["native_dsg_id"] == info.get("review_preferred_native_id", row["native_dsg_id"]):
            connection.execute("UPDATE entities SET desc_zh=? WHERE entity_id=?", (update["desc_zh"], row["entity_id"]))
        bbox, path = row["bbox_2d"], row["source_frame_path"]
        if update.get("box") and (not bbox or min(json.loads(bbox)[2]-json.loads(bbox)[0],json.loads(bbox)[3]-json.loads(bbox)[1]) < 24 or cls):
            bbox = json.dumps(update["box"])
            path = f"{DATASET}/rgb/{update['frame']:06d}.png"
            info["box_source"] = update["box_source"]
        connection.execute("UPDATE entity_observations SET bbox_2d=?,source_frame_path=?,evidence_json=? WHERE obs_id=?",
                           (bbox, path, json.dumps(info, ensure_ascii=False), row["obs_id"]))


def main():
    quality = json.loads(QUALITY.read_text())
    temp = REVIEWED.with_suffix(".tmp")
    with closing(sqlite3.connect(BASE.as_uri() + "?mode=ro", uri=True)) as source, closing(sqlite3.connect(temp)) as new:
        if REVIEWED.exists():
            with closing(sqlite3.connect(REVIEWED.as_uri() + "?mode=ro", uri=True)) as existing:
                for table, key in (("sessions", "session_id"), ("events", "event_id")):
                    keys = f"SELECT {key} FROM {table}"
                    if set(existing.execute(keys)) != set(source.execute(keys)):
                        raise ValueError("Reviewed ledger contains later changes; preserve it and use a new migration")
        source.backup(new)
        new.row_factory = sqlite3.Row
        trigger = new.execute("SELECT sql FROM sqlite_master WHERE name='observations_no_update'").fetchone()[0]
        with new:
            new.execute("PRAGMA foreign_keys=ON")
            new.execute("BEGIN IMMEDIATE")
            new.execute("DROP TRIGGER observations_no_update")
            observations = {r["native_dsg_id"]: r for r in new.execute(
                "SELECT * FROM entity_observations WHERE session_id=?", (SESSION,)
            )}
            merge_aliases(new, quality["aliases"], observations)
            enrich(new, quality["objects"])
            meta = json.loads(new.execute("SELECT metadata_json FROM sessions WHERE session_id=?", (SESSION,)).fetchone()[0])
            meta["snapshot_quality_path"] = QUALITY.relative_to(HERE.parents[3]).as_posix()
            new.execute("UPDATE sessions SET metadata_json=? WHERE session_id=?", (json.dumps(meta, ensure_ascii=False), SESSION))
            new.execute(trigger)
            assert new.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert not new.execute("PRAGMA foreign_key_check").fetchall()
    temp.replace(REVIEWED)
    print(REVIEWED)


if __name__ == "__main__":
    main()
