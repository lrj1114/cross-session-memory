"""Record the original-image review without rewriting source observations or events."""
import json
from pathlib import Path
import sqlite3

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]
SID = "20260813_152548"


def main():
    findings = json.loads((HERE / "exclusion.json").read_text())
    db = RUN / "master_memory-reviewed.sqlite3"
    backup = HERE / "before.sqlite3"
    with sqlite3.connect(db) as con:
        con.execute("PRAGMA foreign_keys=ON")
        if not backup.exists():
            with sqlite3.connect(backup) as dest:
                con.backup(dest)
        con.execute("BEGIN IMMEDIATE")
        meta = json.loads(con.execute("SELECT metadata_json FROM sessions WHERE session_id=?", (SID,)).fetchone()[0])
        reviewed = meta.setdefault("rejected_background_entities", {})
        for entity, review in findings.items():
            if entity in reviewed:
                continue
            if con.execute(
                "SELECT 1 FROM events WHERE entity_id=? OR related_entity_id=? UNION ALL "
                "SELECT 1 FROM graph_edges WHERE src_id=? OR dst_id=?", (entity,)*4,
            ).fetchone():
                raise ValueError(f"Entity has references requiring review: {entity}")
            position, cls = con.execute("SELECT position_m,class_name FROM entities WHERE entity_id=?", (entity,)).fetchone()
            if cls != "drain_grate":
                raise ValueError("Unexpected source class")
            con.execute("UPDATE entities SET status='archived' WHERE entity_id=?", (entity,))
            con.execute("INSERT INTO entity_observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (f"state:{SID}:{entity}:rejected_background", entity, SID, None, None, None, None, None,
                         position, "state", "archived", json.dumps({"decision": "rejected_background", **review}, ensure_ascii=False)))
            reviewed[entity] = review
        con.execute("UPDATE sessions SET metadata_json=? WHERE session_id=?", (json.dumps(meta,ensure_ascii=False), SID))
        assert con.execute("PRAGMA integrity_check").fetchone()==("ok",)
        assert not con.execute("PRAGMA foreign_key_check").fetchall()
    inputs = RUN / "session_inputs.json"
    config = json.loads(inputs.read_text())
    config["sessions"][0].setdefault("rejected_background_entities", {}).update(findings)
    inputs.write_text(json.dumps(config,ensure_ascii=False,indent=2)+"\n")


if __name__ == "__main__":
    main()
