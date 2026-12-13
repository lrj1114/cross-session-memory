"""Preserve a backup, repair the proven 0813 drainage assembly in the active ledger."""
from contextlib import closing
from pathlib import Path
import json
import os
import sqlite3

HERE = Path(__file__).resolve().parent
DB = HERE.parent / "master_memory-reviewed.sqlite3"
P1 = "20260813_152548"


def main():
    aliases = json.loads((HERE / "0813-aliases.json").read_text())
    backup = HERE / "before.sqlite3"
    pending = HERE / f".review-{os.getpid()}.sqlite3"
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as source:
        version = source.execute("PRAGMA data_version").fetchone()
        if not backup.exists():
            with closing(sqlite3.connect(backup)) as saved:
                source.backup(saved)
        with closing(sqlite3.connect(pending)) as staged:
            source.backup(staged)
            repair(staged, aliases)
        if source.execute("PRAGMA data_version").fetchone() != version:
            raise RuntimeError("Ledger changed during review; rebase before publishing")
    pending.replace(DB)


def repair(con, aliases):
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    with con:
        con.execute("BEGIN IMMEDIATE")
        trigger = con.execute("SELECT sql FROM sqlite_master WHERE name='observations_no_update'").fetchone()[0]
        con.execute("DROP TRIGGER observations_no_update")
        for alias, canonical in aliases.items():
            old, keep = [f"entity:{P1}:dsg:{i}" for i in (alias, canonical)]
            old_row = con.execute("SELECT * FROM entities WHERE entity_id=?", (old,)).fetchone()
            keep_row = con.execute("SELECT * FROM entities WHERE entity_id=?", (keep,)).fetchone()
            if old_row is None and con.execute(
                "SELECT 1 FROM entity_observations WHERE entity_id=? AND native_dsg_id=? AND session_id=?",
                (keep, alias, P1),
            ).fetchone():
                continue
            if any(r is None or (r["class_name"],r["mobility"],r["status"]) != ("drain_grate","immovable","live")
                   for r in (old_row,keep_row)):
                raise ValueError(f"Wrong reviewed identity: {old}")
            if con.execute("SELECT 1 FROM graph_edges WHERE src_id=? OR dst_id=? UNION ALL "
                           "SELECT 1 FROM events WHERE entity_id=? OR related_entity_id=?", (old,)*4).fetchone():
                raise ValueError(f"Identity has event references: {old}")
            for r in con.execute("SELECT * FROM entity_observations WHERE entity_id=?", (old,)).fetchall():
                evidence = json.loads(r["evidence_json"])
                evidence.update(review_original_entity_id=old, fixed_assembly_review=True)
                if r["session_id"] == P1:
                    evidence.update(decision="fixed_supplement", purpose="single_visit_original_frame_review")
                else:
                    primary = con.execute(
                        "SELECT native_dsg_id FROM entity_observations WHERE entity_id=? AND session_id=? "
                        "AND observation_kind='seen' AND json_extract(evidence_json,'$.decision')!='fixed_supplement'",
                        (keep, r["session_id"]),
                    ).fetchone()
                    if primary:
                        evidence.update(decision="fixed_supplement", reviewed_same_entity=True,
                                        review_preferred_native_id=primary[0])
                con.execute("UPDATE entity_observations SET entity_id=?,evidence_json=? WHERE obs_id=?",
                            (keep, json.dumps(evidence, ensure_ascii=False), r["obs_id"]))
            if old_row["last_seen_seq"] > keep_row["last_seen_seq"]:
                con.execute("UPDATE entities SET last_seen_seq=?,position_m=? WHERE entity_id=?",
                            (old_row["last_seen_seq"], old_row["position_m"], keep))
            con.execute("DELETE FROM entities WHERE entity_id=?", (old,))
        con.execute(trigger)
        record = con.execute("SELECT metadata_json FROM sessions WHERE session_id=?", (P1,)).fetchone()
        metadata = json.loads(record[0])
        metadata["fixed_aliases_path"] = (HERE / "0813-aliases.json").relative_to(HERE.parents[3]).as_posix()
        con.execute("UPDATE sessions SET metadata_json=? WHERE session_id=?", (json.dumps(metadata), P1))
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not con.execute("PRAGMA foreign_key_check").fetchall()


if __name__ == "__main__":
    main()
