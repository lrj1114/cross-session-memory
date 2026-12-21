#!/usr/bin/env python3
"""Derive a fresh patrol ledger and QA index from a route replay and prior video reviews."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from build_multi_memory import build_multi
from sync_exploration import DEFAULT_RUNS, _check, _hash, _ro
from workspace_paths import CURRENT_PATROL, HERE


def validate_false_track(db, row):
    """Accept only isolated false detections with a single dependent departure."""
    eid, sid = row["entity_id"], row["session_id"]
    if row["exclude_history_track"] is not True or row["change_type"] != "departed":
        raise ValueError(
            "A change-only review requires a separate decision about the current entity state"
        )
    event = db.execute(
        """SELECT event_id, session_id, change_type, event_type, entity_id, details_json FROM events
           WHERE entity_id=? OR related_entity_id=?""",
        (eid, eid),
    ).fetchall()
    if len(event) != 1 or event[0][:5] != (
        row["event_id"],
        sid,
        "departed",
        "object_change",
        eid,
    ):
        raise ValueError(f"Unexpected event history for {eid}")
    frames = [v["frame_idx"] for v in json.loads(event[0][5])["query_views"]]
    if row["detected_frame"] not in frames or not row["reason"].strip():
        raise ValueError(f"Unverified comparison for {eid}")
    obs = db.execute(
        """SELECT obs_id, session_id, observation_kind, status_after, source_frame_path, bbox_2d, evidence_json
           FROM entity_observations WHERE entity_id=? ORDER BY observation_kind""",
        (eid,),
    ).fetchall()
    if (
        len(obs) != 2
        or obs[1][1:4] != (sid, "state", "departed")
        or obs[0][1:4] != (row["history_session_id"], "seen", "live")
        or Path(obs[0][4]).name != f"{row['frame']:06d}.png"
        or json.loads(obs[0][5]) != row["box"]
        or json.loads(obs[0][6]).get("track_id") != row["history_track_id"]
    ):
        raise ValueError(f"Unexpected observation history for {eid}")
    if db.execute(
        "SELECT 1 FROM graph_edges WHERE src_id=? OR dst_id=?", (eid, eid)
    ).fetchone():
        raise ValueError(f"Other graph nodes depend on {eid}")
    for session, kind, payload in db.execute(
        "SELECT session_id,kind,payload FROM online_map WHERE instr(payload,?)", (eid,)
    ):
        info = json.loads(payload)
        if (
            session != sid
            or kind != "change"
            or info.get("entity_id") != eid
            or info.get("detected_frame") != row["detected_frame"]
        ):
            raise ValueError(f"Unexpected live map reference to {eid}")
    if not db.execute(
        """SELECT 1 FROM entities WHERE entity_id=? AND class_name=? AND entity_kind='object'
                            AND status='departed'""",
        (eid, row["class_name"]),
    ).fetchone():
        raise ValueError(f"Unexpected object state for {eid}")
    return {**row, "observation_ids": [x[0] for x in obs]}


def prepare(
    source: Path, previous: Path, reviews: Path, out: Path, objects: Path | None = None
):
    changes = {}
    out.mkdir(parents=True, exist_ok=False)
    ledger, index = out / "ledger.sqlite3", out / ".pending.sqlite3"
    with closing(_ro(source)) as src, closing(sqlite3.connect(ledger, uri=True)) as db:
        removed = [
            validate_false_track(src, row) for row in json.loads(reviews.read_bytes())
        ]
        # Append-only evidence is immutable. Project into an empty ledger with
        # the same schema, indexes and triggers, without changing the source.
        db.execute(
            "ATTACH DATABASE ? AS original", (source.resolve().as_uri() + "?mode=ro",)
        )
        db.execute("PRAGMA foreign_keys=ON")
        tables = {
            "sessions": "",
            "entities": "entity_id",
            "entity_observations": "entity_id",
            "events": "entity_id",
            "graph_edges": "",
            "session_poses": "",
            "online_map": "json_extract(payload,'$.entity_id')",
        }
        with db:
            db.execute("BEGIN")
            for kind, name, sql in src.execute(
                "SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY rowid"
            ):
                if kind == "table" and name not in tables:
                    raise ValueError(f"Unsupported ledger table {name}")
                db.execute(sql)
            db.execute("CREATE TEMP TABLE excluded (id TEXT PRIMARY KEY)")
            db.executemany(
                "INSERT INTO excluded VALUES (?)", [(r["entity_id"],) for r in removed]
            )
            for table, key in tables.items():
                if objects and table in {"entities", "entity_observations"}:
                    if table == "entities":
                        from object_reviews import project_objects

                        changes = project_objects(db, json.loads(objects.read_bytes()))
                    continue
                where = (
                    f" WHERE {key} IS NULL OR {key} NOT IN (SELECT id FROM excluded)"
                    if key
                    else ""
                )
                db.execute(
                    f"INSERT INTO {table} SELECT * FROM original.{table}" + where
                )
            _check(db)
        poses = dict(
            db.execute("SELECT status,count(*) FROM session_poses GROUP BY status")
        )
        areas = {
            k
            for (k,) in db.execute(
                "SELECT event_id FROM events WHERE event_type='new_area'"
            )
        }
    build_multi(ledger, index, previous_index=previous)
    with closing(_ro(previous)) as old, closing(_ro(index)) as qa:
        _check(qa)

        def ids(conn):
            return {
                k
                for (k,) in conn.execute(
                    "SELECT id FROM nodes WHERE kind IN ('Entity','Observation','Episode')"
                )
            }

        old_ids, new_ids = ids(old), ids(qa)
        dropped = {
            k
            for r in removed
            for k in (r["entity_id"], r["event_id"], *r["observation_ids"])
        }
        dropped.update(changes.get("retired", []))
        expected = (
            (old_ids - dropped)
            | areas
            | set(changes.get("new", []))
            | set(changes.get("added", []))
        )
        if new_ids != expected:
            raise ValueError("Unexpected object, observation or event changes")
        meta = dict(qa.execute("SELECT key,value FROM metadata"))
        if (
            meta["extra_events_sha256"]
            != dict(old.execute("SELECT key,value FROM metadata"))[
                "extra_events_sha256"
            ]
        ):
            raise ValueError("Video reviews changed")
        report = {
            "source": str(source.resolve()),
            "source_sha256": _hash(source),
            "previous": str(previous.resolve()),
            "previous_sha256": _hash(previous),
            "excluded": removed,
            "identity_reviews": changes,
            "current_objects": qa.execute(
                "SELECT count(*) FROM current_objects"
            ).fetchone()[0],
            "ledger_sha256": _hash(ledger),
            "qa_sha256": _hash(index),
            "reviews_sha256": meta["extra_events_sha256"],
            "poses": poses,
            "nodes": dict(qa.execute("SELECT kind,count(*) FROM nodes GROUP BY kind")),
            "routes": qa.execute(
                "SELECT count(DISTINCT session_id) FROM coverage"
            ).fetchone()[0],
            "areas": sorted(areas),
        }
    (out / "release.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    index.replace(out / "memory.sqlite3")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=DEFAULT_RUNS / "ledger.sqlite3")
    p.add_argument(
        "--previous", type=Path, default=HERE / "runs/memory-multi-26.sqlite3"
    )
    p.add_argument(
        "--reviews", type=Path, default=HERE / "reviews/incremental-exclusions.json"
    )
    p.add_argument(
        "--out", type=Path, default=CURRENT_PATROL, help="New directory only"
    )
    p.add_argument(
        "--objects",
        type=Path,
        help="Verified corrections for this specific input ledger",
    )
    args = p.parse_args()
    prepare(args.source, args.previous, args.reviews, args.out, args.objects)
