#!/usr/bin/env python3
"""Join a read-only historical ledger with all corrected routes and new-area events, then verify QA."""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from area_events import save_area_events, save_session_poses
from build_multi_memory import build_multi
from park_qa import ask
from workspace_paths import HERE, PROJECT

DEFAULT_RUNS = HERE / "runs/patrol-expanded"
DEFAULT_SOURCE = HERE / "runs/patrol-08-26/20260914_111154/live/memory.sqlite3"


def _read(path):
    return json.loads(path.read_bytes())


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _ro(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def _check(db):
    if (
        db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
        or db.execute("PRAGMA foreign_key_check").fetchone()
    ):
        raise ValueError("Database integrity check failed")


def _sessions(db, runs):
    expected = (runs / "all.txt").read_text().split()
    actual = list(db.execute("SELECT seq_no,session_id,captured_at FROM sessions ORDER BY seq_no"))
    if len(expected) < 2 or [(n, sid) for n, sid, _ in actual] != list(enumerate(expected, 1)):
        raise ValueError("Source ledger does not match the ordered, complete session list")
    manifest = _read(HERE / "map_index/manifest.json")
    if expected[0] != manifest["source_session"]:
        raise ValueError("Source ledger belongs to a different reference map")
    return actual


def _integrate(db, runs):
    sessions = _sessions(db, runs)
    if db.execute("SELECT 1 FROM events WHERE event_type='new_area'").fetchone():
        raise ValueError("Use the historical source ledger before integrating exploration results")
    # Migrate the event type check only in the private backup. Preserve the full ledger,
    # including object states, human reviews and the session-local online_map table.
    db.executescript(
        "BEGIN; ALTER TABLE events RENAME TO prior_events; DROP INDEX IF EXISTS events_timeline;\n"
        + (HERE / "backup/schema.sql").read_text()
        + "\nINSERT INTO events SELECT * FROM prior_events; DROP TABLE prior_events; COMMIT;"
    )
    db.execute("PRAGMA foreign_keys=ON")
    revision = _read(HERE / "map_index/manifest.json")["map_version"]
    known_areas = set()
    for seq, sid, captured in sessions[1:]:
        live = runs / sid / "live"
        runtime = _read(live / "runtime.json")
        times = _read(live / "timestamps.json")
        dataset = (PROJECT / runtime["dataset"]).resolve()
        if (
            runtime.get("session_id") != sid
            or runtime.get("frames") != len(times)
            or not times
            or abs(times[0] - datetime.fromisoformat(captured).timestamp()) > 0.001
            or times != _read(dataset / "timestamps.json")
        ):
            raise ValueError(f"Recording or timestamp mismatch for session {seq} {sid}")
        events = _read(live / "exploration/events.json")
        if not isinstance(events, list):
            raise TypeError(f"Expected event list for {sid}")
        summary = _read(live / "exploration/summary.json")
        parent = summary["parent_revision"]
        if summary["session_id"] != sid or summary["events"] != events or parent != revision:
            raise ValueError(f"Exploration log or parent map mismatch for {sid}")
        manifest = _read(PROJECT / summary["map_index_dir"] / "manifest.json")
        revision = summary["revision"]
        if manifest.get("map_revision", manifest["map_version"]) != revision:
            raise ValueError(f"Missing map revision for {sid}")
        for event in events:
            meta = event["metadata"]
            if (
                not 0 <= meta["confirmed_at_frame"] < len(times)
                or not 0 <= meta["frame_start"] < len(times)
                or not 0 <= meta["frame_end"] < len(times)
                or not math.isclose(times[meta["frame_end"]], meta["timestamp_end"], rel_tol=0, abs_tol=0.001)
                or not math.isclose(
                    times[meta["frame_start"]],
                    event["event_time_s"],
                    rel_tol=0,
                    abs_tol=0.001,
                )
            ):
                raise ValueError(f"Event does not match the recording timeline for {sid}")
            for path in event["evidence_paths"]:
                if not (PROJECT / path).is_file():
                    raise FileNotFoundError(path)
            if meta["status"] == "confirmed":
                if meta["area_id"] in known_areas:
                    raise ValueError(f"Repeated new-area discovery for {sid}")
                if (
                    meta["map_revision"] != revision
                    or meta["parent_revision"] != parent
                    or meta["map_revision"] == parent
                ):
                    raise ValueError(f"Invalid map extension lineage for {sid}")
                for name in ("trajectory_path", "cloud_path"):
                    if not (PROJECT / meta[name]).is_file():
                        raise FileNotFoundError(meta[name])
                known_areas.add(meta["area_id"])
            elif meta["area_id"] not in known_areas:
                raise ValueError(f"Revisit without prior discovery for {sid}")
        if known_areas != {e["area_id"] for e in manifest.get("explored_areas", [])}:
            raise ValueError(f"Map area membership differs from event history for {sid}")
        save_area_events(db, sid, events)
        poses_path = live / "poses.ndjson"
        with poses_path.open() as f:
            save_session_poses(
                db,
                sid,
                map(json.loads, f),
                times,
                dataset,
                poses_path=poses_path,
                observation_source="historical_ledger",
                map_revision=revision,
                parent_revision=parent,
                map_index_dir=PROJECT / summary["map_index_dir"],
            )
    _check(db)


def verify(source: Path, runs: Path, out: Path):
    ledger, qa = out / "ledger.sqlite3", out / "memory.sqlite3"
    with closing(_ro(ledger)) as db, closing(_ro(qa)) as index:
        _check(db)
        _check(index)
        sessions = _sessions(db, runs)
        if (
            list(index.execute("SELECT seq_no,session_id,captured_at FROM recordings ORDER BY seq_no"))
            != sessions
        ):
            raise ValueError("QA recording sequence differs from ledger")
        ledger_hash = _hash(ledger)
        metadata = dict(index.execute("SELECT * FROM metadata"))
        if metadata["ledger_sha256"] != ledger_hash or Path(metadata["source_ledger"]) != ledger.resolve():
            raise ValueError("QA source path or hash differs from ledger")
        db.execute("ATTACH DATABASE ? AS history", (source.resolve().as_uri() + "?mode=ro",))
        history_counts = {}
        for table in ("entities", "entity_observations", "graph_edges", "events"):
            where = " WHERE event_type!='new_area'" if table == "events" else ""
            original = f"SELECT * FROM history.{table}"
            copied = f"SELECT * FROM main.{table}{where}"
            if (
                db.execute(f"{original} EXCEPT {copied} LIMIT 1").fetchone()
                or db.execute(f"{copied} EXCEPT {original} LIMIT 1").fetchone()
            ):
                raise ValueError(f"Historical data changed in {table}")
            history_counts[table] = db.execute(f"SELECT count(*) FROM history.{table}").fetchone()[0]
        routes = {}
        places = index.execute("SELECT count(*) FROM nodes WHERE kind='Place'").fetchone()[0]
        for seq, sid, _ in sessions:
            count, covered = index.execute(
                "SELECT count(*),sum(frames) FROM coverage WHERE session_id=?",
                (sid,),
            ).fetchone()
            views = index.execute(
                "SELECT count(*) FROM nodes WHERE kind='View' AND session_id=?", (sid,)
            ).fetchone()[0]
            if count != places or (seq == 1 and not views):
                raise ValueError(f"Incomplete coverage index for {sid}")
            info = {"session_id": sid, "views": views, "in_reference_zones": covered}
            if seq > 1:
                frames, localized = db.execute(
                    "SELECT count(*),count(pose) FROM session_poses WHERE session_id=?",
                    (sid,),
                ).fetchone()
                meta = json.loads(
                    db.execute("SELECT metadata_json FROM sessions WHERE session_id=?", (sid,)).fetchone()[0]
                )
                replay = meta["localization_replay"]
                digest = _hash(runs / sid / "live/poses.ndjson")
                if (
                    (frames, localized, digest)
                    != (replay["frames"], replay["localized"], replay["poses_sha256"])
                    or not 0 <= covered <= localized
                    or bool(localized) != bool(views)
                ):
                    raise ValueError(f"Route verification failed for {sid}")
                info.update(
                    frames=frames,
                    localized=localized,
                    poses_sha256=digest,
                    map_revision=replay["map_revision"],
                    parent_revision=replay["parent_revision"],
                    map_index_dir=replay["map_index_dir"],
                )
            routes[str(seq)] = info
        events = list(
            db.execute(
                """SELECT e.event_id,s.seq_no,e.details_json FROM events e JOIN sessions s USING(session_id)
               WHERE e.event_type='new_area' ORDER BY s.seq_no,e.event_time_s,e.event_id"""
            )
        )
        answer = ask("有哪些新区域，哪期探索的？", db_path=qa)
        if [r["id"] for r in answer["citations"]] != [e[0] for e in events]:
            raise ValueError("QA citations differ from accepted exploration events")
        for citation, (_, _, raw) in zip(answer["citations"], events, strict=True):
            details = json.loads(raw)
            if any(citation["attributes"][name] != details[name] for name in ("area_id", "map_revision")):
                raise ValueError("QA area or map revision differs from ledger")
            for ref in citation["evidence_refs"]:
                if not (PROJECT / ref).is_file():
                    raise FileNotFoundError(ref)
        result = {
            "source_ledger": str(source.resolve()),
            "source_sha256": _hash(source),
            "ledger": str(ledger.resolve()),
            "ledger_sha256": ledger_hash,
            "qa_index": str(qa.resolve()),
            "qa_sha256": _hash(qa),
            "recordings": len(sessions),
            "reused_history": history_counts,
            "routes": routes,
            "area_events": len(events),
            "area_answer": answer["answer"],
        }
        report = out / "qa-sync.json"
        if report.is_file():
            expected = _read(report)
            if any(result[k] != expected[k] for k in ("source_sha256", "ledger_sha256", "qa_sha256")):
                raise ValueError("Ledger or QA snapshot differs from the published hash")
        return result


def sync(source: Path, runs: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    ledger, qa, report = (
        out / "ledger.sqlite3",
        out / "memory.sqlite3",
        out / "qa-sync.json",
    )
    if any(p.exists() or p.is_symlink() for p in (ledger, qa, report)):
        raise FileExistsError("Use a fresh output directory or --verify-only. Existing files are preserved.")
    with tempfile.TemporaryDirectory(dir=out, prefix=".sync-") as stage:
        tmp = Path(stage) / ledger.name
        with closing(_ro(source)) as src, closing(sqlite3.connect(tmp)) as db, db:
            src.backup(db)
            _integrate(db, runs)
        # Publish with exclusive creation. Never replace a shared ledger or an active QA snapshot.
        os.link(tmp, ledger)
        try:
            candidate = Path(stage) / qa.name
            build_multi(ledger, candidate)
            os.link(candidate, qa)
            try:
                result = verify(source, runs, out)
                with report.open("x", encoding="utf-8") as stream:
                    stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
            except Exception:
                qa.unlink()
                raise
        except Exception:
            ledger.unlink()
            raise
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument(
        "--out",
        type=Path,
        help="New directory for ledger.sqlite3 and memory.sqlite3; defaults to --runs",
    )
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = (verify if args.verify_only else sync)(args.source, args.runs, args.out or args.runs)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "routes"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
