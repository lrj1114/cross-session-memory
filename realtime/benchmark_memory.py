#!/usr/bin/env python3
"""Measure a temporary, synthetic 30-session index. The seed DB is read-only."""
from __future__ import annotations

import argparse
from contextlib import closing
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import tempfile
from time import perf_counter

from build_memory import DEFAULT_DB, LEDGER, PROJECT, edge, pack
from retrieval import Memory


def extend(db, sessions):
    """Repeat the two-session template; provision online output for each extra session."""
    db.row_factory = sqlite3.Row
    r1, r2 = list(db.execute("SELECT * FROM recordings ORDER BY seq_no"))
    nodes = list(db.execute("SELECT * FROM nodes WHERE kind!='Place' ORDER BY kind!='Entity', rowid"))
    edges = list(db.execute("SELECT * FROM edges"))
    coverage = list(db.execute("SELECT * FROM coverage"))
    visual = list(db.execute("SELECT * FROM visual"))
    online = {r["id"] for r in nodes if r["kind"] in ("Track", "Alert")}
    if (not online or any(r["session_id"] != r2["session_id"] for r in nodes if r["id"] in online)
            or len(coverage) != 2 * db.execute("SELECT count(*) FROM nodes WHERE kind='Place'").fetchone()[0]):
        raise ValueError("expected a reference and one online session, each with coverage")

    def copy_node(r, ids, sid, delta):
        n = dict(r)
        n.update(id=ids[r["id"]], session_id=sid, entity_id=ids.get(r["entity_id"]))
        attrs = json.loads(n["attributes"])
        if attrs.get("related_entity_id"):
            attrs["related_entity_id"] = ids[attrs["related_entity_id"]]
        n["attributes"] = pack(attrs)
        for field in ("start_s", "end_s"):
            if n[field] is not None:
                n[field] += delta.total_seconds()
        db.execute("INSERT INTO nodes VALUES(" + ",".join("?" for _ in n) + ")", tuple(n.values()))

    for pair in range(1, sessions // 2):
        # Share place IDs, but create a new population of entities in every pair.
        shift = dt.timedelta(days=28 * pair)
        sids = {None: None}
        for row in (r1, r2):
            seq = row["seq_no"] + 2 * pair
            sid = f"synthetic-{seq:05d}"
            sids[row["session_id"]] = sid
            captured = dt.datetime.fromisoformat(row["captured_at"]) + shift
            db.execute("INSERT INTO recordings VALUES(?,?,?,?)",
                       (sid, seq, captured.isoformat(), row["map_version"]))

        ids = {r["id"]: f"p{pair}:{r['id']}" for r in nodes}
        for n in nodes:
            copy_node(n, ids, sids[n["session_id"]], shift)
        for e in edges:
            edge(db, ids[e["src"]], ids.get(e["dst"], e["dst"]), e["relation"], sids[e["session_id"]], e["weight"])
        for c in coverage:
            db.execute("INSERT INTO coverage VALUES(?,?,?,?,?,?,?)",
                       (c["place_id"], sids[c["session_id"]], c["frames"], c["first_frame"],
                        c["last_frame"], c["anchor_frames"], "synthetic"))
        db.executemany("INSERT INTO visual VALUES(?,?,?)",
                       ((ids[r["node_id"]], r["model"], r["feature"]) for r in visual))

        # The original first session has no Track/Alert. For extra odd sessions
        # add a copy of the online slice, including AT_PLACE and POSSIBLE_MATCH.
        more = {**ids, **{i: f"q{pair}:{i}" for i in online}}
        offset = dt.datetime.fromisoformat(r1["captured_at"]) - dt.datetime.fromisoformat(r2["captured_at"])
        first = sids[r1["session_id"]]
        for n in nodes:
            if n["id"] in online:
                copy_node(n, more, first, shift + offset)
        for e in edges:
            if e["src"] in online:
                edge(db, more[e["src"]], more.get(e["dst"], e["dst"]), e["relation"], first, e["weight"])

    db.execute("INSERT INTO spatial SELECT rowid,x,x,y,y FROM nodes WHERE rowid NOT IN (SELECT node FROM spatial)")
    db.execute("INSERT INTO words(words) VALUES('rebuild')")
    db.execute("ANALYZE")
    db.commit()


def verify(db):
    db.execute("INSERT INTO words(words,rank) VALUES('integrity-check',1)")
    checks = dict(
        integrity=db.execute("PRAGMA integrity_check").fetchone()[0],
        bad_foreign_keys=len(db.execute("PRAGMA foreign_key_check").fetchall()),
        rtree=db.execute("SELECT rtreecheck('spatial')").fetchone()[0],
        missing_points=db.execute("""SELECT count(*) FROM nodes n LEFT JOIN spatial s ON n.rowid=s.node
                                     WHERE s.node IS NULL OR n.x NOT BETWEEN min_x AND max_x
                                        OR n.y NOT BETWEEN min_y AND max_y""").fetchone()[0],
        missing_place_refs=db.execute("""SELECT count(*) FROM nodes n,json_each(n.evidence_refs) j
            WHERE n.kind='Place' AND NOT EXISTS (SELECT 1 FROM nodes t WHERE t.id=j.value)""").fetchone()[0],
        fts="ok")
    if any(v not in (0, "ok") for v in checks.values()):
        raise ValueError(checks)
    db.commit()
    return checks


def snapshot(db):
    tables = ["recordings", "nodes", "spatial", "edges", "coverage", "visual"]
    pages = dict(db.execute("SELECT name,sum(pgsize) FROM dbstat GROUP BY name"))
    rowcounts = {t: db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tables}
    return {"rows": rowcounts, "kinds": dict(db.execute("SELECT kind,count(*) FROM nodes GROUP BY kind")),
            "pages_bytes": pages, "file_bytes": db.execute("PRAGMA page_count").fetchone()[0] *
                                                db.execute("PRAGMA page_size").fetchone()[0]}


def measure_ledger(ledger, tmp, sessions):
    """Independently exercise the reviewed schema and append-only constraints.

    Remap relational IDs only. All media references and provenance JSON retain
    the seed data. Do not use the temporary ledger for inference.
    """
    tables = ("sessions", "entities", "entity_observations", "events", "graph_edges", "observation_box_reviews")
    path = tmp / "ledger.sqlite3"
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as src, \
         closing(sqlite3.connect(path)) as db:
        src.backup(db)
        db.execute("PRAGMA foreign_keys=ON")
        tables += tuple(t for t in ("physical_aliases", "physical_sources") if src.execute(
            "SELECT 1 FROM sqlite_master WHERE name=?", (t,)
        ).fetchone())
        seed = {table: list(src.execute(f"SELECT * FROM {table}")) for table in tables}
        if len(seed["sessions"]) != 2:
            raise ValueError("expected a two-session seed ledger")
        media = {}
        for sid, *_, meta in seed["sessions"]:
            dataset = PROJECT / json.loads(meta)["dataset_path"]
            media[sid] = {name: sum(p.stat().st_size for p in (dataset / name).iterdir() if p.is_file())
                          for name in ("rgb", "depth")}
        for pair in range(1, sessions // 2):
            prefix = f"p{pair}:"
            shift = dt.timedelta(days=28 * pair)
            for table in tables:
                columns = [r[1] for r in db.execute(f"PRAGMA table_info({table})")]
                placeholders = ",".join("?" for _ in columns)
                for row in seed[table]:
                    fields = dict(zip(columns, row))
                    for key, value in fields.items():
                        if value is None:
                            continue
                        if key in ("entity_id", "related_entity_id", "session_id", "obs_id",
                                   "event_id", "src_id", "dst_id", "old_id", "canonical_obs_id"):
                            fields[key] = prefix + value
                        elif key in ("seq_no", "first_seen_seq", "last_seen_seq"):
                            fields[key] += pair * 2
                        elif key == "captured_at":
                            fields[key] = (dt.datetime.fromisoformat(value) + shift).isoformat()
                        elif key == "event_time_s":
                            fields[key] += shift.total_seconds()
                    db.execute(f"INSERT INTO {table} VALUES({placeholders})", tuple(fields.values()))
        db.commit()
        counts = {t: db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tables}
        if (any(counts[t] != len(seed[t]) * (sessions // 2) for t in tables)
                or db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
                or db.execute("PRAGMA foreign_key_check").fetchone()):
            raise RuntimeError("ledger checks failed")
        return {"seed_bytes": ledger.stat().st_size, "expanded_bytes": path.stat().st_size,
                "rows": counts, "integrity": "ok", "bad_foreign_keys": 0, "source_media_bytes": media}


def timings(path, repeats, visual):
    """Use the actual retrieval API. Report warm single-client latency, including result decoding."""
    with Memory(path, "cpu") as mem:
        pid = mem.db.execute("SELECT id FROM nodes WHERE kind='Place' ORDER BY id LIMIT 1").fetchone()[0]
        eid = mem.db.execute("SELECT src FROM edges WHERE relation='IN_GROUP' LIMIT 1").fetchone()[0]
        start = mem.db.execute("SELECT max(start_s) FROM nodes WHERE kind='Episode'").fetchone()[0]
        queries = {
            "P02": ("observations", {"field": "place_id", "value": pid}),
            "P03": ("observations", {"center": [0, 0], "radius_m": 8}),
            "P06": ("episodes", {"start_s": start - 600, "end_s": start + 1}),
            "P07": ("episodes", {"text": "手推车"}),
            "P11_out": ("relations", {"start_refs": [eid], "relation": "IN_GROUP"}),
            "P11_in": ("relations", {"start_refs": [pid], "relation": "AT_PLACE", "direction": "in"}),
            "place_history": None,
        }
        if visual:
            queries["P08"] = ("views", {"text": "大巴"})

        result = {}
        for name, spec in queries.items():
            def run():
                if not spec:
                    return len(mem.place_history(pid)["history"])
                collection, query = spec
                return mem.call(name.split("_")[0], query, {"collection": collection},
                                {"limit": 10})["matched_count"]

            traced = []
            mem.db.set_trace_callback(traced.append)
            count = run()  # warm-up includes any model load
            mem.db.set_trace_callback(None)
            if not count:
                raise RuntimeError(f"empty query: {name}")
            plan = []
            for sql in traced:
                if sql.startswith("SELECT r.*") or sql.startswith("SELECT * FROM nodes WHERE place_id="):
                    plan = [r[3] for r in mem.db.execute("EXPLAIN QUERY PLAN " + sql)]
                    break
            samples = []
            for _ in range(repeats):
                t = perf_counter()
                matches = run()
                samples.append((perf_counter() - t) * 1e3)
                if matches != count:
                    raise RuntimeError(f"unstable count: {name}")
            result[name] = {"matched": count, "p50_ms": round(statistics.median(samples), 3),
                            "p95_ms": round(sorted(samples)[math.ceil(.95 * repeats) - 1], 3),
                            "plan": plan}
        return result


def benchmark(source, sessions, repeats, visual, ledger=LEDGER):
    if sessions < 4 or sessions % 2 or repeats < 1:
        raise ValueError("expected an even number of sessions >=4 and positive repeats")
    with tempfile.TemporaryDirectory(prefix="park-memory-load-") as tmp:
        target = Path(tmp) / "test.sqlite3"
        with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as src, \
             closing(sqlite3.connect(target)) as db:
            src.backup(db)
            db.execute("PRAGMA foreign_keys=ON")
            initial = snapshot(db)
            if visual and not initial["rows"]["visual"]:
                raise ValueError("build with --visual first or pass --no-visual")
            start = perf_counter()
            extend(db, sessions)
            elapsed = perf_counter() - start
            checks = verify(db)
            final = snapshot(db)
            if final["rows"]["recordings"] != sessions or final["rows"]["nodes"] != final["rows"]["spatial"]:
                raise RuntimeError("synthetic cardinality check failed")
        return {"synthetic": True, "sqlite": sqlite3.sqlite_version,
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "schema_sha256": hashlib.sha256(Path(__file__).with_name("retrieval_schema.sql").read_bytes()).hexdigest(),
                "threads": {k: os.getenv(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
                "ledger": measure_ledger(ledger, Path(tmp), sessions),
                "seed": initial, "expanded": final, "extend_seconds": round(elapsed, 3),
                "checks": checks, "repeats": repeats,
                "queries": timings(target, repeats, visual)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_DB)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--sessions", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--no-visual", action="store_true", help="skip P08 timing")
    args = parser.parse_args()
    print(json.dumps(benchmark(args.source, args.sessions, args.repeats, not args.no_visual, args.ledger),
                     ensure_ascii=False, indent=2))
