#!/usr/bin/env python3
"""Build a synthetic memory index and exercise the regular retrieval CLI on CPU."""

import argparse
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from build_memory import Builder, edge, finish
from places import PlaceIndex
from workspace_paths import HERE


PLACE_ID = "place:demo:001"
PLACE_NAME = "示例入口"
ENTITY_ID = "entity:demo:car"
EPISODE_ID = "episode:demo:arrival"
SESSIONS = ("demo-001", "demo-002")
START = 1_700_000_000


def build_demo(path: Path) -> None:
    """Create a new database. All positions, times and descriptions are synthetic."""
    place = {
        "place_id": PLACE_ID,
        "name": PLACE_NAME,
        "map_version": "demo",
        "aliases": ["示例地点"],
        "position_m": [0, 0, 0],
        "polygon_xy": [[-5, -5], [5, -5], [5, 5], [-5, 5]],
        "summary_zh": "合成演示地点",
        "evidence_refs": [],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(path)) as db:
            db.executescript((HERE / "retrieval_schema.sql").read_text(encoding="utf-8"))
            db.execute("INSERT INTO metadata VALUES (?, ?)", ("source", "synthetic-demo"))
            db.executemany("INSERT INTO recordings VALUES (?, ?, ?, ?)", [
                (SESSIONS[0], 1, "2023-11-14T22:13:20Z", "demo"),
                (SESSIONS[1], 2, "2023-11-15T22:13:20Z", "demo"),
            ])
            builder = Builder(db, PlaceIndex([place]))
            builder.add(PLACE_ID, "Place", [0, 0, 0], PLACE_NAME, [], place=place)
            builder.add(ENTITY_ID, "Entity", [1, 0, 0], "示例蓝车", [], cls="car", status="live")
            for day, sid in enumerate(SESSIONS):
                timestamp = START + day * 86_400
                obs = f"observation:{sid}:car"
                builder.add(obs, "Observation", [1, 0, 0], "示例蓝车", [], sid=sid,
                            cls="car", status="observed", entity=ENTITY_ID, start=timestamp,
                            end=timestamp)
                edge(db, obs, ENTITY_ID, "OBSERVES", sid)
                db.execute("INSERT INTO coverage VALUES (?, ?, ?, ?, ?, ?, ?)",
                           (PLACE_ID, sid, 1, 0, 0, 1, "synthetic"))
            event_time = START + 86_400
            builder.add(EPISODE_ID, "Episode", [1, 0, 0], "示例蓝车完成巡检停车", [],
                        sid=SESSIONS[1], cls="object_change", status="synthetic",
                        entity=ENTITY_ID, start=event_time, end=event_time, change_type="appeared")
            edge(db, EPISODE_ID, ENTITY_ID, "INVOLVES", SESSIONS[1])
            finish(db)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def check_demo(path: Path) -> None:
    def query(*args, request=None):
        result = subprocess.run(
            [sys.executable, str(HERE / "retrieval.py"), "--db", str(path), *args],
            input=json.dumps(request), text=True, encoding="utf-8", stdout=subprocess.PIPE,
            check=True,
        )
        return json.loads(result.stdout)

    history = query("--place", PLACE_NAME)
    if (history["status"] != "ok"
            or [row["session_id"] for row in history["history"]] != list(SESSIONS)
            or [len(row["objects"]) for row in history["history"]] != [1, 1]
            or [len(row["episodes"]) for row in history["history"]] != [0, 1]):
        raise AssertionError("synthetic place history did not preserve both recording periods")

    episodes = {"collection": "episodes"}
    results = query(request=[
        {"tool": "P07", "query": {"text": "示例蓝车"}, "scope": episodes,
         "output_format": {"mode": "collection"}},
        {"tool": "P06", "query": {"start_s": START, "end_s": START + 86_400},
         "scope": {"result_set_id": "$previous"}},
        {"tool": "P03", "query": {"center": [1, 0], "radius_m": 1}, "scope": episodes},
        {"tool": "P11", "query": {"start_refs": [EPISODE_ID], "relation": "INVOLVES"},
         "scope": {"collection": "relations"}},
    ])
    if ([result["matched_count"] for result in results] != [1, 1, 1, 1]
            or any(result["records"][0]["id"] != EPISODE_ID for result in results[:3])
            or results[3]["records"][0]["dst"] != ENTITY_ID):
        raise AssertionError("synthetic text, time, spatial or relation query failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="keep the synthetic database at a new path")
    args = parser.parse_args()
    if sqlite3.sqlite_version_info < (3, 34, 0):
        parser.error(f"SQLite 3.34+ with FTS5 trigram is required (found {sqlite3.sqlite_version})")
    if args.db:
        build_demo(args.db)
        check_demo(args.db)
        print(f"Synthetic database: {args.db}")
    else:
        with TemporaryDirectory(prefix="park-memory-smoke-") as directory:
            path = Path(directory) / "demo.sqlite3"
            build_demo(path)
            check_demo(path)
    print("CPU smoke passed: place history, text, time, spatial and relation queries")


if __name__ == "__main__":
    main()
