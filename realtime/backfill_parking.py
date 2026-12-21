"""Import detector evidence into a new copy of a cumulative, pose-corrected ledger."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from two_wheeler_parking import save_parking
from workspace_paths import HERE


def backfill(source, target, runs, reviews):
    source = source.resolve(strict=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    corrections = {r["session_id"]: r for r in json.loads(reviews.read_bytes())}
    with target.open("xb"):
        pass
    try:
        with (
            closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src,
            closing(sqlite3.connect(target)) as db,
        ):
            src.backup(db)
            with db:
                for name in json.loads(runs.read_bytes()):
                    folder = runs.parent / name
                    runtime = json.loads((folder / "runtime.json").read_bytes())
                    sid = runtime["session_id"]
                    record = db.execute(
                        "SELECT seq_no,metadata_json FROM sessions WHERE session_id=?",
                        (sid,),
                    ).fetchone()
                    if record is None:
                        raise ValueError(f"Missing session {sid}")
                    replay = json.loads(record[1])["localization_replay"]
                    if replay["frames"] != runtime["frames"]:
                        raise ValueError(
                            f"Detector run does not match trajectory {sid}"
                        )
                    tracks = json.loads((folder / "tracks.json").read_bytes())
                    with (folder / "activity/vehicles-detected.jsonl").open() as stream:
                        result = save_parking(
                            db, sid, tracks, stream, corrections.pop(sid, None)
                        )
                    print(
                        record[0], sid, [(r["frame"], r["track_ids"]) for r in result]
                    )
                if corrections:
                    raise ValueError(
                        f"Missing runs for parking reviews {list(corrections)}"
                    )
    except Exception:
        target.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument(
        "--runs", type=Path, default=HERE / "runs/showcase-incremental.json"
    )
    parser.add_argument(
        "--reviews", type=Path, default=HERE / "reviews/two-wheeler-parking.json"
    )
    args = parser.parse_args()
    backfill(args.source, args.target, args.runs, args.reviews)
