"""Attach reviewed historical RGB frames and boxes without changing raw observations."""

import argparse
import json
from pathlib import Path
import sqlite3
import sys

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
PROJECT = HERE.parents[3]
sys.path.insert(0, str(RUN))
from object_evidence import validate_image_box

REVIEW_FILE = HERE / "object-evidence-reviews.json"


def apply(connection, reviews, configs):
    connection.execute("""
        CREATE TABLE IF NOT EXISTS observation_box_reviews (
            obs_id TEXT PRIMARY KEY REFERENCES entity_observations(obs_id),
            source_frame_path TEXT NOT NULL,
            bbox_2d TEXT CHECK(bbox_2d IS NULL OR json_valid(bbox_2d)),
            details_json TEXT NOT NULL CHECK(json_valid(details_json))
        )
    """)
    applied = 0
    for sid, objects in reviews.items():
        rgb = Path(configs[sid]["dataset_path"]) / "rgb"
        for native_id, review in objects.items():
            status = review.get("status", "verified")
            box = review.get("box")
            if status not in {"verified", "pending", "rejected"} or (status == "verified") != bool(box):
                raise ValueError(f"Invalid evidence decision for {sid}/{native_id}")
            frame = review["frame"]
            if type(frame) is not int or frame < 0:
                raise ValueError(f"Invalid reviewed frame for {sid}/{native_id}")
            path = rgb / f"{frame:06d}.png"
            if not (PROJECT / path).is_file() or (box and not validate_image_box(PROJECT / path, box)):
                raise ValueError(f"Invalid reviewed image or box for {sid}/{native_id} at frame {frame}")
            rows = connection.execute("""
                SELECT o.obs_id FROM entity_observations o JOIN entities e USING(entity_id)
                WHERE o.session_id=? AND o.native_dsg_id=? AND o.observation_kind IN ('seen','member')
                  AND e.entity_kind <> 'person'
            """, (sid, native_id)).fetchall()
            if len(rows) != 1:
                raise ValueError(f"Expected one observation for {sid}/{native_id}, found {len(rows)}")
            connection.execute("""
                INSERT INTO observation_box_reviews VALUES (?,?,?,?)
                ON CONFLICT(obs_id) DO UPDATE SET source_frame_path=excluded.source_frame_path,
                    bbox_2d=excluded.bbox_2d, details_json=excluded.details_json
            """, (rows[0][0], path.as_posix(), json.dumps(box) if box else None,
                  json.dumps({**review, "status": status}, ensure_ascii=False)))
            applied += 1
    apply_group_evidence(connection)
    return applied


def apply_group_evidence(connection):
    """Use an actual framed member observation for each ordinary group view."""
    representatives = {}
    for group_id, member_id, path, encoded_box in connection.execute("""
        SELECT g.obs_id, m.obs_id,
               CASE WHEN b.obs_id IS NULL THEN m.source_frame_path ELSE b.source_frame_path END,
               CASE WHEN b.obs_id IS NULL THEN m.bbox_2d ELSE b.bbox_2d END
        FROM entity_observations g
        JOIN entities e ON e.entity_id=g.entity_id
        JOIN entity_observations m ON m.session_id=g.session_id AND (
            (m.entity_id=g.entity_id AND m.observation_kind='member')
            OR (m.observation_kind='seen' AND EXISTS (
                SELECT 1 FROM graph_edges edge
                WHERE edge.edge_type='IN_GROUP' AND edge.session_id=g.session_id
                  AND edge.dst_id=g.entity_id AND edge.src_id=m.entity_id
            ))
        )
        LEFT JOIN observation_box_reviews b ON b.obs_id=m.obs_id
        WHERE e.entity_kind='group' AND g.observation_kind='seen' AND g.bbox_2d IS NULL
          AND json_extract(g.evidence_json, '$.sign_review.role') IS NOT 'group'
        ORDER BY g.obs_id, m.obs_id
    """):
        if not path or not encoded_box:
            continue
        path = Path(path)
        if path.is_absolute() or '..' in path.parts:
            continue
        box = json.loads(encoded_box)
        if not validate_image_box(PROJECT / path, box):
            continue
        left, top, right, bottom = box
        area = (right - left) * (bottom - top)
        if group_id not in representatives or area > representatives[group_id][0]:
            representatives[group_id] = (area, member_id, path.as_posix(), box)

    before = connection.total_changes
    connection.executemany("""
        INSERT INTO observation_box_reviews VALUES (?,?,?,?)
        ON CONFLICT(obs_id) DO UPDATE SET source_frame_path=excluded.source_frame_path,
            bbox_2d=excluded.bbox_2d, details_json=excluded.details_json
        WHERE json_extract(observation_box_reviews.details_json, '$.kind')='group_representative'
          AND (observation_box_reviews.source_frame_path <> excluded.source_frame_path
               OR observation_box_reviews.bbox_2d <> excluded.bbox_2d
               OR observation_box_reviews.details_json <> excluded.details_json)
    """, [(group_id, path, json.dumps(box),
           json.dumps({"kind": "group_representative", "member_obs_id": member_id}))
          for group_id, (_, member_id, path, box) in representatives.items()])
    return connection.total_changes - before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, nargs="+")
    parser.add_argument("--reviews", type=Path, default=REVIEW_FILE)
    args = parser.parse_args()
    reviews = json.loads(args.reviews.read_text(encoding="utf-8"))
    inputs = json.loads((RUN / "session_inputs.json").read_text(encoding="utf-8"))
    configs = {config["session_id"]: config for config in inputs["sessions"]}
    for path in args.database:
        with sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True) as connection:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("BEGIN IMMEDIATE")
            count = apply(connection, reviews, configs)
        print(f"{path}: {count} reviewed observation boxes")


if __name__ == "__main__":
    main()
