"""Apply individually verified identity corrections when deriving a new ledger.

Source frames, observation keys and all events stay immutable. A correction
must identify the exact old detection or supply a new reviewable frame.
"""

import json
import math
from collections import defaultdict
from pathlib import Path

from PIL import Image

from workspace_paths import PROJECT


def project_objects(db, review):
    """Copy from the attached original ledger, excluding previously rejected tracks."""
    sessions = {
        seq: sid for sid, seq in db.execute("SELECT session_id,seq_no FROM sessions")
    }
    seqs = {v: k for k, v in sessions.items()}

    def read(table):
        cursor = db.execute(
            f"SELECT * FROM original.{table} WHERE entity_id NOT IN (SELECT id FROM excluded)"
        )
        names = [x[0] for x in cursor.description]
        return {row[0]: dict(zip(names, row)) for row in cursor}

    entities = read("entities")
    obs = read("entity_observations")
    affected, added = set(), set()
    retired = review["aliases"]
    new = review["new_entities"]
    if set(new) & entities.keys() or not retired.keys() <= entities.keys():
        raise ValueError("Unexpected source identities")
    for eid, info in new.items():
        entities[eid] = {
            "entity_id": eid,
            "class_name": info["class_name"],
            "mobility": info.get("mobility", "immovable"),
            "status": "live",
            "desc_zh": info["description"],
            "entity_kind": "object",
        }

    def check(eid, fixed=True):
        ent = entities[eid]
        if (
            ent["entity_kind"] != "object"
            or ent["status"] != "live"
            or (fixed and ent["mobility"] != "immovable")
        ):
            raise ValueError(f"Ineligible object: {eid}")
        affected.add(eid)

    moved = set()
    for edit in review["corrections"]:
        oid, source, target = edit["observation"], edit["from"], edit["to"]
        check(source)
        check(target)
        row = obs[oid]
        if (
            not edit["reason"].strip()
            or source == target
            or oid in moved
            or row["entity_id"] != source
            or row["observation_kind"] != "seen"
            or Path(row["source_frame_path"]).name != f"{edit['frame']:06d}.png"
            or json.loads(row["bbox_2d"]) != edit["box"]
            or retired.get(source, target) != target
            or target in retired
        ):
            raise ValueError(f"Review does not match original observation: {oid}")
        moved.add(oid)
        ev = json.loads(row["evidence_json"])
        ev["identity_review"] = {
            "original_entity": source,
            "reason": edit["reason"],
            "retired": source in retired,
        }
        if entities[source]["class_name"] != entities[target]["class_name"]:
            ev["desc_zh"] = entities[target]["desc_zh"]
        row.update(entity_id=target, evidence_json=json.dumps(ev, ensure_ascii=False))

    reprojected = set()
    for fix in review.get("reprojections", []):
        oid = fix["obs_id"]
        row = obs[oid]
        check(fix["entity_id"], fixed=False)
        evidence = json.loads(row["evidence_json"])
        if (
            oid in reprojected
            or row["entity_id"] != fix["entity_id"]
            or row["observation_kind"] != "seen"
            or row["session_id"] != sessions[fix["seq_no"]]
            or evidence.get("track_id") != fix["track_id"]
            or Path(row["source_frame_path"]).name != f"{fix['frame']:06d}.png"
            or json.loads(row["bbox_2d"]) != fix["box"]
            or not fix["reason"].strip()
            or len(fix["position"]) != 3
            or not all(map(math.isfinite, fix["position"]))
        ):
            raise ValueError(f"Coordinate review does not match track: {oid}")
        evidence["position_review"] = {
            "original_position": json.loads(row["position_m"]),
            "reason": fix["reason"],
        }
        row.update(
            position_m=json.dumps(fix["position"]),
            evidence_json=json.dumps(evidence, ensure_ascii=False),
        )
        reprojected.add(oid)

    for extra in review["additions"]:
        target, frame = extra["entity_id"], extra["frame"]
        sid = sessions[extra["seq_no"]]
        check(target, fixed=target not in new)
        roots = {
            Path(r["source_frame_path"]).parent
            for r in obs.values()
            if r["session_id"] == sid and r["source_frame_path"]
        }
        if len(roots) != 1 or sid != extra["session_id"]:
            raise ValueError(f"Ambiguous video source for {sid}")
        path = roots.pop() / f"{frame:06d}.png"
        oid = f"review:{sid}:{frame:06d}:{target}"
        x, y, u, v = extra["box"]
        xyz = extra["position"]
        with Image.open(PROJECT / path) as image:
            if not (0 <= x < u <= image.width and 0 <= y < v <= image.height):
                raise ValueError(f"Invalid box: {oid}")
        if (
            oid in obs
            or len(xyz) != 3
            or not all(map(math.isfinite, xyz))
            or not extra["reason"].strip()
            or any(
                r["entity_id"] == target and r["session_id"] == sid
                for r in obs.values()
            )
        ):
            raise ValueError(f"Invalid or duplicate manual observation: {oid}")
        info = {
            "mode": "reviewed_frame",
            "track_id": extra.get("track_id"),
            "adjacent_place_id": extra.get("adjacent_place_id"),
            "reason": extra["reason"],
            "frames_sampled": [frame],
        }
        obs[oid] = {
            "obs_id": oid,
            "entity_id": target,
            "session_id": sid,
            "valid_interval": json.dumps([frame, frame]),
            "source_frame_path": str(path),
            "bbox_2d": json.dumps(extra["box"]),
            "native_dsg_id": None,
            "vlm_verdict": None,
            "position_m": json.dumps(xyz),
            "observation_kind": "seen",
            "status_after": "live",
            "evidence_json": json.dumps(info, ensure_ascii=False),
        }
        added.add(oid)
    groups = defaultdict(list)
    for row in obs.values():
        groups[row["entity_id"]].append(row)
    for eid in retired:
        if (
            eid not in affected
            or groups[eid]
            or db.execute(
                """
          SELECT 1 FROM original.graph_edges WHERE src_id=? OR dst_id=?
          UNION ALL SELECT 1 FROM original.events WHERE entity_id=? OR related_entity_id=? OR instr(json_remove(details_json,'$.nearby_objects'),?)
          UNION ALL SELECT 1 FROM original.online_map WHERE instr(payload,?)""",
                [eid] * 6,
            ).fetchone()
        ):
            raise ValueError(f"Cannot retire referenced identity: {eid}")
        del entities[eid]
    for eid in (affected | new.keys()) - retired.keys():
        history = sorted(groups[eid], key=lambda r: seqs[r["session_id"]])
        if not history or any(r["observation_kind"] != "seen" for r in history):
            raise ValueError(f"Unexpected history for {eid}")
        entities[eid].update(
            position_m=history[-1]["position_m"],
            first_seen_seq=seqs[history[0]["session_id"]],
            last_seen_seq=seqs[history[-1]["session_id"]],
        )
    for table, records in (("entities", entities), ("entity_observations", obs)):
        fields = [x[1] for x in db.execute(f"PRAGMA table_info({table})")]
        db.executemany(
            f"INSERT INTO {table} VALUES(" + ",".join(":" + k for k in fields) + ")",
            records.values(),
        )
    return {
        "retired": sorted(retired),
        "new": sorted(new),
        "reassigned": sorted(moved),
        "reprojected": sorted(reprojected),
        "added": sorted(added),
    }
