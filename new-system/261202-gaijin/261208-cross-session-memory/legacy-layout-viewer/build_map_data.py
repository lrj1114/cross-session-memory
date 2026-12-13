#!/usr/bin/env python3
"""Export the official SQLite ledger in the original 4D map's display format."""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from contextlib import closing
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import sys

import numpy as np
from PIL import Image, ImageDraw

from legacy_event_data import build_events
from recording_labels import BASELINE_SESSION, COMPARISON_SESSION, label_recordings
from repair_sign import REVIEWED

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
PROJECT = RUN.parents[2]
sys.path.insert(0, str(RUN))
from object_evidence import box_reviews, reviewed_observation, validate_image_box

BACKUP = RUN / "viewer-backup" / "web-gdino-sam2"
P1, P2 = BASELINE_SESSION, COMPARISON_SESSION
LABELS = {
    "barrier": "隔离围挡", "bench": "长椅", "building": "建筑", "bus": "大巴/客车", "car": "整车",
    "cart": "手推车", "charging_station": "电动汽车充电桩", "door": "门", "drain_grate": "井盖/格栅", "electrical_box": "电箱",
    "fire_cabinet": "消防柜", "furniture": "家具", "lamp_post": "路灯", "pillar": "立柱",
    "railing": "栏杆", "shelf": "货架", "sign": "标牌", "temporary_sign": "临时标牌",
    "traffic_cone": "路锥", "trash_can": "垃圾桶", "tree": "树木", "unclassified": "未分类物体",
}
DECISIONS = {
    "continued": "沿用旧 ID", "reactivated": "重新激活", "appeared": "确认新增",
    "baseline": "第 1 期基线", "baseline_group": "第 1 期基线分组",
    "coverage_completion": "本期补录", "replaced": "确认换车", "pending_identity": "身份待核",
    "group_location_continued": "沿用区域分组",
}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def readonly(path):
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


class Assets:
    def __init__(self):
        self.links = {}

    def url(self, path):
        if not path:
            return None
        path = PROJECT / Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        key = path.relative_to(PROJECT).as_posix()
        digest = hashlib.sha256(key.encode()).hexdigest()[:24]
        name = f"park-memory-two-period-{path.stem}-{digest}{path.suffix}"
        self.links[name] = key
        return f"/guide/{name}"


def transform_position(xyz, transform):
    return (transform[:3, :3] @ np.asarray(xyz, dtype=float) + transform[:3, 3]).round(4).tolist()


def route(meta, matrix):
    poses = np.loadtxt(PROJECT / meta["poses_path"]).reshape(-1, 4, 4)
    return (matrix @ poses[::10])[:, :3, 3].round(4).tolist()


def frame_index(path):
    return int(Path(path).stem) if path else None


def stamp(index, timestamps):
    return timestamps[index] if index is not None and 0 <= index < len(timestamps) else None


def thumbnail(path, box=None, marks=()):
    if not path:
        return None
    with Image.open(PROJECT / path) as source:
        image = source.convert("RGB")
    left = top = 0
    if box:
        x0, y0, x1, y1 = box
        margin = max(18, round(max(x1 - x0, y1 - y0) * .18))
        left, top = max(0, x0 - margin), max(0, y0 - margin)
        image = image.crop((left, top, min(image.width, x1 + margin), min(image.height, y1 + margin)))
    if marks:
        draw = ImageDraw.Draw(image)
        for x0, y0, x1, y1 in marks:
            draw.rectangle((x0 - left, y0 - top, x1 - left, y1 - top), outline="#ff791e", width=3)
    image.thumbnail((400, 240), Image.Resampling.LANCZOS)
    data = io.BytesIO()
    image.save(data, format="JPEG", quality=83)
    return "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")


class LocalPreview:
    def __init__(self, meta, matrix):
        self.dataset = Path(meta["dataset_path"])
        self.poses = matrix @ np.loadtxt(PROJECT / meta["poses_path"]).reshape(-1, 4, 4)
        camera = load(PROJECT / self.dataset / "camera_info.json")
        self.k = np.asarray(camera["intrinsics"])
        self.width, self.height = camera["width"], camera["height"]

    def add(self, record, row, assets):
        if record.get("box"):
            return
        frames = row["evidence_json"].get("frames_sampled", [])
        frames = [f for f in frames if 0 <= f < len(self.poses)]
        if len(frames) > 30:
            frames = [frames[j] for j in np.linspace(0, len(frames) - 1, 30, dtype=int)]
        candidates = []
        for frame in frames:
            pose = self.poses[frame]
            x, y, z = pose[:3, :3].T @ (np.asarray(row["position_m"]) - pose[:3, 3])
            if z < 1 or z > 18:
                continue
            u, v, _ = self.k @ np.array([x, y, z]) / z
            if not (10 < u < self.width - 10 and 10 < v < self.height - 10):
                continue
            score = abs(u / self.width - .5) + abs(v / self.height - .5) + abs(z - 5) / 15
            candidates.append((float(score), frame, u, v, z))
        for _, frame, u, v, z in sorted(candidates):
            depth_path = PROJECT / self.dataset / "depth" / f"{frame:06d}.npy"
            path = self.dataset / "rgb" / f"{frame:06d}.png"
            if not (depth_path.is_file() and (PROJECT / path).is_file()):
                continue
            depth = np.load(depth_path, mmap_mode="r")
            patch = depth[round(v)-5:round(v)+6, round(u)-5:round(u)+6]
            valid = patch[np.isfinite(patch) & (patch > .4)]
            if valid.size < 15 or abs(float(np.median(valid)) - z) > max(.8, .16 * z):
                continue
            radius = round(np.clip(self.k[0, 0] * .8 / z, 45, 180))
            region = [round(u)-radius, round(v)-radius, round(u)+radius, round(v)+radius]
            record.update(frame=frame, frame_url=assets.url(path), crop=thumbnail(path, region),
                          thumbnail_kind="projected_context")
            return


def box_segments(center, dims, rotation):
    axes = np.asarray(dims) / 2
    vertices = np.asarray([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    positions = (vertices * axes) @ rotation.T + center
    result = []
    for a in range(8):
        for b in range(a + 1, 8):
            if sum(vertices[a] != vertices[b]) == 1:
                result.extend([positions[a].round(4).tolist(), positions[b].round(4).tolist(), [None] * 3])
    return result


def load_observations(conn):
    observations = defaultdict(list)
    reviews = box_reviews(conn)
    for row in conn.execute("""
        SELECT o.*, s.seq_no
        FROM entity_observations o JOIN sessions s USING(session_id)
        ORDER BY s.seq_no, o.obs_id
    """):
        val = reviewed_observation(row, reviews)
        for field in ("valid_interval", "bbox_2d", "position_m", "evidence_json"):
            val[field] = json.loads(val[field]) if val[field] is not None else None
        observations[row["entity_id"]].append(val)
    return observations


def history_of(observations, replacements, assets):
    result = []
    for row in observations:
        if row["observation_kind"] == "member" or row.get("box_review", {}).get("status", "verified") != "verified":
            continue
        path = row["source_frame_path"]
        decision = row["evidence_json"].get("decision")
        result.append({
            "session_id": row["session_id"], "phase": row["seq_no"], "seq_no": row["seq_no"],
            "period": row["session_id"][4:6] + "-" + row["session_id"][6:8],
            "status": row["status_after"], "kind": row["observation_kind"], "decision": decision,
            "summary": DECISIONS.get(decision),
            "frame": frame_index(path), "frame_url": assets.url(path), "bbox": row["bbox_2d"],
            "position": row["position_m"], "native_dsg_id": row["native_dsg_id"],
            "replacement_id": replacements.get(row["entity_id"]) if row["observation_kind"] == "state" else None,
        })
    return result


def phase2_sources(meta):
    with closing(readonly(PROJECT / meta["snapshot_db"])) as con:
        states = {
            r["subject"]: json.loads(r["payload"])
            for r in con.execute("SELECT subject,payload FROM memory_records WHERE kind='state' ORDER BY rowid")
        }
    ids = {str(n["node_id"]) for state in states.values() for n in state.get("native_objects", [])}
    dsg = load(PROJECT / meta["snapshot_dsg"])
    native = {str(n["id"]): n for n in dsg["nodes"] if str(n["id"]) in ids}
    return states, native


def detail_payload(row, state, native, timestamps, transform):
    node_id = row["native_dsg_id"]
    source = row["evidence_json"]
    node = native.get(node_id, {})
    a = node.get("attributes", {})
    native_row = next((n for n in state.get("native_objects", []) if n["node_id"] == node_id), {})
    raw_box = a.get("bounding_box", {})
    dimensions = raw_box.get("dimensions", [])
    valid_box = raw_box.get("type") not in (None, "INVALID") and len(dimensions) == 3 and all(d > 0 for d in dimensions)
    bounds = None
    if valid_box:
        bounds = {
            "type": raw_box["type"], "dimensions": dimensions,
            "center": transform_position(raw_box["world_P_center"], transform),
        }
    sampled = native_row.get("history_matches", [])
    frames = [{"frame": f["frame_index"], "native_frame_id": f.get("native_frame_id"), "timestamp": f.get("time_s")}
              for f in sampled]
    if not frames:
        frames = [{"frame": f, "timestamp": stamp(f, timestamps)} for f in source.get("frames_sampled", [])]
    mesh = a.get("mesh") or {}
    details = {
        "node_id": node_id, "semantic_label": a.get("semantic_label"),
        "native_type": a.get("type"), "layer": node.get("layer"), "partition": node.get("partition"),
        "position": row["position_m"], "source": native_row.get("source_kind") or DECISIONS.get(source.get("decision")),
        "bounding_box": bounds, "mesh": {"vertices": len(mesh.get("vertices") or []), "faces": len(mesh.get("faces") or [])},
        "first_observed_ns": [str(n) for n in a.get("first_observed_ns", [])],
        "last_observed_ns": [str(n) for n in a.get("last_observed_ns", [])],
        "trajectory": {"positions": len(a.get("trajectory_positions") or []), "dynamic_points": len(a.get("dynamic_object_points") or [])},
        "states": {k: a.get(k) for k in ("is_active", "is_predicted", "registered")}, "observations": frames,
    }
    return details


def phase2_object(row, entity, state, native, timestamps, transform, assets, source_dir):
    evidence = row["evidence_json"]
    is_group = entity["entity_kind"] == "group" and row["observation_kind"] == "seen"
    is_recovered = ":recovered:" in evidence["item_key"]
    cls = evidence["source_class"]
    label = LABELS.get(cls, cls) + ("组" if is_group else "")
    desc = evidence.get("desc_zh") or entity["desc_zh"]
    if is_group and evidence.get("group_size") is not None:
        desc = f"{label}，本期有 {evidence['group_size']} 条原生成员观测。"
    elif not is_group and entity["entity_kind"] == "group":
        desc = f"{label}，第 2 期原生节点，按同类密集组关联。"
    frame_path = row["source_frame_path"]
    frame = frame_index(frame_path)
    bbox = row["bbox_2d"]
    origin = "recovered" if is_recovered else "group" if is_group else "snapshot"
    interval = row["valid_interval"] or [frame, frame]
    case = evidence.get("purpose") if row["observation_kind"] == "member" else evidence.get("decision")
    notes = ["本期原图与深度补录" if is_recovered else "第 2 期场景图", DECISIONS.get(case)]
    record = {
        "id": "p2:" + str(row["native_dsg_id"] or (row["entity_id"] if is_group else evidence["item_key"])),
        "entity_subject": row["entity_id"], "memory_entity_id": row["entity_id"],
        "memory_status": row["status_after"], "observed_phase": 2,
        "period_label": "第 2 期 · 原图补录" if is_recovered else "第 2 期",
        "observation_origin": origin, "display_decision": case,
        "class_name": cls, "class_zh": label, "mobility": evidence["source_mobility"],
        "key_facility": bool(state.get("key_facility")), "in_safety_curated": bool(state.get("key_facility")),
        "position": row["position_m"], "description": state.get("description") or desc,
        "safety": {"name_zh": label, "name_en": cls, "category_zh": label,
                   "description_zh": desc, "review_note_zh": " · ".join(x for x in notes if x)},
        "region": "", "observations": len(evidence.get("frames_sampled", [])),
        "first": stamp(interval[0], timestamps), "last": stamp(interval[1], timestamps),
        "frame": frame, "frame_url": assets.url(frame_path), "box": bbox,
        "crop": thumbnail(frame_path, bbox), "thumbnail_kind": "verified_target_crop" if bbox else "frame_context",
        "native_node_url": None, "native_details_url": None, "box_segments": [], "dimensions": [],
        "merged_native_ids": evidence.get("native_ids", []),
        "merged_native_count": len(evidence.get("native_ids", [])),
    }
    if row["native_dsg_id"]:
        details = detail_payload(row, state, native, timestamps, transform)
        record["source_kind"] = details["source"]
        p = source_dir / f"object-0827-{row['native_dsg_id']}.json"
        write_json(p, {"details": details})
        record["native_details_url"] = assets.url(p)
        if details["bounding_box"]:
            center = np.asarray(details["bounding_box"]["center"])
            dims = details["bounding_box"]["dimensions"]
            record["dimensions"] = dims
            if details["bounding_box"]["type"] == "AABB":
                record["box_segments"] = box_segments(center, dims, transform[:3, :3])
    else:
        record["source_kind"] = "supplementary_evidence" if is_recovered else "group"
    return record


def older_group(row, entity, timestamps, assets):
    evidence = row["evidence_json"]
    name = LABELS.get(entity["class_name"], entity["class_name"]) + "组"
    path = row["source_frame_path"]
    frame = frame_index(path)
    a, b = row["valid_interval"] or [frame, frame]
    return {
        "id": "p1:" + entity["entity_id"], "entity_subject": entity["entity_id"], "memory_entity_id": entity["entity_id"],
        "memory_status": row["status_after"], "observed_phase": 1, "period_label": "第 1 期",
        "observation_origin": "group", "class_name": entity["class_name"], "class_zh": name,
        "mobility": entity["mobility"], "in_safety_curated": False, "source_kind": "group",
        "description": entity["desc_zh"], "position": row["position_m"], "region": "",
        "safety": {"name_zh": name, "category_zh": name, "description_zh": entity["desc_zh"]},
        "observations": len(evidence.get("frames_sampled", [])), "first": stamp(a, timestamps), "last": stamp(b, timestamps),
        "frame": frame, "frame_url": assets.url(path), "box": None, "crop": thumbnail(path),
        "thumbnail_kind": "frame_context", "native_node_url": None, "native_details_url": None,
        "box_segments": [], "dimensions": [], "merged_native_count": len(evidence.get("native_ids", [])),
    }


def combined_record(entity, latest, history):
    record = dict(latest)
    pos = json.loads(entity["position_m"])
    label = latest["class_zh"] if latest.get("sign_review_role") else (
        LABELS.get(entity["class_name"], entity["class_name"]) + ("组" if entity["entity_kind"] == "group" else "")
    )
    delta = np.asarray(pos) - np.asarray(record["position"])
    if record.get("box_segments") and np.any(np.abs(delta) > 1e-4):
        record["box_segments"] = [
            (np.asarray(point) + delta).round(4).tolist() if point[0] is not None else point
            for point in record["box_segments"]
        ]
    record.update({
        "id": "master:" + entity["entity_id"], "class_name": entity["class_name"], "position": pos,
        "class_zh": label,
        "memory_status": entity["status"], "mobility": entity["mobility"], "history": history,
        "entity_kind": entity["entity_kind"],
    })
    if entity["class_name"] != latest["class_name"]:
        record["safety"] = {**record["safety"], "name_zh": label, "name_en": entity["class_name"], "category_zh": label}
    return record


SIGN_MEMBER_NAMES = {"near": "近端", "middle": "中间", "far": "远端"}


def sign_review_record(row, entity, timestamps, assets, track_xy, original=None):
    evidence = row["evidence_json"]
    review = evidence["sign_review"]
    role = review["role"]
    path, box = row["source_frame_path"], row["bbox_2d"]
    frame = frame_index(path)
    first, last = row["valid_interval"] or [frame, frame]
    member_key = review.get("member") or review.get("member_key")
    if role == "group":
        name = review.get("name_zh") or "入口 A 字临时停车牌组"
        english = review.get("name_en") or "Entrance A-frame Parking Sign Group"
    elif role == "member":
        member = SIGN_MEMBER_NAMES.get(member_key, "")
        name = (review.get("member_name_zh") or "A 字临时停车牌") + (f" · {member}" if member else "")
        english = "A-frame Parking Sign"
    else:
        name, english = "门/出入口", "Door"
    description = evidence.get("desc_zh") or entity["desc_zh"]
    phase = row["seq_no"]
    native_id = row["native_dsg_id"]
    record_id = original["id"] if original else f"p{phase}:" + str(native_id or row["entity_id"])
    marks = review.get("reference_boxes") or []
    if isinstance(marks, dict):
        marks = marks.values()
    marks = [entry.get("box", entry.get("bbox")) if isinstance(entry, dict) else entry for entry in marks]
    marks = [entry for entry in marks if entry is not None]
    result = {
        "id": str(record_id), "entity_subject": row["entity_id"], "memory_entity_id": row["entity_id"],
        "memory_status": row["status_after"], "observed_phase": phase,
        "review_session_id": row["session_id"],
        "observation_origin": "group" if role == "group" else "sign_review",
        "class_name": entity["class_name"], "class_zh": name, "mobility": entity["mobility"],
        "entity_kind": entity["entity_kind"], "sign_review_role": role,
        "sign_member_key": member_key, "in_safety_curated": role != "door",
        "source_kind": "rgbd_review",
        "position": row["position_m"], "region": original.get("region", "") if original else "",
        "description": description, "frame": frame, "frame_url": assets.url(path), "box": box,
        "observations": len(evidence.get("frames_sampled", [])) or (1 if frame is not None else 0),
        "safety": {"name_zh": name, "name_en": english, "category_zh": LABELS.get(entity["class_name"], entity["class_name"]),
                   "description_zh": description, "review_note_zh": "门口原图与深度复核"},
        "first": stamp(first, timestamps), "last": stamp(last, timestamps), "crop": thumbnail(path, box, marks),
        "dist_to_path_m": round(float(np.linalg.norm(track_xy - np.asarray(row["position_m"][:2]), axis=1).min()), 2),
        "thumbnail_kind": "verified_group_crop" if role == "group" else "verified_target_crop" if box else "frame_context",
        "native_node_url": None, "native_details_url": None, "box_segments": [], "dimensions": [],
        "merged_native_ids": evidence.get("native_ids", []), "merged_native_count": len(evidence.get("native_ids", [])),
    }
    if marks:
        result["group_member_boxes"] = marks
    if original and "index" in original:
        result["index"] = original["index"]
    return result


def reviewed_sign_observations(observations):
    corrected = defaultdict(dict)
    aliases = defaultdict(dict)
    for eid, rows in observations.items():
        for row in rows:
            review = row["evidence_json"].get("sign_review") or {}
            if review.get("replacement_entity_id"):
                source = (row["session_id"], review.get("native_dsg_id"))
                target = review["replacement_entity_id"]
                if aliases[eid].setdefault(source, target) != target:
                    raise ValueError(f"Conflicting sign aliases for {eid} and {source}")
            if row["observation_kind"] == "seen" and review.get("role") in {"group", "member", "door"}:
                corrected[eid][row["session_id"]] = row
    return corrected, aliases


def attach_sign_group_members(conn, records):
    group_members = defaultdict(list)
    for member_id, group_id, sid in conn.execute("""
        SELECT src_id, dst_id, session_id
        FROM graph_edges
        WHERE edge_type='IN_GROUP'
        ORDER BY session_id, src_id
    """):
        group = records.get(sid, {}).get(group_id)
        member = records.get(sid, {}).get(member_id)
        if (group and group.get("sign_review_role") == "group" and
                member and member.get("sign_review_role") == "member"):
            group_members[(sid, group_id)].append(member)
    order = {key: index for index, key in enumerate(SIGN_MEMBER_NAMES)}
    member_groups = {}
    for (sid, group_id), members in group_members.items():
        group = records[sid][group_id]
        members.sort(key=lambda member: (order.get(member.get("sign_member_key"), len(order)), member["id"]))
        group["group_members"] = [member["id"] for member in members]
        group["group_visits"] = {key: period[group_id]["id"] for key, period in records.items() if group_id in period}
        for member in members:
            member["sign_group_view_id"] = group["id"]
            member_groups[member["memory_entity_id"]] = group_id
    return member_groups


def attach_group_evidence(conn, records, phase2_display, assets):
    """Choose one real member frame as evidence for each historical group."""
    members = defaultdict(list)
    for member_id, group_id, sid in conn.execute("""
        SELECT src_id, dst_id, session_id FROM graph_edges
        WHERE edge_type='IN_GROUP' AND session_id=?
    """, (P1,)):
        member = records[sid].get(member_id)
        if member:
            members[(sid, group_id)].append(member)
    for member in phase2_display:
        if member.get("group_entity_id"):
            members[(P2, member["group_entity_id"])].append(member)

    for (sid, group_id), group_members in members.items():
        group = records[sid].get(group_id)
        if not group or group.get("source_kind") != "group":
            continue
        frames = defaultdict(set)
        for member in group_members:
            box, frame, url = member.get("box"), member.get("frame"), member.get("frame_url")
            if (member.get("thumbnail_kind") not in {
                "verified_target_crop", "gdino_refined_crop", "mesh_depth_crop",
            } or frame is None or not url or not box):
                continue
            if len(box) == 4 and box[2] > box[0] and box[3] > box[1]:
                frames[(frame, url)].add(tuple(box))
        if not frames:
            continue
        (frame, url), marks = max(
            frames.items(),
            key=lambda item: (len(item[1]), sum((r-l)*(b-t) for l, t, r, b in item[1]), -item[0][0]),
        )
        bounds = [min(box[0] for box in marks), min(box[1] for box in marks),
                  max(box[2] for box in marks), max(box[3] for box in marks)]
        boxes = [list(box) for box in sorted(marks)]
        path = assets.links[url.rsplit("/", 1)[-1]]
        group.update(frame=frame, frame_url=url, box=bounds, group_member_boxes=boxes,
                     crop=thumbnail(path, bounds, boxes), thumbnail_kind="group_representative_crop")


def build_map(conn, assets, generated):
    legacy = load(BACKUP / "map-evidence-gdino-sam2.json")
    sessions = {row["session_id"]: dict(row) for row in conn.execute("SELECT * FROM sessions ORDER BY seq_no")}
    meta = {sid: json.loads(row["metadata_json"]) for sid, row in sessions.items()}
    matrices = {sid: np.asarray(json.loads(row["T_master_from_session"])) for sid, row in sessions.items()}
    previews = {sid: LocalPreview(meta[sid], matrices[sid]) for sid in (P1, P2)}
    track_xy = {sid: preview.poses[::10, :2, 3] for sid, preview in previews.items()}
    timestamps = {sid: load(PROJECT / m["timestamps_path"]) for sid, m in meta.items()}
    rejected = {eid for m in meta.values() for eid in m.get("rejected_background_entities", {})}
    entities = {row["entity_id"]: dict(row) for row in conn.execute("SELECT * FROM entities ORDER BY entity_id")
                if row["entity_id"] not in rejected}
    replacements = dict(conn.execute("SELECT src_id,dst_id FROM graph_edges WHERE edge_type='REPLACED_BY'"))
    observations = load_observations(conn)
    sign_rows, sign_aliases = reviewed_sign_observations(observations)
    histories = {
        eid: history_of(
            [row for row in rows if row["session_id"] not in sign_rows[eid]
             or row is sign_rows[eid][row["session_id"]]],
            replacements, assets,
        )
        for eid, rows in observations.items()
    }
    legacy_records = {str(o["entity_subject"]): o for o in legacy["objects"]}
    seen_records = {P1: {}, P2: {}}
    objects = []
    views = {sid: {"object_ids": [], "event_ids": []} for sid in ("all", P1, P2)}
    object_aliases = {}
    for eid, rows in observations.items():
        for row in rows:
            alias = row["evidence_json"].get("review_original_entity_id")
            if alias in legacy_records and eid in legacy_records:
                object_aliases[str(legacy_records[alias]["id"])] = str(legacy_records[eid]["id"])
                object_aliases["master:" + alias] = "master:" + eid

    for eid, original in legacy_records.items():
        if eid not in entities or eid in sign_aliases:
            continue
        if P1 in sign_rows[eid]:
            record = sign_review_record(sign_rows[eid][P1], entities[eid], timestamps[P1], assets, track_xy[P1], original)
            record["history"] = histories[eid]
        else:
            record = deepcopy(original)
            raw_path = PROJECT / meta[P1]["dataset_path"] / "rgb" / f"{int(original['frame']):06d}.png" if original.get("frame") is not None else None
            record.update({"id": str(record["id"]), "memory_entity_id": eid, "memory_status": "live",
                           "observed_phase": 1, "period_label": "第 1 期", "observation_origin": "snapshot",
                           "entity_kind": "object", "history": histories[eid]})
            if raw_path and raw_path.is_file():
                record["frame_url"] = assets.url(raw_path)
            baseline = next(r for r in observations[eid] if r["session_id"] == P1 and r["observation_kind"] == "seen")
            if baseline.get("box_review"):
                path, box = baseline["source_frame_path"], baseline["bbox_2d"]
                record.update(frame=frame_index(path), frame_url=assets.url(path), box=box,
                              crop=thumbnail(path, box),
                              thumbnail_kind="verified_target_crop" if box else "frame_context")
                if not box:
                    record["evidence_hold"] = baseline["box_review"]["status"]
            previews[P1].add(record, baseline, assets)
        native_ids = {r["native_dsg_id"] for r in observations[eid]
                      if r["session_id"] == P1 and r["native_dsg_id"]}
        if len(native_ids) > 1:
            record["merged_native_ids"] = sorted(native_ids | set(record.get("merged_native_ids", [])))
            record["merged_native_count"] = len(record["merged_native_ids"])
        seen_records[P1][eid] = record
        objects.append(record)
        views[P1]["object_ids"].append(record["id"])

    states, native = phase2_sources(meta[P2])
    p2_camera = route(meta[P2], matrices[P2])
    p2_track_xy = np.asarray(p2_camera)[:, :2]
    phase2_display = []
    p1_index = max((record["index"] for record in objects), default=0)
    for eid, entity in entities.items():
        if eid in sign_aliases:
            continue
        for sid, row in sign_rows[eid].items():
            if sid not in seen_records or eid in seen_records[sid]:
                continue
            record = sign_review_record(row, entity, timestamps[sid], assets, track_xy[sid])
            record["history"] = histories[eid]
            seen_records[sid][eid] = record
            if record["entity_kind"] == "group":
                objects.append(record)
            elif sid == P2:
                phase2_display.append(record)
            else:
                p1_index += 1
                record["index"] = p1_index
                objects.append(record)
                views[sid]["object_ids"].append(record["id"])
        rows = observations[eid]
        for row in rows:
            sid, kind = row["session_id"], row["observation_kind"]
            if sid in sign_rows[eid]:
                continue
            if sid == P1 and kind == "seen" and entity["entity_kind"] == "group":
                group = older_group(row, entity, timestamps[P1], assets)
                previews[P1].add(group, row, assets)
                seen_records[P1][eid] = group
            if sid != P2 or kind not in {"seen", "member"}:
                continue
            evidence = row["evidence_json"]
            if evidence.get("reviewed_same_entity") and row["native_dsg_id"] != evidence["review_preferred_native_id"]:
                object_aliases["p2:" + row["native_dsg_id"]] = "p2:" + evidence["review_preferred_native_id"]
                continue
            group_center = entity["entity_kind"] == "group" and kind == "seen"
            state = states.get(evidence["item_key"], {})
            record = phase2_object(row, entity, state, native, timestamps[P2], matrices[P2], assets, generated)
            if row.get("box_review") and row["box_review"].get("status", "verified") != "verified":
                record["evidence_hold"] = row["box_review"]["status"]
            previews[P2].add(record, row, assets)
            if evidence.get("reviewed_same_entity"):
                aliases = [r["native_dsg_id"] for r in rows if r["session_id"] == P2]
                record["merged_native_ids"] = sorted(set(record["merged_native_ids"] + aliases))
                record["merged_native_count"] = len(record["merged_native_ids"])
                record["safety"]["review_note_zh"] = "原图复核 · 合并同一块标牌的两条观测并沿用第 1 期 ID"
            record["dist_to_path_m"] = round(float(
                np.linalg.norm(p2_track_xy - np.asarray(row["position_m"][:2]), axis=1).min()
            ), 2)
            record["entity_kind"] = "group" if group_center else "object"
            if not group_center and entity["entity_kind"] == "group":
                record["history"] = []
                record["group_entity_id"] = eid
            else:
                record["history"] = histories[eid]
            if kind == "seen":
                seen_records[P2][eid] = record
            if not group_center:
                phase2_display.append(record)
    phase2_display.sort(key=lambda row: (row["observation_origin"] == "recovered",
                                        row.get("first") or float("inf"), row["id"]))
    for index, record in enumerate(phase2_display, 1):
        record["index"] = index
        objects.append(record)
        views[P2]["object_ids"].append(record["id"])

    sign_member_groups = attach_sign_group_members(conn, seen_records)
    attach_group_evidence(conn, seen_records, phase2_display, assets)
    for old, corrections in sign_aliases.items():
        groups = {sign_member_groups.get(target, target) for target in corrections.values()}
        if len(groups) == 1:
            object_aliases["master:" + old] = "master:" + next(iter(groups))
        for (sid, native_id), target in corrections.items():
            record = seen_records.get(sid, {}).get(target)
            if native_id and record:
                display_id = f"p2:{native_id}" if sid == P2 else native_id
                object_aliases[display_id] = record["id"]

    catalog = sorted(entities.values(), key=lambda e: (e["entity_kind"] == "group", e["first_seen_seq"], e["class_name"], e["entity_id"]))
    global_ids = {}
    for entity in catalog:
        eid = entity["entity_id"]
        if entity["status"] != "live" or eid in sign_member_groups or eid in sign_aliases:
            continue
        recent = seen_records[P2].get(eid)
        earlier = seen_records[P1].get(eid)
        latest = recent or earlier
        if recent and recent.get("evidence_hold") and earlier and not earlier.get("evidence_hold"):
            latest = earlier
        record = combined_record(entity, latest, histories[eid])
        record["index"] = len(views["all"]["object_ids"]) + 1
        for sid in record.get("group_visits", {}):
            seen_records[sid][eid]["index"] = record["index"]
        global_ids[eid] = record["id"]
        objects.append(record)
        views["all"]["object_ids"].append(record["id"])
    for member, group in sign_member_groups.items():
        if group in global_ids:
            global_ids[member] = global_ids[group]
            object_aliases["master:" + member] = global_ids[group]

    held = {record["id"] for record in objects if record.get("evidence_hold")}
    objects = [record for record in objects if record["id"] not in held]
    for view in views.values():
        view["object_ids"] = [obj for obj in view["object_ids"] if obj not in held]
    object_aliases = {key: value for key, value in object_aliases.items() if value not in held}
    global_ids = {key: value for key, value in global_ids.items() if value not in held}

    # Historical replacements still resolve from event details and period 1.
    object_links = {
        P1: {eid: o["id"] for eid, o in seen_records[P1].items()
             if o["id"] not in held and (not o["id"].startswith("p1:") or o.get("sign_review_role") in {"door", "member"})},
        P2: {o["memory_entity_id"]: o["id"] for o in phase2_display
             if not o.get("group_entity_id") and o["id"] not in held},
        "all": global_ids,
    }
    for old, corrections in sign_aliases.items():
        master = object_aliases.get("master:" + old)
        if master:
            object_links["all"][old] = master
        for sid in (P1, P2):
            records = {object_links[sid][eid] for (session, _), eid in corrections.items()
                       if session == sid and eid in object_links[sid]}
            if len(records) == 1:
                object_links[sid][old] = next(iter(records))
    events = build_events(conn, PROJECT, assets.url, object_links)
    records_by_id = {o["id"]: o for o in objects}
    for event in events:
        for nearby in event["nearby_objects"]:
            if nearby["entity_id"] not in sign_aliases:
                continue
            record = records_by_id.get(nearby["object_id"])
            if record:
                nearby["position"] = record["position"]
                nearby["distance_m"] = round(float(np.linalg.norm(
                    np.asarray(event["position"][:2]) - np.asarray(record["position"][:2])
                )), 2)
        views[event["session_id"]]["event_ids"].append(event["id"])
        views["all"]["event_ids"].append(event["id"])
    views[P1]["camera"] = route(meta[P1], matrices[P1])
    views[P2]["camera"] = p2_camera
    live = Counter(record["entity_kind"] for record in objects if record["id"] in views["all"]["object_ids"])
    p2_sources = Counter(o["observation_origin"] for o in phase2_display if o["id"] not in held)
    baseline_objects = "个物体" if any(o.get("sign_review_role") for o in seen_records[P1].values()) else "个原生物体"
    p2_objects = (f"{len(views[P2]['object_ids'])} 个物体" if p2_sources["sign_review"]
                  else f"{p2_sources['snapshot']} 个原生物体和 {p2_sources['recovered']} 条原图补录")
    cross_count = sum(e["session_id"] == P2 and e["event_type"] == "object_state_change" for e in events)
    p2_event_count = len(views[P2]["event_ids"]) - cross_count
    views.update({
        "all": {**views["all"],
                "note": f"主账本 · {live['object']} 个在库单体和 {live['group']} 个密集组 · {len(events)} 条事件",
                "camera": views[P1]["camera"], "camera_paths": [views[P1]["camera"], views[P2]["camera"]]},
        P1: {**views[P1],
             "note": f"{len(views[P1]['object_ids'])} {baseline_objects} · {len(views[P1]['event_ids'])} 条单期事件"},
        P2: {**views[P2],
             "note": f"{p2_objects} · {p2_event_count} 条单期事件和 {cross_count} 条跨期变化"},
    })
    if len({o["id"] for o in objects}) != len(objects) or len({e["id"] for e in events}) != len(events):
        raise ValueError("Display IDs must be unique")
    mesh = load(RUN / "viewer" / "map_v1.json")["mesh"]
    display_meta = dict(legacy["meta"], session_id="20260813_152548 / 20260827_151638", map_version="map_v1",
                        display_voxel_m=0.85, original_vertices=929605, original_faces=1274815,
                        objects_count=len(views["all"]["object_ids"]), events_count=len(events),
                        mesh_vertices_light=len(mesh["v"]), mesh_faces_light=len(mesh["f"]))
    return label_recordings({
        "meta": display_meta, "mesh": mesh, "camera": views["all"]["camera"],
        "regions": legacy["regions"], "places": legacy["places"], "objects": objects,
        "events": events, "recheck_events": [], "session_views": views,
        "object_aliases": object_aliases,
    })


def verify_object_evidence(data, assets):
    invalid = []
    for record in data["objects"]:
        name = (record.get("frame_url") or "").rsplit("/", 1)[-1]
        source = assets.links.get(name)
        boxes = record.get("group_member_boxes") or [record.get("box")]
        if (not source or not record.get("crop") or record.get("thumbnail_kind") in {
            "frame_context", "projected_context", "position_projection_crop",
        } or not all(validate_image_box(PROJECT / source, box) for box in boxes)):
            invalid.append(record["id"])
    if invalid:
        raise ValueError(f"Publication blocked: {len(invalid)} object cards lack a verified frame, box or thumbnail: "
                         + ", ".join(invalid))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=REVIEWED)
    args = parser.parse_args()
    assets = Assets()
    with closing(readonly(args.db)) as conn:
        data = build_map(conn, assets, HERE / "generated")
    verify_object_evidence(data, assets)
    write_json(HERE / "map-data.json", data)
    write_json(HERE / "publish-manifest.json", {"assets": assets.links})
    summary = {sid: {"objects": len(s["object_ids"]), "events": len(s["event_ids"])} for sid, s in data["session_views"].items()}
    print(json.dumps({"views": summary, "evidence_assets": len(assets.links)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
