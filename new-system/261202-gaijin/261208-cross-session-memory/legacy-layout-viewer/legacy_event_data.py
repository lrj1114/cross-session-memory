"""Read official SQLite events and adapt them to the original map's event cards."""
from __future__ import annotations

import base64
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageDraw


EVENT_LABELS = {
    "human_object_interaction": "人-物交互",
    "human_activity": "人物活动",
    "dynamic_object_motion": "动态物体运动",
}
CHANGE_LABELS = {"appeared": "新增", "replaced": "换车", "departed": "离开"}
CLASS_NAMES = {
    "barrier": "围挡", "bench": "长椅", "bicycle": "自行车", "building": "建筑", "bus": "大巴",
    "car": "汽车", "cart": "推车", "door": "门", "drain_grate": "井盖", "electrical_box": "电箱",
    "fire_cabinet": "消防柜", "furniture": "家具", "lamp_post": "路灯", "pillar": "立柱",
    "railing": "护栏", "shelf": "置物架", "sign": "标牌", "temporary_sign": "临时标牌",
    "traffic_cone": "路锥", "trash_can": "垃圾桶", "tree": "树木", "unclassified": "未分类物体",
}
BOX_COLORS = {
    "object_change": "#ff5e14",
    "dynamic_object_motion": "#0284c7",
    "human_object_interaction": "#d97706",
    "human_activity": "#9333ea",
}


def _jpeg(image, maxsize=(560, 315)):
    preview = image.copy()
    preview.thumbnail(maxsize, Image.Resampling.LANCZOS)
    stream = BytesIO()
    preview.save(stream, format="JPEG", quality=78, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _boxes_at(detail, frame, event_type):
    if event_type == "dynamic_object_motion":
        if frame == detail.get("frame_start") and detail.get("box_start"):
            return [detail["box_start"]]
        if frame == detail.get("frame_end") and detail.get("box_end"):
            return [detail["box_end"]]
        return []
    if frame != detail.get("frame"):
        return []
    detections = sorted(detail.get("boxes") or [], key=lambda x: x.get("confidence") or 0, reverse=True)
    return [x["bbox_xyxy"] for x in detections if len(x.get("bbox_xyxy") or []) == 4]


def _view(raw, event_type, root, evidence_url, preview):
    path = raw["path"]
    frame = raw["frame"]
    boxes = raw.get("boxes") or ([raw["box"]] if raw.get("box") else [])
    anchor = raw.get("anchor_uv")
    session_id = raw["session_id"]
    view = {
        "session_id": session_id,
        "period": f"{session_id[4:6]}-{session_id[6:8]}",
        "frame": frame,
        "original_url": evidence_url(path),
        "box": boxes[0] if boxes else None,
        "boxes": boxes,
        "anchor_uv": anchor,
    }
    if not preview:
        return view, None
    with Image.open(root / path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    for box in boxes:
        draw.rectangle(box, outline=BOX_COLORS[event_type], width=6)
    if anchor is not None:
        x, y = anchor
        draw.ellipse((x - 16, y - 16, x + 16, y + 16), outline="#00dffc", width=5)
        draw.line((x - 24, y, x + 24, y), fill="#00dffc", width=4)
        draw.line((x, y - 24, x, y + 24), fill="#00dffc", width=4)
    view["image"] = _jpeg(image)
    if boxes and event_type.startswith("human_"):
        x0, y0, x1, y1 = boxes[0]
        px, py = max(55, int((x1 - x0) * 0.6)), max(45, int((y1 - y0) * 0.5))
        crop = image.crop((max(0, x0 - px), max(0, y0 - py), min(image.width, x1 + px), min(image.height, y1 + py)))
        return view, _jpeg(crop, maxsize=(320, 220))
    return view, None


def _frame_time(timestamps, view):
    times = timestamps[view["session_id"]]
    frame = view["frame"]
    return times[frame] if 0 <= frame < len(times) else None


def _related_objects(nearby, entity_ids, session_id, entities, object_ids):
    ids_in_view = object_ids.get(session_id, {})
    related = {}
    for candidate in nearby:
        entity_id = candidate["entity_id"]
        cls = candidate["class_name"]
        related[entity_id] = {
            **candidate,
            "object_id": ids_in_view.get(entity_id),
            "name_zh": CLASS_NAMES[cls] if cls in CLASS_NAMES and candidate.get("name_zh") in (None, cls)
            else candidate.get("name_zh", cls),
        }
    for entity_id in filter(None, entity_ids):
        if entity_id in related:
            continue
        cls, mobility, xyz = entities[entity_id]
        related[entity_id] = {
            "entity_id": entity_id,
            "object_id": ids_in_view.get(entity_id),
            "class_name": cls,
            "name_zh": CLASS_NAMES.get(cls, cls),
            "short_id": entity_id.rsplit(":", 1)[-1][-6:],
            "mobility": mobility,
            "position": xyz,
            "distance_m": 0,
        }
    return list(related.values())


def _change_evidence(evidence, timestamps):
    by_session = defaultdict(list)
    for view in evidence:
        by_session[view["session_id"]].append(view)
    earlier, later = (by_session[key] for key in sorted(by_session))
    first, last = earlier[0], later[0]
    interleaved = [view for slot in range(max(len(earlier), len(later)))
                   for series in (earlier, later) for view in series[slot:slot + 1]]
    return {
        "crop": first["image"],
        "full_thumb": last["image"],
        "frame": first["frame"],
        "frame_start": first["frame"],
        "frame_end": last["frame"],
        "frame_count": len(evidence),
        "first": _frame_time(timestamps, first),
        "last": _frame_time(timestamps, last),
        "evidence_views": interleaved,
        "additional_views": [{"period": v["period"], "frame": v["frame"], "image": v["image"]} for v in interleaved[2:]],
    }


def _action_evidence(evidence, detail, crops, event_type, event_id, event_time):
    frame = detail.get("frame", evidence[0]["frame"])
    frame_start = detail.get("frame_start", frame)
    frame_end = detail.get("frame_end", frame)
    by_frame = {v["frame"]: v for v in evidence}
    key = by_frame.get(frame, evidence[0])
    starts_at = by_frame.get(frame_start, evidence[0])
    ends_at = by_frame.get(frame_end, evidence[-1])
    depicts_interval = event_type == "dynamic_object_motion" or (event_id.startswith("event:ledger:") and frame_end > frame_start)
    return {
        "crop": starts_at["image"] if depicts_interval else crops.get(frame, key["image"]),
        "full_thumb": (ends_at if depicts_interval else key)["image"],
        "frame": frame,
        "frame_start": frame_start,
        "frame_end": frame_end,
        "frame_count": detail.get("frame_count", len(evidence)),
        "first": detail.get("timestamp", event_time),
        "last": detail.get("timestamp_end", event_time),
        "evidence_views": [{key: val for key, val in view.items() if key != "image"} for view in evidence],
    }


def _needs_preview(event_type, frame, detail, fallback, event_id):
    if event_type == "object_change":
        return True
    keyframe = detail.get("frame", fallback[0])
    first = detail.get("frame_start", keyframe)
    last = detail.get("frame_end", keyframe)
    depicts_interval = event_type == "dynamic_object_motion" or (event_id.startswith("event:ledger:") and last > first)
    return frame in {first, last, *fallback} if depicts_interval else frame in {keyframe, fallback[0]}


def build_events(conn, project_root, evidence_url, object_ids_by_session=None):
    """Produce cards and register every ledger evidence path with evidence_url."""
    root = Path(project_root)
    object_ids = object_ids_by_session or {}
    timestamps = {}
    tags = {}
    for session, seq_no, metadata in conn.execute("SELECT session_id, seq_no, metadata_json FROM sessions"):
        tags[session] = f"p{seq_no}"
        timestamps[session] = json.loads((root / json.loads(metadata)["timestamps_path"]).read_text())
    entities = {
        entity_id: (cls, mobility, json.loads(position))
        for entity_id, cls, mobility, position in conn.execute("SELECT entity_id, class_name, mobility, position_m FROM entities")
    }
    result = []
    for event_id, session, kind, change, position, summary, paths_json, confidence, review, entity_id, new_id, event_time, detail_json in conn.execute(
        """
        SELECT e.event_id, e.session_id, e.event_type, e.change_type, e.position_m, e.summary_zh,
               e.evidence_paths, e.confidence, e.human_review, e.entity_id, e.related_entity_id,
               e.event_time_s, e.details_json
        FROM events e JOIN sessions s ON s.session_id = e.session_id
        ORDER BY CASE WHEN e.event_type = 'object_change' THEN 0 ELSE 1 END, s.seq_no, e.event_time_s, e.event_id
        """
    ):
        detail = json.loads(detail_json)
        paths = json.loads(paths_json)
        if kind == "object_change":
            raw_views = detail["views"]
        else:
            raw_views = [
                {"path": path, "session_id": session, "frame": frame, "boxes": _boxes_at(detail, frame, kind)}
                for path in paths for frame in (int(Path(path).stem),)
            ]
        evidence = []
        thumbnail_crops = {}
        for raw_view in raw_views:
            preview = _needs_preview(kind, raw_view["frame"], detail, (raw_views[0]["frame"], raw_views[-1]["frame"]), event_id)
            view, crop = _view(raw_view, kind, root, evidence_url, preview)
            evidence.append(view)
            if crop is not None:
                thumbnail_crops[view["frame"]] = crop
        related = _related_objects(detail.get("nearby_objects") or [], (entity_id, new_id), session, entities, object_ids)
        related_labels = "、".join(f"{item['name_zh']} (#{item['short_id']})" for item in related)
        common = {
            "id": event_id,
            "index": len(result) + 1,
            "session_id": session,
            "session_tag": tags[session],
            "episode_kind": "action",
            "event_type": kind,
            "status": "observed",
            "human_review": review,
            "entity_id": entity_id,
            "related_entity_id": new_id,
            "nearby_objects": related,
            "nearby_summary": related_labels,
            "actor_desc": summary,
            "summary_zh": summary,
            "position": json.loads(position),
            "max_conf": confidence,
            "duration_s": detail.get("duration_s", 0),
            "displacement_m": detail.get("displacement_m", 0),
            "human_count": detail.get("human_count", 0),
            "position_source": detail.get("position_source"),
        }
        if kind == "object_change":
            name = CLASS_NAMES.get(entities[entity_id][0], entities[entity_id][0])
            tag = "换车" if change == "replaced" and entities[entity_id][0] == "car" else "更换" if change == "replaced" else CHANGE_LABELS[change]
            result.append({
                **common,
                "session_tag": "xsession",
                "episode_kind": "change",
                "event_type": "object_state_change",
                "change_type": change,
                "count_before": int(change != "appeared"),
                "count_after": int(change != "departed"),
                "is_group": detail.get("is_group", False),
                "activity_tag": name + tag,
                "label": f"跨期物体变化 · {name}{tag}",
                **_change_evidence(evidence, timestamps),
            })
        else:
            activity = detail.get("activity_tag") or EVENT_LABELS[kind]
            result.append({
                **common,
                "activity_tag": activity,
                "label": detail.get("label") or f"{EVENT_LABELS[kind]} · {activity}",
                "position_end": detail.get("position_end"),
                "interaction_basis": detail.get("interaction_basis"),
                **_action_evidence(evidence, detail, thumbnail_crops, kind, event_id, event_time),
            })
    return result
