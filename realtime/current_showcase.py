"""Build the latest-map layer from the same immutable recording index used by QA."""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from current_state import current_inventory
from history_crops import boxed_crop
from park_qa import _Question
from retrieval import Memory
from workspace_paths import PROJECT

EVENT_NAMES = {
    "human_activity": "人物活动",
    "human_object_interaction": "人和物体交互",
    "dynamic_object_motion": "物体移动",
    "vehicle_sighting": "车辆出现",
    "new_area": "地图扩展",
    "object_change": "跨期物体变化",
    "construction_zone": "施工区域",
    "facility_blocked": "设施被遮挡",
    "cargo_transfer": "货物转移",
    "scene_review": "现场复核",
    "scene_anomaly": "场景变化",
}
STATUS_NAMES = {
    "pending": "待核",
    "verified": "已复核",
    "vlm_confirmed": "模型判断 · 待核",
    "legacy_import": "历史导入",
}
CATEGORIES = {
    "bench": "园区长椅",
    "fire_cabinet": "消防器材与标识",
    "fire_hydrant": "消防器材与标识",
    "traffic_cone": "交通锥",
}
BEIJING = ZoneInfo("Asia/Shanghai")


def continued_runs(runs, ledger):
    """Keep the curated replays, then follow only runs recorded by the cumulative ledger."""
    result = list(runs)
    for sid, metadata in ledger.execute(
        "SELECT session_id,metadata_json FROM sessions WHERE seq_no>? ORDER BY seq_no",
        (len(runs) + 1,),
    ):
        replay = json.loads(metadata).get("localization_replay", {})
        if replay.get("observation_source") != "online" or not replay.get("poses_path"):
            raise ValueError(f"No completed online recording for {sid}")
        poses = Path(replay["poses_path"]).resolve(strict=True)
        if hashlib.sha256(poses.read_bytes()).hexdigest() != replay.get("poses_sha256"):
            raise ValueError(f"Changed pose file for recording {sid}")
        result.append(poses.parent)
    return result


def _asset_urls(assets):
    """Reuse the other layers' published files. Never serialize a filesystem path."""
    urls = {path.resolve(): "/guide/" + key for key, path in assets.items()}

    def image(path):
        source = (PROJECT / path).resolve(strict=True)
        if source not in urls:
            if (
                source.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp")
                or not source.is_file()
            ):
                raise ValueError(f"Invalid evidence image: {source}")
            key = (
                "patrol-"
                + hashlib.sha256(str(source).encode()).hexdigest()[:24]
                + source.suffix
            )
            if assets.setdefault(key, source) != source:
                raise ValueError(f"Conflicting evidence name: {key}")
            urls[source] = "/guide/" + key
        return urls[source]

    return image


def _preview(path, box):
    jpeg, _ = boxed_crop(cv2.imread(str(path)), [box])
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def apply_reviewed_frames(periods, index, assets):
    """Use a reviewed observation only for the matching track and entity in its own patrol."""
    from incremental_showcase import _segments

    tracks = {
        (p["session_id"], t["track_id"], t["memory_entity_id"]): (p, t)
        for p in periods
        for t in p["objects"]
        if t.get("memory_entity_id") and t.get("track_id") is not None
    }
    image = _asset_urls(assets)
    with Memory(index) as memory:
        for row in memory.db.execute("""
            SELECT * FROM nodes WHERE kind='Observation' AND status='observed'
              AND json_extract(attributes,'$.reviewed_frame')=1
              AND json_extract(attributes,'$.track_id') IS NOT NULL
            ORDER BY end_s,id"""):
            attrs = json.loads(row["attributes"])
            key = (row["session_id"], attrs["track_id"], row["entity_id"])
            if key not in tracks:
                continue
            period, track = tracks[key]
            path = PROJECT / json.loads(row["evidence_refs"])[0]
            frame, box = int(path.stem), attrs["bbox_2d"]
            if (frame, box) == (track["frame"], track["box"]):
                continue
            position = [row["x"], row["y"], row["z"]]
            camera = np.asarray(period["camera"])[:, :2]
            distance = np.min(np.linalg.norm(camera - position[:2], axis=1))
            track.pop("crop_region", None)
            track.update(
                frame=frame,
                box=box,
                frame_url=image(path),
                crop=_preview(path, box),
                first=row["start_s"],
                last=row["end_s"],
                observations=1,
                position=position,
                dist_to_path_m=round(float(distance), 2),
                box_segments=_segments(position, track["dimensions"]),
                description=f"Reviewed frame #{frame}",
            )
            track["safety"].update(
                description_zh=f"已关联历史实体。原片复核采用第 {frame} 帧。",
                review_note_zh="已同步复核后的代表帧和位置。",
            )


def attach_parking(periods, inventory, assets):
    """Associate raw tracks within one recording. Never infer vehicle identity across visits."""
    by_session = {p["session_id"]: p for p in periods}
    image = _asset_urls(assets)
    aliases = {}
    for item in inventory:
        for visit in item["observations"]:
            period = by_session.get(visit["session_id"])
            if period is None:
                continue  # The first patrol has a separate, archived map format.
            group_id = period["prefix"] + ":" + item["entity_id"]
            tracks = {o["track_id"]: o for o in period["objects"]}
            duplicates = {int(k): v for k, v in visit["aliases"].items()}
            mixed = set(visit["mixed_ids"])
            members, reviews = [], []
            for tid in visit["track_ids"]:
                track = tracks[tid]
                if tid in mixed or tid in duplicates:
                    target = duplicates.get(tid)
                    aliases[track["id"]] = (
                        tracks[target]["id"] if target is not None else group_id
                    )
                    if target is not None:
                        tracks[target].setdefault("parking_aliases", []).append(tid)
                    reviews.append(
                        {
                            "index": track["index"],
                            "frame": track["frame"],
                            "frame_url": track["frame_url"],
                            "box": track["box"],
                            "crop": track["crop"],
                            "alias_of": target,
                            "split_boxes": visit.get("split_boxes", {}).get(
                                str(tid), []
                            ),
                        }
                    )
                    continue
                members.append(track)
                track["parking_group"] = group_id
                label = track["safety"].get("name_zh") or "两轮车"
                track["safety"].update(
                    name_zh="两轮车观测",
                    name_en="two-wheeler",
                    category_zh="两轮车",
                    review_note_zh=f"模型原始分类为{label}，具体车型待核。轨迹可能发生漂移，不能逐条折算为车辆数。",
                )
            if set(duplicates.values()) - {m["track_id"] for m in members}:
                raise ValueError(f"Missing parking observations for {group_id}")
            period["objects"] = [o for o in period["objects"] if o["id"] not in aliases]
            note = "橙框标出这一帧里的两轮车停车区。"
            if members:
                note += "组内轨迹可能重叠，无法据此确定车辆总数。"
            else:
                note += "仅保留整组画面，没有可单独核对的车辆轨迹。"
            period["groups"].append(
                {
                    "id": group_id,
                    "index": item["code"],
                    "session_id": visit["session_id"],
                    "review_session_id": visit["session_id"],
                    "source_kind": "incremental",
                    "period_label": f"第 {visit['seq_no']} 期",
                    "entity_kind": "group",
                    "memory_entity_id": item["entity_id"],
                    "class_name": item["class_name"],
                    "name": item["name"],
                    "class_zh": item["name"],
                    "mobility": item["mobility"],
                    "position": visit["position"],
                    "region": "",
                    "observation_id": visit["id"],
                    "first": visit["start_s"],
                    "last": visit["end_s"],
                    "frame": visit["frame"],
                    "box": visit["box"],
                    "frame_url": image(visit["path"]),
                    "crop": _preview(visit["path"], visit["box"]),
                    "thumbnail_kind": "group_representative_crop",
                    "group_members": [m["id"] for m in members],
                    "parking_reviews": reviews,
                    "observations": 1,
                    "description": f"Two-wheeler parking area · frame #{visit['frame']}",
                    "safety": {
                        "name_zh": item["name"],
                        "category_zh": "两轮车停车区",
                        "description_zh": note,
                        "review_note_zh": "点击原图查看完整画面。",
                    },
                }
            )
    return aliases


def _current_object(item, times, image, crops):
    visits = []
    for observation in item["observations"]:
        visit = observation.copy()
        path = visit.pop("path")
        visit["frame_url"] = image(path) if path else None
        visits.append(visit)
    main = next(v for v in visits if v["id"] == item["observation_id"])
    label = f"第 {main['seq_no']} 期"
    if main["track_id"] is not None:
        label += f" · #{main['track_id']}"
    name = item["name"]
    kind = item["class_name"]
    description = (
        f"第 {item['first_seen_seq']} 期首次记录，共 {item['visit_count']} 期有观测。"
        f"最近观测为{label}。"
    )
    if item.get("adjacent"):
        area = item["place_id"].split(":")[-1].lstrip("0").zfill(2)
        description += f"位于 {area} 区旁，地图坐标在分区边界外。"
    mobility = "固定物体" if item["mobility"] == "immovable" else "可移动物体"
    raw = crops.get((main["session_id"], str(main["track_id"])))
    crop = main["frame_url"]
    if raw and raw["frame"] == main["frame"] and raw["box"] == main["box"]:
        crop = raw["crop"]
    elif main["box"]:
        # Reviewed objects can share one original frame but have different boxes.
        path = next(v["path"] for v in item["observations"] if v["id"] == main["id"])
        crop = _preview(path, main["box"])
    return {
        "id": "current:" + item["entity_id"],
        "index": item["code"],
        "memory_entity_id": item["entity_id"],
        "entity_kind": "object",
        "source_kind": "current",
        "period_label": label,
        "class_name": kind,
        "class_zh": name,
        "mobility": item["mobility"],
        "position": item["position"],
        "place_id": item["place_id"],
        "adjacent": bool(item.get("adjacent")),
        "in_safety_curated": kind in CATEGORIES
        or kind
        in {
            "sign",
            "temporary_sign",
            "electrical_box",
            "drain_grate",
        },
        "region": "",
        "frame_url": main["frame_url"],
        "box": main["box"],
        "frame": main["frame"],
        "track_id": main["track_id"],
        "crop": crop,
        "thumbnail_kind": "track_crop",
        "first": times[visits[0]["id"]][0],
        "last": times[main["id"]][1],
        "visits": visits,
        "observations": len(visits),
        "description": description,
        "anchor_id": item["anchor_id"],
        "observation_id": item["observation_id"],
        "safety": {
            "name_zh": name,
            "name_en": kind,
            "category_zh": CATEGORIES.get(kind, name),
            "description_zh": description,
            "review_note_zh": mobility,
        },
    }


def _episode(row, session, code, image, raw):
    attrs = json.loads(row["attributes"])
    kind = row["class_name"]
    # Retain the rich paired evidence for a single matching change or expansion,
    # but never substitute a merged display card for one constituent episode.
    event = dict(raw or {})
    if not event.get("evidence_views"):
        views = []
        for path in json.loads(row["evidence_refs"]):
            url = image(path)
            frame = (
                int(Path(path).stem)
                if Path(path).stem.isdigit()
                else attrs.get("frame")
            )
            caption = "证据原图" if frame is None else f"原图 · 第 {frame} 帧"
            views.append(
                {"image": url, "original_url": url, "caption": caption, "frame": frame}
            )
        if not views:
            raise ValueError(f"Missing evidence for {row['id']}")
        event.update(
            evidence_views=views,
            crop=views[0]["image"],
            full_thumb=views[min(1, len(views) - 1)]["image"],
        )
    views = event["evidence_views"]
    frame = event.get("frame", attrs.get("frame", views[0].get("frame")))
    first = event.get("frame_start", attrs.get("frame_start", frame))
    last = event.get("frame_end", attrs.get("frame_end", views[-1].get("frame", frame)))
    count = last - first + 1 if first is not None and last is not None else len(views)
    status = STATUS_NAMES.get(row["status"], row["status"])
    if attrs.get("superseded_by"):
        status = "已有更新记录 · 保留原始事件"
    title = EVENT_NAMES.get(kind, kind)
    label = event.get("label") or attrs.get("activity_tag") or title
    stamp = datetime.fromtimestamp(row["start_s"], BEIJING).strftime("%H:%M:%S")
    event.update(
        id="current:" + row["id"],
        ledger_event_id=row["id"],
        index=code,
        current_record=True,
        source="incremental",
        is_v4_event=True,
        session_id=row["session_id"],
        view_id=session["view_id"],
        event_type="object_state_change" if kind == "object_change" else kind,
        is_model_change=kind == "object_change",
        change_type=attrs.get("change_type") or event.get("change_type"),
        label=label,
        record_label=title,
        status=row["status"],
        record_status=status,
        summary_zh=row["text"],
        nearby_summary=" · ".join(filter(None, [status, event.get("nearby_summary")])),
        place_id=row["place_id"],
        position=[row["x"], row["y"], row["z"]],
        first=row["start_s"],
        last=row["end_s"],
        time_label=event.get("time_label") or stamp,
        duration_s=round(row["end_s"] - row["start_s"], 1),
        frame=frame,
        frame_start=first,
        frame_end=last,
        frame_count=event.get("frame_count", count),
    )
    return event


def build_current(index: Path, history: dict, assets: dict, parking=()) -> dict:
    periods = history.get("incrementals") or (
        [history["incremental"]] if history.get("incremental") else []
    )
    by_session = {p["session_id"]: p.get("view_id") or p["session_id"] for p in periods}
    crops = {
        (p["session_id"], str(o["track_id"])): o
        for p in periods
        for o in p["objects"]
        if o.get("track_id") is not None
    }
    raw = {}
    for period in periods:
        for event in period["events"]:
            if len(event.get("source_event_ids") or []) > 1:
                continue
            key = event.get("ledger_event_id") or event["id"].split(":", 1)[-1]
            raw[key] = event
    image = _asset_urls(assets)
    with Memory(index) as memory:
        db = memory.db
        codes = _Question(memory, {}).codes
        sessions = {}
        for sid, seq, captured in db.execute(
            "SELECT session_id,seq_no,captured_at FROM recordings ORDER BY seq_no"
        ):
            view_id = by_session.get(sid, sid)
            if view_id not in history["session_views"] or (
                seq > 1 and sid not in by_session
            ):
                raise ValueError(f"Missing patrol view for recording {seq}: {sid}")
            stamp = (
                datetime.fromisoformat(captured)
                .astimezone(BEIJING)
                .strftime("%m-%d %H:%M")
            )
            sessions[sid] = {
                "session_id": sid,
                "view_id": view_id,
                "seq_no": seq,
                "stamp": stamp,
            }
        if by_session.keys() - sessions.keys():
            raise ValueError("Patrol map contains recordings absent from the QA index")
        times = {
            oid: (first, last)
            for oid, first, last in db.execute(
                "SELECT id,start_s,end_s FROM nodes WHERE kind='Observation'"
            )
        }
        objects = [
            _current_object(item, times, image, crops)
            for item in current_inventory(index)
        ]
        last = next(reversed(sessions.values()))
        latest_parking = {
            g["observation_id"]: g
            for p in periods
            if p["session_id"] == last["session_id"]
            for g in p["groups"]
            if g.get("class_name") == "two_wheeler_parking"
        }
        groups = []
        for item in parking:
            if item["last_seen_seq"] != last["seq_no"]:
                continue
            group = _current_object(item, times, image, crops)
            group.update(entity_kind="group", name=item["name"])
            sample = latest_parking.get(item["observation_id"])
            group["group_members"] = sample["group_members"] if sample else []
            group["parking_reviews"] = sample["parking_reviews"] if sample else []
            group["safety"]["name_en"] = ""
            group["safety"]["review_note_zh"] = (
                "车辆可能更换，轨迹数不能折算为车辆总数。"
                if group["group_members"]
                else "仅保留整组画面，没有可单独核对的车辆轨迹。"
            )
            groups.append(group)
        camera = history["session_views"][last["view_id"]].get("camera")
        if camera:
            path = np.asarray(camera)[:, :2]
            for obj in objects:
                distance = np.min(np.linalg.norm(path - obj["position"][:2], axis=1))
                obj["dist_to_path_m"] = round(float(distance), 2)
        events = [
            _episode(
                r, sessions[r["session_id"]], codes[r["id"]], image, raw.get(r["id"])
            )
            for r in db.execute(
                "SELECT * FROM nodes WHERE kind='Episode' ORDER BY start_s,id"
            )
        ]
    return {
        "objects": objects,
        "groups": groups,
        "events": events,
        "sessions": list(sessions.values()),
    }
