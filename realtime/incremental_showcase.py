"""Export one completed incremental patrol for the existing multi-period map."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from build_memory import LABEL
from history_crops import boxed_crop
from map_changes import map_change_events
from v4_review_payload import comparison_file
from vehicle_passages import LABEL as VEHICLE_NAMES
from vehicle_passages import VEHICLE_EVENTS
from workspace_paths import PROJECT


EXCLUSIONS = Path(__file__).resolve().parent / "reviews/incremental-exclusions.json"


def _track_index(tid):
    """Keep detector IDs. Give LocalWindowSettler's generated IDs a stable namespace."""
    first_split = 1_000_000_000
    return tid if tid < first_split else f"S{tid - first_split + 1}"


def _matches_member(track, frame, ref):
    if "track_id" in ref and ref["track_id"] != track["track_id"]:
        return False
    if "entity_id" in ref and ref["entity_id"] != track.get("matched_entity_id"):
        return False
    return any(o["frame_idx"] == frame and o["box"] == ref["bbox"] for o in track["observations"])


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _day(sid):
    return f"{sid[4:6]}-{sid[6:8]}"


def _stamp(sid):
    return f"{_day(sid)} {sid[9:11]}:{sid[11:13]}"


def incremental_view_id(sid):
    """Keep the historical 08-27 view and its original frame URLs available."""
    return sid + "-inc" if sid == "20260827_151638" else sid


def period_fields(sid, phase):
    """Keep old links to the original incremental layer, scope later IDs to a recording."""
    number = "〇一二三四五六七八九十"[phase] if 1 <= phase <= 10 else str(phase)
    return {
        "view_id": incremental_view_id(sid),
        "phase": phase, "day": _day(sid), "time": f"{sid[9:11]}:{sid[11:13]}",
        "label": f"{_stamp(sid)} 第{number}期跨期增量",
        "prefix": f"inc{sid[4:8]}" if phase == 2 else f"inc{sid}",
    }


def _history_roots(db, sessions):
    """A historical frame must come from an RGB directory used by an earlier session.

    Some recordings are staged on another disk. Resolve the directory once per
    session and compare canonical paths so symlinks cannot relabel frames.
    """
    roots = {}
    folders = {(sid, (PROJECT / name).parent) for sid, name in db.execute(
        """SELECT DISTINCT session_id, source_frame_path FROM entity_observations
           WHERE source_frame_path IS NOT NULL AND observation_kind IN ('seen','member')"""
    ) if sid in sessions}
    for sid, folder in folders:
        root = folder.resolve()
        if root.name != "rgb":
            continue
        if roots.setdefault(root, sid) != sid:
            raise ValueError(f"Ambiguous historical RGB directory {root}")
    return roots


def _segments(center, dims):
    corners = [[round(p + size * (.5 if mask & (1 << i) else -.5), 4)
                for i, (p, size) in enumerate(zip(center, dims))] for mask in range(8)]
    return [point for i in range(8) for bit in (1, 2, 4) if not i & bit
            for point in (corners[i], corners[i | bit], [None] * 3)]


def marked_frame_jpeg(image, boxes):
    """Build the event card from the same full-frame coordinates used in the zoom dialog."""
    marked = image.copy()
    for box in boxes:
        x, y, r, b = map(round, box)
        for color, width in (((14, 20, 33), 4), ((30, 121, 255), 2)):
            cv2.rectangle(marked, (x - 2, y - 2), (r + 2, b + 2), color, width)
    ok, preview = cv2.imencode(".jpg", marked, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("Cannot encode event image")
    return preview.tobytes()


class _Evidence:
    """Expose only referenced images via the existing flat /guide/ asset namespace."""

    def __init__(self, run, dataset, sid, inline, output_dir=None):
        self.run = run
        self.dataset = dataset
        self.sid = sid
        self.inline = inline
        self.assets = {}
        self.output = (output_dir or run) / "showcase-assets"
        if not inline:
            self.output.mkdir(exist_ok=True)

    def link(self, key, path):
        source = path.resolve(strict=True)
        if self.assets.setdefault(key, source) != source:
            raise ValueError(f"Conflicting images for {key}")
        return "/guide/" + key

    def frame(self, frame):
        name = f"{frame:06d}.png"
        return self.link(f"history-frame-{incremental_view_id(self.sid)}-{name}", self.dataset / "rgb" / name)

    def history(self, roots, filename):
        path = (PROJECT / filename).resolve(strict=True)
        sid = roots.get(path.parent)
        if not sid or not re.fullmatch(r"[0-9]{6,8}\.png", path.name):
            raise ValueError(f"Unexpected prior frame {filename}")
        return sid, self.link(f"inc-{self.sid}-prior-{sid}-{path.name}", path)

    def jpeg(self, data):
        if self.inline:
            return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
        name = f"inc-{self.sid}-{hashlib.sha256(data).hexdigest()[:24]}.jpg"
        path = self.output / name
        if not path.exists() or path.read_bytes() != data:
            tmp = self.output / (".new-" + uuid4().hex)
            tmp.write_bytes(data)
            tmp.replace(path)
        return self.link(name, path)

    def comparison(self, alert):
        path = comparison_file(self.run, alert["comparison_image"]).resolve(strict=True)
        if not path.is_relative_to(self.run) or path.suffix.lower() != ".jpg":
            raise ValueError("Invalid comparison image")
        return self.link(f"inc-{self.sid}-comparison-{hashlib.sha256(path.read_bytes()).hexdigest()[:24]}.jpg", path)

    def render(self, rows):
        by_frame = defaultdict(list)
        for row in rows:
            if row.get("box"):
                by_frame[row["frame"]].append(row)

        def draw(frame):
            image = cv2.imread(str(self.dataset / "rgb" / f"{frame:06d}.png"))
            if image is None:
                raise ValueError(f"Cannot decode frame {frame}")
            for obj in by_frame[frame]:
                boxes = obj.get("group_member_boxes") or obj.get("boxes") or [obj["box"]]
                jpeg, obj["crop_region"] = boxed_crop(image, boxes)
                obj["crop"] = self.jpeg(jpeg)
                if not (obj.get("is_person_evidence") or obj.get("vehicle_type")):
                    continue
                obj["full_thumb"] = self.jpeg(marked_frame_jpeg(image, boxes))
                obj["evidence_views"][0]["image"] = obj["full_thumb"]
                subject = obj.get("vehicle_name") or ("多人" if len(boxes) > 1 else "人物")
                obj["evidence_views"].insert(0, {"image": obj["crop"], "frame": frame,
                                                "caption": f"{subject}局部 · 第 {frame} 帧"})

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(draw, by_frame))


def _objects(state, tracks, prior, photos, clock, camera, prefix):
    if not tracks and not state["groups"]:
        return [], []
    if not camera:
        raise ValueError("Cannot place tracked objects without a localized camera path")
    sid = state["session_id"]
    path = np.asarray(camera)[:, :2]
    names = {**LABEL, "potted_plant": "盆栽", "chair": "椅子", "table": "桌子",
             "parking_a_frame": "A 字停车标牌"}

    def record(key, index, row, eid, title, first, last, frame, box, observations, note, group=False):
        position, cls = row["position_m"], row["class_name"]
        english = (row.get("instance_type") or cls).replace("_", " ") + (" group" if group else "")
        return {
            "id": key, "index": index, "session_id": sid, "review_session_id": sid,
            "source_kind": "incremental", "period_label": _stamp(sid) + " · 实时建图",
            "memory_entity_id": eid, "matched_entity_id": eid, "entity_subject": eid,
            "entity_kind": "group" if group else "object", "class_name": cls, "class_zh": title,
            "position": position, "region": "", "mobility": row.get("mobility", "movable"),
            "dist_to_path_m": round(float(np.min(np.linalg.norm(path - position[:2], axis=1))), 2),
            "observations": observations, "first": clock[first], "last": clock[last],
            "frame": frame, "frame_url": photos.frame(frame), "box": box,
            "description": f"{english.capitalize()} · {observations} observations · frame #{frame}",
            "safety": {"name_zh": title, "name_en": english, "category_zh": names.get(cls, cls),
                       "description_zh": note, "review_note_zh": "在线模型结果，需结合原图核实。"},
        }

    objects, groups = [], []
    obj_id = {tid: f"{prefix}:{tid}" for tid in tracks}
    for t in tracks.values():
        if t.get("group_observation"):
            continue
        tid, frame, box = t["track_id"], t["best_frame"], t["best_box"]
        if not any(o["frame_idx"] == frame and o["box"] == box for o in t["observations"]):
            raise ValueError(f"No same-frame box for track {tid} in frame {frame}")
        eid = t.get("matched_entity_id")
        name = names.get(t.get("instance_type") or t.get("subtype")) or names.get(t["class_name"], t["class_name"])
        association = "未关联历史实体" if not eid else ("已关联历史实体" if eid in prior else "本期记录的实体")
        item = record(obj_id[tid], _track_index(tid), t, eid, name, t["first_frame"], t["last_frame"], frame,
                      box, t["num_obs"], f"{association}。本期观测 {t['num_obs']} 次，代表帧为第 {frame} 帧。")
        ids = t.get("merged_track_ids", [tid])
        instance = t.get("row_instance")
        inputs = instance.get("input_track_ids", []) if isinstance(instance, dict) else []
        if ids and ids != [tid]:
            item["safety"]["review_note_zh"] += "来源轨迹 " + "、".join(f"#{_track_index(n)}" for n in ids) + "。"
        elif "parking_silhouette" in (t.get("sources") or []) and not ids:
            item["safety"]["review_note_zh"] += "由多帧轮廓和深度共同确认。"
        item.update(track_id=tid, dimensions=t["dimensions_m"], box_segments=_segments(t["position_m"], t["dimensions_m"]),
                    merged_native_ids=ids, merged_native_count=len(ids), input_track_ids=inputs, thumbnail_kind="track_crop",
                    group_entity_id=t.get("group_entity_id"), linked_prior=eid in prior)
        objects.append(item)
    by_id = {o["id"]: o for o in objects}
    for number, g in enumerate(state["groups"], 1):
        gid = g["group_entity_id"]
        key = f"{prefix}:{gid}"
        members = [obj_id[tid] for tid in g["member_track_ids"]]
        for member in members:
            by_id[member]["sign_group_view_id"] = key
        frames = {f for tid in [*g["member_track_ids"], *g["overview_track_ids"]] for f in tracks[tid]["frames"]}
        frame, box = g["overview_frame"], g["overview_box"]
        if frame is None or not box:
            sample = tracks[g["member_track_ids"][0]]
            frame, box = sample["best_frame"], sample["best_box"]
        item = record(key, f"G{number}", g, gid, g["name"], min(frames), max(frames), frame, box, len(frames),
                      f"本期关联 {len(members)} 个成员。", group=True)
        item.update(g, group_members=members, dimensions=[], box_segments=[], thumbnail_kind="group_representative_crop")
        if g["member_reference_frame"] == frame and g["member_reference_boxes"]:
            for ref in g["member_reference_boxes"]:
                if not any(_matches_member(tracks[tid], frame, ref) for tid in g["member_track_ids"]):
                    raise ValueError(f"Stale member box for group {gid} in frame {frame}")
            item["group_member_boxes"] = [b["bbox"] for b in g["member_reference_boxes"]]
        groups.append(item)
    return objects, groups


def _event(sid, key, index, kind, label, summary, pos, frame, first, last, count, clock):
    start, end = clock[first], clock[last]
    return {
        "id": key, "index": index, "session_id": sid, "source": "incremental", "is_v4_event": True,
        "event_type": kind, "label": label, "description": summary, "summary_zh": summary, "position": pos,
        "frame": frame, "frame_start": first, "frame_end": last, "frame_count": count,
        "timestamp": start, "timestamp_end": end, "first": start, "last": end, "timestamp_s": start,
        "start_s": start, "end_s": end, "duration_s": round(end - start, 3), "displacement_m": None,
    }


_PARK_TZ = timezone(timedelta(hours=8))


def _clock_label(timestamp):
    return datetime.fromtimestamp(round(timestamp, 3), _PARK_TZ).strftime("%H:%M:%S.%f")[:-3]


def _detection_index(run, category, sid):
    detections = {}
    with (run / f"activity/{category}-detected.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("session_id", sid) != sid:
                raise ValueError(f"Foreign {category} detections for {sid}")
            detections[row["frame_index"]] = {tuple(p["bbox_xyxy"]) for p in row[category]}
    return detections


def _activities(state, photos, clock, prefix):
    sid = state["session_id"]
    people = _detection_index(photos.run, "humans", sid)
    has_vehicles = any(e["event_type"] in VEHICLE_EVENTS for e in state["events"])
    vehicle_boxes = _detection_index(photos.run, "vehicles", sid) if has_vehicles else {}
    output = []
    human_number = vehicle_number = 0
    for event in sorted(state["events"], key=lambda e: e["metadata"]["frame_start"]):
        if event.get("session_id", sid) != sid:
            raise ValueError(f"Foreign activity in {sid}")
        m, kind = event["metadata"], event["event_type"]
        frame, text = m["frame"], event["summary_zh"]
        is_vehicle = kind in VEHICLE_EVENTS
        if is_vehicle:
            vehicle_number += 1
            number = f"V{vehicle_number}"
            subject = VEHICLE_NAMES.get(m["vehicle_type"], "车辆")
            category = "车辆移动" if kind == "dynamic_object_motion" else "车辆出现"
        else:
            human_number += 1
            sources = m.get("source_event_indices") or [human_number]
            number = f"A{min(sources)}"
            subject = "人物"
            category = "人-物交互" if kind == "human_object_interaction" else "人物活动"
        item = _event(sid, f"{prefix}:{event['event_id']}", number, kind,
                      f"[{_stamp(sid)} {category}] {m.get('activity_tag') or text}", text, event["position_m"], frame,
                      m["frame_start"], m["frame_end"], m["frame_count"], clock)
        views = []
        for view in sorted(m["evidence_views"], key=lambda v: (v["frame"] != frame, v["frame"])):
            i = view["frame"]
            boxes = [b["bbox_xyxy"] for b in view["boxes"]]
            detected = (vehicle_boxes if is_vehicle else people).get(i, set())
            if (not m["frame_start"] <= i <= m["frame_end"] or not boxes
                    or view.get("timestamp", clock[i]) != clock[i]
                    or (i == frame and view.get("position", event["position_m"]) != event["position_m"])
                    or not all(tuple(b) in detected for b in boxes)):
                raise ValueError(f"Unverified {'vehicle' if is_vehicle else 'person'} box for {item['id']} in frame {i}")
            url = photos.frame(i)
            caption = "施工区周边人物" if view.get("site_context") else f"整帧{subject}框"
            views.append({"image": url, "original_url": url, "frame": i, "box": boxes[0], "boxes": boxes,
                          "timestamp": clock[i], "caption": f"{caption} · 第 {i} 帧 · {_clock_label(clock[i])}"})
        if not views or views[0]["frame"] != frame or views[0]["boxes"] != [b["bbox_xyxy"] for b in m["boxes"]]:
            raise ValueError(f"Missing representative view for {item['id']}")
        item.update(status=event["human_review"], activity_source="replay" if state.get("event_replay") else "online",
                    activity_tag=m.get("activity_tag"), max_conf=m["max_conf"], nearby_objects=m.get("nearby_objects", []),
                    box=views[0]["box"], boxes=views[0]["boxes"], frame_url=views[0]["original_url"],
                    evidence_views=views, time_label=f"{_clock_label(item['first'])} – {_clock_label(item['last'])}")
        if is_vehicle:
            anchor = "相机观测点（车辆距离未知）" if m["position_source"] == "camera_observer" else "车辆估计位置"
            item.update(vehicle_type=m["vehicle_type"], vehicle_name=subject, position_source=m["position_source"],
                        position_label=anchor, nearby_summary=anchor, observation_path=m.get("observation_path", []),
                        max_visible=m.get("max_visible", len(item["boxes"])))
            if kind == "dynamic_object_motion":
                item["displacement_m"] = m.get("displacement_m")
                a, b = m.get("motion_start_s"), m.get("motion_end_s")
                if a is not None and b is not None:
                    if not item["first"] <= a <= b <= item["last"]:
                        raise ValueError(f"Movement interval outside observation for {item['id']}")
                    segments = m.get("motion_segments") or [[a, b]]
                    last = a
                    for start, end in segments:
                        if not last <= start < end <= b:
                            raise ValueError(f"Invalid movement evidence for {item['id']}")
                        last = end
                    label = "、".join(f"{_clock_label(start)} – {_clock_label(end)}" for start, end in segments)
                    item.update(motion_start_s=a, motion_end_s=b, motion_label=label, motion_segments=segments)
        else:
            origin = "、".join(f"A{i}" for i in sources)
            context = m.get("context_event_indices", [])
            note = f"合并 {len(sources)} 条记录（{origin}）" if len(sources) > 1 else "人物活动 · 待人工核实"
            if context:
                note += "。其中 " + "、".join(f"A{i}" for i in context) + " 仅作场景参照。"
            item.update(is_person_evidence=True, person_track_id=m["person_track_id"],
                        source_event_indices=sources, source_event_ids=m.get("source_event_ids", []),
                        context_event_indices=context, nearby_summary=note,
                        episode_kind=m.get("episode_kind"), max_people_in_ep=m.get("max_people_in_ep", 1),
                        person_track_ids=m.get("person_track_ids", [m["person_track_id"]]))
        output.append(item)
    return output


def _zones(state, photos, clock, prefix):
    sid = state["session_id"]
    output = []
    for number, z in enumerate(state["zones"], 1):
        frame, text = z["frame"], z["summary_zh"]
        name = f"施工区 · 约 {round(z['area_m2'])} m²"
        item = _event(sid, f"{prefix}:{z['id']}", f"Z{number}", z["event_type"], f"[{_stamp(sid)} {name}] {text}",
                      text, z["position"], frame, z["frame_start"], z["frame_end"], z["sightings"], clock)
        views = []
        for i in dict.fromkeys([frame, *z["evidence_frames"]]):
            url = photos.frame(i)
            views.append({"image": url, "original_url": url, "frame": i, "caption": f"施工区原图 · 第 {i} 帧"})
        views[0]["box"] = z["best_bbox_xyxy"]
        item.update(is_zone_event=True, area_m2=z["area_m2"], footprint_xy=z["footprint_xy"], status=z["status"],
                    nearby_summary=name, frame_url=views[0]["image"], full_thumb=views[0]["image"],
                    box=z["best_bbox_xyxy"], evidence_views=views)
        output.append(item)
    return output


def _changes(state, photos, clock, prefix, roots, details):
    sid = state["session_id"]
    output = []
    for alert in state["changes"]:
        kind, tid, eid = alert["change_type"], alert["track_id"], alert["entity_id"]
        event_id = f"event:rt:{sid}:{kind}:{eid or tid}"
        record = details.pop(event_id)
        if (alert.get("provisional") or alert.get("conflict") or record["verdict"] != alert["verdict"]
                or record["best_frame"] != alert.get("best_frame", record["best_frame"])):
            raise ValueError(f"Unresolved change {alert['seq']}")
        candidate = {
            **alert, "stage": "live", "machine_status": "confirmed",
            "id": f"{prefix}:change:{alert['seq']}", "comparison": photos.comparison(alert),
            "class_label": LABEL.get(alert["class_name"], alert["class_name"]),
        }
        item, = map_change_events([candidate], sid)
        if alert.get("review_stage") != "local":
            item["review_stage"] = "final"
            for key in ("label", "summary_zh"):
                item[key] = item[key].replace("流式模型判断", "期末模型判断", 1)
        # The trigger may come long after the car left the field of view.
        # Use the actual review RGB and keep the detection frame separately.
        frame = record["best_frame"] if record["best_frame"] is not None else alert["detected_frame"]
        url = photos.frame(frame)
        views = item["evidence_views"]
        current = {"image": url, "original_url": url, "frame": frame, "box": alert.get("best_box"),
                   "session_id": sid, "caption": f"{_stamp(sid)} 证据原图 · 第 {frame} 帧"}
        views.append(current)
        sources = []
        for v in record["history_views"]:
            origin, original = photos.history(roots, v["rgb_path"])
            if origin not in sources:
                sources.append(origin)
            i = int(Path(v["rgb_path"]).stem)
            views.append({"image": original, "original_url": original, "frame": i, "box": v.get("box"),
                          "session_id": origin, "caption": f"{_stamp(origin)} 历史原图 · 第 {i} 帧"})
        if not sources:
            raise ValueError(f"Missing history for change {item['id']}")
        stamp = _day if prefix == f"inc{sid[4:8]}" and all(s[:8] != sid[:8] for s in sources) else _stamp
        label = "、".join(map(stamp, sources)) + "→" + stamp(sid)
        item.update(history_session_ids=sources, comparison_label=label, ledger_event_id=event_id,
                    class_name=alert["class_name"])
        views[0]["caption"] = f"{label} · 模型对比图"
        for v in record.get("query_views") or []:
            i = v["frame_idx"]
            if v.get("rgb_path") and (PROJECT / v["rgb_path"]).resolve() != (
                    photos.dataset / "rgb" / f"{i:06d}.png").resolve():
                raise ValueError(f"Unexpected current frame for change {item['id']}")
            if i == frame:
                current["anchor_uv"] = v["proj_uv"]
                continue
            original = photos.frame(i)
            views.append({"image": original, "original_url": original, "frame": i, "anchor_uv": v["proj_uv"],
                          "session_id": sid, "caption": f"{_stamp(sid)} 空位原图 · 第 {i} 帧"})
        item.update(frame=frame, frame_url=url, full_thumb=url, detected_frame=alert["detected_frame"],
                    submitted_frame=alert.get("submitted_frame"), source="incremental", entity_id=eid, track_id=tid,
                    new_entity_id=alert["new_entity_id"], first=clock[frame], last=clock[frame],
                    frame_start=frame, frame_end=frame, index=f"C{alert['seq']}", seq=alert["seq"])
        output.append(item)
    if details:
        raise ValueError("Missing map changes from the incremental ledger")
    return output


def _apply_exclusions(sid, objects, groups, changes, reviews):
    """Apply reviewed decisions before creating place, marker and thumbnail indexes."""
    excluded = []
    for review in reviews:
        if sid not in (review["history_session_id"], review["session_id"]):
            continue
        if not review["reason"].strip() or type(review["exclude_history_track"]) is not bool:
            raise ValueError(f"Invalid exclusion {review['event_id']}")
        if sid == review["session_id"]:
            matches = [c for c in changes if c["ledger_event_id"] == review["event_id"]]
            if not matches:
                continue  # A later replay may no longer have the rejected change.
            change, = matches
            if (any(change[k] != review[k] for k in ("entity_id", "change_type", "class_name", "detected_frame"))
                    or not any(view.get("session_id") == review["history_session_id"]
                               and view.get("frame") == review["frame"] and view.get("box") == review["box"]
                               for view in change["evidence_views"])):
                raise ValueError(f"Stale change review {review['event_id']}")
            changes.remove(change)
            excluded.append(dict(review, kind="change", index=change["index"]))
        elif review["exclude_history_track"]:
            matches = [o for o in objects if o["matched_entity_id"] == review["entity_id"]
                       and o["track_id"] == review["history_track_id"]]
            if not matches:
                continue
            obj, = matches
            if any(obj[k] != review[k] for k in ("class_name", "frame", "box")):
                raise ValueError(f"Stale object review {review['event_id']}")
            if any(obj["id"] in g["group_members"] for g in groups):
                raise ValueError(f"Review grouped object and group together: {obj['id']}")
            objects.remove(obj)
            excluded.append(dict(review, kind="object", index=obj["index"]))
    return excluded


def _exploration(db, history, photos, clock, prefix):
    """Read corrected routes separately from the original object and timing measurements."""
    sid = photos.sid
    sessions = list(db.execute("SELECT session_id, metadata_json FROM sessions ORDER BY seq_no LIMIT ?",
                               (len(history) + 1,)))
    if [s for s, _ in sessions] != [*history, sid]:
        raise ValueError(f"Exploration ledger history mismatch for {sid}")
    replay = json.loads(sessions[-1][1])["localization_replay"]
    if (replay["frames"] != len(clock)
            or Path(replay["dataset"]).resolve(strict=True) != photos.dataset):
        raise ValueError(f"Exploration recording mismatch for {sid}")
    points, breaks = [], []
    previous = None
    poses = db.execute(
        "SELECT frame_idx,timestamp_s,status,pose FROM session_poses WHERE session_id=? ORDER BY frame_idx",
        (sid,),
    )
    for i, (t, (idx, stamp, status, pose)) in enumerate(zip(clock, poses, strict=True)):
        if (i != idx or not math.isclose(stamp, t, rel_tol=0, abs_tol=.001)
                or (status == "localized") != (pose is not None)):
            raise ValueError(f"Exploration timeline mismatch for {sid} at frame {i}")
        if pose is None:
            previous = None
            continue
        if points and (previous is None or t - previous > .5):
            breaks.append(len(points))
        previous = t
        points.append([round(axis[3], 4) for axis in json.loads(pose)[:3]])
    if len(points) != replay["localized"]:
        raise ValueError(f"Exploration coverage mismatch for {sid}")
    events = []
    for key, xyz, title, review, start, detail in db.execute(
        """SELECT event_id,position_m,summary_zh,human_review,event_time_s,details_json
           FROM events WHERE session_id=? AND event_type='new_area' ORDER BY event_time_s,event_id""", (sid,)
    ):
        row = json.loads(detail)
        first, frame, last = row["frame_start"], row["frame_idx"], row["frame_end"]
        if (not 0 <= first <= frame <= last <= row["confirmed_at_frame"] < len(clock)
                or not math.isclose(clock[first], start, rel_tol=0, abs_tol=.001)
                or not math.isclose(clock[last], row["timestamp_end"], rel_tol=0, abs_tol=.001)
                or row["status"] not in ("confirmed", "revisit")
                or not key.startswith(f"new_area:{sid}:") or not row["area_id"]):
            raise ValueError(f"Invalid exploration evidence for {key}")
        label = "首次扩图" if row["status"] == "confirmed" else "扩图区域复访"
        item = _event(sid, f"{prefix}:{key}", f"N{len(events)+1}", "new_area", label,
                      title, json.loads(xyz), frame, first, last, last - first + 1, clock)
        views = []
        for j in dict.fromkeys([frame, first, last]):
            url = photos.frame(j)
            views.append(dict(image=url, original_url=url, frame=j, session_id=sid,
                              caption=f"{label} · 第 {j} 帧 · {_clock_label(clock[j])}"))
        item.update(status=review, area_status=row["status"], area_id=row["area_id"],
                    nearby_summary=label, ledger_event_id=key, map_revision=row["map_revision"],
                    time_label=f"{_clock_label(clock[first])} – {_clock_label(clock[last])}",
                    frame_url=views[0]["image"], full_thumb=views[0]["image"], evidence_views=views)
        events.append(item)
    return points, breaks, replay["map_revision"], events


def build_incremental_payload(run: Path, *, inline_crops=False, exploration_db=None, output_dir=None):
    """Return a map projection and image aliases, leaving deployment to the publisher."""
    run = Path(run).resolve(strict=True)
    if (run / "live").is_dir():
        run = run / "live"
    state = _read(run / "live_map.json")
    activity = _read(run / "activity/events.json")
    clock = _read(run / "timestamps.json")
    sid = state["session_id"]
    if (not re.fullmatch(r"[0-9]{8}_[0-9]{6}", sid) or state["stage"] != "finished"
            or state["frame"] + 1 != len(clock) or activity["session_id"] != sid
            or activity["source"] != "online" or activity["events"] != state["events"]):
        raise ValueError("Expected one completed online patrol and matching activity export")
    dataset = (PROJECT / activity["dataset"]).resolve(strict=True)
    if re.fullmatch(r"[0-9]{8}_[0-9]{6}", dataset.name) and dataset.name != sid:
        raise ValueError(f"Wrong RGB-D recording for {sid}")
    photos = _Evidence(run, dataset, sid, inline_crops, output_dir)
    rows = _read(run / "tracks.json")
    tracks = {t["track_id"]: t for t in rows}
    if (len(rows) != len(tracks) or len(tracks) != len(state["tracks"])
            or tracks.keys() != {t["track_id"] for t in state["tracks"]}):
        raise ValueError("Incremental map and final tracks disagree")
    for t in state["tracks"]:
        if any(t[k] != tracks[t["track_id"]][k] for k in ("class_name", "position_m", "best_box", "best_frame",
                                                         "matched_entity_id")):
            raise ValueError(f"Stale track {t['track_id']}")
    # Legacy runs have no window decisions. New runs must be backed by
    # the same verified physical instances that reached the session ledger.
    instance_audit = None
    decisions = run / "window_decisions.json"
    if decisions.exists():
        from physical_audit import audit_instances

        instance_audit = audit_instances(rows, state, _read(decisions), ledger=run / "memory.sqlite3")
    with closing(sqlite3.connect((run / "memory.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        sessions = dict(db.execute("SELECT session_id,seq_no FROM sessions ORDER BY seq_no"))
        phase = sessions.get(sid)
        if (not phase or phase < 2 or list(sessions.values()) != list(range(1, phase + 1))
                or list(sessions) != sorted(sessions)
                or not all(re.fullmatch(r"[0-9]{8}_[0-9]{6}", key) for key in sessions)):
            raise ValueError(f"Expected chronological ledger through {sid}")
        history = list(sessions)[:-1]
        roots = _history_roots(db, history)
        prior = {eid for eid, in db.execute("SELECT entity_id FROM entities WHERE first_seen_seq < ?", (phase,))}
        details = {eid: json.loads(data) for eid, data in db.execute(
            "SELECT event_id,details_json FROM events WHERE session_id=? AND event_type='object_change'", (sid,))}
        if exploration_db is None and db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_poses'").fetchone() and db.execute(
                "SELECT 1 FROM session_poses WHERE session_id=? LIMIT 1", (sid,)).fetchone():
            exploration_db = db
        fields = period_fields(sid, phase)
        prefix = fields["prefix"]
        camera, areas = [], []
        if exploration_db is not None:
            camera, breaks, revision, areas = _exploration(exploration_db, history, photos, clock, prefix)
            fields.update(camera_breaks=breaks, route_revision=revision, route_frames=len(camera))
        else:
            with (run / "poses.ndjson").open(encoding="utf-8") as f:
                for line in f:
                    pose = json.loads(line)
                    if pose["status"] == "localized":
                        camera.append([round(row[3], 4) for row in pose["pose"][:3]])
    objects, groups = _objects(state, tracks, prior, photos, clock, camera, prefix)
    activities = _activities(state, photos, clock, prefix)
    changes = _changes(state, photos, clock, prefix, roots, details)
    excluded = _apply_exclusions(sid, objects, groups, changes, _read(EXCLUSIONS))
    if excluded:
        fields["review_exclusions"] = excluded
    zones = _zones(state, photos, clock, prefix)
    photos.render([*objects, *groups, *activities, *zones])
    metrics = run.parent / "performance.json"
    performance = _read(metrics) if metrics.is_file() else None
    if performance and (performance.get("session_id", sid) != sid or performance.get("frames") != len(clock)):
        raise ValueError(f"Mismatched performance report for {sid}")
    payload = {
        **fields, "session_id": sid, "baseline_session_id": history[0], "previous_session_id": history[-1],
        "history_session_ids": history, "camera": camera, "objects": objects,
        "groups": groups, "events": [*activities, *changes, *zones, *areas],
        "performance": performance,
        "event_replay": bool(state.get("event_replay")),
    }
    if instance_audit is not None:
        payload["instance_audit"] = instance_audit
    return payload, photos.assets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Run directory or its live subdirectory")
    args = parser.parse_args()
    data, images = build_incremental_payload(args.run_dir)
    print(json.dumps({"session_id": data["session_id"], "objects": len(data["objects"]),
                      "groups": len(data["groups"]), "events": Counter(e["event_type"] for e in data["events"]),
                      "image_assets": len(images)}, ensure_ascii=False))
