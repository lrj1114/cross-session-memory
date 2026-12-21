"""Adapt the rich-event filtering, projection and blind review to the master map."""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from contextlib import closing

import numpy as np
from PIL import Image, ImageDraw

from .common import db_read, normalized_event, read_dataset, read_json, read_transform, rgb_path, workspace_path, write_json
from . import build_rich_events as legacy
from .object_quality import _iou


REVIEW_PROMPT = (
    "请仔细查看图中框出的人物及紧邻画面。"
    "区分手提袋和推车。袋子悬挂在手中时用 bag，只有能看清车体、车轮和推行动作时才用 cart。"
    "路锥、雕塑和倒影不算人。"
    "严格只根据画面肉眼真实可见的内容回答，禁止猜测画面中看不见的物体，也禁止在描述中出现“检测框/紫框/橙框/红框”等字样！只输出一个JSON对象："
    '{"has_person":true或false（框内是否真的有人）,'
    '"activity_tag":"4-8字动作标签，如步行经过/骑车通过/坐在长椅上/车旁停留/多人交谈/推车行走",'
    '"interacts_with_object":true或false（画面中人是否明确正在接触、使用或紧挨着车/长椅/推车/消防柜/门等物体）,'
    '"object_class":"与人明确交互的唯一可见物体类别，优先用以下代码 car,bus,bench,bag,cart,bicycle,motorcycle,fire_cabinet,door,trash_can,barrier,sign,chair，若无或无法确定则为 null",'
    '"summary_zh":"1-2句简洁客观的中文自然语言描述，说明人数、正在做什么以及与周围物体的实际关系（不要提检测框或框的颜色）"}'
)
STRICT_REVIEW_PROMPT = (
    "只看这张真实原帧，判断框内这一人的实际可见证据。框只是提示，雕塑、倒影或阴影不算人。"
    "看到此人主动握、提、推、坐在或具体操作某物才算交互。能看清此人只是路过或在旁边站立时，填 false。"
    "手部遮挡、动作或具体物体无法确认时，交互和物体都填 null。"
    "只描述眼下可见的动作，不推断进门、开车等结果或动作的方向。"
    "整张图只返回一个 JSON 对象，禁止数组或多人分别列示。未知布尔值用 null："
    '{"has_person":true或false或null,"interacts_with_object":true或false或null,'
    '"object_class":"交互物类别的简短英文，例如 door/bag/broom/pole/cart/car，无或不清楚填null",'
    '"activity_tag":"简洁中文动作","summary_zh":"仅描述可见的动作和接触证据"}'
)


def cluster_humans(path, timestamps, poses, width):
    records = []
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        frame = int(row["frame_index"])
        if not 0 <= frame < len(timestamps) or frame in seen:
            raise ValueError(f"Invalid or duplicate human detection frame {frame} in {path}")
        seen.add(frame)
        clean = legacy.filter_human_event_boxes(row.get("humans") or [])
        clean = [person for person in clean if not edge_clipped(person["bbox_xyxy"], width)]
        if clean:
            pose = poses[frame]
            position = pose[:3, 3] if np.isfinite(pose).all() else None
            records.append((frame, float(timestamps[frame]), position, clean))
    records.sort(key=lambda row: row[0])
    clusters = []
    for record in records:
        if not clusters or starts_cluster(record, clusters[-1]):
            clusters.append([])
        clusters[-1].append(record)
    valid = [cluster for cluster in clusters if len(cluster) >= 8 and cluster[-1][1] - cluster[0][1] >= 1.5]
    return valid, {"raw_detection_frames": len(seen), "clean_detection_frames": len(records),
                   "total_clusters": len(clusters), "eligible_clusters": len(valid)}


def edge_clipped(box, width):
    return (box[2] >= width - 2 or box[0] <= 2) and box[2] - box[0] < 45


def starts_cluster(record, cluster):
    frame, timestamp, position, _ = record
    prev_frame, prev_time, _, _ = cluster[-1]
    # Only split on a true temporal/spatial discontinuity — no artificial 15s/12m cap
    # so a continuous activity (e.g. pushing a cart for 150s) stays one single event.
    if timestamp - prev_time > 3.5 or frame - prev_frame > 40:
        return True
    if position is None:
        return False
    localized = [row[2] for row in cluster if row[2] is not None]
    return bool(localized and np.linalg.norm(position[:2] - localized[-1][:2]) > 8.0)


def peak_score(record, image_area):
    person = best_person(record)
    x0, y0, x1, y1 = person["bbox_xyxy"]
    area_ratio = max(1, (x1 - x0) * (y1 - y0)) / image_area
    return float(person["confidence"]) + 0.25 * min(area_ratio * 8.0, 1.0)


def best_person(record):
    return max(record[3], key=lambda person: float(person["confidence"]))


def representative_record(cluster, width, height):
    """Prefer a complete view of the peak subject within the same second."""
    area = width * height
    peak = max(cluster, key=lambda record: peak_score(record, area))
    target = best_person(peak)["bbox_xyxy"]
    margin = 0.05 * min(width, height)

    def score(record):
        space = min(min(x, y, width - right, height - bottom)
                    for x, y, right, bottom in (p["bbox_xyxy"] for p in record[3]))
        return peak_score(record, area) - 0.2 * max(0, 1 - space / margin)

    # A different passer-by in the same episode must not displace the subject.
    nearby = (record for record in cluster
              if abs(record[1] - peak[1]) <= 1 and len(record[3]) == len(peak[3])
              and _iou(target, best_person(record)["bbox_xyxy"]) >= 0.25)
    return max(nearby, key=score, default=peak)


def project_person(record, intrinsics, poses):
    frame = record[0]
    if record[2] is None:
        return None, "unlocalized"
    position = legacy.project_box_to_world(frame, best_person(record)["bbox_xyxy"], intrinsics, poses[frame])
    camera = [round(float(value), 2) for value in poses[frame, :3, 3]]
    return position, "camera_pose_fallback" if position == camera else "depth_backprojection"


def blind_verdict(image, prompt):
    for attempt in range(2):
        try:
            verdict = legacy.call_vlm_json(image, prompt)
            if isinstance(verdict.get("has_person"), bool):
                return verdict
        except (OSError, ValueError, KeyError, IndexError) as exc:
            verdict = {"error": str(exc)}
        if attempt == 0:
            print(f"Retrying inconclusive VLM response: {verdict}", flush=True)
    return verdict


def strict_review_records(cluster, peak, image_area):
    thirds = np.array_split(np.arange(len(cluster)), 3)
    records = [max((cluster[index] for index in span), key=lambda row: peak_score(row, image_area))
               for span in thirds]
    for shift in (-1.1, 1.1):
        before_or_after = [row for row in cluster if (row[1] - peak[1]) * shift >= 0.4]
        if before_or_after:
            records.append(min(before_or_after, key=lambda row: abs(row[1] - peak[1] - shift)))
    selected = {row[0]: row for row in [peak, *records]}
    return [selected[frame] for frame in sorted(selected)]


def strict_review_view(record, dataset):
    frame, _, _, people = record
    path = rgb_path(dataset, frame)
    view = {"frame": frame, "evidence_path": workspace_path(path), "boxes": people}
    if not path.is_file():
        return {**view, "vlm": {"error": "Missing RGB frame"}}
    with Image.open(path) as source:
        image = source.convert("RGB")
    left, top, right, bottom = best_person(record)["bbox_xyxy"]
    pad_x = max(120, 0.45 * (right - left))
    pad_y = max(70, 0.40 * (bottom - top))
    crop = (max(0, round(left - pad_x)), max(0, round(top - pad_y)),
            min(image.width, round(right + pad_x)), min(image.height, round(bottom + pad_y)))
    focus = [left, top, right, bottom]
    ImageDraw.Draw(image).rectangle(focus, outline=(147, 51, 234), width=3)
    view["crop_xyxy"] = list(crop)
    view["focus_bbox_xyxy"] = focus
    view["vlm"] = blind_verdict(image.crop(crop), STRICT_REVIEW_PROMPT)
    return view


def resolve_multiframe_verdict(views, peak_frame):
    positive_views = [view for view in views if view["vlm"].get("has_person") is True]
    if len(positive_views) < 2:
        no_person_count = sum(view["vlm"].get("has_person") is False for view in views)
        rejected = not positive_views and no_person_count >= 2
        return {"has_person": False if rejected else None,
                "status": "rejected" if rejected else "pending_person",
                "person_evidence_frames": [view["frame"] for view in positive_views]}
    # Repeated evidence must agree on the visible target category. Proximity does
    # not establish an interaction or identify a particular mapped entity.
    same_target = defaultdict(list)
    for view in positive_views:
        raw = view["vlm"]
        value = raw.get("object_class")
        category = value.strip().lower() if isinstance(value, str) else ""
        if raw.get("interacts_with_object") is True and category not in {"", "null", "none", "unknown"}:
            same_target[category].append(view)
    if len(same_target) == 1 and len(next(iter(same_target.values()))) >= 2:
        category, interaction = next(iter(same_target.items()))
        winner = min(interaction, key=lambda view: abs(view["frame"] - peak_frame))
        return {**winner["vlm"], "status": "visual_interaction", "object_class": category,
                "evidence_frame": winner["frame"],
                "person_evidence_frames": [view["frame"] for view in positive_views],
                "interaction_evidence_frames": [view["frame"] for view in interaction]}
    uncertain = any(view["vlm"].get("interacts_with_object") is not False for view in positive_views)
    winner = min(positive_views, key=lambda view: abs(view["frame"] - peak_frame))
    details = ({"activity_tag": "人物活动待核", "summary_zh": "画面中可见人员，具体物体交互待核。"} if uncertain
               else {key: winner["vlm"].get(key) for key in ("activity_tag", "summary_zh")})
    return {**details, "status": "pending_interaction" if uncertain else "human_activity",
            "has_person": True, "interacts_with_object": False, "object_class": None,
            "evidence_frame": winner["frame"],
            "person_evidence_frames": [view["frame"] for view in positive_views]}


def review_cluster(cluster, dataset, poses, intrinsics, image_area, *, strict=False, frame_size=None):
    first, last = cluster[0], cluster[-1]
    peak = (representative_record(cluster, *frame_size) if frame_size else
            max(cluster, key=lambda record: peak_score(record, image_area)))
    peak_frame, _, _, people = peak
    position, position_source = project_person(peak, intrinsics, poses)
    position_start, start_source = project_person(first, intrinsics, poses)
    position_end, end_source = project_person(last, intrinsics, poses)
    evidence_frames = sorted({first[0], peak_frame, last[0]})
    evidence = [rgb_path(dataset, frame) for frame in evidence_frames]
    image_path = rgb_path(dataset, peak_frame)
    verdict = {}
    if not strict and image_path.is_file():
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        for person in people:
            draw.rectangle([round(value) for value in person["bbox_xyxy"]], outline=(147, 51, 234), width=4)
        verdict = blind_verdict(image, REVIEW_PROMPT)
    elif not strict:
        verdict = {"error": f"Missing RGB frame {workspace_path(image_path)}"}
    candidate = {
        "id": f"ep:{first[0]:06d}-{last[0]:06d}", "frame": peak_frame,
        "frame_start": first[0], "frame_end": last[0], "frame_count": len(cluster),
        "timestamp": first[1], "timestamp_end": last[1], "duration_s": round(last[1] - first[1], 1),
        "position": position, "position_source": position_source, "position_start": position_start, "position_end": position_end,
        "displacement_m": round(math.dist(position_start[:2], position_end[:2]), 2)
        if start_source == end_source == "depth_backprojection" else None,
        "human_count": len(people), "max_people_in_ep": max(len(record[3]) for record in cluster),
        "max_conf": round(float(best_person(peak)["confidence"]), 3), "boxes": people,
        "evidence_frames": evidence_frames, "evidence_paths": [workspace_path(path) for path in evidence if path.is_file()],
        "vlm": verdict,
    }
    # A full-frame model can mistake a hanging bag for a wheeled cart.
    # Check the same person locally before publishing a cart interaction.
    check_cart = (len(people) == 1 and verdict.get("has_person") is True and
                  (verdict.get("object_class") == "cart" or
                   re.search(r"购物车|推车|推着[^，。]{0,8}车", str(verdict.get("summary_zh", "")))))
    if strict or check_cart:
        if strict:
            records = strict_review_records(cluster, peak, image_area)
        else:
            candidate["full_frame_vlm"] = verdict
            records = [peak]
            for other in sorted(cluster, key=lambda r: abs(r[1] - peak[1])):
                if (abs(other[1] - peak[1]) <= 1 and len(other[3]) == 1
                        and all(abs(other[1] - r[1]) >= .25 for r in records)
                        and _iou(people[0]["bbox_xyxy"], other[3][0]["bbox_xyxy"]) >= .25):
                    records.append(other)
                    if len(records) == 3:
                        break
        views = [strict_review_view(record, dataset) for record in records]
        gate = resolve_multiframe_verdict(views, peak_frame)
        if gate.get("status") == "visual_interaction" and not gate.get("summary_zh"):
            gate["summary_zh"] = next(
                (view["vlm"]["summary_zh"] for view in views
                 if view["frame"] in gate["interaction_evidence_frames"] and view["vlm"].get("summary_zh")),
                gate.get("activity_tag"),
            )
        if gate.get("has_person") is True:
            supporting = gate.get("interaction_evidence_frames") or gate["person_evidence_frames"]
            localized = min(
                (record for record in records if record[0] in supporting and record[2] is not None),
                key=lambda record: abs(record[0] - gate["evidence_frame"]),
                default=None,
            )
            if localized is None:
                candidate.update(position=None, position_source="unlocalized", position_frame=None)
            else:
                candidate["position"], candidate["position_source"] = project_person(localized, intrinsics, poses)
                candidate["position_frame"] = localized[0]
        verified_frames = [view["frame"] for view in views if "error" not in view["vlm"]]
        candidate.update(vlm=gate, strict_views=views, evidence_frames=verified_frames,
                         evidence_paths=[workspace_path(rgb_path(dataset, frame)) for frame in verified_frames])
    return candidate


def review(args):
    start = time.monotonic()
    transform = read_transform(args.session_id, args.align_json, args.ledger)
    timestamps, poses, intrinsics, width, height = read_dataset(args.dataset, transform)
    legacy.DATASET_1280 = args.dataset
    legacy.VLM_URL = args.vlm_url
    clusters, counts = cluster_humans(args.humans_log, timestamps, poses, width)
    print(f"Human clusters: {counts}", flush=True)
    candidates = []
    for index, cluster in enumerate(clusters, 1):
        candidate = review_cluster(cluster, args.dataset, poses, intrinsics, width * height,
                                   strict=args.strict_human_events, frame_size=(width, height))
        candidates.append(candidate)
        print(f"Human {index}/{len(clusters)} {candidate['id']}: {candidate['vlm'].get('has_person')}", flush=True)
    counts.update({"visual_passed": sum(c["vlm"].get("has_person") is True for c in candidates),
                   "visual_rejected": sum(c["vlm"].get("has_person") is False for c in candidates),
                   "visual_unverified": sum(not isinstance(c["vlm"].get("has_person"), bool) for c in candidates)})
    result = {"session_id": args.session_id, "dataset": workspace_path(args.dataset), "T_master_from_session": transform.tolist(),
              "humans_log": workspace_path(args.humans_log), "vlm_url": args.vlm_url,
              "elapsed_s": round(time.monotonic() - start, 1), "counts": counts, "candidates": candidates}
    if args.strict_human_events:
        result["review_mode"] = "strict_multiframe"
        counts["pending_interactions"] = sum(row["vlm"]["status"] == "pending_interaction" for row in candidates)
    write_json(args.output / "human-review.json", result)
    return result


def timestamp_window(interval, timestamps):
    if not interval or len(interval) != 2 or any(value is None for value in interval):
        return None
    start, end = interval
    if (start == int(start) and end == int(end) and 0 <= start <= end < len(timestamps)):
        return float(timestamps[int(start)]), float(timestamps[int(end)])
    if timestamps[0] <= start <= end <= timestamps[-1]:
        return float(start), float(end)
    raise ValueError(f"Invalid observation time window {interval}")


def live_objects(ledger, session_id, timestamps):
    windows = defaultdict(list)
    native_entities = {}
    with closing(db_read(ledger)) as connection:
        rows = connection.execute(
            """SELECT entity_id, valid_interval, native_dsg_id FROM entity_observations
            WHERE session_id=? AND valid_interval IS NOT NULL""", (session_id,)).fetchall()
        entities = connection.execute(
            """SELECT entity_id, class_name, mobility, position_m FROM entities
            WHERE status='live' AND entity_kind='object' ORDER BY entity_id""").fetchall()
        latest_session = connection.execute("SELECT session_id FROM sessions ORDER BY seq_no DESC LIMIT 1").fetchone()
        if latest_session is None or latest_session[0] != session_id:
            raise ValueError(f"Associate {session_id} with a ledger snapshot taken at the end of that session")
    for row in rows:
        window = timestamp_window(json.loads(row["valid_interval"]), timestamps)
        if window is not None:
            windows[row["entity_id"]].append(window)
        if row["native_dsg_id"]:
            native_entities[str(row["native_dsg_id"])] = row["entity_id"]
    objects = []
    for row in entities:
        position = json.loads(row["position_m"])
        if position is None:
            continue
        name = row["class_name"]
        objects.append({"entity_id": row["entity_id"], "short_id": row["entity_id"][-8:], "class_name": name,
                        "name_zh": legacy.CLASS_ZH.get(name, name), "mobility": row["mobility"], "position": position,
                        "windows": windows.get(row["entity_id"], [])})
    return objects, native_entities


def nearby_objects(candidate, objects):
    if candidate["position"] is None or candidate["position_source"] == "camera_pose_fallback":
        return []
    start, end = candidate["timestamp"], candidate["timestamp_end"]
    eligible = [obj for obj in objects if math.dist(candidate["position"][:2], obj["position"][:2]) <= 5.5
                and (obj["mobility"] == "immovable" or
                     any(start <= right + 25.0 and left <= end + 25.0 for left, right in obj["windows"]))]
    return legacy.find_nearby_objects(candidate["position"], eligible, max_dist_m=5.5, limit=len(eligible))


def human_event(session_id, candidate, objects):
    evidence_review = candidate.get("evidence_review")
    verdict = evidence_review or candidate["vlm"]
    nearby = nearby_objects(candidate, objects)
    close_meaningful = [obj for obj in nearby if obj["class_name"] != "unclassified" and
                        obj["distance_m"] <= (5.0 if obj["class_name"] in {"car", "bus", "bench", "fire_cabinet"} else 3.5)]
    visible_interaction = verdict.get("interacts_with_object") is True
    strict = "strict_views" in candidate
    legacy_interaction = not strict and evidence_review is None and any(obj in close_meaningful for obj in nearby[:3])
    is_interaction = visible_interaction or legacy_interaction
    # The legacy spatial rule can label an interaction but cannot establish which nearby entity was involved.
    target_class = str(verdict.get("object_class") or "").lower().strip()
    compatible = [obj["entity_id"] for obj in close_meaningful if obj["class_name"] == target_class]
    linked = compatible if visible_interaction and len(compatible) == 1 and (not strict or evidence_review) else []
    activity = str(verdict.get("activity_tag") or "人物活动").strip()[:16]
    default = f"第 {candidate['frame_start']}→{candidate['frame_end']} 帧持续 {candidate['duration_s']} 秒，检出 {candidate['human_count']} 位人员。"
    summary = str(verdict.get("summary_zh") or default).strip()
    summary = re.sub(r"(?:图中|画面中)?(?:的)?[紫橙红绿蓝]?色?(?:检测)?框(?:内|中|里|旁边)?(?:的)?", "", summary).strip("，。 ") or default
    kind = "human_object_interaction" if is_interaction else "human_activity"
    basis = ("agent_original_frame_review" if evidence_review is not None else
             "multiframe_visual" if strict and visible_interaction else
             "image" if visible_interaction else "legacy_proximity" if legacy_interaction else "none")
    metadata = {**candidate, "activity_tag": activity, "nearby_objects": nearby[:3],
                "linked_objects": [obj for obj in close_meaningful if obj["entity_id"] in linked],
                "interaction_basis": basis}
    return normalized_event(session_id, candidate["id"], kind, candidate["position"], summary,
                            candidate["evidence_paths"], candidate["max_conf"], metadata, linked)


def trajectory_events(args, transform, objects, native_entities):
    if args.episodes is None:
        return [], {"trajectory_rows": 0, "other_ledger_episode_rows": 0}
    events = []
    info = Counter(trajectory_rows=0, other_ledger_episode_rows=0, trajectory_outside_human_scope=0,
                   trajectory_review_rejected=0, trajectory_review_unverified=0)
    current_objects = {obj["entity_id"]: obj for obj in objects}
    for line in args.episodes.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        episode = json.loads(line)
        points = episode.get("trajectory") or []
        if not points:
            info["other_ledger_episode_rows"] += 1
            continue
        info["trajectory_rows"] += 1
        entity_id = native_entities.get(str(episode.get("native_node_id")))
        obj = current_objects.get(entity_id, {})
        if obj.get("class_name") not in {"cart", "bicycle", "suitcase"}:
            info["trajectory_outside_human_scope"] += 1
            continue
        start, end = points[0], points[-1]
        paths = [rgb_path(args.dataset, int(point["frame_index"])) for point in (start, end)]
        if not all(path.is_file() for path in paths):
            info["trajectory_review_unverified"] += 1
            continue
        image = Image.new("RGB", (960, 270))
        for i, path in enumerate(paths):
            with Image.open(path) as source:
                image.paste(source.convert("RGB").resize((480, 270)), (480 * i, 0))
        verdict = blind_verdict(image, REVIEW_PROMPT)
        if verdict.get("has_person") is not True or verdict.get("interacts_with_object") is not True:
            status = "unverified" if not isinstance(verdict.get("has_person"), bool) else "rejected"
            info[f"trajectory_review_{status}"] += 1
            continue
        start_position, end_position = [(transform @ np.asarray([*point["position_m"], 1.0]))[:3].tolist() for point in (start, end)]
        details = {"timestamp": start["timestamp"], "timestamp_end": end["timestamp"], "position_end": end_position,
                   "frame_start": start["frame_index"], "frame_end": end["frame_index"], "vlm": verdict,
                   "activity_tag": verdict.get("activity_tag") or "人物交互", "native_dsg_id": episode.get("native_node_id")}
        events.append(normalized_event(args.session_id, f"ledger:{episode['id']}", "human_object_interaction", start_position,
                                       verdict.get("summary_zh") or "人员在园区内与移动物体交互。",
                                       [workspace_path(path) for path in paths], None, details, [entity_id]))
    return events, dict(info)


def evidence_reviews(args, reviewed):
    if args.evidence_reviews is None:
        return {}
    source = read_json(args.evidence_reviews)
    if source["session_id"] != args.session_id or source["dataset"] != reviewed["dataset"]:
        raise ValueError("Original-frame review does not match the session and dataset")
    by_id = {candidate["id"]: candidate for candidate in reviewed["candidates"]}
    corrections = {}
    for correction in source["reviews"]:
        cid = correction["candidate_id"]
        candidate = by_id.get(cid)
        if candidate is None or candidate["frame"] != correction["peak_frame"] or cid in corrections:
            raise ValueError(f"Original-frame review did not match a unique candidate: {cid}")
        frames = correction["evidence_frames"]
        if not frames or any(not candidate["frame_start"] <= frame <= candidate["frame_end"]
                             or not rgb_path(args.dataset, frame).is_file() for frame in frames):
            raise ValueError(f"Invalid original-frame review evidence for {cid}")
        if any(not isinstance(correction[key], bool) for key in ("has_person", "interacts_with_object")):
            raise ValueError(f"Original-frame review must specify boolean verdict fields for {cid}")
        corrected = {**candidate, "evidence_review": {**correction, "reviewer_source": source["reviewer_source"]},
                     "evidence_frames": sorted(set(candidate["evidence_frames"] + frames)),
                     "evidence_paths": list(dict.fromkeys([*(workspace_path(rgb_path(args.dataset, frame)) for frame in frames),
                                                           *candidate["evidence_paths"]]))}
        if "keep_box_indices" in correction:
            corrected["boxes"] = [candidate["boxes"][i] for i in correction["keep_box_indices"]]
            corrected["human_count"] = len(corrected["boxes"])
        corrections[cid] = corrected
    return corrections


def associate(args):
    start = time.monotonic()
    transform = read_transform(args.session_id, None, args.ledger)
    timestamps, _, _, _, _ = read_dataset(args.dataset, transform)
    reviewed = read_json(args.output / "human-review.json")
    if (reviewed["session_id"] != args.session_id or reviewed["T_master_from_session"] != transform.tolist()
            or reviewed["dataset"] != workspace_path(args.dataset)):
        raise ValueError("Human review does not match the ledger session, transform and dataset")
    legacy.VLM_URL = args.vlm_url
    objects, native_entities = live_objects(args.ledger, args.session_id, timestamps)
    corrected = evidence_reviews(args, reviewed)
    final_candidates = [corrected.get(candidate["id"], candidate) for candidate in reviewed["candidates"]]
    events = []
    pending = []
    for candidate in final_candidates:
        verdict = candidate.get("evidence_review") or candidate["vlm"]
        if verdict.get("has_person") is not True:
            continue
        event = human_event(args.session_id, candidate, objects)
        if "strict_views" in candidate and verdict.get("status") == "pending_interaction":
            pending.append(event)
        else:
            events.append(event)
    trajectory, trajectory_counts = trajectory_events(args, transform, objects, native_entities)
    events.extend(trajectory)
    from dynamic_tracker import deduplicate_session_events
    before_dedup = len(events)
    events = deduplicate_session_events(events)
    trajectory_counts["deduplicated_away"] = max(0, before_dedup - len(events))
    result = {key: reviewed[key] for key in ("session_id", "dataset", "T_master_from_session")}
    result.update(ledger=workspace_path(args.ledger), episodes=workspace_path(args.episodes) if args.episodes else None,
                  evidence_reviews=workspace_path(args.evidence_reviews) if args.evidence_reviews else None,
                  counts={**reviewed["counts"], **trajectory_counts, **Counter(event["event_type"] for event in events),
                          "source_frame_reviews_applied": len(corrected),
                          "source_frame_review_recoveries": sum(row["vlm"].get("has_person") is not True and
                                                               row["evidence_review"]["has_person"] for row in corrected.values()),
                          "live_objects": len(objects), "interaction_links": sum(len(event["related_entity_ids"]) for event in events)},
                  elapsed_s=round(time.monotonic() - start, 1), events=events)
    if reviewed.get("review_mode") == "strict_multiframe":
        result["review_mode"] = reviewed["review_mode"]
        result["pending_human_event_candidates"] = pending
    write_json(args.output / "human-events.json", result)
    return result
