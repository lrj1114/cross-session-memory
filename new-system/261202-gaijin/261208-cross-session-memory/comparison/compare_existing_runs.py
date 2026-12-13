#!/usr/bin/env python3
"""Read the frozen local runs and assemble reproducible comparison evidence."""

import argparse
import base64
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFont


OUT = Path(__file__).resolve().parent
LEGACY = OUT.parents[1]
REPO = LEGACY.parents[1]
VERIFY = LEGACY / "verification"
DATASETS = (
    REPO / "new-system/261130/dataset-1280x720",
    REPO / "daaam-runtime/multi-session-20261031/datasets/20260827_151638",
)
BUS_PROMPT = (
    "Each row shows an earlier view on the left (yellow projected location) and a later view on the right (green detection). "
    "Use road edges, signs, and background to compare the actual marked location. Ignore vehicles elsewhere in the scene. "
    "What is inside the green box? Is the corresponding yellow location free of that kind of object in both earlier views, "
    "or is it blocked by a closer vehicle or too uncertain? Treat the two later views as views of the same possible target "
    "only if supported by the pixels. Return JSON with same_place, box_is_target_bus, both_history_views_clear, "
    "empty_of_bus_before, same_target_in_later_views, confidence (high/medium/low), and reason. Use null if uncertain."
)
DEPARTURE_PROMPT = (
    "Compare two earlier views on the left with two later views on the right. Orange marks the earlier target on the left "
    "and a projection of its previous 3D location on the right. Cyan marks a possible nearby vehicle. An image overlap "
    "may be a different object at a different depth. Compare the curb, lamp, building and metal cabinet. Use only what "
    "the photos support. Return JSON with same_place, original_vehicle_visible_in_later_views, cyan_vehicle_is_same_as_original, "
    "old_ground_location_unobstructed_in_both, exact_old_location_empty, confidence (high/medium/low), reason. "
    "Use null for fields whose location or identity cannot be established visually."
)
IDENTITY_PROMPT = (
    "The orange box in each left panel identifies the same reference vehicle. Search both unmarked right panels for "
    "that one specific physical vehicle. Compare its visible front grille, lamp assembly, body and registration; do "
    "not count a different nearby vehicle. Return JSON with reference_vehicle_visible_in_right_panels (boolean or null), "
    "confidence (high/medium/low), and visual_evidence. If true, state its location and the specific matching features. "
    "Use null if the images prevent deciding."
)
REPLACEMENT_PROMPT = (
    "Each row shows the earlier view on the left and the later view on the right. Compare the marked vehicles and the "
    "specific parking bays under them. In layouts with adjacent spaces, use curbs, road markings and building landmarks to "
    "distinguish the exact space from the next one. Return JSON with same_place, same_specific_parking_bay, same_vehicle, "
    "prior_vehicle_elsewhere_visible_in_later_views, confidence (high/medium/low), reason. Use null for uncertain fields."
)
sys.path.insert(0, str(LEGACY))
from change_visibility import clear_location_frames


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_ledger(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        rows = db.execute("SELECT payload FROM memory_records WHERE kind='state' ORDER BY subject")
        objects = [json.loads(row[0]) for row in rows]
        counts = dict(db.execute("SELECT kind, count(*) FROM memory_records GROUP BY kind"))
    return objects, counts


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def asset(dataset, kind, frame):
    suffix = {"rgb": "png", "depth": "npy"}[kind]
    return dataset / kind / f"{frame:06d}.{suffix}"


def window_stats(dataset, frame, position, poses, camera):
    rotation, origin = poses[frame, :3, :3], poses[frame, :3, 3]
    x, y, z = rotation.T @ (position - origin)
    if z <= 0:
        return {"frame": frame, "z_m": round(float(z), 3)}
    u = round(camera[0, 0] * x / z + camera[0, 2])
    v = round(camera[1, 1] * y / z + camera[1, 2])
    radius = max(5, round(camera[0, 0] * 0.50 / z))
    depth = np.load(asset(dataset, "depth", frame), mmap_mode="r")
    result = {"frame": frame, "pixel": [u, v], "z_m": round(float(z), 3), "radius_px": radius}
    if not (radius <= u < depth.shape[1] - radius and radius <= v < depth.shape[0] - radius):
        return result
    patch = depth[v - radius:v + radius + 1, u - radius:u + radius + 1]
    valid = np.isfinite(patch) & (patch > 0.4)
    result["valid_ratio"] = round(float(valid.mean()), 4)
    if valid.any():
        result["closer_ratio"] = round(float((patch[valid] < z - 0.60).mean()), 4)
    return result


def contact_sheet(rows, path):
    width, height = 640, 360
    sheet = Image.new("RGB", (width * 2, height * len(rows)), (0, 0, 0))
    font = ImageFont.load_default(size=19)
    for row_no, panels in enumerate(rows):
        for column, (period, frame, note, marks) in enumerate(panels):
            with Image.open(asset(DATASETS[period - 1], "rgb", frame)) as source:
                image = source.convert("RGB")
            paint = ImageDraw.Draw(image)
            for box, color in marks:
                paint.rectangle(box, outline=color, width=5)
            image = image.resize((width, height), Image.Resampling.LANCZOS)
            paint = ImageDraw.Draw(image)
            label = f"08-{13 if period == 1 else 27}   f={frame}   {note}"
            paint.rectangle((0, height - 29, width, height), fill="#152338")
            paint.text((9, height - 27), label, fill="white", font=font)
            sheet.paste(image, (column * width, row_no * height))
    sheet.save(path, quality=89, optimize=True)


def box_observation(period, frame, box, poses, camera):
    dataset = DATASETS[period - 1]
    x0, y0, x1, y1 = box
    u, v = (x0 + x1) // 2, (y0 + y1) // 2
    rx, ry = (x1 - x0) // 4, (y1 - y0) // 4
    depth = np.load(asset(dataset, "depth", frame), mmap_mode="r")
    patch = depth[v - ry:v + ry, u - rx:u + rx]
    valid = np.isfinite(patch) & (patch > 0.4) & (patch < 14.5)
    center_depth = float(np.median(patch[valid]))
    point = poses[frame] @ np.append(np.linalg.solve(camera, np.array([u, v, 1])) * center_depth, 1)
    return {
        "period": period,
        "frame": frame,
        "bbox_2d": box,
        "source_frame_path": str(asset(dataset, "rgb", frame).relative_to(REPO)),
        "depth_path": str(asset(dataset, "depth", frame).relative_to(REPO)),
        "center_depth_m": round(center_depth, 3),
        "position_m": point[:3].round(4).tolist(),
    }


def model_review(stem, panels, endpoint, prompt):
    name = "Qwen2.5-VL-7B-Instruct-Q4_K_M"
    target = OUT / f"{stem}-model-input.jpg"
    contact_sheet(panels, target)
    request = urllib.request.Request(endpoint, method="POST", headers={"Content-Type": "application/json"}, data=json.dumps({
        "model": name,
        "temperature": 0,
        "max_tokens": 320,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(target.read_bytes()).decode()}},
        ]}],
    }).encode())
    with urllib.request.urlopen(request, timeout=90) as response:
        result = json.load(response)
    record = {"request_model": name, "endpoint": endpoint, "prompt": prompt, "input_sha256": sha256(target), "response": result}
    (OUT / f"{stem}-model-review.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def review_vehicle_models(endpoint, followup, correction):
    orange, cyan = "#ffad42", "#28feb4"
    before_targets = [[752, 199, 1014, 405], [787, 202, 1116, 453]]
    possible_after = [[1024, 173, 1242, 332], [1013, 171, 1257, 337]]
    panels = []
    for earlier, target, window, neighbor in zip((5558, 5568), before_targets,
                                                followup["307129"]["old_position_depth_windows"], possible_after):
        u, v = window["pixel"]
        r = window["radius_px"]
        panels.append(((1, earlier, "Prior vehicle", [(target, orange)]), (2, window["frame"], "Projected location and nearby vehicle",
                       [(neighbor, cyan), ((u - r, v - r, u + r, v + r), orange)])))
    model_review("307129", panels, endpoint, DEPARTURE_PROMPT)
    identity_panels = [(left, (*right[:2], "Later view", [])) for left, right in panels]
    model_review("307129-identity", identity_panels, endpoint, IDENTITY_PROMPT)

    panels = [((1, 1540, "Earlier view", [((819, 225, 1279, 447), orange)]),
               (2, 1559, "Later native observation", [((741, 180, 977, 355), orange)])),
              ((1, 1554, "Earlier view", [((740, 196, 1279, 475), orange)]),
               (2, 1604, "Later native observation", [((666, 145, 1180, 455), orange)]))]
    model_review("306986", panels, endpoint, REPLACEMENT_PROMPT)

    panels = [((1, correction["frames"][0], "Earlier view", [(correction["boxes_before"][1], orange)]),
               (2, correction["frames"][1], "Later view", [(correction["boxes_after"][1], orange)]))]
    model_review("307028-near", panels, endpoint, REPLACEMENT_PROMPT)


def followup_vehicle_evidence(poses, cameras, corrections, previous, current):
    green, yellow = "#28feb4", "#ffcf46"
    near = corrections["event:xsession:0813-0827:307028"]
    suv_before = (1, 7344, [711, 173, 1049, 454])
    suv_later = [(2, 3120, [743, 207, 1049, 435]), (2, 3130, [766, 210, 1134, 489])]
    silver_before = (1, 2665, [859, 226, 1154, 458])
    silver_later = (2, 1130, [1013, 171, 1257, 337])
    dark_before = (1, 5568, [787, 202, 1116, 453])
    contact_sheet([
        ((*suv_before[:2], "Previous target with rear spare tire", [(suv_before[2], green)]),
         (2, 3040, "Automatic comparison, gold sedan in foreground", [((696, 224, 1277, 516), yellow)])),
        ((2, 3090, "Adjacent dark SUV in the same sequence", []),
         (*suv_later[0][:2], "Dark SUV rear geometry and registration match", [(suv_later[0][2], green)])),
    ], OUT / "307186-adjacent-suv.jpg")
    contact_sheet([
        ((*dark_before[:2], "Previous dark vehicle", [(dark_before[2], green)]),
         (*silver_later[:2], "Silver MPV beyond the projected point", [(silver_later[2], yellow)])),
        ((*silver_before[:2], "Earlier silver MPV in another road segment", [(silver_before[2], yellow)]),
         (2, 1120, "Later silver MPV, same registration", [((1024, 173, 1242, 332), yellow)])),
    ], OUT / "307129-307026-vehicle-identity.jpg")

    def observation(panel):
        period, frame, box = panel
        return box_observation(period, frame, box, poses[period - 1], cameras[period - 1])

    old_dark, new_silver = previous['5692549928996307129'], current['5692549928996306971']
    return {
        "306986": {
            "historical_entity_id": "entity:20260813_152548:dsg:5692549928996306986",
            "current_entity_id": "entity:20260827_151638:dsg:5692549928996306985",
            "finding": "different_vehicles_in_same_end_bay",
            "evidence": [observation(panel) for panel in ((1, 1554, [740, 196, 1279, 475]),
                                                           (2, 1559, [741, 180, 977, 355]), (2, 1604, [666, 145, 1180, 455]))],
            "dsg_center_distance_xy_m": round(float(np.linalg.norm((previous['5692549928996306986'] - current['5692549928996306985'])[:2])), 3),
            "note_zh": "两期目标都处于入口方向最后一格车位。第二期银色旅行车的白色车顶行李箱在原生 f1559 和 f1604 及重检 f1615 均可识别。另一侧相邻灰色 SUV 的车标、车尾与号牌和历史深色车不同。",
        },
        "307186": {
            "historical_entity_id": "entity:20260813_152548:dsg:5692549928996307186",
            "finding": "same_vehicle_seen_nearby_outside_automatic_gate",
            "evidence": [observation(panel) for panel in (suv_before, *suv_later)],
            "note_zh": "尾部备胎、车身细节与号牌一致。金色轿车与同一辆深色 SUV 同时出现在第 2 期帧中。",
        },
        "307028_near_pair": {
            "historical_entity_id": "entity:20260813_152548:dsg:5692549928996307028",
            "finding": "visually_confirmed_near_slot_replaced",
            "evidence": [observation((1, near["frames"][0], near["boxes_before"][1])),
                         observation((2, near["frames"][1], near["boxes_after"][1]))],
            "note_zh": "人工修正的近框。旧白色轿车换成红色大众，红车未进入第 2 期全量快照。",
        },
        "307129": {
            "historical_entity_id": "entity:20260813_152548:dsg:5692549928996307129",
            "nearby_current_entity_id": "entity:20260827_151638:dsg:5692549928996306971",
            "finding": "original_target_absent_from_local_position_nearby_vehicle_has_independent_identity",
            "evidence": [observation(dark_before), observation(silver_later)],
            "historical_position_m": old_dark.tolist(),
            "nearby_current_position_m": new_silver.tolist(),
            "old_position_depth_windows": [window_stats(DATASETS[1], f, old_dark, poses[1], cameras[1]) for f in (1120, 1130)],
            "note_zh": "旧车位投影窗口无遮挡。银色 MPV 的中心在同一段路缘更远处，且与原来的深色车辆有不同头灯和号牌。",
        },
        "307026": {
            "historical_entity_id": "entity:20260813_152548:dsg:5692549928996307026",
            "current_entity_id": "entity:20260827_151638:dsg:5692549928996306971",
            "finding": "same_vehicle_seen_elsewhere_outside_automatic_gate",
            "evidence": [observation(silver_before), observation(silver_later)],
            "dsg_center_distance_xy_m": round(float(np.linalg.norm((previous['5692549928996307026'] - new_silver)[:2])), 3),
            "note_zh": "两期车标、车体、颜色和车牌一致。第 2 期该银色 MPV 在另一段园区道路。",
        },
    }


def summarize_light(folder):
    cross = read_json(VERIFY / folder / "cross-session-changes-0813-vs-0827.json")
    incremental = read_json(VERIFY / folder / "phase2-0827-incremental.json")
    return {
        "cross_generated_at": cross["generated_at"],
        "incremental_generated_at": incremental["generated_at"],
        "cross_counts": cross["stats"],
        "incremental_counts": incremental["counts"],
        "cross_events": cross["events"],
        "appeared_events": incremental["appeared_events"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bus-model-endpoint", help="Optionally recheck the exact bus comparison with a local multimodal endpoint")
    parser.add_argument("--vehicle-model-endpoint", help="Optionally recheck precise vehicle evidence with a local multimodal endpoint")
    args = parser.parse_args()
    snapshots = [VERIFY / f"phase{n}-gdino-sam2/memory.sqlite3" for n in (1, 2)]
    (earlier, count1), (later, count2) = map(read_ledger, snapshots)
    align_path = VERIFY / "phase1-gdino-sam2/align-0827-to-0813.json"
    align = read_json(align_path)
    transform = np.array(align["T_target_from_source"])
    xyz2 = np.array([item["position_m"] for item in later])
    xyz2 = xyz2 @ transform[:3, :3].T + transform[:3, 3]
    xyz1 = np.array([item["position_m"] for item in earlier])
    distances = np.linalg.norm(xyz2[:, None, :2] - xyz1[None, :, :2], axis=-1)
    nearest = distances.argmin(axis=1)
    within = distances.min(axis=1) <= 2.5
    categories_match = np.array([a["class_name"] == earlier[j]["class_name"] for a, j in zip(later, nearest)])
    light = {folder: summarize_light(folder) for folder in ("phase1-gdino-sam2", "recheck-20261207")}
    bus_index = next(i for i, item in enumerate(later) if item["class_name"] == "bus")
    bus = later[bus_index]
    bus_pos = xyz2[bus_index]
    bus_frames = sorted({hit["frame_index"] for native in bus["native_objects"] for hit in native["history_matches"]})
    p1_poses, p2_poses = (np.loadtxt(ds / "pose/poses.txt").reshape(-1, 4, 4) for ds in DATASETS)
    p1_camera, p2_camera = (np.array(read_json(ds / "camera_info.json")["intrinsics"]) for ds in DATASETS)
    bus_events = []
    bus_panels = []
    bus_model_panels = []
    for event in light["phase1-gdino-sam2"]["appeared_events"]:
        if event["class_name"] != "bus":
            continue
        frame_after = event["frame_after"]
        pos = np.array(event["position"])
        windows = [window_stats(DATASETS[0], i, bus_pos, p1_poses, p1_camera) for i in event["clear_frames_before"]]
        bus_events.append({
            "event_id": event["id"],
            "frame_inside_dsg_observations": frame_after in bus_frames,
            "distance_to_dsg_xy_m": round(float(np.linalg.norm(pos[:2] - bus_pos[:2])), 3),
            "old_position_clear_frames": clear_location_frames(DATASETS[0], event["frame_before"], pos, p1_poses, p1_camera),
            "full_snapshot_position_clear_frames": clear_location_frames(DATASETS[0], event["frame_before"], bus_pos, p1_poses, p1_camera),
            "historical_depth_at_snapshot_position": windows,
        })
        window = windows[1] if frame_after == 3600 else windows[0]
        u, v = window["pixel"]
        r = window["radius_px"]
        window_marks = [((u - r, v - r, u + r, v + r), "#ffcf46")]
        detection_marks = [(box, "#28feb4") for box in event["boxes_after"]]
        bus_panels.append(((1, window["frame"], "Full-snapshot projection", window_marks), (2, frame_after,
                           "Lightweight detection", detection_marks)))
        if frame_after in (3570, 3600):
            bus_model_panels.append(((1, window["frame"], "Earlier", window_marks), (2, frame_after, "Later", detection_marks)))
    bus_panels.append(((2, bus_frames[0], "First full-snapshot observation", []),
                       (2, bus_frames[-1], "Last full-snapshot observation", [])))
    contact_sheet(bus_panels, OUT / "bus-comparison.jpg")

    correction_path = VERIFY / "review-corrections-0813-0827.json"
    corrections = read_json(correction_path)["events"]
    followup = followup_vehicle_evidence((p1_poses, transform @ p2_poses), (p1_camera, p2_camera), corrections,
                                        {o["subject"].split(":")[-1]: pos for o, pos in zip(earlier, xyz1)},
                                        {o["subject"].split(":")[-1]: pos for o, pos in zip(later, xyz2)})
    (OUT / "additional-vehicle-review.json").write_text(json.dumps(followup, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    vehicle_panels = []
    for event in light["recheck-20261207"]["cross_events"]:
        evidence = corrections.get(event["id"], event)
        colors = ("#28feb4", "#ffcf46")
        vehicle_panels.append(tuple(
            (period, event[f"frame_{side}"], f"{event['short_id']} {event['status']}",
             list(zip(evidence[f"boxes_{side}"], colors)))
            for period, side in ((1, "before"), (2, "after"))
        ))
    contact_sheet(vehicle_panels, OUT / "vehicle-comparison.jpg")

    timings_path = LEGACY / "phase2-gdino-sam2-5989/telemetry/gpu_summary_mapping.json"
    fingerprints = snapshots + [align_path, correction_path, timings_path, *(
        VERIFY / folder / filename for folder in light for filename in
        ("cross-session-changes-0813-vs-0827.json", "phase2-0827-incremental.json")
    )]
    outcome = {
        "ledger_counts": [count1, count2],
        "class_counts": [Counter(x["class_name"] for x in rows) for rows in (earlier, later)],
        "mobility_counts": [Counter(x["mobility"] for x in rows) for rows in (earlier, later)],
        "mapping_wall_seconds": read_json(timings_path)["duration_s"],
        "alignment": align,
        "nearest_at_2_5_m": dict(zip(("near", "same_class", "different_class", "unique_phase1_neighbors"), map(int, (
            within.sum(), (within & categories_match).sum(), (within & ~categories_match).sum(), len(set(nearest[within]))
        )))),
        "bus": {"id": bus["subject"], "local_position_m": bus["position_m"], "master_position_m": bus_pos.tolist(),
                "source_ids": bus["source_ids"], "native_observation_frames": bus_frames, "light_candidates": bus_events},
        "light_runs": light,
        "inputs_sha256": {str(p.relative_to(REPO)): sha256(p) for p in fingerprints},
    }
    (OUT / "existing-run-comparison.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.bus_model_endpoint:
        model_review("bus", bus_model_panels, args.bus_model_endpoint, BUS_PROMPT)
    if args.vehicle_model_endpoint:
        review_vehicle_models(args.vehicle_model_endpoint, followup, corrections["event:xsession:0813-0827:307028"])


if __name__ == "__main__":
    main()
