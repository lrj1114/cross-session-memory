"""Recompute the reviewed entrance sign locations from recorded RGB-D frames."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from memory_inputs import Dataset, alignment, read_json  # noqa: E402


# Boxes and panel samples are measured on the original 1280 × 720 frames.
ANNOTATIONS = {
    "20260813_152548": {
        "thumbnail": {"frame": 403, "bbox": [32, 395, 335, 691]},
        "members": {
            "near": [
                (403, [205, 491, 324, 677], (245, 539)),
                (410, [212, 451, 342, 680], (269, 515)),
                (9296, [987, 366, 1071, 492], (1038, 396)),
            ],
            "middle": [
                (403, [113, 438, 199, 568], (148, 474)),
                (410, [165, 363, 250, 504], (209, 405)),
                (9274, [823, 334, 863, 399], (837, 354)),
            ],
            "far": [
                (403, [39, 403, 106, 493], (64, 431)),
                (410, [124, 319, 189, 404], (154, 350)),
                (9312, [975, 376, 1019, 445], (993, 425)),
            ],
        },
        "aliases": {
            "near": ["7998392938210000934", "7998392938210000935"],
            "middle": [],
            "far": [],
        },
        "ambiguous_native_group_captions": ["7998392938210001913"],
        "door": {
            "entity_id": "entity:20260813_152548:dsg:5692549928996306949",
            "views": [
                (202, [27, 11, 270, 714], (207, 338)),
                (188, [392, 10, 510, 709], (491, 326)),
            ],
        },
    },
    "20260827_151638": {
        "thumbnail": {"frame": 310, "bbox": [42, 264, 411, 545]},
        "members": {
            "near": [
                (310, [301, 382, 398, 533], (345, 426)),
                (308, [278, 390, 384, 535], (341, 433)),
                (5320, [1052, 326, 1104, 400], (1085, 345)),
            ],
            "middle": [
                (310, [156, 323, 250, 441], (197, 362)),
                (308, [134, 339, 226, 456], (179, 373)),
                (5320, [1089, 315, 1132, 375], (1113, 339)),
            ],
            "far": [
                (310, [50, 272, 121, 362], (79, 306)),
                (311, [20, 262, 96, 353], (50, 296)),
                (5330, [1134, 304, 1167, 369], (1152, 346)),
            ],
        },
        "aliases": {
            "near": ["5692549928996306947", "7998392938210000940"],
            "middle": ["7998392938210000941"],
            "far": [],
        },
        "ambiguous_native_group_captions": ["7998392938210001502"],
    },
}


def measurement(dataset, depth_by_frame, frame, box, pixel):
    x, y = pixel
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x < x1 <= dataset.width and 0 <= y0 < y < y1 <= dataset.height):
        raise ValueError(f"Invalid frame annotation at {frame}: {box}, {pixel}")
    if frame not in depth_by_frame:
        if not dataset.rgb(frame).is_file():
            raise ValueError(f"No RGB evidence frame: {dataset.rgb(frame)}")
        depth_by_frame[frame] = np.load(dataset.root / "depth" / f"{frame:06d}.npy", allow_pickle=False)
    patch = depth_by_frame[frame][y - 2:y + 3, x - 2:x + 3]
    valid = patch[np.isfinite(patch) & (patch > 0.2)]
    if len(valid) < 12:
        raise ValueError(f"Insufficient depth support at frame {frame}: {pixel}")
    depth_m = float(np.median(valid))
    point_camera = np.linalg.solve(dataset.k, [x, y, 1]) * depth_m
    point_world = dataset.poses[frame, :3, :3] @ point_camera + dataset.poses[frame, :3, 3]
    return {
        "frame": frame, "bbox": box, "anchor_pixel": list(pixel),
        "depth_m": round(depth_m, 4), "valid_depth_pixels": len(valid),
        "sample_position_m": point_world.round(4).tolist(),
    }


def locate(dataset, depth_by_frame, views):
    observations = [measurement(dataset, depth_by_frame, *view) for view in views]
    position = np.median([observation["sample_position_m"] for observation in observations], axis=0)
    origins = [dataset.origins[observation["frame"]] for observation in observations]
    baseline_m = max(np.linalg.norm(point - other) for point in origins for other in origins)
    if baseline_m < 0.30:
        raise ValueError(f"Evidence baseline is too small: {baseline_m:.3f} m")
    u, v, z = dataset.project(position)
    for observation in observations:
        frame = observation["frame"]
        projection = np.array([u[frame], v[frame]])
        difference = np.linalg.norm(projection - observation["anchor_pixel"])
        depth_difference = abs(z[frame] - observation["depth_m"])
        x0, y0, x1, y1 = observation["bbox"]
        tolerance = max(16, 0.32 * np.hypot(x1 - x0, y1 - y0))
        if not (
            x0 - 4 <= u[frame] <= x1 + 4 and y0 - 4 <= v[frame] <= y1 + 4
            and difference <= tolerance and depth_difference <= 0.40
        ):
            raise ValueError(
                f"Reprojection check failed at frame {frame}: {projection.round(1)}, "
                f"{difference:.1f} px, {depth_difference:.2f} m"
            )
        observation["projected_pixel"] = projection.round(2).tolist()
        observation["reprojection_px"] = round(float(difference), 2)
        observation["depth_error_m"] = round(float(depth_difference), 4)
    return {
        "position_m": position.round(4).tolist(),
        "frame": observations[0]["frame"],
        "bbox": observations[0]["bbox"],
        "baseline_m": round(float(baseline_m), 3),
        "observations": observations,
    }


def recorded_views(observations):
    return [(row["frame"], row["bbox"], row["anchor_pixel"]) for row in observations]


def build_evidence(annotations=ANNOTATIONS, *, site_id="entrance-a-frame", name_zh="入口 A 字停车标牌组"):
    configs = read_json(HERE.parent / "session_inputs.json")["sessions"]
    by_id = {config["session_id"]: config for config in configs}
    sessions = {}
    for session_id, annotation in annotations.items():
        config = by_id[session_id]
        dataset = Dataset(config, alignment(config, configs[0])[0])
        depth_by_frame = {}
        panels = annotation["members"]
        if isinstance(panels, list):
            panels = {member["member_key"]: recorded_views(member["observations"]) for member in panels}
        members = [
            {"member_key": name, **locate(dataset, depth_by_frame, views)}
            for name, views in panels.items()
        ]
        points = np.asarray([member["position_m"][:2] for member in members])
        separation = np.linalg.norm(np.diff(points, axis=0), axis=1)
        axis = points[-1] - points[0]
        residual = abs(np.linalg.det(np.stack([axis, points[1] - points[0]]))) / np.linalg.norm(axis)
        if min(separation) < 0.5 or residual > 0.25:
            raise ValueError(f"Invalid entrance row geometry for {session_id}")
        thumbnail = annotation["thumbnail"]
        left, top, right, bottom = thumbnail["bbox"]
        for member in members:
            x0, y0, x1, y1 = member["bbox"]
            if not (member["frame"] == thumbnail["frame"] and left <= x0 < x1 <= right and top <= y0 < y1 <= bottom):
                raise ValueError(f"Group thumbnail omits a member in {session_id}")
        session = {
            "thumbnail": thumbnail, "members": members, "aliases": annotation["aliases"],
            "ambiguous_native_group_captions": annotation.get("ambiguous_native_group_captions", []),
            "adjacent_member_distance_m": separation.round(3).tolist(),
            "middle_to_row_m": round(float(residual), 3),
        }
        if annotation.get("superseded_groups"):
            session["superseded_groups"] = annotation["superseded_groups"]
        if "door" in annotation:
            door = annotation["door"]
            views = door["views"] if "views" in door else recorded_views(door["observations"])
            session["door"] = {
                "entity_id": door["entity_id"], "position_reference": "opaque_door_frame",
                **locate(dataset, depth_by_frame, views),
            }
        sessions[session_id] = session
    return {
        "version": 1, "site_id": site_id, "name_zh": name_zh,
        "class_name": "temporary_sign", "mobility": "movable", "coordinate_frame": "map_v1",
        "position_reference": "median_of_reviewed_panel_rgbd_samples", "sessions": sessions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, help="Reviewed frame boxes and sample pixels in JSON")
    parser.add_argument("--output", type=Path, default=HERE / "entrance-a-frame.json")
    args = parser.parse_args()
    if args.annotations:
        source = read_json(args.annotations)
        document = build_evidence(source["sessions"], site_id=source["site_id"], name_zh=source["name_zh"])
    else:
        document = build_evidence()
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
