"""Publish the reviewed safety-view selection and lazy node details for the first map."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from hashlib import sha256
from pathlib import Path
import base64
import io
import json
import tempfile

import numpy as np
from PIL import Image


SESSION = "20260813_152548"
SAFETY_LIMIT = 100
OBJECT_CATALOG = Path(__file__).with_name("first-session-safety-objects.json")


def _write_json(path, data):
    """Keep a page open during an export without exposing partially written JSON."""
    temporary = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temp_path = Path(temporary.name)
    try:
        with temporary as output:
            json.dump(data, output, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        temp_path.chmod(0o644)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def _frame_index(timestamps, timestamp):
    """Match the timestamp; historical tracker IDs are not export frame indexes."""
    right = bisect_left(timestamps, timestamp)
    candidates = [i for i in (right - 1, right) if 0 <= i < len(timestamps)]
    if not candidates:
        return None
    index = min(candidates, key=lambda i: abs(timestamps[i] - timestamp))
    return index if abs(timestamps[index] - timestamp) <= 1e-5 else None


def _observations(attributes, timestamps):
    history = attributes.get("metadata", {}).get("temporal_history", {})
    return [
        {"frame": _frame_index(timestamps, timestamp), "native_frame_id": native_id, "timestamp": timestamp}
        for native_id, timestamp in zip(history.get("frame_ids", []), history.get("timestamps", []))
    ]


def _nanoseconds(value):
    # Spark-DSG stores the native timestamps as exact integers, often in arrays.
    return [str(stamp) for stamp in value] if isinstance(value, list) else (str(value) if value is not None else None)


def _details(node, timestamps, dsg_path):
    a = node["attributes"]
    box = a.get("bounding_box", {})
    mesh = a.get("mesh", {})
    feature = a.get("semantic_feature") or {}
    meta = a.get("metadata") or {}
    return {
        "node_id": str(node["id"]),
        "layer": node["layer"],
        "partition": node["partition"],
        "native_type": a.get("type"),
        "semantic_label": a.get("semantic_label"),
        "position": a.get("position"),
        "bounding_box": {
            "type": box.get("type"),
            "center": box.get("world_P_center"),
            "dimensions": box.get("dimensions"),
            "orientation": box.get("world_R_center"),
        },
        "orientation": a.get("world_R_object"),
        "mesh": {
            "vertices": len(mesh.get("points", [])),
            "faces": len(mesh.get("faces", [])),
            "colored": bool(mesh.get("colors")),
            "coordinate_frame": "三维包围框中心为局部原点",
        },
        "first_observed_ns": _nanoseconds(a.get("first_observed_ns")),
        "last_observed_ns": _nanoseconds(a.get("last_observed_ns")),
        "last_update_time_ns": _nanoseconds(a.get("last_update_time_ns")),
        "observations": _observations(a, timestamps),
        "trajectory": {
            "positions": len(a.get("trajectory_positions", [])),
            "timestamps": len(a.get("trajectory_timestamps", [])),
            "dynamic_points": len(a.get("dynamic_object_points", [])),
        },
        "states": {key: a.get(key) for key in ("is_active", "is_predicted", "registered")},
        "semantic_feature_shape": [feature.get("rows"), feature.get("cols")] if feature else None,
        "metadata_keys": list(meta),
        "source": str(dsg_path),
        "native_attribute_names": list(a),
    }


def _world_mesh_points(attributes):
    # Khronos stores the extracted mesh relative to the bounding-box center.
    center = np.asarray(attributes.get("bounding_box", {}).get("world_P_center"), dtype=float)
    points = np.asarray(attributes.get("mesh", {}).get("points", []), dtype=float)
    if center.shape != (3,) or points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(center).all():
        return np.empty((0, 3))
    points = np.unique(points[np.isfinite(points).all(axis=1)], axis=0)
    indices = np.linspace(0, len(points) - 1, min(len(points), 1200), dtype=int)
    return points[indices] + center


def _depth_supported_crop(points, pose, camera, depth_path):
    """Return a crop around mesh vertices supported by the recorded depth image."""
    if len(points) < 8 or not depth_path.is_file():
        return None
    camera_points = (points - pose[:3, 3]) @ pose[:3, :3]
    in_front = (camera_points[:, 2] > .25) & (camera_points[:, 2] <= 8)
    camera_points = camera_points[in_front]
    if not len(camera_points):
        return None
    projected = camera_points @ camera.T
    pixels = np.rint(projected[:, :2] / projected[:, 2, None]).astype(int)
    depth = np.load(depth_path, allow_pickle=False, mmap_mode="r")
    height, width = depth.shape
    in_frame = (pixels[:, 0] >= 1) & (pixels[:, 0] < width - 1) & (pixels[:, 1] >= 1) & (pixels[:, 1] < height - 1)
    pixels, z = pixels[in_frame], camera_points[in_frame, 2]
    if len(pixels) < .55 * len(points):
        return None
    measured = depth[pixels[:, 1], pixels[:, 0]]
    supported = np.isfinite(measured) & (measured > .25) & (abs(measured - z) <= np.clip(.045 * z, .15, .32))
    if supported.sum() < max(8, .30 * len(points)):
        return None
    lo, hi = np.percentile(pixels[supported], [4, 96], axis=0)
    extent = hi - lo
    if np.min(extent) < 4 or np.prod(extent) < 40:
        return None
    padding = np.clip(extent * .16, 5, 18)
    lo = np.maximum(np.floor(lo - padding).astype(int), 0)
    hi = np.minimum(np.ceil(hi + padding).astype(int), [width, height])
    score = np.prod(extent) * np.sqrt(supported.sum() / len(points))
    return score, [*lo.tolist(), *hi.tolist()]


def _representative_frame(attributes, details, dataset, poses, camera, reviewed_frame=None):
    # Consider frames with an actual RGB source before picking the context fallback.
    frames = sorted({o["frame"] for o in details["observations"] if o["frame"] is not None
                     and (dataset / "rgb" / f'{o["frame"]:06d}.png').is_file()})
    if not frames:
        return None
    has_review = reviewed_frame in frames
    indexes = np.linspace(0, len(frames) - 1, min(len(frames), 18), dtype=int)
    candidates = [reviewed_frame] if has_review else [frames[i] for i in indexes]
    points = _world_mesh_points(attributes)
    best = None
    for frame in candidates:
        depth_path = dataset / "depth" / f"{frame:06d}.npy"
        crop = _depth_supported_crop(points, poses[frame], camera, depth_path)
        if crop and (best is None or crop[0] > best[0]):
            best = (crop[0], frame, crop[1])
    if best:
        return best[1], best[2]
    return (reviewed_frame if has_review else frames[len(frames) // 2]), None


def _image_url(image, *, quality=82):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _thumbnail(image, box):
    if box is not None:
        xmin, ymin, xmax, ymax = box
        if not (0 <= xmin < xmax <= image.width and 0 <= ymin < ymax <= image.height):
            raise ValueError(f"Thumbnail box lies outside its source frame: {box}")
        image = image.crop(box)
    else:
        image = image.copy()
    image.thumbnail((160, 160), Image.Resampling.LANCZOS)
    return _image_url(image)


def _publish_frame(path, image, frame, timestamp):
    if path.is_file():
        return
    _write_json(path, {
        "session_id": SESSION,
        "frame": frame,
        "timestamp": timestamp,
        "image": _image_url(image),
        "width": image.width,
        "height": image.height,
        "image_is_unannotated_rgb": True,
    })


def _add_thumbnail(row, entry, attributes, details, dataset, poses, camera, timestamps, guide_dir, asset_prefix):
    review_box, review_frame = entry.get("review_box"), entry.get("review_frame")
    if review_box is None and row.get("crop") and row.get("box") and row.get("frame_url"):
        frame_path = guide_dir / row["frame_url"]
        if not frame_path.is_file():
            frame = row["frame"]
            with Image.open(dataset / "rgb" / f"{frame:06d}.png") as raw:
                _publish_frame(frame_path, raw.convert("RGB"), frame, timestamps[frame])
        row["thumbnail_kind"] = "context_crop"
        return

    if review_box is not None:
        if review_frame is None or not any(o["frame"] == review_frame for o in details["observations"]):
            raise ValueError(f"Reviewed crop is not in the observations for {row['id']}")
        frame, box = review_frame, review_box
    else:
        sample = _representative_frame(attributes, details, dataset, poses, camera, review_frame)
        if sample is None:
            raise ValueError(f"No recorded RGB frame for safety display object {row['id']}")
        frame, box = sample

    frame_name = f"{asset_prefix}frame-{frame:06d}.json"
    with Image.open(dataset / "rgb" / f"{frame:06d}.png") as raw:
        image = raw.convert("RGB")
        _publish_frame(guide_dir / frame_name, image, frame, timestamps[frame])
        row.update(frame=frame, frame_url=frame_name, crop=_thumbnail(image, box))
    if box is None:
        row.pop("box", None)
        row.update(thumbnail_kind="frame_context", evidence_status="recorded_frame_only")
    elif review_box is not None:
        row.update(box=box, thumbnail_kind="context_crop", evidence_status="review_frame_context_crop")
    else:
        row.update(box=box, thumbnail_kind="mesh_projection_crop", evidence_status="mesh_projection_context_crop")


def apply_first_session_safety(payload, *, dsg_path, dataset, guide_dir):
    """Select fixed, caption-pinned candidates and publish per-node JSON beside the page.

    The caller may keep the unfiltered export for full-map archival consumers.
    The generated HTML embeds only the selected display data and links to the
    detailed native records; the full local meshes never load as part of the page.
    """
    meta = payload["meta"]
    if meta["session_id"] != SESSION:
        return payload
    dsg_path, dataset, guide_dir = map(Path, (dsg_path, dataset, guide_dir))
    catalog = json.loads(OBJECT_CATALOG.read_text(encoding="utf-8"))
    entries = catalog["objects"]
    ids = {entry["node_id"] for entry in entries}
    if len(ids) != len(entries) or len(ids) > SAFETY_LIMIT:
        raise ValueError("Duplicate safety nodes or selection above the object limit")
    display_objects = {str(row["id"]): row for row in payload["objects"]}
    with dsg_path.open(encoding="utf-8") as source:
        native = {str(node["id"]): node for node in json.load(source)["nodes"] if str(node["id"]) in ids}
    timestamps = json.loads((dataset / "timestamps.json").read_text())
    poses = np.loadtxt(dataset / "pose" / "poses.txt").reshape(-1, 4, 4)
    camera = np.asarray(json.loads((dataset / "camera_info.json").read_text())["intrinsics"])
    if len(timestamps) != len(poses):
        raise ValueError("Safety evidence poses do not match the capture timestamps")

    selected = []
    counts = Counter()
    asset_prefix = f"first-session-safety-{SESSION}-"
    guide_dir.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        node_id = entry["node_id"]
        node = native[node_id]
        row = dict(display_objects[node_id])
        caption = node["attributes"].get("metadata", {}).get("description")
        if caption != row["description"] or sha256(caption.encode()).hexdigest() != entry["description_sha256"]:
            raise ValueError(f"Safety translation and original caption do not agree for node {node_id}")
        safety = {key: entry[key] for key in ("name_zh", "name_en", "description_zh", "category_zh")}
        if entry.get("review_note_zh"):
            safety["review_note_zh"] = entry["review_note_zh"]
        details = _details(node, timestamps, dsg_path)
        node_name = f"{asset_prefix}{node_id}-node.json"
        details_name = f"{asset_prefix}{node_id}-details.json"
        _write_json(guide_dir / node_name, node)
        _write_json(guide_dir / details_name, {"details": details})
        row.update(safety=safety, native_node_url=node_name, native_details_url=details_name)
        _add_thumbnail(row, entry, node["attributes"], details, dataset, poses, camera, timestamps, guide_dir, asset_prefix)
        for note in ("evidence_note_zh", "focus_note_zh"):
            if entry.get(note):
                row[note] = entry[note]
        selected.append(row)
        counts[safety["category_zh"]] += 1

    payload["objects"] = selected
    meta.update(safety_only=True, safety_objects=len(selected), safety_limit=SAFETY_LIMIT,
                safety_category_counts=dict(counts), safety_scope=catalog["scope_zh"])
    return payload
