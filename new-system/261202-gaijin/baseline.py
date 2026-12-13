"""Import the frozen DAAAM map without revising its graph or recording files."""

from bisect import bisect_left
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np

from event_memory import file_fingerprint
from object_quality import (
    KEY_FACILITIES, STRUCTURAL_CLASSES, classify_caption, classify_mobility, merge_objects, normalize_label,
)

ROOT = Path(__file__).resolve().parents[2]
PHASE1_ID = "20260813_152548"
DEFAULT_MAP_ROOT = ROOT / "new-system/261130/full-9940"
DEFAULT_DATASET_ROOT = ROOT / "new-system/261130/dataset-1280x720"
LEGACY_ROOT = ROOT / "data/processed-recordings" / PHASE1_ID
TIMESTAMP_TOLERANCE_S = 1e-5
RULE_VERSION = "phase1-frozen-import-v1"
_DIRECT_BACKGROUND_RECOVERY = {"fire_cabinet", "fire_hydrant", "fire_extinguisher", "emergency_sign"}


def _json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _uid(prefix, *keys):
    payload = json.dumps(keys, separators=(",", ":"), ensure_ascii=False).encode()
    return prefix + ":" + sha256(payload).hexdigest()[:24]


def _position(values):
    if not isinstance(values, (list, tuple)) or len(values) != 3 or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values
    ):
        return None
    return [float(v) for v in values]


def nearest_frame(timestamps, timestamp, tolerance_s=TIMESTAMP_TOLERANCE_S):
    """Choose the earliest nearest frame, within 10 microseconds by default."""
    if not timestamps or not math.isfinite(timestamp) or not math.isfinite(tolerance_s) or tolerance_s < 0:
        return None
    index = bisect_left(timestamps, timestamp)
    nearest = min((max(0, index - 1), min(index, len(timestamps) - 1)),
                  key=lambda i: (abs(timestamps[i] - timestamp), i))
    return nearest if abs(timestamps[nearest] - timestamp) <= tolerance_s else None


class _Archive:
    def __init__(self, dataset, memory, recording_id):
        self.dataset, self.memory, self.recording_id = dataset, memory, recording_id
        with (dataset / "timestamps.json").open(encoding="utf-8") as stream:
            exact_timestamps = json.load(stream, parse_float=Decimal)
        self.times = [float(t) for t in exact_timestamps]
        if not self.times or any(not math.isfinite(t) for t in self.times) or any(
            left >= right for left, right in zip(self.times, self.times[1:])
        ):
            raise ValueError("frozen dataset timestamps must be finite and strictly increasing")
        self.ns = [str(int(Decimal(t) * 1_000_000_000)) for t in exact_timestamps]
        self.start, self.end = self.times[0], self.times[-1]
        self.camera_path = dataset / "camera_info.json"
        self.pose_path = dataset / "pose/poses.txt"
        self.paths, self.records, self.frames = {}, {}, {}
        self.poses = None

    def relative(self, path):
        relative = Path(path).absolute().relative_to(self.memory.evidence_root).as_posix()
        self.memory.evidence_path(relative)
        return relative

    def asset(self, path, role):
        relative = self.relative(path)
        if relative not in self.paths:
            self.paths[relative] = file_fingerprint(self.memory.evidence_path(relative))
        return {"path": relative, "role": role, **self.paths[relative]}

    def source(self, identifier, interval, primary, tier, *, related=(), **fields):
        record = {
            "id": identifier, "kind": "source", "subject": self.recording_id,
            "capture_start": interval[0], "capture_end": interval[1], "available": self.end,
            "locator": primary, "retention_tier": tier, "availability_status": "retained",
            "assets": [primary, *related], **fields,
        }
        self.records[identifier] = record
        return identifier

    def raw_frame(self, index):
        if index in self.frames:
            return self.frames[index]
        rgb = self.dataset / "rgb" / f"{index:06d}.png"
        if not rgb.is_file():
            alternative = rgb.with_suffix(".jpg")
            if not alternative.is_file():
                self.frames[index] = None
                return None
            rgb = alternative
        depth = self.dataset / "depth" / f"{index:06d}.npy"
        related = [self.asset(depth, "depth")] if depth.is_file() else []
        frame_id = f"source:{self.recording_id}:frame-{index:06d}"
        self.frames[index] = self.source(
            frame_id, [self.times[index]] * 2, self.asset(rgb, "rgb"), "degraded",
            related=related, frame_index=index, capture_ns_str=self.ns[index],
            dataset_camera_info=self.relative(self.camera_path) if self.camera_path.is_file() else None,
            dataset_poses=self.relative(self.pose_path) if self.pose_path.is_file() else None,
            pose_row=index, provenance="selected_frozen_archive_rgbd_reference",
        )
        return frame_id

    def point_from_pixel(self, frame, uv):
        if self.poses is None:
            self.poses = np.loadtxt(self.pose_path).reshape(-1, 4, 4)
            if len(self.poses) != len(self.times):
                raise ValueError("pose row count differs from exported frame count")
        uv = np.asarray(uv, dtype=float)
        if uv.shape != (2,) or not np.isfinite(uv).all():
            raise ValueError("reviewed anchor requires two finite pixel coordinates")
        u, v = np.rint(uv).astype(int)
        path = self.dataset / "depth" / f"{frame:06d}.npy"
        depth = np.load(path, mmap_mode="r", allow_pickle=False)
        if depth.ndim != 2 or not (0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]):
            raise ValueError("reviewed anchor pixel is outside the RGB-D frame")
        patch = depth[max(v - 1, 0):v + 2, max(u - 1, 0):u + 2]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if len(valid) < 3 or not np.isfinite(depth[v, u]) or depth[v, u] <= 0 or np.ptp(valid) > .15:
            raise ValueError("reviewed anchor depth is missing or spans a discontinuity")
        k = np.asarray(_json(self.camera_path)["intrinsics"], dtype=float)
        z = float(np.median(valid))
        camera = np.linalg.solve(k, [uv[0] * z, uv[1] * z, z])
        pose = self.poses[frame]
        return (pose[:3, :3] @ camera + pose[:3, 3]).tolist()


def _topology(graph_path):
    graph = _json(graph_path)
    layers = graph.get("layer_names", {})
    wanted = {
        "OBJECTS": (2, 0), "BACKGROUND_OBJECTS": (2, 2),
        "TRAVERSABILITY": (3, 2), "ROOMS": (4, 0), "BUILDINGS": (5, 0),
    }
    keys = {(layers[name]["layer"], layers[name].get("partition", 0)) if name in layers else default: name
            for name, default in wanted.items()}
    objects, places, regions, buildings = [], {}, {}, {}
    for node in graph["nodes"]:
        layer = keys.get((node["layer"], node.get("partition", 0)))
        if not layer:
            continue
        attributes = node["attributes"]
        position = _position(attributes.get("position"))
        if position is None:
            continue
        node_id = str(node["id"])
        if layer == "TRAVERSABILITY":
            distance = attributes.get("distance")
            places[node_id] = {"position_m": position}
            if isinstance(distance, (int, float)) and math.isfinite(distance):
                places[node_id]["distance"] = distance
        elif layer == "ROOMS":
            metadata = attributes.get("metadata") or {}
            regions[node_id] = {
                "node_id": node_id, "position_m": position,
                "name": metadata.get("region_label", node_id),
                "description": metadata.get("llm_overview_zh") or metadata.get("description"),
                "summary_evidence_ids": metadata.get("summary_evidence_ids", []),
                "traversability_node_ids": [],
            }
        elif layer == "BUILDINGS":
            buildings[node_id] = {"node_id": node_id, "position_m": position}
        elif attributes.get("type") != "AgentNodeAttributes":
            objects.append(_object_row(node, "fg_merged" if layer == "OBJECTS" else "bg_recovered"))
    traversability_edges = []
    for edge in graph.get("edges", []):
        a, b = str(edge["source"]), str(edge["target"])
        if a in regions and b in places:
            regions[a]["traversability_node_ids"].append(b)
        elif b in regions and a in places:
            regions[b]["traversability_node_ids"].append(a)
        elif a in places and b in places:
            traversability_edges.append(sorted((a, b)))
    for region in regions.values():
        ids = region["traversability_node_ids"]
        region["traversability_node_ids"] = sorted(set(ids))
    return objects, places, regions, buildings, sorted({tuple(edge) for edge in traversability_edges})


def _object_row(node, source_kind, overrides=None):
    a = node["attributes"]
    m = a.get("metadata") or {}
    overrides = overrides or {}
    thumbnail = dict(m.get("thumbnail") or {})
    if overrides.get("frame") is not None and overrides.get("box") and not thumbnail:
        thumbnail = {"frame_index": overrides["frame"], "crop_xyxy": overrides["box"],
                     "kind": overrides.get("thumbnail_kind")}
    return {
        "node_id": str(node["id"]), "semantic_id": str(a.get("semantic_label", "")),
        "partition": node.get("partition", 0), "source_kind": source_kind,
        "description": str(overrides.get("description") or m.get("description") or a.get("name") or "").strip(),
        "class_name": normalize_label(a.get("class_name") or m.get("class_name") or ""),
        "position_m": _position(a.get("position")), "bounding_box": a.get("bounding_box"),
        "history": m.get("temporal_history") or {}, "thumbnail": thumbnail,
        "native_ns": {key: _strings(a.get(key))
                      for key in ("first_observed_ns", "last_observed_ns")},
        "trajectory_positions": a.get("trajectory_positions") or [],
        "trajectory_timestamps_ns": _strings(a.get("trajectory_timestamps")),
    }


def _strings(value):
    return [str(v) for v in value] if isinstance(value, list) else [str(value)] if value is not None else []


def _corrections(path):
    if not path or not path.is_file():
        return {}
    import yaml

    with path.open(encoding="utf-8") as stream:
        data = yaml.load(stream, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
    return {str(row["label"]): row for row in data.get("label_names", [])}


def _retrieval(path):
    if not path or not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as archive:
        keys = [("image", "clip_embeddings"), ("text", "sentence_embeddings"), ("legacy_text", "embeddings")]
        channels = {name: archive[array] for name, array in keys if array in archive}
        return {str(semantic): {name: channel[i] for name, channel in channels.items()}
                for i, semantic in enumerate(archive["semantic_ids"])}


def _web_recovery(path, objects):
    if not path or not path.is_file():
        return
    existing = {row["node_id"]: row for row in objects}
    for entry in _json(path)["objects"]:
        kind, node_id = entry.get("source_kind"), str(entry["id"])
        if kind not in {"fe_unmerged", "bg_recovered"} or entry.get("in_safety_curated") is not True:
            continue
        path_name = entry.get("native_node_url")
        if not path_name or Path(path_name).name != path_name:
            continue
        node_path = path.parent / path_name
        if not node_path.is_file():
            continue
        if node_id in existing and kind != "bg_recovered":
            continue
        node = _json(node_path)
        if str(node.get("id")) != node_id:
            raise ValueError("recovered object ID does not match native graph artifact")
        row = _object_row(node, kind, overrides=entry)
        row["recovered_node_path"] = node_path
        if node_id in existing:
            existing[node_id].update(row)
        elif row["position_m"] is not None:
            objects.append(row)


def _merge_lineage(path):
    if not path or not path.is_file():
        return {}
    by_semantic = defaultdict(list)
    pairs = _json(path).get("applied_merge_pairs", [])
    for pair in pairs:
        by_semantic[str(pair["from_semantic_id"])].append(pair)
        if str(pair["to_semantic_id"]) != str(pair["from_semantic_id"]):
            by_semantic[str(pair["to_semantic_id"])].append(pair)
    return by_semantic


def _matched_history(row, archive):
    history = row["history"]
    samples = history.get("timestamps", [])
    source_frame_ids = history.get("frame_ids") or []
    if not samples:
        history_frames = [history.get("first_observed"), history.get("last_observed")]
        native_frames = [int(t) / 1e9 for group in row["native_ns"].values() for t in group]
        samples = [t for t in history_frames if t is not None] or native_frames
        source_frame_ids = []
    matched, unmatched = {}, 0
    for offset, observed in enumerate(samples):
        index = nearest_frame(archive.times, float(observed))
        if index is None:
            unmatched += 1
            continue
        entry = {"frame_index": index, "time_s": archive.times[index], "native_time_s": float(observed)}
        if len(source_frame_ids) == len(samples):
            entry["native_frame_id"] = source_frame_ids[offset]
        matched[index] = entry
    thumbnail = row["thumbnail"]
    candidate = thumbnail.get("frame_index")
    if isinstance(candidate, int) and 0 <= candidate < len(archive.times):
        if "timestamp_s" in thumbnail and nearest_frame(archive.times, float(thumbnail["timestamp_s"])) != candidate:
            candidate = None
        elif (thumbnail.get("observation_source") != "bg_position_projection"
              and thumbnail.get("kind") != "position_projection_crop" and candidate not in matched):
            matched[candidate] = {"frame_index": candidate, "time_s": archive.times[candidate],
                                  "match_basis": "archived_crop_with_exported_frame"}
    return [matched[i] for i in sorted(matched)], unmatched, candidate


def _project_box(pos_world, frame, archive):
    if pos_world is None or frame is None or not archive.camera_path.is_file() or not archive.pose_path.is_file():
        return None
    if archive.poses is None:
        archive.poses = np.loadtxt(archive.pose_path).reshape(-1, 4, 4)
    if not (0 <= frame < len(archive.poses)):
        return None
    cam = _json(archive.camera_path)
    K = np.asarray(cam["intrinsics"], dtype=float)
    w, h = int(cam["width"]), int(cam["height"])
    pose = archive.poses[frame]
    p_cam = pose[:3, :3].T @ (np.asarray(pos_world, dtype=float) - pose[:3, 3])
    z = float(p_cam[2])
    if z < 0.35 or z > 25.0:
        return None
    u = float(K[0, 0] * p_cam[0] / z + K[0, 2])
    v = float(K[1, 1] * p_cam[1] / z + K[1, 2])
    if not (16 <= u <= w - 16 and 16 <= v <= h - 16):
        return None
    half = int(np.clip(420.0 / max(z, 1.2), 42, 170))
    x0, y0 = max(0, int(u - half)), max(0, int(v - half))
    x1, y1 = min(w, int(u + half)), min(h, int(v + half))
    return [x0, y0, x1, y1] if (x1 - x0 >= 24 and y1 - y0 >= 24) else None


def _crop(row, frame, archive, thumbnails, *, open_rgb):
    if frame is None:
        matches = row.get("matches") or []
        if open_rgb and matches:
            frame = matches[len(matches) // 2]["frame_index"]
        else:
            return None
    stored = row["thumbnail"].get("path")
    if stored:
        crop = thumbnails.parent / stored
        if crop.is_file() and crop.resolve().is_relative_to(thumbnails.resolve()):
            return crop
    # Fused and semantic snapshots can have different thumbnail metadata.
    # Crop directly from original RGB when the viewer provides the verified pixel box.
    if not open_rgb:
        return None
    box = row["thumbnail"].get("crop_xyxy")
    if not (isinstance(box, list) and len(box) == 4):
        matches = row.get("matches") or []
        cand_frames = [frame] + [m["frame_index"] for m in matches[::max(1, len(matches) // 8)]]
        for fi in cand_frames:
            if fi is None:
                continue
            proj = _project_box(row.get("position_m"), fi, archive)
            if proj is not None:
                frame, box = fi, proj
                break
    rgb = archive.dataset / "rgb" / f"{frame:06d}.png"
    if not rgb.is_file() or not isinstance(box, list) or len(box) != 4:
        return None
    from PIL import Image, ImageDraw

    with Image.open(rgb) as image:
        if not (0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height):
            return None
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
        pad_x, pad_y = max(int(bw * 0.45), 48), max(int(bh * 0.45), 48)
        cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        cx1, cy1 = min(image.width, x1 + pad_x), min(image.height, y1 + pad_y)
        crop = image.convert("RGB").crop((cx0, cy0, cx1, cy1))
        draw = ImageDraw.Draw(crop)
        draw.rectangle([x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0], outline=(255, 110, 0), width=3)
        return crop


def _zones(raw_zones, map_id, places, regions):
    if raw_zones is None:
        rows = [{
            "zone_id": _uid("zone", map_id, "region", node_id), "version": "semantic-region-v1",
            "name": region["name"], "region_id": node_id, "critical": False,
            "basis": "imported_semantic_region",
            "traversability_node_ids": region["traversability_node_ids"],
        } for node_id, region in sorted(regions.items()) if region["traversability_node_ids"]]
    else:
        rows = raw_zones["zones"] if isinstance(raw_zones, dict) else raw_zones
    if not isinstance(rows, list):
        raise ValueError("zones must be a list of versioned passage zone objects")
    zones, seen = [], set()
    for zone in rows:
        identifier = zone.get("zone_id") or zone.get("id")
        node_ids = [str(v) for v in zone.get("traversability_node_ids", [])]
        if (not isinstance(identifier, str) or not identifier or identifier == map_id or identifier in seen
                or not node_ids or (set(node_ids) - places.keys())):
            raise ValueError("zone requires a unique ID and known traversability node IDs")
        seen.add(identifier)
        if type(zone.get("critical", True)) is not bool:
            raise ValueError("zone critical flag must be boolean")
        zones.append({**zone, "zone_id": identifier, "version": zone.get("version") or "reviewed-zone-v1",
                      "critical": zone.get("critical", True), "traversability_node_ids": sorted(set(node_ids)),
                      "basis": zone.get("basis") or "user_supplied_passage_annotation"})
    return zones


def _explicit_anchors(raw_anchors, archive):
    if raw_anchors is None:
        return []
    rows = raw_anchors["anchors"] if isinstance(raw_anchors, dict) else raw_anchors
    if not isinstance(rows, list):
        raise ValueError("anchors must be a list of structural anchor objects")
    seen, anchors = set(), []
    for row in rows:
        identifier = row.get("anchor_id") or row.get("id")
        position = _position(row.get("position_m"))
        frame = row.get("frame_index")
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError("reviewed anchor must have a unique anchor_id")
        seen.add(identifier)
        if frame is not None and (type(frame) is not int or not 0 <= frame < len(archive.times)):
            raise ValueError("reviewed anchor frame is outside the frozen recording")
        if row.get("uv") is not None:
            if frame is None:
                raise ValueError("reviewed anchor pixel requires a frozen frame index")
            measured = archive.point_from_pixel(frame, row["uv"])
            if position is not None and math.dist(position, measured) > .1:
                raise ValueError("supplied reviewed anchor disagrees with frozen RGB-D position")
            position = measured
        if position is None:
            raise ValueError("reviewed anchor requires position_m or a frozen RGB-D pixel")
        source = archive.raw_frame(frame) if frame is not None else None
        if frame is not None and source is None:
            raise ValueError("reviewed anchor source frame is unavailable")
        anchors.append({**row, "anchor_id": identifier, "position_m": position,
                        "basis": "reviewed_frozen_depth_pixel" if row.get("uv") is not None else "supplied_world_point",
                        "source_ids": [source] if source else []})
    return anchors


def _map_paths(root):
    graph_dir = root / "map"
    if not graph_dir.is_dir():
        graph_dir = root
    semantics = root / "semantics"
    if not semantics.is_dir() and root.name == "mapping-1":
        semantics = root.parent / "semantics"
    if not semantics.is_dir() and root.name == "map":
        semantics = root.parent / "semantics"
    if not semantics.is_dir() and root.parent.name == "mapping-1":
        semantics = root.parent.parent / "semantics"
    graph = graph_dir / "dsg.json"
    enriched = semantics / "clustered_dsg_with_summaries.json"
    return graph_dir, {
        "semantic_graph": enriched if enriched.is_file() else graph,
        "native_graph": graph,
        "corrections": graph_dir / "corrections.yaml",
        "online_merge_audit": graph_dir / "online-merge-audit.json",
        "retrieval_index": semantics / "retrieval-index.npz",
        "region_summaries": semantics / "region_summaries.json",
        "mesh": graph_dir / "hydra_output/backend/mesh.ply",
        "reviewed_recovery_index": root / "web/map-evidence-261130.json",
    }


def _prepare_objects(rows, corrections, features, archive, thumbnails, reviewer, counts, *, include_background=False):
    for row in rows:
        caption = corrections.get(row["semantic_id"], {})
        if not row["description"] or row["description"].lower() == "unknown":
            row["description"] = str(caption.get("name") or row["description"])
        if not row["history"]:
            row["history"] = caption.get("temporal_history") or {}
        class_name = row["class_name"]
        if class_name == "unclassified":
            class_name = classify_caption(row["description"])
        if class_name in {"human_fragment", "vehicle_fragment"}:
            counts["filtered_" + class_name] += 1
            continue
        archived_background = row["source_kind"] == "bg_recovered"
        recovery = include_background or bool(row.get("recovered_node_path")) or class_name in _DIRECT_BACKGROUND_RECOVERY
        if archived_background and not recovery and class_name not in STRUCTURAL_CLASSES | {"person"}:
            continue
        samples, unmatched, frame = _matched_history(row, archive)
        counts["unmatched_history_timestamps"] += unmatched
        trajectory = _trajectory(row, archive)
        if not samples and not trajectory:
            counts["no_matching_timestamp"] += 1
            continue
        if class_name == "unclassified" and row["description"].strip().lower() in {"", "unknown"}:
            counts["unclassified_without_description"] += 1
            continue
        row.update({"matches": samples, "representative_frame": frame, "trajectory": trajectory,
                    "dynamic": bool(trajectory), "observation_count": len(samples),
                    "features": features.get(row["semantic_id"], {}),
                    "anchor_only": archived_background and not recovery and class_name in STRUCTURAL_CLASSES})
        if class_name == "person":
            row["class_name"] = class_name
            yield row
            continue
        needs_review = reviewer is not None and not row["anchor_only"]
        crop = _crop(row, frame, archive, thumbnails, open_rgb=needs_review)
        crop_for_review = crop if row["thumbnail"].get("kind") != "frame_context" else None
        row.update(classify_mobility(class_name, row["description"], crop_for_review, reviewer if needs_review else None))
        if isinstance(crop, Path):
            row["crop_path"] = crop
        if row["class_name"] in {"human_fragment", "vehicle_fragment"}:
            counts["filtered_" + row["class_name"]] += 1
            continue
        if include_background or not archived_background or row["class_name"] in KEY_FACILITIES | STRUCTURAL_CLASSES | {"person"}:
            yield row


def _trajectory(row, archive):
    raw_points = row["trajectory_positions"]
    raw_times = row["trajectory_timestamps_ns"]
    if len(raw_times) != len(raw_points) or len(raw_times) < 2:
        return []
    matched = {}
    for raw_time, raw_point in zip(raw_times, raw_points):
        position = _position(raw_point)
        frame = nearest_frame(archive.times, int(raw_time) / 1e9)
        if position is not None and frame is not None:
            matched[frame] = {"frame_index": frame, "timestamp": archive.times[frame],
                              "timestamp_ns": raw_time, "position_m": position}
    return [matched[i] for i in sorted(matched)] if len(matched) >= 2 else []


def _frame_record(row, archive, thumbnails):
    samples = row["matches"]
    if samples:
        frame_indices = [samples[0]["frame_index"], samples[-1]["frame_index"]]
    else:
        frame_indices = [row["trajectory"][0]["frame_index"], row["trajectory"][-1]["frame_index"]]
    if row["representative_frame"] is not None:
        frame_indices.append(row["representative_frame"])
    if row["trajectory"]:
        frame_indices += [row["trajectory"][0]["frame_index"], row["trajectory"][-1]["frame_index"]]
    sources = [source for i in sorted(set(frame_indices)) if (source := archive.raw_frame(i))]
    crop = row.get("crop_path") or _crop(row, row["representative_frame"], archive, thumbnails, open_rgb=False)
    if isinstance(crop, Path):
        frame = row["representative_frame"]
        frame_context = row["thumbnail"].get("kind") == "frame_context"
        sources.append(archive.source(
            _uid("source:crop", archive.recording_id, row["node_id"], frame), [archive.times[frame]] * 2,
            archive.asset(crop, "frame_thumbnail" if frame_context else "object_crop"),
            "degraded" if frame_context else "crop", frame_index=frame, capture_ns_str=archive.ns[frame],
            crop_xyxy=row["thumbnail"].get("crop_xyxy"), crop_kind=row["thumbnail"].get("kind"),
            node_id=row["node_id"], provenance="frozen_archive_thumbnail",
        ))
    return sources


def _anchor_candidates(rows, explicit, archive, thumbnails, spacing_m=2.0, limit=32):
    anchors, ids = list(explicit), {row["anchor_id"] for row in explicit}
    remaining = [row for row in rows if row["class_name"] in STRUCTURAL_CLASSES
                 and row["mobility"] == "immovable" and not row["dynamic"] and len(row["matches"]) >= 3]
    while remaining and len(anchors) < limit + len(explicit):
        if anchors:
            def spacing(row):
                return min(math.dist(row["position_m"], a["position_m"]) for a in anchors)

            row = max(remaining, key=spacing)
            if spacing(row) < spacing_m:
                break
        else:
            row = remaining[0]
        remaining.remove(row)
        identifier = "anchor:dsg:" + row["node_id"]
        if identifier in ids:
            continue
        sources = _frame_record(row, archive, thumbnails)
        if sources:
            anchors.append({"anchor_id": identifier, "position_m": row["position_m"],
                            "class_name": row["class_name"], "node_id": row["node_id"],
                            "basis": "frozen_dsg_structural_candidate", "source_ids": sources})
    return anchors


def _plain_features(features):
    return {
        name: vector.tolist() for name, vector in features.items()
        if np.isfinite(vector).all() and np.linalg.norm(vector) > 0
    }


def _source_interval(ids, archive):
    return [min(archive.records[s]["capture_start"] for s in ids),
            max(archive.records[s]["capture_end"] for s in ids)]


def _entity_state(rows, archive, thumbnails, spatial, graph_source, lineage):
    main = rows[0]
    ids = sorted({source for row in rows for source in _frame_record(row, archive, thumbnails)})
    if not ids:
        return None
    native = []
    for row in rows:
        recovered = None
        if row.get("recovered_node_path"):
            evidence = row["matches"] or row["trajectory"]
            key = "time_s" if row["matches"] else "timestamp"
            recovered = archive.source(
                _uid("source:dsg-node", archive.recording_id, row["node_id"]),
                [evidence[0][key], evidence[-1][key]],
                archive.asset(row["recovered_node_path"], "dsg_node"), "degraded",
                native_node_id=row["node_id"], provenance="premerge_or_background_node_recovery",
            )
        native.append({
            "node_id": row["node_id"], "semantic_id": row["semantic_id"], "source_kind": row["source_kind"],
            "partition": row["partition"], "history_matches": row["matches"],
            "native_observation_ns": row["native_ns"], "position_m": row["position_m"],
            "native_online_merge_pairs": lineage.get(row["semantic_id"], []),
            "recovered_node_source_id": recovered,
        })
    interval = _source_interval(ids, archive)
    entity_id = f"entity:{archive.recording_id}:dsg:{main['node_id']}"
    state_id = _uid("state", spatial["map_id"], entity_id, "baseline")
    hypothesis_id = _uid("hyp", state_id, main["node_id"])
    dimensions = _position((main["bounding_box"] or {}).get("dimensions"))
    prior_mobility = {key: main[key] for key in ("mobility", "mobility_initial", "mobility_changed",
                                                "mobility_reason", "mobility_method")}
    state = {
        "id": state_id, "kind": "state", "subject": entity_id, "field": "location_and_condition",
        "previous_id": None, "transition_id": None,
        "source_ids": [*ids, graph_source, *(row["recovered_node_source_id"]
                                              for row in native if row["recovered_node_source_id"])],
        "valid_interval": interval, "available": archive.end, "status": "observed",
        "class_name": main["class_name"], "key_facility": main["key_facility"], "description": main["description"],
        **prior_mobility, "presence": "observed", "position_m": main["position_m"], "spatial": spatial,
        "radius_m": min(.5, max(dimensions) / 2) if dimensions and min(dimensions) > 0 else 0.0,
        "update_action": "OVERWRITE", "active_hypothesis_id": hypothesis_id,
        "hypotheses": [{"hypothesis_id": hypothesis_id, "position_m": main["position_m"], "confidence": .5,
                        "uncertainty_m": None, "confidence_calibrated": False}],
        "features": _plain_features(main["features"]), "native_objects": native,
        "position_scope": "whole_session_frozen_dsg", "validity_scope": "observed_frames_only",
        "rule_version": RULE_VERSION,
    }
    meta = {
        "id": _uid("meta", state_id), "kind": "meta", "subject": entity_id, "previous_id": None,
        "available": archive.end, "volatility_vt": .05 if main["mobility"] == "immovable" else .30,
        "evidence_label": "BASELINE", "counts": {"BASELINE": 1}, "valid_interval": interval,
        "source_ids": state["source_ids"], "rule_version": RULE_VERSION,
    }
    return (state, meta)


_SITTING = re.compile(r"\b(?:sit(?:s|ting)?|sat|seated)\b|坐在", re.I)
_RIDING = re.compile(r"\b(?:rid(?:e|es|ing)|rode)\b|骑着", re.I)
_WALKING = re.compile(r"\b(?:walk(?:s|ing)?|pedestrian)\b|步行", re.I)
_PUSHING = re.compile(r"\b(?:push(?:es|ing)?|pull(?:s|ing)?)\b|推着|拉着", re.I)
_HUMAN_FRAGMENT = re.compile(r"^(?:the |a |an )?(?:head|face|hair|arm|hand|leg|foot|feet|skin)(?:\s|$)", re.I)


_POST_VLM_DEDUP_RADII = {
    "fire_cabinet": 1.5,
    "electrical_box": 1.5,
    "fire_hydrant": 1.5,
    "bench": 1.5,
    "traffic_cone": 1.0,
}


def deduplicate_fixed_facility_groups(groups, radius_m=1.5, class_radii=None):
    """Merge post-VLM groups of the same facility/cone class within its spatial radius."""
    radii = dict(_POST_VLM_DEDUP_RADII if class_radii is None else class_radii)
    merged = []
    for group in groups:
        if not group:
            continue
        cls = group[0].get("class_name")
        max_dist = radii.get(cls)
        if max_dist is None:
            merged.append(group)
            continue
        pos = [
            sum(r["position_m"][i] for r in group) / len(group)
            for i in range(3)
        ]
        target = None
        for existing in merged:
            if existing[0].get("class_name") != cls:
                continue
            epos = [
                sum(r["position_m"][i] for r in existing) / len(existing)
                for i in range(3)
            ]
            if math.hypot(pos[0] - epos[0], pos[1] - epos[1]) <= max_dist:
                target = existing
                break
        if target is not None:
            target.extend(group)
        else:
            merged.append(list(group))
    return merged


def _human_action(row, states):
    desc = row["description"]
    role, classes = None, set()
    if _SITTING.search(desc):
        action = "seated in the view"
        if re.search(r"\bbench\b|长椅", desc, re.I):
            role, classes = "support", {"bench"}
    elif _RIDING.search(desc):
        action, role, classes = "riding through the view", "ridden_object", {"bicycle"}
    elif _PUSHING.search(desc):
        action, role, classes = "pushing or pulling an object", "handled_object", {"cart"}
    elif _WALKING.search(desc):
        action = "walking through the view"
    else:
        action = "person visible, activity unresolved"
    if not classes:
        return action, None
    frames = {sample["frame_index"] for sample in row["matches"]}
    matched = [
        state for state in states if state["class_name"] in classes
        and math.dist(row["position_m"], state["position_m"]) <= 2.5
        and any(frames.intersection(sample["frame_index"] for sample in native["history_matches"])
                for native in state["native_objects"])
    ]
    if len(matched) != 1:
        return action, None
    return action, {"entity_id": matched[0]["subject"], "role": role, "mobility": matched[0]["mobility"]}


def _action_episode(row, archive, thumbnails, spatial, graph_source, states, entity=None):
    sources = _frame_record(row, archive, thumbnails)
    if not sources:
        return None
    if entity is None:
        action, participant = _human_action(row, states)
        event_type = "human_object_interaction" if participant else "human_activity"
        involved = [participant] if participant else []
        details = {"actor": {"kind": "human", "description": row["description"]}}
    else:
        trajectory = row["trajectory"]
        if len(trajectory) < 2 or math.dist(trajectory[0]["position_m"], trajectory[-1]["position_m"]) < .5:
            return None
        if entity.get("class_name") in {"cart", "bicycle", "suitcase"}:
            action, event_type = "human-pushed object displacement across matched RGB-D samples", "human_object_interaction"
            role = "handled_object"
        else:
            action, event_type = "object displacement across matched RGB-D samples", "dynamic_object_motion"
            role = "moving_object"
        involved = [{"entity_id": entity["subject"], "role": role, "mobility": entity["mobility"]}]
        details = {"trajectory": trajectory}
    identifier = _uid("event", spatial["map_id"], event_type, row["node_id"])
    interval = _source_interval(sources, archive)
    return {
        "id": _uid("episode", identifier), "kind": "episode", "subject": identifier,
        "previous_episode_id": None, "episode_kind": "action", "event_type": event_type,
        "label": action, "action": action, "status": "inferred", "spatial": spatial,
        "source_ids": [*sources, graph_source], "valid_interval": interval, "available": archive.end,
        "first_observed_at": interval[0], "occurrence": {"mode": "observed_interval"}, "lifecycle": "closed",
        "rule_version": RULE_VERSION, "participants": [participant["entity_id"] for participant in involved],
        "involved_objects": involved, "native_node_id": row["node_id"], **details,
    }


def import_baseline(memory, *, map_root=None, dataset_root=None, legacy=False, recording_id=PHASE1_ID,
                    coordinate_frame=None, zones=None, anchors=None, mobility_classifier=None,
                    min_similarity=.85, bench_radius_m=2.5, default_radius_m=.5,
                    include_background_objects=False):
    """Append a complete baseline in one transaction from DAAAM artifacts.

    Map set, object scope, archived evidence, and release-clock timestamps come
    from the frozen Phase 1 output. All original files remain read-only inputs.
    """
    if not recording_id:
        raise ValueError("recording_id is required")
    default_root = LEGACY_ROOT / "mapping-1" if legacy else DEFAULT_MAP_ROOT
    default_dataset = LEGACY_ROOT / "droid-dataset" if legacy else DEFAULT_DATASET_ROOT
    map_root = Path(map_root or default_root).absolute()
    dataset = Path(dataset_root or default_dataset).absolute()
    graph_dir, map_paths = _map_paths(map_root)
    map_paths.update({
        "dataset_timestamps": dataset / "timestamps.json",
        "camera_info": dataset / "camera_info.json",
        "poses": dataset / "pose/poses.txt",
        "dataset_manifest": dataset / "manifest.json",
    })
    archive = _Archive(dataset, memory, recording_id)
    graph_path = map_paths["semantic_graph"]
    rows, places, regions, buildings, edges = _topology(graph_path)
    counts = Counter(foreground_native=sum(r["source_kind"] == "fg_merged" for r in rows),
                     background_native=sum(r["source_kind"] == "bg_recovered" for r in rows),
                     traversability=len(places), semantic_regions=len(regions))
    _web_recovery(map_paths["reviewed_recovery_index"], rows)
    counts["unmerged_recovery_candidates"] = sum(row["source_kind"] == "fe_unmerged" for row in rows)
    # Unresolved human parts are never promoted to object state.
    prior_count = len(rows)
    rows = [row for row in rows if not _HUMAN_FRAGMENT.search(row["description"])]
    counts["filtered_human_fragment"] += prior_count - len(rows)
    corrections = _corrections(map_paths["corrections"])
    features = _retrieval(map_paths["retrieval_index"])
    lineage = _merge_lineage(map_paths["online_merge_audit"])
    thumbnails = graph_dir / "object-thumbnails"
    candidates = list(_prepare_objects(rows, corrections, features, archive, thumbnails, None, counts,
                                       include_background=include_background_objects))
    people = [row for row in candidates if row["class_name"] == "person"]
    objects = [row for row in candidates if row["class_name"] != "person" and not row["anchor_only"]
               and not (row["dynamic"] and row["class_name"] == "unclassified")]
    asset_fingerprints = {role: archive.asset(path, role) for role, path in map_paths.items() if path.is_file()}
    coordinate_frame = coordinate_frame or "map:" + recording_id
    basis = asset_fingerprints["semantic_graph"]
    version = map_root.name + ":" + basis["sha256"][:16]
    map_id = _uid("map", recording_id, coordinate_frame, version, zones, anchors)
    spatial = {"map_id": map_id, "coordinate_frame": coordinate_frame}
    zone_rows = _zones(zones, map_id, places, regions)
    explicit = _explicit_anchors(anchors, archive)
    structural_candidates = sorted((row for row in candidates if row["class_name"] in STRUCTURAL_CLASSES), key=lambda row: (
        row["source_kind"] != "fg_merged", -row["observation_count"], row["node_id"]))
    anchor_rows = _anchor_candidates(structural_candidates, explicit, archive, thumbnails)
    map_source = archive.source(_uid("source:map", map_id), [archive.start, archive.end], basis,
                                "degraded", provenance="frozen_phase1_semantic_dsg")
    map_row = {
        "id": map_id, "kind": "map", "subject": recording_id, "map_kind": "frozen_daaam_baseline",
        "available": archive.end, "coordinate_frame": coordinate_frame, "version": version,
        "source_ids": [map_source, *sorted({sid for anchor in anchor_rows for sid in anchor["source_ids"]})],
        "artifacts": asset_fingerprints, "recording_start": archive.start,
        "recording_end": archive.end, "recording_frames": len(archive.times), "structural_anchors": anchor_rows,
        "traversability": places, "traversability_edges": edges, "semantic_regions": list(regions.values()),
        "buildings": list(buildings.values()), "zones": zone_rows,
        "thumbnail_root": archive.relative(thumbnails) if thumbnails.is_dir() else None,
        "object_merge_policy": {"min_similarity": min_similarity, "bench_radius_m": bench_radius_m,
                                "default_radius_m": default_radius_m, "same_class_and_mobility": True},
        "coordinate_accuracy_independently_verified": False, "rule_version": RULE_VERSION,
    }
    zone_records = [
        {**zone, "id": zone["zone_id"], "kind": "map", "map_kind": "zone", "subject": zone["zone_id"],
         "available": archive.end, "coordinate_frame": coordinate_frame, "map_id": map_id,
         "source_ids": [map_source]} for zone in zone_rows
    ]
    groups, merge_audit = merge_objects(objects, min_similarity=min_similarity, bench_radius_m=bench_radius_m,
                                        default_radius_m=default_radius_m)
    if mobility_classifier is not None:
        reviewed_groups = []
        for group in groups:
            def _vis_rank(r):
                th = r.get("thumbnail") or {}
                kind = th.get("kind") or ""
                box = th.get("crop_xyxy")
                has_box = isinstance(box, list) and len(box) == 4
                area = (box[2] - box[0]) * (box[3] - box[1]) if has_box else 0
                if kind == "mesh_projection_crop" and has_box:
                    return (0, -area)
                if kind == "position_projection_crop" and has_box:
                    return (1, -area)
                if kind != "frame_context" and (has_box or th.get("path")):
                    return (2, -area)
                return (3, 0)

            best = min(group, key=_vis_rank)
            crop = _crop(best, best["representative_frame"], archive, thumbnails, open_rgb=True)
            crop_for_review = crop if (crop is not None and (best["thumbnail"].get("kind") != "frame_context" or not isinstance(crop, Path))) else None
            if crop_for_review is not None:
                main = group[0]
                verdict = classify_mobility(main["class_name"], best["description"], crop_for_review, mobility_classifier)
                if verdict["class_name"] in {"human_fragment", "vehicle_fragment", "background_noise"}:
                    counts["filtered_" + verdict["class_name"]] += len(group)
                    continue
                if verdict["class_name"] == "person":
                    for r in group:
                        r.update(verdict)
                        people.append(r)
                    continue
                if all(r["source_kind"] == "bg_recovered" for r in group) and verdict["class_name"] not in KEY_FACILITIES | STRUCTURAL_CLASSES:
                    continue
                for r in group:
                    r.update(verdict)
                reason_txt = str(verdict.get("mobility_reason") or "")
                if (verdict.get("mobility_method") == "vlm"
                        and re.search(r"女人|男人|女子|男子|行人|人员|骑车人|小朋友|老人|一个人(?!行道)|有人", reason_txt)
                        and not re.search(r"没有人|无人", reason_txt)):
                    group[0]["vlm_human_interaction"] = {
                        "description": reason_txt,
                        "source_row": best,
                    }
            reviewed_groups.append(group)
        groups = deduplicate_fixed_facility_groups(reviewed_groups, radius_m=1.5)
    entity_rows, meta_rows, events = [], [], []
    for group in groups:
        item = _entity_state(group, archive, thumbnails, spatial, map_source, lineage)
        if item is None:
            counts["no_readable_rgb_evidence"] += 1
            continue
        state, meta = item
        entity_rows.append(state)
        meta_rows.append(meta)
        interaction = group[0].get("vlm_human_interaction")
        if interaction:
            src_row = interaction["source_row"]
            ev_sources = _frame_record(src_row, archive, thumbnails)
            if ev_sources:
                ev_id = _uid("event", spatial["map_id"], "human_object_interaction", src_row["node_id"])
                ev_interval = _source_interval(ev_sources, archive)
                ev_desc = interaction["description"]
                events.append({
                    "id": _uid("episode", ev_id), "kind": "episode", "subject": ev_id,
                    "previous_episode_id": None, "episode_kind": "action",
                    "event_type": "human_object_interaction",
                    "label": f"人员与{state['class_name']}交互",
                    "action": ev_desc, "status": "inferred",
                    "spatial": {**spatial, "position_m": state["position_m"]},
                    "source_ids": [*ev_sources, map_source],
                    "valid_interval": ev_interval, "available": archive.end,
                    "first_observed_at": ev_interval[0],
                    "occurrence": {"mode": "observed_interval"}, "lifecycle": "closed",
                    "rule_version": RULE_VERSION,
                    "participants": [state["subject"]],
                    "involved_objects": [{
                        "entity_id": state["subject"], "role": "interacted_object",
                        "mobility": state["mobility"],
                    }],
                    "native_node_id": src_row["node_id"],
                    "actor": {"kind": "human", "description": ev_desc},
                })
        for row in group:
            if row["dynamic"] and row["mobility"] == "movable":
                episode = _action_episode(row, archive, thumbnails, spatial, map_source, entity_rows, state)
                if episode:
                    events.append(episode)
    for row in sorted(people, key=lambda row: (not row["dynamic"], row["node_id"])):
        episode = _action_episode(row, archive, thumbnails, spatial, map_source, entity_rows)
        if episode:
            events.append(episode)
    map_row["postprocess_merge_audit"] = merge_audit
    memory.layers.append_many([
        *archive.records.values(), map_row, *zone_records, *entity_rows, *meta_rows, *events,
    ])
    counts.update({
        "source": len(archive.records), "state": len(entity_rows), "meta": len(meta_rows), "episode": len(events),
        "anchors": len(anchor_rows), "reviewed_depth_anchors": sum(a["basis"] == "reviewed_frozen_depth_pixel"
                                                                 for a in explicit),
        "zones": len(zone_rows), "critical_zones": sum(zone["critical"] for zone in zone_rows),
        "new_merges": len(merge_audit),
        "vlm_mobility": sum(state["mobility_method"] == "vlm" for state in entity_rows),
    })
    counts.update(Counter(event["event_type"] for event in events))
    return {"map_id": map_id, "coordinate_frame": coordinate_frame, "map_version": version,
            "recording_id": recording_id, "recording_start": archive.start, "recording_end": archive.end,
            "anchors": anchor_rows, "zones": zone_rows, "counts": dict(counts), "artifacts": asset_fingerprints,
            "rule_version": RULE_VERSION}
