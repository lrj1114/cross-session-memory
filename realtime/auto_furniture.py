"""Class-agnostic furniture proposals to independent, typed RGB-D subjects.

The resolver uses the same source-key partition contract as instance_fusion.
All evidence comes from the current recording and its estimated poses.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from furniture_detection import FurnitureDetector
from static_observations import area, overlap
from workspace_paths import PROJECT

MODELS = PROJECT / "daaam-runtime/models"


def _evidence(row):
    for item in (row, *row.get("parts", [])):
        yield from item.get("observations", ())
        yield from item.get("duplicate_observations", ())


def _unique(candidates, width, height):
    """Remove nested proposals of the same kind, never a chair against a table."""
    eligible = []
    for candidate in candidates:
        box = candidate["box"]
        x, y, r, b = box
        kind = candidate["instance_type"]
        if min(x, y, width - r, height - b) < max(3, 0.01 * height):
            continue
        if candidate["conf"] < (0.38 if kind == "chair" else 0.24):
            continue
        if not 0.28 < (r - x) / (b - y) < (1.6 if kind == "chair" else 3.8):
            continue
        score = candidate["conf"] * area(box) ** 0.18
        eligible.append((score, candidate))
    kept = []
    for _, item in sorted(eligible, key=lambda pair: -pair[0]):
        a = item["box"]
        if any(
            item["instance_type"] == other["instance_type"]
            and overlap(a, other["box"]) >= 0.68 * min(area(a), area(other["box"]))
            for other in kept
        ):
            continue
        kept.append(item)
    return kept


def _polygons(mask):
    """Return display contours, excluding holes and preserving disconnected legs."""
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    positive, negative = [], []
    for j, c in enumerate(contours):
        if cv2.contourArea(c) < 6:
            continue
        poly = cv2.approxPolyDP(c, 0.9, True).reshape(-1, 2)
        if len(poly) >= 3:
            (positive if hierarchy[0, j, 3] < 0 else negative).append(poly.tolist())
    return positive, negative


def _voxel(points):
    if not len(points):
        return points
    _, ids = np.unique(np.floor(points / 0.025).astype(np.int32), axis=0, return_index=True)
    return points[ids]


def _separation(views, poses):
    centers = [poses[v["frame_idx"]][:3, 3] for v in views]
    return max((float(np.linalg.norm(a - b)) for j, a in enumerate(centers) for b in centers[j + 1 :]), default=0.0)


def _groups(samples, poses):
    """Assign each independent view once. Co-visible, disjoint instances never merge."""
    groups = []
    for view, points in sorted(samples, key=lambda pair: (pair[0]["frame_idx"], -pair[0]["quality"])):
        kind = view["instance_type"]
        options = []
        for j, group in enumerate(groups):
            if group["kind"] != kind or view["frame_idx"] in group["frames"]:
                continue
            distance = math.dist(view["position_m"], group["center"])
            if distance < (0.48 if kind == "chair" else 0.56):
                options.append((distance, j))
        options.sort()
        if len(options) > 1 and options[1][0] < options[0][0] + 0.08:
            continue
        if not options:
            group = {"kind": kind, "frames": set(), "views": [], "clouds": []}
            groups.append(group)
        else:
            group = groups[options[0][1]]
        group["frames"].add(view["frame_idx"])
        group["views"].append(view)
        group["clouds"].append(points)
        group["center"] = np.median([v["position_m"] for v in group["views"]], axis=0)
    accepted = []
    for group in groups:
        views = group["views"]
        if len(views) < 3 or _separation(views, poses) < 0.18:
            continue
        if max(v["conf"] for v in views) < (0.50 if group["kind"] == "chair" else 0.30):
            continue
        group["cloud"] = _voxel(np.concatenate(group.pop("clouds")))
        group["main"] = []
        group["parts"] = []
        accepted.append(group)
    return accepted


def _identity(views):
    chair = views[0]["instance_type"] == "chair"
    if chair:
        dark = np.median([v["luma_q25"] for v in views]) < 82
        office = sum("office" in v["phrase"] for v in views) >= 2
        kind = "office_chair" if office else "chair"
        name = ("黑色" if dark else "") + ("办公椅" if office else "椅子")
    else:
        # A desk box is insufficient evidence of a folded table. Require
        # repeated support from an upright panel and a much thinner base.
        folded = sum(v["upright_panel"] for v in views) >= 2
        kind = "folding_table" if folded else "table"
        name = "折叠桌" if folded else "桌子"
    return {"name": name, "kind": kind, "method": "grounding_dino_sam2_rgbd", "view_count": len(views)}


def _near_views(views, poses):
    """Avoid letting long-range mesh/background depth dominate the center.

    The same object subtends less than 40% of the nearby area at 1.6x
    distance. Keep the longer-range masks as reprojection evidence only
    when multiple, well-separated closer views are available.
    """
    cutoff = 1.6 * float(np.percentile([v["depth_m"] for v in views], 10))
    close = [v for v in views if v["depth_m"] <= cutoff]
    if len(close) >= 5 and _separation(close, poses) >= 0.18:
        return close, [v for v in views if v["depth_m"] > cutoff]
    return views, []


class AutoFurniture:
    def __init__(self, dataset, poses, camera_k, device="cuda:0"):
        self.dataset = Path(dataset)
        camera = json.loads((self.dataset / "camera_info.json").read_text())
        self.width, self.height = int(camera["width"]), int(camera["height"])
        self.k = np.asarray(camera_k, dtype=float)
        self.inv_k = np.linalg.inv(self.k)
        self.poses = poses
        self.device = device
        self.detector = FurnitureDetector(MODELS, device)
        self.segment = None
        self.mask_directory = None
        self.audit = {"input_tracks": 0, "sampled_frames": [], "type_counts": {}, "held_reasons": {}, "instances": []}

    def include_candidates(self, tracks, input_dir, semantic_audit=None):
        """Coarse detections provide evidence but cannot commit a whole subject online."""
        self.mask_directory = Path(input_dir) / "static_masks"
        path = Path(input_dir) / "tentative_tracks.json"
        if not path.is_file():
            return tracks
        proposed = list(tracks)
        seen = {r["track_id"] for r in tracks}
        if semantic_audit:
            seen.update(s["track_id"] for s in semantic_audit["rows"])
        for row in json.loads(path.read_bytes()):
            tid = row["track_id"]
            if tid in seen or row["class_name"] != "furniture" or not row.get("observations"):
                continue
            if row.get("motion_state", "static") != "static":
                continue
            seen.add(tid)
            proposed.append(row)
            if semantic_audit is not None:
                semantic_audit["rows"].append(
                    {
                        "track_id": tid,
                        "action": "keep",
                        "reason": "仅用于自动家具实例取证",
                        "original": "furniture",
                        "target": "furniture",
                        "views": [],
                    }
                )
        if semantic_audit is not None:
            semantic_audit["counts"] = dict(Counter(s["action"] for s in semantic_audit["rows"]))
        self.audit["additional_candidates"] = len(proposed) - len(tracks)
        return proposed

    def _frames(self, by_frame):
        """Sample moving viewpoints, densely around typed or overlapping subjects."""
        chosen = []
        for frame, items in sorted(by_frame.items()):
            if frame not in self.poses:
                continue
            boxes = [
                o
                for _, o in items
                if not o["truncated"]
                and min(o["box"][2] - o["box"][0], o["box"][3] - o["box"][1]) >= self.height * 0.044
            ]
            if not boxes:
                continue
            if chosen:
                last = chosen[-1]
                if frame - last < 3:
                    continue
                a, b = self.poses[frame], self.poses[last]
                if (
                    frame - last < 60
                    and np.linalg.norm(a[:3, 3] - b[:3, 3]) < 0.085
                    and np.trace(a[:3, :3].T @ b[:3, :3]) > 2.995
                ):
                    continue
            chosen.append(frame)
        return chosen

    def _depth(self, frame):
        return np.load(self.dataset / "depth" / f"{frame:06d}.npy", mmap_mode="r")

    def _views(self, frame):
        if self.segment is None:
            from activity_masks import build_segmenter

            self.segment = build_segmenter(MODELS / "sam2/sam2.1_b.pt", self.device)
        image = cv2.imread(str(self.dataset / "rgb" / f"{frame:06d}.png"))
        if image is None:
            raise OSError(f"Missing furniture evidence frame {frame}")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        proposals = _unique(self.detector.proposals(rgb), self.width, self.height)
        if not proposals:
            return []
        masks = self.segment(rgb, [r["box"] for r in proposals])
        depth = self._depth(frame)
        claimed = np.zeros(depth.shape, bool)
        if self.mask_directory is not None:
            excluded = self.mask_directory / f"{frame:06d}.png"
            if excluded.is_file():
                mask = cv2.imread(str(excluded), cv2.IMREAD_UNCHANGED)
                claimed = cv2.resize(mask, (self.width, self.height), interpolation=cv2.INTER_NEAREST) > 0
        # Disjoint mask ownership. A lower confidence box covering two
        # subjects cannot transfer the first subject's depth into the other.
        result = []
        for det, mask in sorted(zip(proposals, masks), key=lambda pair: -pair[0]["conf"]):
            m = mask.astype(bool) & ~claimed
            if m.sum() < 0.10 * area(det["box"]):
                continue
            measurement = self._lift(frame, det, m, depth, rgb)
            if measurement is None:
                continue
            result.append(measurement)
            claimed |= m
        return result

    def _lift(self, frame, det, mask, depth, rgb):
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        bbox = [x, y, x + w, y + h]
        if min(x, y, self.width - x - w, self.height - y - h) < 2 or overlap(bbox, det["box"]) < 0.50 * area(
            det["box"]
        ):
            return None
        if area(bbox) > 1.5 * area(det["box"]):
            return None
        step = max(1, self.width // 420)
        yy, xx = np.nonzero(mask[::step, ::step])
        yy, xx = yy * step, xx * step
        z = depth[yy, xx]
        valid = np.isfinite(z) & (z > 0.35) & (z < 12)
        if valid.sum() < 32:
            return None
        mid = np.median(z[valid])
        valid &= np.abs(z - mid) <= max(0.32, 0.10 * mid)
        if valid.sum() < 32 or valid.mean() < 0.30:
            return None
        z = z[valid]
        camera = np.column_stack((xx[valid], yy[valid], np.ones(len(z)))) @ self.inv_k.T * z[:, None]
        pose = self.poses[frame]
        points = camera @ pose[:3, :3].T + pose[:3, 3]
        p10, p90 = np.percentile(points, [10, 90], axis=0)
        zref = float(np.median(z))
        real_height = zref * h / self.k[1, 1]
        real_width = zref * w / self.k[0, 0]
        chair = det["instance_type"] == "chair"
        if not (0.42 < real_height < 1.95 and 0.28 < real_width < (1.48 if chair else 3.2)):
            return None
        patch = mask[y : y + h, x : x + w]
        upper = patch[: h // 2].mean()
        lower = patch[3 * h // 4 :].mean()
        upright = bool(upper > 0.26 and lower < 0.66 * upper and p90[2] - p10[2] > 0.25)
        positives, holes = _polygons(mask)
        if not positives:
            return None
        luma = np.percentile(rgb[yy[valid], xx[valid]].mean(axis=1), 25)
        quality = det["conf"] + 0.22 * valid.mean() + 0.25 * min(1.0, h / (0.52 * self.height))
        if not chair:
            quality += 0.15 * upright
        view = {
            "frame_idx": frame,
            "box": bbox,
            "polygons": positives,
            "exclude_polygons": holes,
            "source": "gdino_sam2_rgbd",
            "instance_type": det["instance_type"],
            "phrase": det["phrase"],
            "conf": round(det["conf"], 5),
            "quality": round(float(quality), 5),
            "truncated": False,
            "position_m": np.median(points, axis=0).round(4).tolist(),
            "dimensions_m": np.maximum(0.08, p90 - p10).round(4).tolist(),
            "depth_m": round(zref, 4),
            "mask_pixels": int(mask.sum()),
            "depth_samples": len(points),
            "upright_panel": upright,
            "luma_q25": round(float(luma), 2),
        }
        return view, _voxel(points)

    def _project(self, frame, cloud, depth):
        pose = self.poses[frame]
        cam = (cloud - pose[:3, 3]) @ pose[:3, :3]
        cam = cam[cam[:, 2] > 0.35]
        z = cam[:, 2]
        x, y = np.rint((cam @ self.k.T)[:, :2] / z[:, None]).astype(np.int32).T
        ok = (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
        x, y, z = x[ok], y[ok], z[ok]
        seen = np.abs(depth[y, x] - z) <= np.maximum(0.20, 0.055 * z)
        if seen.sum() < 12:
            return None
        mask = np.zeros(((self.height + 3) // 4, (self.width + 3) // 4), np.uint8)
        mask[y[seen] // 4, x[seen] // 4] = 1
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        x, y, w, h = cv2.boundingRect(mask)
        lo, hi = np.percentile(z[seen], [5, 95])
        return cv2.integral(mask), int(mask.sum()), [x * 4, y * 4, (x + w) * 4, (y + h) * 4], lo - 0.32, hi + 0.32

    @staticmethod
    def _assign(obs, groups, projected):
        hits = []
        box = obs["box"]
        x, y = max(0, math.floor(box[0] / 4)), max(0, math.floor(box[1] / 4))
        for j, (group, support) in enumerate(zip(groups, projected)):
            if support is None or obs.get("instance_type") not in (None, group["kind"]):
                continue
            integral, visible, bounds, lo, hi = support
            if not lo <= obs["depth_m"] <= hi:
                continue
            r = min(math.ceil(box[2] / 4), integral.shape[1] - 1)
            b = min(math.ceil(box[3] / 4), integral.shape[0] - 1)
            if r <= x or b <= y:
                continue
            n = int(integral[b, r] - integral[b, x] - integral[y, r] + integral[y, x])
            dens = n / max(1, (r - x) * (b - y))
            cover = n / visible
            if n < 5 or dens < 0.15:
                continue
            if not obs.get("instance_type") and area(box) > 1.65 * area(bounds):
                continue
            part = cover < 0.48 or area(box) < 0.37 * area(bounds)
            score = 0.7 * dens + 0.3 * cover
            hits.append((score, j, part))
        hits.sort(reverse=True)
        if not hits:
            return None, "unsupported"
        if len(hits) > 1 and hits[1][0] > 0.64 * hits[0][0]:
            return None, "ambiguous_overlap"
        return hits[0][1], "parts" if hits[0][2] else "main"

    def __call__(self, tracks):
        by_frame = defaultdict(list)
        subjects = [
            t
            for t in tracks
            if t["class_name"] == "furniture" and not t.get("furniture_review") and t.get("observations")
        ]
        self.audit["input_tracks"] = len(subjects)
        if not subjects:
            return None
        for row in subjects:
            for obs in _evidence(row):
                by_frame[obs["frame_idx"]].append((row["track_id"], obs))
        frames = self._frames(by_frame)
        self.audit["sampled_frames"] = frames
        samples = [pair for frame in frames for pair in self._views(frame)]
        self.audit["measured_views"] = len(samples)
        groups = _groups(samples, self.poses)
        held = []
        for frame, items in sorted(by_frame.items()):
            support = []
            if frame in self.poses and groups:
                depth = self._depth(frame)
                support = [self._project(frame, g["cloud"], depth) for g in groups]
            for tid, obs in items:
                key = [obs["source_track_id"], frame]
                j, reason = self._assign(obs, groups, support)
                if j is None:
                    held.append({"key": key, "reason": reason})
                else:
                    groups[j][reason].append((tid, key))
        resolved = []
        context_views = []
        used = set()
        for group in groups:
            main = group["main"]
            if len({k[1] for _, k in main}) < 2:
                held.extend({"key": k, "reason": "sparse_subject"} for _, k in main + group["parts"])
                continue
            choices = [tid for tid, _ in Counter(tid for tid, _ in main).most_common()]
            owner = next((tid for tid in choices if tid not in used), choices[0])
            used.add(owner)
            precise, farther = _near_views(group["views"], self.poses)
            context_views.extend({"template_track_id": owner, **v} for v in farther)
            resolved.append(
                {
                    "template_track_id": owner,
                    "instance_type": group["kind"],
                    "main_keys": [k for _, k in main],
                    "part_keys": [k for _, k in group["parts"]],
                    "evidence": precise,
                }
            )
        self.audit["held_reasons"] = dict(Counter(v["reason"] for v in held))
        self.audit["context_views"] = context_views
        return {"consumed_track_ids": [r["track_id"] for r in subjects], "instances": resolved, "held": held}

    def annotate(self, tracks):
        instances = []
        for row in tracks:
            if not row.get("furniture_reconstructed") or row.get("furniture_review"):
                continue
            views = row["instance_views"]
            row["furniture_auto"] = _identity(views)
            instances.append(
                {
                    "track_id": row["track_id"],
                    "instance_type": row["instance_type"],
                    **row["furniture_auto"],
                    "baseline_m": round(_separation(views, self.poses), 4),
                    "part_observations": sum(len(s["observations"]) for s in row["parts"]),
                }
            )
        self.audit["instances"] = instances
        self.audit["type_counts"] = dict(Counter(r["instance_type"] for r in instances))
        return tracks
