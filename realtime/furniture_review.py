"""Resolve dense furniture from checked instance masks and recorded RGB-D poses."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from perception_tracker import is_truncated


class FurnitureReview:
    """Retain original detector evidence while rebuilding verified subjects.

    A review describes the photographed site and foreground pixels in original
    frames. It has no dependency on raw detector IDs or reference odometry.
    """

    grid_size = 4

    @classmethod
    def from_file(cls, path, dataset, poses, camera_k, *, session_id):
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
        if spec["session_id"] != session_id:
            raise ValueError("Furniture review is for another recording")
        return cls(spec, dataset, poses, camera_k)

    def __init__(self, spec, dataset, poses, camera_k):
        self.spec = spec
        self.dataset = Path(dataset)
        self.poses = poses
        self.k = np.asarray(camera_k, dtype=float)
        camera = json.loads((self.dataset / "camera_info.json").read_text())
        self.w, self.h = int(camera["width"]), int(camera["height"])
        self.grid_w = (self.w + self.grid_size - 1) // self.grid_size
        self.grid_h = (self.h + self.grid_size - 1) // self.grid_size
        self.start, self.end = spec["frame_window"]
        self.radius = float(spec["radius_m"])
        if not 0 <= self.start <= self.end or not 0.3 <= self.radius <= 2:
            raise ValueError("Invalid furniture review scope")
        if not spec["instances"] or len({i["entity_id"] for i in spec["instances"]}) != len(spec["instances"]):
            raise ValueError("Expected distinct reviewed furniture identities")

    def depth(self, frame):
        depth = np.load(self.dataset / "depth" / f"{frame:06d}.npy", mmap_mode="r")
        if depth.shape != (self.h, self.w):
            raise ValueError(f"Unexpected RGB-D shape for frame {frame}")
        return depth

    def mask(self, view):
        left, top, right, bottom = view["box"]
        if not 0 <= left < right <= self.w or not 0 <= top < bottom <= self.h:
            raise ValueError(f"Invalid reviewed box for frame {view['frame_idx']}")
        mask = np.zeros((self.h, self.w), dtype=np.uint8)
        for key, value in (("polygons", 1), ("exclude_polygons", 0)):
            for points in view.get(key, []):
                poly = np.asarray(points, dtype=np.int32)
                if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3 or (
                    np.any(poly < (left, top)) or np.any(poly > (right, bottom))
                ):
                    raise ValueError(f"Invalid reviewed polygon for frame {view['frame_idx']}")
                cv2.fillPoly(mask, [poly], value)
        return mask

    def lift_view(self, view):
        frame = view["frame_idx"]
        if not self.start <= frame <= self.end or frame not in self.poses:
            raise ValueError(f"Missing in-scope localized furniture view f{frame}")
        depth = self.depth(frame)
        mask = self.mask(view)
        y, x = np.nonzero(mask[::4, ::4])
        x, y = x * 4, y * 4
        z = depth[y, x]
        valid = np.isfinite(z) & (z > .35) & (z < 12)
        if np.count_nonzero(valid) < 25:
            return None
        depth_center = float(np.median(z[valid]))
        # See-through mesh and a reflective window can return the back wall.
        valid &= np.abs(z - depth_center) <= max(.30, .10 * depth_center)
        if np.count_nonzero(valid) < 25:
            return None
        z = z[valid]
        camera_points = np.column_stack((x[valid], y[valid], np.ones(len(z)))) @ np.linalg.inv(self.k).T * z[:, None]
        pose = self.poses[frame]
        points = camera_points @ pose[:3, :3].T + pose[:3, 3]
        bbox = view["box"]
        truncated = is_truncated(bbox, self.w, self.h)
        p10, p90 = np.percentile(points, (10, 90), axis=0)
        coverage = float(np.mean(valid))
        evidence = {
            **view,
            "position_m": np.median(points, axis=0).round(4).tolist(),
            "dimensions_m": np.maximum(.10, p90 - p10).round(4).tolist(),
            "depth_m": round(float(np.median(z)), 4),
            "conf": round(coverage, 5),
            "quality": round(coverage + (0 if truncated else 1) + .05 * min(1, len(points) / 400), 5),
            "truncated": truncated,
        }
        return evidence, points

    def reconstruct(self, instance):
        frames = [row["frame_idx"] for row in instance["views"]]
        if len(set(frames)) != len(frames):
            raise ValueError("Review views must be distinct frames")
        accepted = [result for view in instance["views"] if (result := self.lift_view(view)) is not None]
        centers = np.asarray([view["position_m"] for view, _ in accepted])
        if len(centers) < 3:
            raise ValueError(f"Insufficient RGB-D evidence for {instance['entity_id']}")
        mid = np.median(centers, axis=0)
        consistent = [item for item, point in zip(accepted, centers) if np.linalg.norm(point - mid) <= .52]
        camera_centers = [self.poses[view["frame_idx"]][:3, 3] for view, _ in consistent]
        if len(consistent) < 3 or max(np.linalg.norm(a - b) for a in camera_centers for b in camera_centers) < .20:
            raise ValueError(f"Review needs agreeing, separated viewpoints for {instance['entity_id']}")
        views, clouds = zip(*consistent)
        cloud = np.concatenate(clouds)
        # Grid the source cloud so close-up frames do not dominate the reprojection.
        _, keep = np.unique(np.floor(cloud / .02).astype(np.int32), axis=0, return_index=True)
        return list(views), cloud[keep], np.median([view["position_m"] for view in views], axis=0)

    def project(self, frame, cloud, depth):
        pose = self.poses[frame]
        camera = (cloud - pose[:3, 3]) @ pose[:3, :3]
        camera = camera[camera[:, 2] > .35]
        z = camera[:, 2]
        uv = np.rint((camera @ self.k.T)[:, :2] / z[:, None]).astype(np.int32)
        x, y = uv.T
        inside = (x >= 0) & (x < self.w) & (y >= 0) & (y < self.h)
        x, y, z = x[inside], y[inside], z[inside]
        seen = np.abs(depth[y, x] - z) <= np.maximum(.20, .05 * z)
        if np.count_nonzero(seen) < 12:
            return None
        mask = np.zeros((self.grid_h, self.grid_w), dtype=np.uint8)
        mask[y[seen] // self.grid_size, x[seen] // self.grid_size] = 1
        mask = cv2.dilate(mask, np.ones((3, 3), dtype=np.uint8))
        return cv2.integral(mask), int(mask.sum()), np.percentile(z[seen], (5, 95))

    def box_support(self, obs, projected):
        left, top, right, bottom = obs["box"]
        unit = self.grid_size
        x, y = max(0, left // unit), max(0, top // unit)
        r, b = min(self.grid_w, (right + unit - 1) // unit), min(self.grid_h, (bottom + unit - 1) // unit)
        area = (r - x) * (b - y)
        if area <= 0:
            return []
        hits = []
        for index, projection in enumerate(projected):
            if projection is None:
                continue
            integral, full_area, (low, high) = projection
            n = int(integral[b, r] - integral[y, r] - integral[b, x] + integral[y, x])
            precision, recall = n / area, n / full_area
            if n >= 5 and (precision >= .20 or recall >= .14):
                hits.append((index, precision, recall, low - .30 <= obs["depth_m"] <= high + .30))
        return hits

    @staticmethod
    def raw_evidence(row):
        yield from row["observations"]
        yield from row.get("duplicate_observations", [])
        for part in row.get("parts", []):
            yield from part["observations"]

    def __call__(self, tracks):
        instances = self.spec["instances"]
        recon = [self.reconstruct(instance) for instance in instances]
        centers = np.asarray([center for _, _, center in recon])
        candidate_rows = []
        by_frame = {}
        for row in tracks:
            if row["class_name"] != "furniture" or min(np.linalg.norm(centers[:, :2] - row["position_m"][:2], axis=1)) > self.radius:
                continue
            observations = list(self.raw_evidence(row))
            in_scope = sum(self.start <= obs["frame_idx"] <= self.end for obs in observations)
            if in_scope * 2 <= len(observations):
                continue
            candidate_rows.append(row["track_id"])
            for obs in observations:
                by_frame.setdefault(obs["frame_idx"], []).append((row["track_id"], obs))
        buckets = [{"main": [], "part": []} for _ in instances]
        held = []
        for frame, pairs in sorted(by_frame.items()):
            if frame in self.poses and self.start <= frame <= self.end:
                depth = self.depth(frame)
                projections = [self.project(frame, cloud, depth) for _, cloud, _ in recon]
            else:
                projections = []
            for tid, obs in pairs:
                key = (obs["source_track_id"], frame)
                hits = self.box_support(obs, projections)
                if len(hits) == 1 and hits[0][1] >= .18 and hits[0][3]:
                    index, precision, recall, _ = hits[0]
                    bucket = "main" if recall >= .48 else "part"
                    buckets[index][bucket].append((tid, key, precision + recall, obs))
                else:
                    reason = ("mixed_instances" if len(hits) > 1 else "unverified_view" if not projections
                              else "no_exclusive_surface_support")
                    held.append({"key": key, "reason": reason})
        resolved = []
        unused = set(candidate_rows)
        for instance, (views, _, _), bucket in zip(instances, recon, buckets):
            main, parts = bucket["main"], bucket["part"]
            if not main and parts:
                # A verified independent view can establish a whole object
                # even when every original box was only a fragment.
                item = max(range(len(parts)), key=lambda index: parts[index][2])
                main.append(parts.pop(item))
            if not main:
                raise ValueError(f"No original furniture evidence associated with {instance['entity_id']}")
            order = Counter(item[0] for item in main + parts).most_common()
            template = next((tid for tid, _ in order if tid in unused), order[0][0])
            unused.discard(template)
            resolved.append({
                "template_track_id": template,
                "instance_type": instance["instance_type"],
                "main_keys": [item[1] for item in main],
                "part_keys": [item[1] for item in parts],
                "evidence": views,
                "furniture_review": {
                    "review_id": self.spec["review_id"],
                    **{key: instance[key] for key in ("entity_id", "name", "link_kind")},
                },
            })
        return {"consumed_track_ids": candidate_rows, "instances": resolved, "held": held}
