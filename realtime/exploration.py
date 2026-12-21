"""Causal RGB-D excursions, closure checks and immutable localization map revisions.

Coordinates are camera-to-map (metres). Only a verified return to the input map
can turn an unanchored track into global poses and a reusable map extension.
"""
from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from dynamic_mask import mask_depth


def _write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)


def _pcd(path, points):
    with path.open("wb") as f:
        f.write((
            "VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
            f"WIDTH {len(points)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n"
            f"POINTS {len(points)}\nDATA binary\n"
        ).encode("ascii"))
        np.asarray(points, dtype="<f4").tofile(f)


def _close(raw, anchor):
    """Blend the left- and right-anchored measurements at each camera centre."""
    residual = anchor @ np.linalg.inv(raw[-1])
    rvec = cv2.Rodrigues(residual[:3, :3])[0]
    angle = float(np.degrees(np.linalg.norm(rvec)))
    drift = float(np.linalg.norm(raw[-1, :3, 3] - anchor[:3, 3]))
    length = float(np.linalg.norm(np.diff(raw[:, :3, 3], axis=0), axis=1).sum())
    checks = dict(closure_error_m=round(drift, 4), closure_angle_deg=round(angle, 3),
                  length_m=round(length, 3))
    if drift > min(2., 0.4 + 0.06 * length) or angle > 10.:
        return None, checks
    right = residual @ raw
    result = raw.copy()
    for i, alpha in enumerate(np.linspace(0., 1., len(raw))):
        result[i, :3, :3] = cv2.Rodrigues(alpha * rvec)[0] @ raw[i, :3, :3]
        result[i, :3, 3] += alpha * (right[i, :3, 3] - raw[i, :3, 3])
    return result, checks


def _longest_run(mask):
    edge = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return max(zip(edge[::2], edge[1::2]), key=lambda x: x[1] - x[0], default=(0, 0))


def _transform(points, pose):
    return (points @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)


def _fuse(views, voxel=0.12):
    """Each sampled depth frame may vote only once per voxel."""
    batches = [np.unique(np.floor(x / voxel).astype(np.int32), axis=0) for x in views]
    if len(batches) < 2:
        return np.empty((0, 3), np.float32)
    voxels, counts = np.unique(np.concatenate(batches), axis=0, return_counts=True)
    return ((voxels[counts >= 2] + .5) * voxel).astype(np.float32)


@dataclass
class _View:
    slot: int
    xyz: np.ndarray
    jpeg: np.ndarray
    features: tuple | None


def _sample(loc, slot, rgb, depth, boxes):
    import torch
    from PIL import Image

    clean = mask_depth(depth, boxes)
    step = max(1, int(round(clean.shape[1] / 120)))
    v, u = np.mgrid[step//2:clean.shape[0]:step, step//2:clean.shape[1]:step]
    z = clean[v, u]
    keep = (z > 0.6) & (z < 10.)
    xyz = np.column_stack(((u[keep] - loc.k[0, 2]) / loc.k[0, 0],
                           (v[keep] - loc.k[1, 2]) / loc.k[1, 1],
                           np.ones(keep.sum()))) * z[keep, None]
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise OSError("cannot encode exploration evidence")
    bundle = None
    # Save only sparse features and sampled local geometry during the outage.
    # CLIP retrieves candidates, masked 3-D correspondences verify them by PnP.
    with torch.inference_mode():
        local, points = loc._lift_query_points(loc._extract_sp(rgb), clean, np.eye(4))
        if len(points) >= 40:
            image = loc.clip_preprocess(Image.fromarray(rgb)).unsqueeze(0).to(loc.device)
            clip = loc.clip_model.encode_image(image)
            clip = clip / clip.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            bundle = (local["keypoints"][0].cpu().numpy(),
                      local["descriptors"][0].cpu().numpy().astype(np.float16),
                      local["keypoint_scores"][0].cpu().numpy().astype(np.float16),
                      points, clip[0].float().cpu().numpy())
    return _View(slot, xyz.astype(np.float32), jpeg, bundle)


def _publish(target, loc, manifest, points, features):
    """Commit all four OnlineRelocalizer inputs together. Never edit a parent."""
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".build-") as temp:
        root = Path(temp)
        kpts, desc, scores, pts, clips = zip(*features)
        offsets = loc.kf_offsets[-1] + np.cumsum([len(x) for x in kpts])
        np.savez(root / "superpoint_kfs.npz",
                 keypoints=np.concatenate([loc.kf_kpts, *kpts]),
                 descriptors=np.concatenate([loc.kf_descs, *desc]),
                 scores=np.concatenate([loc.kf_scores, *scores]),
                 pts3d_map=np.concatenate([loc.kf_pts3d, *pts]),
                 offsets=np.concatenate([loc.kf_offsets, offsets]))
        np.save(root / "clip_descs.npy", np.vstack([loc.clip_descs, *clips]))
        _pcd(root / "map_v1.pcd", np.vstack([loc.surface.tree.data, *points]))
        manifest["num_keyframes"] = len(manifest["keyframe_indices"])
        manifest["total_valid_3d_keypoints"] = int(offsets[-1])
        _write_json(root / "manifest.json", manifest)
        root.rename(target)


class ExplorationTracker:
    """Observe one live pose record before its backfilled list is consumed."""

    def __init__(self, reloc, out_dir, session_id, map_index_dir):
        self.loc = reloc
        self.sid = session_id
        self.root = Path(out_dir).resolve() / "exploration"
        self.root.mkdir(parents=True, exist_ok=True)
        self.target = self.root / "map_index"
        self.source = Path(map_index_dir).resolve()
        if self.target.exists() or (self.root / "summary.json").exists():
            raise FileExistsError(f"Use a new exploration output directory: {self.root}")
        self.manifest = json.loads((self.source / "manifest.json").read_text())
        self.parent = self.manifest.get("map_revision", self.manifest["map_version"])
        self.revision = self.parent
        self.areas = self.manifest.setdefault("explored_areas", [])
        self.area_by_kf = {kf: area for area in self.areas for kf in area["keyframe_ids"]}
        self.matches = {}
        self.events = []
        self.candidates = []
        self.clouds, self.features = [], []
        self.surface_xy = cKDTree(reloc.surface.tree.data[:, :2]) if reloc.surface else None
        self.prev = self.frame = self.time = self.last_anchor = None
        self.track, self.views = [], []
        self.summary = None

    def _event(self, area_id, status, idx, timestamp, position, jpeg, **details):
        evidence = self.root / f"{idx:06d}.jpg"
        evidence.write_bytes(jpeg.tobytes())
        summary = ("在原底图覆盖范围外发现新区域，已返回已知区域并完成扩图。"
                   if status == "confirmed" else "再次到达此前探索并写入底图的区域。")
        meta = dict(area_id=area_id, status=status, frame_idx=idx,
                    map_revision=self.revision, parent_revision=self.parent,
                    confirmed_at_frame=self.frame, **details)
        self.events.append(dict(event_id=f"new_area:{self.sid}:{idx:06d}",
                                session_id=self.sid, event_type="new_area",
                                event_time_s=timestamp, timestamp_end=details["timestamp_end"],
                                position_m=position.tolist(), summary_zh=summary,
                                evidence_paths=[str(evidence)], confidence=None,
                                human_review="pending", metadata=meta))
        _write_json(self.root / "events.json", self.events)

    def _revisit(self, rec, rgb, pose):
        area = self.area_by_kf.get(rec.get("matched_kf"))
        if not area or rec["inliers"] < 25 or not rec["method"].startswith("map_"):
            return
        area_id = area["area_id"]
        if any(e["metadata"]["area_id"] == area_id for e in self.events):
            return
        # Verify several distinct visual anchors in the core of the extension.
        distance = np.linalg.norm(np.asarray(area["core_xy"]) - pose[:2, 3], axis=1).min()
        if distance > 2.5:
            return
        hits = self.matches.setdefault(area_id, [])
        if hits and self.frame - hits[-1][0] > 50:
            hits.clear()
        hits.append((self.frame, self.time, rec["matched_kf"]))
        if len(hits) >= 3 and len({hit[2] for hit in hits}) >= 2:
            ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if not ok:
                raise OSError("cannot encode revisit evidence")
            self._event(area_id, "revisit", self.frame, hits[0][1], pose[:3, 3], jpeg,
                        frame_start=hits[0][0], frame_end=self.frame, timestamp_end=self.time,
                        matched_kfs=sorted({hit[2] for hit in hits}))

    def observe(self, rec, rgb, depth, timestamp, dynamic_boxes=None, *, load_images=None):
        """Replay may defer this frame's RGB-D decode until the image pair is needed."""
        if self.summary is not None:
            raise RuntimeError("observation after finish()")
        if self.surface_xy is None:
            return []
        count = len(self.events)
        idx, timestamp = int(rec["frame_idx"]), float(timestamp)
        if self.frame is not None and (idx != self.frame + 1 or not 0 <= timestamp - self.time <= .5):
            self._stop("input_gap")
            self.prev = self.last_anchor = None
            self.matches.clear()
        self.frame, self.time = idx, timestamp
        pose = None if rec.get("pose") is None else np.asarray(rec["pose"], dtype=float)
        anchor = pose is not None and rec["method"].startswith("map_")
        if pose is not None and rec.get("matched_kf") in self.area_by_kf:
            if rgb is None:
                rgb, depth = load_images()
            self._revisit(rec, rgb, pose)
        if anchor:
            self.last_anchor = idx
        if not self.track and not anchor and self.prev is not None:
            if pose is None or self.surface_xy.query(pose[:2, 3])[0] > 3.:
                self.track.append(self.prev)
                prior_rgb, prior_depth, prior_boxes, loader = self.previous_images
                if prior_rgb is None:
                    prior_rgb, prior_depth = loader()
                self.previous_flow = self.loc.flow.prepare(prior_rgb, prior_depth, prior_boxes)
        if self.track:
            # A weak intervening map lock can already have delivered some
            # regular backfills. Remember them even if closure happens later.
            for item in rec.get("backfilled", ()):
                slot = item["frame_idx"] - self.track[0]["idx"]
                if 0 <= slot < len(self.track):
                    self.track[slot]["recovered"] = True
            if rgb is None:
                rgb, depth = load_images()
            current = self.loc.flow.prepare(rgb, depth, dynamic_boxes)
            step = self.loc.flow.estimate(self.previous_flow, current)
            if step is None or len(self.track) >= 1200:
                self._stop("flow_failed" if step is None else "limit")
            else:
                predicted = self.track[-1]["pose"] @ step["pose"]
                self.track.append(dict(idx=idx, timestamp=timestamp, pose=predicted,
                                       lost=pose is None, inliers=int(step["inliers"]),
                                       residual=float(step["depth_residual_m"])))
                self.previous_flow = current
                if anchor and rec.get("inliers", 0) >= 25:
                    self._complete(rec, pose)
                elif (len(self.track) - 1) % 10 == 1:
                    self.views.append(_sample(self.loc, len(self.track)-1, rgb, depth, dynamic_boxes))
        self.prev = None
        if not self.track and pose is not None and self.last_anchor is not None and idx - self.last_anchor <= 80:
            self.prev = dict(idx=idx, timestamp=timestamp, pose=pose, lost=False)
            # Keep input references until the next frame. No image processing
            # on the fully localized path, including during replay.
            self.previous_images = (rgb, depth, dynamic_boxes, load_images)
        return self.events[count:]

    def _save(self, status, poses, cloud, **checks):
        begin, end = self.track[0]["idx"], self.track[-1]["idx"]
        directory = self.root / f"{begin:06d}-{end:06d}"
        directory.mkdir(exist_ok=False)
        path, pcd = directory / "trajectory.npz", directory / "cloud.pcd"
        np.savez(path, frame_idx=[x["idx"] for x in self.track],
                 timestamps=[x["timestamp"] for x in self.track],
                 raw=[x["pose"] for x in self.track], poses=poses,
                 lost=[x["lost"] for x in self.track])
        _pcd(pcd, cloud)
        info = dict(status=status, start=begin, end=end, trajectory_path=str(path),
                    cloud_path=str(pcd), points=len(cloud), **checks)
        self.candidates.append(info)
        _write_json(directory / "checks.json", info)
        return info

    def _stop(self, reason, **checks):
        if len(self.track) >= 15:
            raw = np.asarray([x["pose"] for x in self.track])
            cloud = _fuse([_transform(v.xyz, raw[v.slot]) for v in self.views])
            self._save("pending", raw, cloud, reason=reason, **checks)
        self.track, self.views = [], []

    def _complete(self, rec, anchor):
        if len(self.track) < 15:
            self._stop("short")
            return
        raw = np.asarray([x["pose"] for x in self.track])
        poses, checks = _close(raw, anchor)
        if poses is None:
            self._stop("closure_rejected", **checks)
            return
        distances = self.surface_xy.query(poses[:, :2, 3])[0]
        left, right = _longest_run(distances > 5.)
        checks.update(max_distance_to_map_m=round(float(distances.max()), 3),
                      outside_frames=int(right-left))
        if right-left < 15:
            self._stop("inside_coverage", **checks)
            return
        path = poses[left:right, :2, 3]
        for area in self.areas:
            if np.mean(cKDTree(area["core_xy"]).query(path)[0] < 3.) > .5:
                self._stop("overlap", **checks)
                return
        cloud = _fuse([_transform(v.xyz, poses[v.slot]) for v in self.views])
        # Preserve the original map near existing surfaces. Keep only voxels
        # supported by multiple views and extending beyond existing geometry.
        cloud = cloud[self.loc.surface.tree.query(cloud, distance_upper_bound=.3)[0] > .3]
        qualified = [v for v in self.views if v.features is not None]
        evidence = max((v for v in qualified if left <= v.slot < right),
                       key=lambda v: distances[v.slot], default=None)
        if (evidence is None or len(qualified) < 3 or len(cloud) < 200
                or self.surface_xy.query(anchor[:2, 3])[0] > 3.
                or (self.surface_xy.query(cloud[:, :2])[0] > 3.).sum() < 100):
            self._stop("insufficient_support", **checks)
            return
        begin, end = self.track[left], self.track[right-1]
        area_id = f"area:{self.sid}:{begin['idx']:06d}"
        info = self._save("confirmed", poses, cloud, area_id=area_id, **checks)
        self._extend(area_id, qualified, cloud, poses, path)
        recovered = rec.setdefault("backfilled", [])
        for row, pose in zip(self.track, poses):
            if not row["lost"] or row.get("recovered"):
                continue
            recovered.append(dict(frame_idx=row["idx"], status="localized",
                                  method="exploration_backfill", recovered_at_frame=self.frame,
                                  matched_kf=None, inliers=row["inliers"], area_id=area_id,
                                  depth_residual_m=row["residual"], elapsed_ms=0.,
                                  pose=pose.tolist()))
        recovered.sort(key=lambda r: r["frame_idx"])
        self._event(area_id, "confirmed", self.track[evidence.slot]["idx"],
                    begin["timestamp"], poses[evidence.slot, :3, 3], evidence.jpeg,
                    frame_start=begin["idx"], frame_end=end["idx"], timestamp_end=end["timestamp"],
                    trajectory_path=info["trajectory_path"], cloud_path=info["cloud_path"],
                    points=len(cloud), keyframes=len(qualified), **checks)
        self.track, self.views = [], []

    def _extend(self, area_id, views, cloud, poses, path):
        m = self.manifest
        self.revision = f"{self.parent}+{self.sid}"
        m.update(parent_revision=self.parent, map_revision=self.revision)
        ids = []
        next_id = max(1_000_000_000, max(m["keyframe_indices"]) + 1)
        for view in views:
            pose, row = poses[view.slot], self.track[view.slot]
            kpts, desc, scores, xyz, clip = view.features
            self.features.append((kpts, desc, scores, _transform(xyz, pose), clip))
            ids.append(next_id)
            m["keyframe_indices"].append(next_id)
            m["keyframe_timestamps"].append(row["timestamp"])
            m["keyframe_poses"].append(pose.tolist())
            next_id += 1
        self.clouds.append(cloud)
        self.areas.append(dict(area_id=area_id, session_id=self.sid,
                               keyframe_ids=ids, core_xy=path[::5].round(4).tolist(),
                               source_frames=[self.track[v.slot]["idx"] for v in views]))

    def finish(self):
        if self.summary is not None:
            return self.summary
        self._stop("no_return_anchor")
        if self.features:
            _publish(self.target, self.loc, self.manifest, self.clouds, self.features)
        _write_json(self.root / "events.json", self.events)
        summary = dict(session_id=self.sid, enabled=self.surface_xy is not None,
                       parent_revision=self.parent, revision=self.revision,
                       map_index_dir=str(self.target if self.features else self.source),
                       events=self.events, candidates=self.candidates,
                       added_keyframes=len(self.features), added_points=sum(map(len, self.clouds)))
        _write_json(self.root / "summary.json", summary)
        self.summary = summary
        return summary
