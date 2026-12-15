#!/usr/bin/env python3
"""Step 2: Online visual relocalizer against map_v1 (zero query-pose cheating).

Hybrid strategy:
  - Global relocalization (startup / lost): OpenCLIP top-K -> SuperPoint + LightGlue -> PnP + depth check
  - Local map anchoring (periodic while localized): nearby map_v1 keyframes -> LightGlue -> PnP + depth check
  - Frame-to-frame RGB-D VO bridging: bridges brief occlusions / appearance changes between map anchors
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from workspace_paths import CROSS_SESSION, HERE, PROJECT

MODELS_DIR = PROJECT / "daaam-runtime/models"

os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "lightglue"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def rotation_angle_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    rel = r1.T @ r2
    tr = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(tr)))


def sample_depth_fast(depth: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    ui = np.clip(np.round(u).astype(np.int32), 0, w - 1)
    vi = np.clip(np.round(v).astype(np.int32), 0, h - 1)
    z = depth[vi, ui].astype(np.float32)
    z[~np.isfinite(z) | (z <= 0.4) | (z >= 25.0)] = 0.0
    return z


def _interp_se3(t_a: np.ndarray, t_b: np.ndarray, alpha: float) -> np.ndarray:
    """Smooth SE(3) interpolation between two 4x4 poses using Rodrigues/axis-angle."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    r_a, p_a = t_a[:3, :3], t_a[:3, 3]
    r_b, p_b = t_b[:3, :3], t_b[:3, 3]
    r_rel = r_a.T @ r_b
    rvec, _ = cv2.Rodrigues(r_rel)
    r_inc, _ = cv2.Rodrigues(rvec * alpha)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = r_a @ r_inc
    out[:3, 3] = (1.0 - alpha) * p_a + alpha * p_b
    return out


class OnlineRelocalizer:
    def __init__(
        self,
        map_index_dir: Path,
        device_str: str = "cuda:0",
        anchor_interval: int = 5,
        max_vo_streak: int = 80,
        *,
        query_camera: dict | None = None,
    ):
        self.device = torch.device(device_str if torch.cuda.is_available() else "cpu")
        self.anchor_interval = anchor_interval
        self.max_vo_streak = max_vo_streak

        manifest = json.loads((map_index_dir / "manifest.json").read_text())
        map_camera = manifest["camera_info"]
        self.cam = map_camera if query_camera is None else query_camera
        self.k = np.asarray(self.cam["intrinsics"], dtype=np.float64)
        self.orig_w = int(self.cam["width"])
        self.orig_h = int(self.cam["height"])
        if (
            self.orig_w <= 0
            or self.orig_h <= 0
            or self.k.shape != (3, 3)
            or not np.isfinite(self.k).all()
            or self.k[0, 0] <= 0
            or self.k[1, 1] <= 0
        ):
            raise ValueError("Invalid query camera calibration")
        self.sp_w, self.sp_h = int(manifest["sp_size"][0]), int(manifest["sp_size"][1])
        self.sx = self.orig_w / float(self.sp_w)
        self.sy = self.orig_h / float(self.sp_h)
        self.reprojection_scale = min(
            self.orig_w / map_camera["width"], self.orig_h / map_camera["height"]
        )

        self.kf_indices = np.asarray(manifest["keyframe_indices"], dtype=np.int32)
        self.kf_poses = np.asarray(manifest["keyframe_poses"], dtype=np.float64)
        self.kf_origins = self.kf_poses[:, :3, 3]
        self.kf_dirs = self.kf_poses[:, :3, 2]

        self.clip_descs = np.load(map_index_dir / "clip_descs.npy").astype(np.float32)
        sp_data = np.load(map_index_dir / "superpoint_kfs.npz")
        self.kf_kpts = sp_data["keypoints"].astype(np.float32)
        self.kf_descs = sp_data["descriptors"]  # float16
        self.kf_scores = sp_data["scores"]
        self.kf_pts3d = sp_data["pts3d_map"].astype(np.float32)
        self.kf_offsets = sp_data["offsets"].astype(np.int64)

        self._load_models()
        self.reset()

    def _load_models(self):
        import open_clip
        from lightglue import LightGlue, SuperPoint

        ckpt = Path.home() / ".cache/clip/ViT-B-16.pt"
        self.clip_model = torch.jit.load(str(ckpt), map_location=self.device)
        self.clip_model.eval()
        self.clip_preprocess = open_clip.image_transform(224, is_train=False)

        self.sp = SuperPoint(max_num_keypoints=768).eval().to(self.device)
        self.lg = LightGlue(features="superpoint", depth_confidence=0.9, width_confidence=0.95).eval().to(self.device)

    def reset(self):
        self.last_pose: np.ndarray | None = None
        self.last_frame_idx: int = -1
        self.last_map_pose: np.ndarray | None = None
        self.last_map_frame_idx: int = -1
        self.vo_streak: int = 0
        self.prev_sp: dict | None = None
        self.prev_pts3d_map: np.ndarray | None = None
        # Lost-window local VO ring buffer for retroactive backfill upon relock
        self.lost_anchor_pose: np.ndarray | None = None
        self.lost_anchor_frame: int = -1
        self.lost_vo_pose: np.ndarray | None = None
        self.lost_vo_sp: dict | None = None
        self.lost_vo_pts3d: np.ndarray | None = None
        self.lost_window: list[dict] = []  # [{"frame_idx": int, "rel_pose": np.ndarray | None}]

    @torch.no_grad()
    def _extract_sp(self, rgb: np.ndarray) -> dict:
        small = cv2.resize(rgb, (self.sp_w, self.sp_h), interpolation=cv2.INTER_AREA)
        img_t = torch.from_numpy(small).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(self.device)
        feats = self.sp.extract(img_t)
        return {
            "keypoints": feats["keypoints"],  # [1, N, 2]
            "descriptors": feats["descriptors"],  # [1, N, 256]
            "keypoint_scores": feats["keypoint_scores"],
            "image_size": torch.tensor([[self.sp_w, self.sp_h]], device=self.device, dtype=torch.float32),
        }

    @torch.no_grad()
    def _clip_topk(self, rgb: np.ndarray, k: int = 5) -> list[int]:
        tensor = self.clip_preprocess(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        feat = self.clip_model.encode_image(tensor)
        feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        q = feat.float().cpu().numpy()[0]
        sims = self.clip_descs @ q
        top = np.argsort(-sims)[:k]
        return [int(i) for i in top]

    def _local_kf_candidates(self, pose: np.ndarray, k: int = 3) -> list[int]:
        pos = pose[:3, 3]
        fwd = pose[:3, 2]
        dists = np.linalg.norm(self.kf_origins - pos, axis=1)
        dots = np.clip(self.kf_dirs @ fwd, -1.0, 1.0)
        angs = np.degrees(np.arccos(dots))
        mask = (dists <= 12.0) & (angs <= 65.0)
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            idxs = np.argsort(dists)[:k]
            return [int(i) for i in idxs]
        score = dists[idxs] + 0.08 * angs[idxs]
        order = idxs[np.argsort(score)[:k]]
        return [int(i) for i in order]

    def _get_kf_feats(self, kf_slot: int) -> tuple[dict, np.ndarray]:
        a, b = int(self.kf_offsets[kf_slot]), int(self.kf_offsets[kf_slot + 1])
        kpts = torch.from_numpy(self.kf_kpts[a:b]).unsqueeze(0).to(self.device)
        descs = torch.from_numpy(self.kf_descs[a:b].astype(np.float32)).unsqueeze(0).to(self.device)
        scores = torch.from_numpy(self.kf_scores[a:b].astype(np.float32)).unsqueeze(0).to(self.device)
        feats = {
            "keypoints": kpts,
            "descriptors": descs,
            "keypoint_scores": scores,
            "image_size": torch.tensor([[self.sp_w, self.sp_h]], device=self.device, dtype=torch.float32),
        }
        return feats, self.kf_pts3d[a:b]

    @torch.no_grad()
    def _match_and_pnp(
        self,
        q_feats: dict,
        q_depth: np.ndarray,
        ref_feats: dict,
        ref_pts3d: np.ndarray,
        min_inliers: int = 18,
        reproj_err_px: float = 6.0,
        max_depth_res_m: float = 0.45,
    ) -> dict | None:
        if len(ref_pts3d) < min_inliers:
            return None
        out = self.lg({"image0": q_feats, "image1": ref_feats})
        matches = out["matches"][0].cpu().numpy()  # [M, 2]
        if len(matches) < min_inliers:
            return None

        q_kpts = q_feats["keypoints"][0].cpu().numpy()[matches[:, 0]]
        pts2d = np.stack([q_kpts[:, 0] * self.sx, q_kpts[:, 1] * self.sy], axis=1).astype(np.float64)
        pts3d = ref_pts3d[matches[:, 1]].astype(np.float64)

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts3d,
            pts2d,
            self.k,
            None,
            iterationsCount=200,
            reprojectionError=reproj_err_px * self.reprojection_scale,
            confidence=0.995,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < min_inliers:
            return None

        inl = inliers.ravel()
        # Refine with iterative PnP on inliers
        ok2, rvec, tvec = cv2.solvePnP(
            pts3d[inl], pts2d[inl], self.k, None, rvec, tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok2:
            return None

        r_cw, _ = cv2.Rodrigues(rvec)
        t_cw = tvec.reshape(3)
        r_wc = r_cw.T
        t_wc = -r_wc @ t_cw

        # Verify against query frame's aligned depth
        pts_cam = (pts3d[inl] @ r_cw.T) + t_cw
        z_pred = pts_cam[:, 2]
        z_obs = sample_depth_fast(q_depth, pts2d[inl, 0], pts2d[inl, 1])
        valid = (z_obs > 0.4) & (z_pred > 0.4)
        if int(valid.sum()) < max(8, min_inliers // 2):
            return None
        depth_res = float(np.median(np.abs(z_pred[valid] - z_obs[valid])))
        if depth_res > max_depth_res_m:
            return None

        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = r_wc
        pose[:3, 3] = t_wc
        return {
            "pose": pose,
            "inliers": int(len(inl)),
            "matches": int(len(matches)),
            "depth_residual_m": depth_res,
        }

    def _lift_query_points(self, q_feats: dict, q_depth: np.ndarray, pose: np.ndarray) -> tuple[dict, np.ndarray]:
        kpts = q_feats["keypoints"][0].cpu().numpy()
        u = kpts[:, 0] * self.sx
        v = kpts[:, 1] * self.sy
        z = sample_depth_fast(q_depth, u, v)
        valid = z > 0.4
        if int(valid.sum()) < 20:
            return q_feats, np.zeros((0, 3), dtype=np.float32)

        idx = np.where(valid)[0]
        idx_t = torch.from_numpy(idx).to(self.device)
        sub_feats = {
            "keypoints": q_feats["keypoints"][:, idx_t, :],
            "descriptors": q_feats["descriptors"][:, idx_t, :],
            "keypoint_scores": q_feats["keypoint_scores"][:, idx_t],
            "image_size": q_feats["image_size"],
        }
        fx, fy, cx, cy = self.k[0, 0], self.k[1, 1], self.k[0, 2], self.k[1, 2]
        x_c = (u[valid] - cx) * z[valid] / fx
        y_c = (v[valid] - cy) * z[valid] / fy
        pts_cam = np.stack([x_c, y_c, z[valid]], axis=1)
        pts_map = (pts_cam @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)
        return sub_feats, pts_map

    def _is_smooth(self, pose: np.ndarray, frame_idx: int) -> bool:
        if self.last_pose is None:
            return True
        dt = max(1, frame_idx - self.last_frame_idx)
        if dt > 15:
            # Allow accumulated VO drift but reject impossible global jumps.
            return float(np.linalg.norm(pose[:3, 3] - self.last_pose[:3, 3])) <= 8.0 + 0.35 * dt
        trans = float(np.linalg.norm(pose[:3, 3] - self.last_pose[:3, 3]))
        rot = rotation_angle_deg(self.last_pose[:3, :3], pose[:3, :3])
        return trans <= max(2.5, 0.65 * dt) and rot <= max(30.0, 10.0 * dt)

    def _track_lost_vo(self, frame_idx: int, q_feats: dict, depth: np.ndarray) -> np.ndarray | None:
        """Maintain relative VO pose inside a lost window for retroactive backfill."""
        if not self.lost_window:
            # Start a new lost window from last known pose (or identity at startup)
            self.lost_anchor_pose = self.last_pose.copy() if self.last_pose is not None else None
            self.lost_anchor_frame = self.last_frame_idx
            init_pose = np.eye(4, dtype=np.float64)
            self.lost_vo_pose = init_pose
            self.lost_vo_sp, self.lost_vo_pts3d = self._lift_query_points(q_feats, depth, init_pose)
            self.lost_window.append({"frame_idx": int(frame_idx), "rel_pose": init_pose.copy()})
            return init_pose

        rel_pose = None
        if self.lost_vo_sp is not None and self.lost_vo_pts3d is not None and len(self.lost_vo_pts3d) >= 18:
            cand = self._match_and_pnp(
                q_feats, depth, self.lost_vo_sp, self.lost_vo_pts3d, min_inliers=16, reproj_err_px=6.0, max_depth_res_m=0.45
            )
            if cand is not None:
                # Sanity check relative jump
                dt = max(1, frame_idx - self.lost_window[-1]["frame_idx"])
                if self.lost_vo_pose is not None:
                    trans = float(np.linalg.norm(cand["pose"][:3, 3] - self.lost_vo_pose[:3, 3]))
                    rot = rotation_angle_deg(self.lost_vo_pose[:3, :3], cand["pose"][:3, :3])
                    if trans <= max(2.5, 0.7 * dt) and rot <= max(30.0, 12.0 * dt):
                        rel_pose = cand["pose"]
                else:
                    rel_pose = cand["pose"]

        if rel_pose is not None:
            self.lost_vo_pose = rel_pose
            self.lost_vo_sp, self.lost_vo_pts3d = self._lift_query_points(q_feats, depth, rel_pose)
        self.lost_window.append({"frame_idx": int(frame_idx), "rel_pose": rel_pose.copy() if rel_pose is not None else None})
        return rel_pose

    def _backfill_lost_window(self, end_frame_idx: int, end_pose: np.ndarray) -> list[dict]:
        """Use actual VO at the relock frame. Never invent untracked positions."""
        win = self.lost_window
        anchor, first = self.lost_anchor_pose, self.lost_anchor_frame
        self.lost_window = []
        self.lost_anchor_pose = self.lost_vo_pose = None
        self.lost_vo_sp = self.lost_vo_pts3d = None
        if len(win) < 2 or len(win) > 201 or win[-1]["frame_idx"] != end_frame_idx:
            return []
        rel_end = win[-1]["rel_pose"]
        if rel_end is None:
            return []
        # Interpolate the two estimates of each *camera* pose. A world-frame
        # correction matrix's translation grows with distance to the map origin
        # even for a pure rotation around the camera, so cannot gate drift.
        right = end_pose @ np.linalg.inv(rel_end)
        if anchor is not None:
            predicted = anchor @ rel_end
            drift = np.linalg.norm(predicted[:3, 3] - end_pose[:3, 3])
            angle = rotation_angle_deg(predicted[:3, :3], end_pose[:3, :3])
            if drift > 8.0 or angle > 35.0 or first >= end_frame_idx:
                return []
        output = []
        for item in win[:-1]:
            rel = item["rel_pose"]
            if rel is None:
                continue
            pose = right @ rel
            if anchor is not None:
                alpha = (item["frame_idx"] - first) / (end_frame_idx - first)
                pose = _interp_se3(anchor @ rel, pose, alpha)
            output.append({
                "frame_idx": item["frame_idx"], "status": "localized",
                "method": "startup_backfill" if anchor is None else "lost_window_backfill",
                "recovered_at_frame": int(end_frame_idx), "matched_kf": None,
                "inliers": 0, "depth_residual_m": None, "elapsed_ms": 0.0,
                "pose": pose.tolist(),
            })
        return output

    def localize_frame(self, frame_idx: int, rgb: np.ndarray, depth: np.ndarray) -> dict:
        expected_shape = (self.orig_h, self.orig_w)
        if rgb.shape[:2] != expected_shape or depth.shape != expected_shape:
            raise ValueError(f"Frame {frame_idx} RGB/depth size differs from query camera calibration")
        t0 = time.perf_counter()
        q_feats = self._extract_sp(rgb)

        res = None
        method = "unlocalized"
        reason = "no_match"
        matched_kf = None

        need_map_anchor = (
            self.last_pose is None
            or (frame_idx - self.last_frame_idx) > 10
            or self.vo_streak >= self.max_vo_streak
            or ((self.vo_streak + 1) >= self.anchor_interval
                and (self.vo_streak + 1 - self.anchor_interval) % 2 == 0)
        )

        # 1. Try local map anchor if already localized and due for anchoring
        if self.last_pose is not None and need_map_anchor and (frame_idx - self.last_frame_idx) <= 10:
            for slot in self._local_kf_candidates(self.last_pose, k=3):
                kf_feats, kf_pts3d = self._get_kf_feats(slot)
                cand = self._match_and_pnp(q_feats, depth, kf_feats, kf_pts3d, min_inliers=16, max_depth_res_m=0.45)
                if cand is not None and self._is_smooth(cand["pose"], frame_idx):
                    if res is None or cand["inliers"] > res["inliers"]:
                        res = cand
                        matched_kf = int(self.kf_indices[slot])
                        method = "map_local_anchor"
                    if cand["inliers"] >= 35:
                        break

        # 2. Try fast frame-to-frame VO if we have a recent localized frame and haven't exceeded VO streak
        if res is None and self.prev_sp is not None and self.prev_pts3d_map is not None and self.vo_streak < self.max_vo_streak:
            cand = self._match_and_pnp(
                q_feats, depth, self.prev_sp, self.prev_pts3d_map, min_inliers=20, reproj_err_px=5.0, max_depth_res_m=0.38
            )
            if cand is not None and self._is_smooth(cand["pose"], frame_idx):
                res = cand
                method = "vo_bridge"

        # 3. Global CLIP + spatial-neighborhood + LightGlue relocalization when lost or startup
        # Bound repeated expensive global searches in a sustained outage.
        retry_global = len(self.lost_window) < (30 if self.last_pose is None else 3) or frame_idx % 3 == 0
        if res is None and retry_global and (
            self.last_pose is None or self.vo_streak >= self.max_vo_streak or frame_idx - self.last_frame_idx >= 3
        ):
            top_slots = self._clip_topk(rgb, k=12)
            if self.last_pose is not None:
                # Also include nearby map_v1 keyframes around last known pose
                for s in self._local_kf_candidates(self.last_pose, k=5):
                    if s not in top_slots:
                        top_slots.append(s)
            for slot in top_slots:
                kf_feats, kf_pts3d = self._get_kf_feats(slot)
                cand = self._match_and_pnp(q_feats, depth, kf_feats, kf_pts3d, min_inliers=16, max_depth_res_m=0.45)
                if cand is not None and self._is_smooth(cand["pose"], frame_idx):
                    if res is None or cand["inliers"] > res["inliers"]:
                        res = cand
                        matched_kf = int(self.kf_indices[slot])
                        method = "map_global_reloc"
                    if cand["inliers"] >= 32:
                        break

        if res is not None:
            pose = res["pose"]
            backfilled = []
            # Trigger lost-window backfill when we re-anchor to map_v1 (or recover from lost)
            if self.lost_window:
                if method.startswith("map_"):
                    self._track_lost_vo(frame_idx, q_feats, depth)
                    backfilled = self._backfill_lost_window(frame_idx, pose)
                else:
                    # VO resumed without a map anchor. Never splice this stale
                    # window onto a later outage or send tracks out of order.
                    self.lost_window.clear()
                    self.lost_vo_sp = self.lost_vo_pts3d = None
            self.last_pose = pose
            self.last_frame_idx = frame_idx
            if method.startswith("map_"):
                self.last_map_pose = pose
                self.last_map_frame_idx = frame_idx
            self.vo_streak = 0 if method.startswith("map_") else (self.vo_streak + 1)
            self.prev_sp, self.prev_pts3d_map = self._lift_query_points(q_feats, depth, pose)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "frame_idx": int(frame_idx),
                "status": "localized",
                "method": method,
                "matched_kf": matched_kf,
                "inliers": res["inliers"],
                "depth_residual_m": round(res["depth_residual_m"], 4),
                "elapsed_ms": round(elapsed_ms, 2),
                "pose": pose.tolist(),
                "backfilled": backfilled,
            }

        # Lost: clear VO bridge if stale, and track relative VO inside lost_window for backfill
        if (frame_idx - self.last_frame_idx) > 3:
            self.prev_sp = None
            self.prev_pts3d_map = None
        if len(self.lost_window) <= 200:
            self._track_lost_vo(frame_idx, q_feats, depth)
        # 201 entries mark an unrecoverable outage. Keep retrying global
        # relocalization without holding an unbounded VO history.
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "frame_idx": int(frame_idx),
            "status": "unlocalized",
            "method": "unlocalized",
            "reason": reason,
            "inliers": 0,
            "depth_residual_m": None,
            "elapsed_ms": round(elapsed_ms, 2),
            "pose": None,
            "backfilled": [],
        }


def evaluate_against_gt(records: list[dict], gt_poses: np.ndarray) -> dict:
    trans_errs = []
    rot_errs = []
    times = []
    methods: dict[str, int] = {}
    max_lost_streak = 0
    cur_lost = 0
    relock_streaks = []

    for rec in records:
        times.append(rec["elapsed_ms"])
        m = rec["method"]
        methods[m] = methods.get(m, 0) + 1
        if rec["status"] == "localized":
            if cur_lost > 0:
                relock_streaks.append(cur_lost)
                cur_lost = 0
            pose = np.asarray(rec["pose"], dtype=np.float64)
            gt = gt_poses[rec["frame_idx"]]
            trans_errs.append(float(np.linalg.norm(pose[:3, 3] - gt[:3, 3])))
            rot_errs.append(rotation_angle_deg(pose[:3, :3], gt[:3, :3]))
        else:
            cur_lost += 1
            if cur_lost > max_lost_streak:
                max_lost_streak = cur_lost

    total = len(records)
    loc = len(trans_errs)
    t_arr = np.asarray(times, dtype=np.float64)
    summary = {
        "total_frames": total,
        "localized_frames": loc,
        "localized_ratio": round(loc / max(1, total), 4),
        "methods": methods,
        "max_lost_streak_frames": int(max_lost_streak),
        "max_lost_streak_s": round(max_lost_streak / 10.0, 2),
        "median_relock_frames": float(np.median(relock_streaks)) if relock_streaks else 0.0,
        "time_ms_p50": round(float(np.percentile(t_arr, 50)), 2),
        "time_ms_p95": round(float(np.percentile(t_arr, 95)), 2),
        "time_ms_mean": round(float(np.mean(t_arr)), 2),
        "fps_mean": round(1000.0 / max(1e-3, float(np.mean(t_arr))), 2),
    }
    if trans_errs:
        te = np.asarray(trans_errs)
        re = np.asarray(rot_errs)
        summary.update(
            trans_err_m_median=round(float(np.median(te)), 4),
            trans_err_m_p75=round(float(np.percentile(te, 75)), 4),
            trans_err_m_p90=round(float(np.percentile(te, 90)), 4),
            rot_err_deg_median=round(float(np.median(re)), 3),
            rot_err_deg_p90=round(float(np.percentile(re, 90)), 3),
            within_1m_ratio=round(float(np.mean(te <= 1.0)), 4),
            within_2m_ratio=round(float(np.mean(te <= 2.0)), 4),
        )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map-index", type=Path, default=HERE / "map_index")
    p.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT / "daaam-runtime/multi-session-20261031/datasets/20260827_151638",
    )
    p.add_argument(
        "--gt-align",
        type=Path,
        default=CROSS_SESSION.parent / "verification/phase1-gdino-sam2/align-0827-to-0813.json",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    camera = json.loads((args.dataset / "camera_info.json").read_text(encoding="utf-8"))
    reloc = OnlineRelocalizer(args.map_index, device_str=args.device, query_camera=camera)
    timestamps = json.loads((args.dataset / "timestamps.json").read_text())
    end = len(timestamps) if args.limit is None else min(len(timestamps), args.start + args.limit)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    rec_by_idx: dict[int, int] = {}
    t_start = time.perf_counter()
    for fidx in range(args.start, end):
        bgr = cv2.imread(str(args.dataset / "rgb" / f"{fidx:06d}.png"), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        depth = np.load(args.dataset / "depth" / f"{fidx:06d}.npy")
        rec = reloc.localize_frame(fidx, rgb, depth)
        bf_list = rec.pop("backfilled", [])
        for bf in bf_list:
            pos = rec_by_idx.get(int(bf["frame_idx"]))
            if pos is not None:
                bf["elapsed_ms"] = records[pos]["elapsed_ms"]
                records[pos] = bf
        rec_by_idx[int(fidx)] = len(records)
        records.append(rec)
        if (len(records)) % 200 == 0 or fidx + 1 == end:
            done = len(records)
            loc = sum(1 for r in records if r["status"] == "localized")
            fps = done / max(1e-3, time.perf_counter() - t_start)
            print(f"[reloc] {done}/{end - args.start} frames | loc={loc}/{done} ({100*loc/done:.1f}%) | wall_fps={fps:.1f}")

    with args.out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

    if args.gt_align and args.gt_align.is_file():
        align = json.loads(args.gt_align.read_text())
        if "T_target_from_source" in align:
            mat = np.asarray(align["T_target_from_source"], dtype=np.float64)
        else:
            mat = np.eye(4, dtype=np.float64)
            mat[:3, :3] = np.asarray(align["R"], dtype=np.float64)
            mat[:3, 3] = np.asarray(align["t"], dtype=np.float64)
        raw_poses = np.loadtxt(args.dataset / "pose/poses.txt").reshape(-1, 4, 4)
        gt_poses = mat @ raw_poses
        summary = evaluate_against_gt(records, gt_poses)
        summary_path = args.out.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[reloc] Evaluation vs audited GT:")
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
