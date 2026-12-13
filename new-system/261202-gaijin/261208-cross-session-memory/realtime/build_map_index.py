#!/usr/bin/env python3
"""Step 1: Build map_v1 visual relocalization index from Phase 1 (20260813_152548).

Extracts:
  - Spatial/angular keyframes (~1.5 m or >= 25 deg)
  - OpenCLIP ViT-B-16 normalized global scene descriptors
  - SuperPoint local features + pre-lifted 3D map_v1 coordinates from aligned depth
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PROJECT = BASE.parents[2]
MODELS_DIR = PROJECT / "daaam-runtime/models"

os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "lightglue"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def rotation_angle_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    rel = r1.T @ r2
    tr = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(tr)))


def select_keyframes(poses: np.ndarray, min_dist_m: float, min_rot_deg: float) -> list[int]:
    kept: list[int] = []
    for idx in range(len(poses)):
        pose = poses[idx]
        if not np.all(np.isfinite(pose)):
            continue
        if not kept:
            kept.append(idx)
            continue
        prev = poses[kept[-1]]
        dist = float(np.linalg.norm(pose[:3, 3] - prev[:3, 3]))
        ang = rotation_angle_deg(prev[:3, :3], pose[:3, :3])
        if dist >= min_dist_m or ang >= min_rot_deg:
            kept.append(idx)
    return kept


def load_clip(device: torch.device):
    import open_clip

    ckpt = Path.home() / ".cache/clip/ViT-B-16.pt"
    model = torch.jit.load(str(ckpt), map_location=device)
    model.eval()
    preprocess = open_clip.image_transform(224, is_train=False)
    return model, preprocess


def load_superpoint(device: torch.device, max_kpts: int = 1024):
    from lightglue import SuperPoint

    extractor = SuperPoint(max_num_keypoints=max_kpts).eval().to(device)
    return extractor


def sample_depth_robust(depth: np.ndarray, u: np.ndarray, v: np.ndarray, radius: int = 2) -> np.ndarray:
    h, w = depth.shape
    out = np.zeros(len(u), dtype=np.float32)
    ui = np.round(u).astype(np.int32)
    vi = np.round(v).astype(np.int32)
    for i, (x, y) in enumerate(zip(ui, vi)):
        x0, x1 = max(0, x - radius), min(w, x + radius + 1)
        y0, y1 = max(0, y - radius), min(h, y + radius + 1)
        patch = depth[y0:y1, x0:x1]
        valid = patch[np.isfinite(patch) & (patch > 0.4) & (patch < 25.0)]
        if len(valid) > 0:
            out[i] = float(np.median(valid))
    return out


@torch.no_grad()
def build_index(
    dataset_dir: Path,
    out_dir: Path,
    device_str: str = "cuda:0",
    min_dist_m: float = 1.5,
    min_rot_deg: float = 25.0,
    sp_width: int = 640,
    sp_height: int = 360,
    max_kpts: int = 1024,
):
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    cam = json.loads((dataset_dir / "camera_info.json").read_text())
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    orig_w, orig_h = int(cam["width"]), int(cam["height"])
    sx, sy = orig_w / float(sp_width), orig_h / float(sp_height)

    timestamps = json.loads((dataset_dir / "timestamps.json").read_text())
    poses = np.loadtxt(dataset_dir / "pose/poses.txt").reshape(-1, 4, 4)

    kf_indices = select_keyframes(poses, min_dist_m=min_dist_m, min_rot_deg=min_rot_deg)
    print(f"[map_index] Selected {len(kf_indices)} keyframes from {len(poses)} frames (dist>={min_dist_m}m, rot>={min_rot_deg}deg)")

    clip_model, clip_preprocess = load_clip(device)
    sp = load_superpoint(device, max_kpts=max_kpts)

    clip_descs = np.zeros((len(kf_indices), 512), dtype=np.float32)
    all_kpts: list[np.ndarray] = []
    all_descs: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_pts3d: list[np.ndarray] = []
    offsets = [0]

    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]

    batch_imgs: list[torch.Tensor] = []
    batch_slots: list[int] = []

    def flush_clip():
        if not batch_imgs:
            return
        tensor = torch.stack(batch_imgs, dim=0).to(device)
        feats = clip_model.encode_image(tensor)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        clip_descs[batch_slots] = feats.float().cpu().numpy()
        batch_imgs.clear()
        batch_slots.clear()

    for slot, fidx in enumerate(kf_indices):
        rgb_path = dataset_dir / "rgb" / f"{fidx:06d}.png"
        depth_path = dataset_dir / "depth" / f"{fidx:06d}.npy"
        bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        depth = np.load(depth_path)
        pose = poses[fidx]

        # Queue CLIP
        batch_imgs.append(clip_preprocess(Image.fromarray(rgb)))
        batch_slots.append(slot)
        if len(batch_imgs) >= 32:
            flush_clip()

        # SuperPoint on resized RGB (float32 [0, 1], shape 1x3xHxW)
        small = cv2.resize(rgb, (sp_width, sp_height), interpolation=cv2.INTER_AREA)
        img_t = torch.from_numpy(small).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        feats = sp.extract(img_t)
        kpts_sp = feats["keypoints"][0].cpu().numpy().astype(np.float32)  # [N, 2] in sp_width x sp_height
        descs_sp = feats["descriptors"][0].cpu().numpy().astype(np.float16)  # [N, 256]
        scores_sp = feats["keypoint_scores"][0].cpu().numpy().astype(np.float16)  # [N]

        # Lift to 3D in map_v1 using aligned depth
        u_orig = kpts_sp[:, 0] * sx
        v_orig = kpts_sp[:, 1] * sy
        z = sample_depth_robust(depth, u_orig, v_orig, radius=2)
        valid = z > 0.4

        kpts_v = kpts_sp[valid]
        descs_v = descs_sp[valid]
        scores_v = scores_sp[valid]
        u_v, v_v, z_v = u_orig[valid], v_orig[valid], z[valid]

        x_c = (u_v - cx) * z_v / fx
        y_c = (v_v - cy) * z_v / fy
        pts_cam = np.stack([x_c, y_c, z_v], axis=1)
        pts_map = (pts_cam @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)

        all_kpts.append(kpts_v)
        all_descs.append(descs_v)
        all_scores.append(scores_v)
        all_pts3d.append(pts_map)
        offsets.append(offsets[-1] + len(kpts_v))

        if (slot + 1) % 100 == 0 or slot + 1 == len(kf_indices):
            print(f"[map_index] Processed {slot + 1}/{len(kf_indices)} keyframes ({time.perf_counter() - t0:.1f}s)")

    flush_clip()

    np.save(out_dir / "clip_descs.npy", clip_descs)
    np.savez(
        out_dir / "superpoint_kfs.npz",
        keypoints=np.concatenate(all_kpts, axis=0),
        descriptors=np.concatenate(all_descs, axis=0),
        scores=np.concatenate(all_scores, axis=0),
        pts3d_map=np.concatenate(all_pts3d, axis=0),
        offsets=np.asarray(offsets, dtype=np.int64),
    )

    manifest = {
        "map_version": "map_v1",
        "source_session": "20260813_152548",
        "dataset_dir": str(dataset_dir),
        "camera_info": cam,
        "sp_size": [sp_width, sp_height],
        "min_dist_m": min_dist_m,
        "min_rot_deg": min_rot_deg,
        "max_kpts": max_kpts,
        "num_keyframes": len(kf_indices),
        "total_valid_3d_keypoints": int(offsets[-1]),
        "build_time_s": round(time.perf_counter() - t0, 2),
        "keyframe_indices": kf_indices,
        "keyframe_timestamps": [timestamps[i] for i in kf_indices],
        "keyframe_poses": poses[kf_indices].tolist(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[map_index] Done in {manifest['build_time_s']}s: {len(kf_indices)} KFs, "
        f"{offsets[-1]} 3D keypoints -> {out_dir}"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT / "new-system/261130/dataset-1280x720",
    )
    p.add_argument("--out", type=Path, default=HERE / "map_index")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--min-dist", type=float, default=1.5)
    p.add_argument("--min-rot", type=float, default=25.0)
    args = p.parse_args()
    build_index(args.dataset, args.out, device_str=args.device, min_dist_m=args.min_dist, min_rot_deg=args.min_rot)


if __name__ == "__main__":
    main()
