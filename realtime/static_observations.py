"""Causal RGB-D visibility and part classification for the live detector.

The mask grid has one sample per four pixels in either direction. Masks are
generated before world-coordinate lifting, including while replaying a gap.
"""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

STEP = 4
TWO_WHEELERS = {"bicycle", "motorcycle"}
VEHICLES = {"car", "bus"} | TWO_WHEELERS
HUMAN = 1
MOTION = 2


def grid_input(bgr, depth):
    z = depth[::STEP, ::STEP].astype(np.float32, copy=True)
    z[~np.isfinite(z) | (z < 0.4) | (z > 30.0)] = 0.0
    gray = cv2.cvtColor(np.ascontiguousarray(bgr[::STEP, ::STEP]), cv2.COLOR_BGR2GRAY)
    return z, gray


def person_mask(z, people):
    """Estimate the foreground depth band per torso, avoiding rectangle-only suppression."""
    mask = np.zeros(z.shape, np.uint8)
    h, w = z.shape
    for person in people:
        x1, y1, x2, y2 = [round(a / STEP) for a in person["bbox_xyxy"]]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        bw, bh = x2 - x1, y2 - y1
        if min(bw, bh) < 1:
            continue
        roi = z[y1:y2, x1:x2]
        core = roi[bh // 5 : max(1, 3 * bh // 5), bw // 4 : bw - bw // 4]
        valid = core[core > 0.0]
        if valid.size < 4:
            # No reliable depth for separating foreground from background.
            mask[y1:y2, x1:x2] = HUMAN
            continue
        center = float(np.percentile(valid, 40))
        same_depth = (roi == 0) | (np.abs(roi - center) <= max(0.45, 0.10 * center))
        mask[y1:y2, x1:x2][same_depth] = HUMAN
    return mask


class MotionGate:
    """Compare current depths with a previous live frame under camera motion."""

    def __init__(self, camera_k):
        self.fx, self.fy = camera_k[0, 0] / STEP, camera_k[1, 1] / STEP
        self.cx, self.cy = camera_k[0, 2] / STEP, camera_k[1, 2] / STEP
        self.history = deque(maxlen=3)
        self.rays = None

    def mask(self, frame, pose, grid, people):
        depth, gray = grid
        mask = person_mask(depth, people)
        reference = self.history[0] if self.history else None
        self.history.append((frame, pose, depth, gray))
        if reference is None:
            return mask
        previous, prev_pose, prev_depth, prev_gray = reference
        if not 0 < frame - previous <= 4 or depth.shape != prev_depth.shape:
            return mask
        transform = prev_pose[:3, :3].T
        rot = (transform @ pose[:3, :3]).astype(np.float32)
        t = (transform @ (pose[:3, 3] - prev_pose[:3, 3])).astype(np.float32)
        if np.linalg.norm(t) > 1.5 or np.trace(rot) < 2.75:
            return mask
        if self.rays is None or self.rays[0].shape != depth.shape:
            yy, xx = np.indices(depth.shape, np.float32)
            self.rays = (xx - self.cx) / self.fx, (yy - self.cy) / self.fy
        x, y = self.rays

        def project(i):
            return (x * rot[i, 0] + y * rot[i, 1] + rot[i, 2]) * depth + t[i]

        z = project(2)
        inv_z = 1.0 / np.maximum(z, 0.1)
        u = (self.fx * project(0) * inv_z + self.cx).astype(np.float32)
        v = (self.fy * project(1) * inv_z + self.cy).astype(np.float32)
        # A static point must fit the depth range of a small reprojection
        # neighborhood. Disocclusions and depth edges are not motion votes.
        nearby = cv2.erode(prev_depth, np.ones((5, 5), np.uint8))
        old_z = cv2.remap(nearby, u, v, cv2.INTER_NEAREST)
        old_gray = cv2.remap(prev_gray, u, v, cv2.INTER_LINEAR)
        moved = (
            (depth > 0.0) & (z > 0.4) & (old_z > z + 0.30 + 0.025 * z) & (cv2.absdiff(old_gray, gray) >= 20)
        ).astype(np.uint8)
        moved = cv2.morphologyEx(moved, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        mask |= cv2.dilate(moved, np.ones((3, 3), np.uint8)) * MOTION
        return mask


def area(box):
    return max(1.0, (box[2] - box[0]) * (box[3] - box[1]))


def overlap(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def evidence(d, reason, parent=None):
    row = {
        "class_name": d["cls"],
        "box": [round(v) for v in d["box"]],
        "conf": round(d["conf"], 4),
        "source": d["source"],
        "reason": reason,
        "occlusion": d.get("occlusion", 0.0),
        "motion_ratio": d.get("motion_ratio", 0.0),
    }
    if parent is not None:
        row["parent_box"] = [round(v) for v in parent["box"]]
        row["parent_class"] = parent["cls"]
    return row


def possible_fire_label(image, box):
    """Preserve a red label with light printing for later cabinet projection."""
    x, y, r, b = map(round, box)
    if min(r-x, b-y) < 14 or not .18 <= (r-x)/(b-y) <= 1.1:
        return False
    crop = image[max(0, y):b:2, max(0, x):r:2]
    if not crop.size:
        return False
    h, s, v = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    red = ((h < 11) | (h >= 164)) & (s > 85) & (v > 65)
    light = (s < 75) & (v > 100)
    return bool(red.mean() >= .12 and light.mean() >= .015)


def separate_parts(detections, rejected):
    """Keep whole detections. Attach only contained and depth-compatible parts."""
    kept = []
    for d in sorted(detections, key=lambda r: -area(r["box"])):
        a = area(d["box"])
        for whole in kept:
            if d.get("possible_fire_label"):
                continue
            b = area(whole["box"])
            if a > 0.36 * b or overlap(d["box"], whole["box"]) < 0.90 * a:
                continue
            parent = whole["cls"]
            if parent in {"car", "bus"}:
                if d["cls"] not in {"car", "bus", "sign", "temporary_sign", "pillar", "electrical_box", "trash_can"}:
                    continue
            elif parent in TWO_WHEELERS:
                # Keep actual signs behind a parked bike available for
                # context review, especially small fire cabinet labels.
                if d["cls"] not in TWO_WHEELERS:
                    continue
            elif parent in {"sign", "temporary_sign", "door"}:
                if d["cls"] not in {"sign", "temporary_sign", "trash_can", "electrical_box"}:
                    continue
            else:
                continue
            if abs(d["cloud"][1] - whole["cloud"][1]) > (1.05 if parent in {"car", "bus"} else 0.38):
                continue
            detail = evidence(d, "contained_part", whole)
            rejected.append(detail)
            whole.setdefault("parts", []).append(detail)
            break
        else:
            kept.append(d)
    return sorted(kept, key=lambda d: -d["conf"])


def motion_state(frames, positions, observations):
    """Only admit vehicles after sustained spatial support in map coordinates."""
    n = min(16, len(frames))
    if n < 8:
        return "uncertain"
    # Do not count a revisit minutes later as continuity.
    if any(b - a > 4 for a, b in zip(frames[-n:], frames[-n + 1 :])):
        return "uncertain"
    xy = np.asarray(positions[-n:])[:, :2]
    k = max(2, n // 4)
    delta = np.median(xy[-k:], axis=0) - np.median(xy[:k], axis=0)
    distance = math.hypot(*delta)
    moved = sum(o["motion_ratio"] >= 0.08 for o in observations[-n:])
    if distance > 1.25 or (distance > 0.65 and moved >= 3):
        return "moving"
    if distance < 0.70 and moved <= n // 4 and np.max(np.std(xy, axis=0)) < 0.45:
        return "parked"
    return "uncertain"
