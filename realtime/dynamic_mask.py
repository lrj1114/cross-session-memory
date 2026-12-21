"""Causal, per-frame exclusions for localization, in original RGB-D pixels."""

from __future__ import annotations

import math

import numpy as np


def _clip(box, width, height):
    if box is None or len(box) != 4 or not all(math.isfinite(x) for x in box):
        return None
    x, y, r, b = box
    x, y, r, b = max(0, x), max(0, y), min(width, r), min(height, b)
    if x < r and y < b:
        return x, y, r, b
    return None


# Minimum detector score and visible image fraction. Large vehicles can
# dominate motion estimates even when the detector sees only part of a bus.
# Single-frame detections are not evidence of actual vehicle motion.
_RISK = {
    "bus": (0.15, 0.04),
    "truck": (0.18, 0.04),
    "car": (0.4, 0.18),
    "person": (0.4, 0.005),
    "bicycle": (0.4, 0.025),
    "motorcycle": (0.4, 0.025),
}


def dynamic_boxes(people, vehicles, width, height):
    """Select probable moving foreground without masking whole parking rows."""
    selected = []
    for row in (*people, *vehicles):
        limits = _RISK.get(row.get("class_name"))
        if limits is None:
            continue
        box = _clip(row.get("bbox_xyxy"), width, height)
        if box is None or not row.get("confidence", 0) >= limits[0]:
            continue
        x, y, r, b = box
        if row.get("moving") is True or (r - x) * (b - y) >= limits[1] * width * height:
            selected.append(box)
    return selected


def exclusion_mask(shape, boxes):
    """Return a binary exclusion mask, or None on the no-detections path."""
    if boxes is None:
        return None
    if isinstance(boxes, np.ndarray) and boxes.dtype == bool and boxes.shape == shape:
        return boxes
    h, w = shape
    # Keep feature centers off vehicle edges, including downsampling rounding.
    pad = max(1, round(w / 160))
    mask = None
    for item in boxes:
        box = _clip(item, w, h)
        if box is None:
            continue
        x, y, r, b = box
        if mask is None:
            mask = np.zeros(shape, dtype=bool)
        mask[
            max(0, math.floor(y) - pad) : math.ceil(b) + pad,
            max(0, math.floor(x) - pad) : math.ceil(r) + pad,
        ] = True
    return mask


def mask_depth(depth, dynamic_boxes):
    """Exclude foreground from geometric support. Never change the input array."""
    excluded = exclusion_mask(depth.shape, dynamic_boxes)
    if excluded is None:
        return depth
    result = depth.copy()
    result[excluded] = 0
    return result
