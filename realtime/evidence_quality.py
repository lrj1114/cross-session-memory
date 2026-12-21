"""Choose a real, readable RGB observation for each settled instance.

Run before semantic confirmation and again after merging across windows. Rejected
rows stay available to the caller for audit or a later, better view. No position,
frame span, observation or identity is changed by representative selection.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from rgbd_io import load_color

_SIGNS = {"sign", "temporary_sign"}
_APPROVED = {"accept", "correct"}


@lru_cache(maxsize=16)
def _decode(path, modified):
    return load_color(path)[0]


def read_image(path: Path):
    """Shared BGR frame cache for review. Copy before drawing on a frame."""
    path = Path(path)
    try:
        return _decode(path, path.stat().st_mtime_ns)
    except OSError:
        return None


def _size(view):
    x, y, r, b = view["box"]
    return r - x, b - y


def _usable(view):
    box = view.get("box")
    return (
        view.get("frame_idx") is not None
        and box is not None
        and len(box) == 4
        and all(math.isfinite(x) for x in box)
        and min(_size(view)) > 0
        and view.get("review_action") not in {"part", "hold", "reject"}
        and not view.get("partial_or_wide")
    )


def _off_target(row, view):
    # A weak detection of a much higher panel on the same post must not
    # replace the lower panel simply because the upper one is larger.
    if row.get("class_name") not in _SIGNS or view.get("conf", 1.0) >= 0.5:
        return False
    a, b = row.get("position_m"), view.get("position_m")
    return (
        a is not None
        and b is not None
        and min(len(a), len(b)) >= 3
        and abs(a[2] - b[2]) > 1.0
        and view.get("review_action") not in _APPROVED
    )


@lru_cache(maxsize=16)
def _focal_y(path, modified):
    try:
        focal = float(json.loads(path.read_text())["intrinsics"][1][1])
        return focal if focal > 0 else None
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def _metadata_score(view, label, focal):
    """Reward resolution without letting a big background box win on size alone."""
    w, h = _size(view)
    conf = float(view.get("conf", 0))
    quality = float(view.get("quality", conf))
    size = min(1.0, math.sqrt(w * h) / 160) + min(1.0, min(w, h) / 85)
    # Tracker sharpness is measured on a subsampled image. It is a useful
    # tie-breaker but can be very high on tiny unreadable text or a clipped edge.
    focus = min(1.0, math.log1p(max(0.0, view.get("sharpness", 0))) / 10)
    score = 0.45 * quality + 0.26 * conf + 0.18 * size + 0.12 * focus
    score -= 0.75 * view.get("occlusion", 0) + 0.35 * view.get("motion_ratio", 0)
    if label in _SIGNS:
        # A detector may jump from a placard to the entire door behind it or
        # follow the post instead of the face. Prefer a legible face when seen.
        score -= 0.28 * (min(w, h) < 0.24 * max(w, h))
        if focal and view.get("depth_m", 0) > 0:
            height = h * view["depth_m"] / focal
            score -= 0.32 * (height > 3.0 or height < 0.18)
    return score


def _grille(gray):
    """Repeated horizontal slats across most of a wide, shallow crop."""
    h, w = gray.shape
    if h < 14 or w < h * 1.7:
        return False
    x = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    y = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    if np.abs(y).mean() < 1.8 * np.abs(x).mean():
        return False
    # Count alternating light/dark bands per column, even on an oblique view.
    d = np.diff(gray.astype(np.float32), axis=0)
    peaks = (d[:-1] > 0) & (d[1:] <= 0) & ((d[:-1] - d[1:]) > 7)
    return bool(np.median(peaks.sum(axis=0)) >= 4)


@lru_cache(maxsize=2048)
def _details(path, modified, box):
    """Cache only small measurements. Check the file timestamp on a revisit."""
    image = read_image(path)
    if image is None:
        return None
    x, y, r, b = box
    patch = image[max(0, y) : max(0, b), max(0, x) : max(0, r)]
    if min(patch.shape[:2]) < 4:
        return None
    # Evaluate visible detail at comparable thumbnail scales. Ignore the edge
    # of the detection box to reduce the influence of textured backgrounds.
    scale = min(1.0, 180 / max(patch.shape[:2]))
    if scale < 1:
        patch = cv2.resize(
            patch,
            tuple(max(1, round(n * scale)) for n in patch.shape[1::-1]),
            interpolation=cv2.INTER_AREA,
        )
    h, w = patch.shape[:2]
    patch = patch[h // 10 : h - h // 10, w // 10 : w - w // 10]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    contrast = float(gray.std())
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.9)
    lap = float(cv2.Laplacian(smooth, cv2.CV_32F).std())
    return dict(
        contrast=round(contrast, 2),
        brightness=round(float(gray.mean()), 2),
        detail=round(lap, 2),
        focus=round(lap / max(12.0, contrast), 3),
        clipped=round(float(((gray < 12) | (gray > 248)).mean()), 3),
        overexposed=round(float((gray > 248).mean()), 3),
        saturated_channel=round(float((patch > 245).mean(axis=(0, 1)).max()), 3),
        foliage=round(
            float((cv2.inRange(hsv, (29, 45, 30), (80, 255, 210)) > 0).mean()), 3
        ),
        grille=_grille(gray),
    )


def _inspect(dataset, view):
    path = dataset / "rgb" / f"{int(view['frame_idx']):06d}.png"
    try:
        return _details(path, path.stat().st_mtime_ns, tuple(map(round, view["box"])))
    except OSError:
        return None


def _visual_score(detail):
    if detail is None:
        return 0.0
    return (
        0.22 * min(1.0, detail["focus"] / 0.35)
        + 0.16 * min(1.0, detail["detail"] / 12)
        + 0.08 * min(1.0, detail["contrast"] / 30)
        - 0.4 * detail["clipped"]
    )


def _track_issue(label, views, whole, focal):
    if label == "building" and focal:
        # Only a complete silhouette gives a useful upper bound on height.
        sizes = [
            (w / h, h * o["depth_m"] / focal)
            for o in whole
            if o.get("depth_m", 0) > 0
            for w, h in [_size(o)]
        ]
        if (
            len(views) >= 3
            and sum(a > 1.7 and h < 1.65 for a, h in sizes) > len(sizes) / 2
        ):
            return "small_facade_component"
    if label in _SIGNS:
        if not whole or (len(views) >= 5 and len(whole) < 2):
            return "no_complete_sign"
        if label == "sign" and all(o.get("conf", 1) < 0.45 for o in whole):
            return "weak_sign_support"
    return None


def _view_issue(label, view, detail):
    w, h = _size(view)
    if min(w, h) < 12 or (min(w, h) < 28 and max(w, h) < 70):
        return "too_small"
    if label in _SIGNS:
        if (
            min(w, h) < 40
            or w * h < 3500
            or (min(w, h) < 80 and max(w, h) > 3.8 * min(w, h))
        ):
            return "insufficient_sign_resolution"
        if detail and detail["foliage"] > 0.55:
            return "foliage_background"
        if detail and min(w, h) < 85:
            # Small print needs both contrast and enough unsaturated pixels.
            if detail["overexposed"] > 0.18 or detail["saturated_channel"] > 0.50:
                return "washed_out_sign"
            if max(w, h) < 110 and (
                detail["contrast"] < 18 or detail["brightness"] < 45
            ):
                return "low_contrast_sign"
    if detail:
        if (
            label in {"railing", "building"}
            and detail["grille"]
            and detail["contrast"] < 20
        ):
            return "vent_grille"
        if detail["contrast"] < 9 or detail["clipped"] > 0.87:
            return "poor_exposure"
        if detail["detail"] < 4 or detail["focus"] < 0.10:
            return "blurred"
    return None


def refine_evidence(rows, *, dataset=None):
    """Return (kept, deferred) track copies with an evidence_quality audit.

    Single rows can be passed as a one-element list. Missing image data leaves
    the metadata rank available. Specialized cone and parking-board selectors
    already have a same-frame crop and may use corrected boxes.
    """
    dataset = Path(dataset) if dataset is not None else None
    focal = None
    if dataset is not None:
        info = dataset / "camera_info.json"
        try:
            focal = _focal_y(info, info.stat().st_mtime_ns)
        except OSError:
            pass
    kept, deferred = [], []
    for original in rows:
        row = dict(original)
        label = row.get("class_name")
        audit = {"decision": "keep", "previous_frame": row.get("best_frame")}
        row["evidence_quality"] = audit
        if row.get("cone_instance") or row.get("subtype") == "parking_a_frame":
            audit.update(reason="specialized_selection", score=row.get("best_score"))
            kept.append(row)
            continue
        observations = row.get("observations") or []
        if not observations:
            audit.update(reason="no_observations", score=row.get("best_score"))
            kept.append(row)
            continue
        views = [o for o in observations if _usable(o) and not _off_target(row, o)]
        if not views:
            audit.update(decision="defer", reason="no_usable_view", score=None)
            deferred.append(row)
            continue
        whole = [o for o in views if not o.get("truncated")]
        approved = [o for o in views if o.get("review_action") in _APPROVED]
        pool = approved or whole or views
        ranked = sorted(
            pool, key=lambda o: _metadata_score(o, label, focal), reverse=True
        )
        track_issue = _track_issue(label, views, whole, focal)
        # Decode only the best candidate and one independent alternative. In a
        # slow camera pass adjacent frames are usually near duplicates.
        first = ranked[0]
        candidates = [first]
        if dataset and not track_issue and len(ranked) > 1:
            spaced = [
                o for o in ranked[1:] if abs(o["frame_idx"] - first["frame_idx"]) >= 3
            ]
            other = (spaced or ranked[1:])[0]
            if label in _SIGNS:
                # Include a closer candidate even if a tiny distant sign has
                # slightly better confidence. The second view still has to
                # pass exposure, resolution and focus checks independently.
                def closer(o):
                    resolution = min(1.0, math.sqrt(math.prod(_size(o))) / 145)
                    return _metadata_score(o, label, focal) + 0.2 * resolution

                other = max(spaced or ranked[1:], key=closer)
            candidates.append(other)
        choices = []
        for view in candidates:
            reason = track_issue or _view_issue(label, view, None)
            detail = _inspect(dataset, view) if dataset and not reason else None
            score = _metadata_score(view, label, focal) + _visual_score(detail)
            if label in _SIGNS:
                score += 0.2 * min(1.0, math.sqrt(math.prod(_size(view))) / 145)
            reason = reason or _view_issue(label, view, detail)
            choices.append((view, score, detail, reason))
            if (
                detail
                and not reason
                and label not in _SIGNS
                and label != "bench"
                and detail["detail"] >= 8
                and detail["clipped"] < 0.2
            ):
                break
        best, score, detail, reason = max(
            choices, key=lambda c: (c[2] is not None, c[3] is None, c[1])
        )
        row.update(
            best_frame=best["frame_idx"],
            best_box=list(best["box"]),
            best_score=best.get("quality", best.get("conf", 0.0)),
            best_truncated=bool(best.get("truncated")),
        )
        audit.update(
            decision="defer" if reason else "keep",
            reason=reason or "selected",
            score=round(score, 5),
            complete_views=len(whole),
            metrics=detail,
        )
        (deferred if reason else kept).append(row)
    return kept, deferred
