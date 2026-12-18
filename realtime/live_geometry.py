"""Cheap causal checks on stabilized boxes, before they can create change candidates.

Rejected evidence stays in tentative_tracks. Final reconciliation can revisit
it with multiple views. Nothing here uses map coordinates of a known site.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from math import dist


def shape_ok(label, view, intrinsics):
    """Scale a silhouette at the measured depth, not at the background wall."""
    x, y, r, b = view["box"]
    w, h = r - x, b - y
    if min(w, h) <= 0 or view["depth_m"] <= 0:
        return False
    width = w * view["depth_m"] / intrinsics[0, 0]
    height = h * view["depth_m"] / intrinsics[1, 1]
    if label == "traffic_cone":
        return 0.17 <= w / h <= 1.35 and 0.075 <= width <= 1.2 and 0.22 <= height <= 1.55
    if label == "lamp_post":
        return h >= 1.65 * w and height >= 0.95 and width < 2.25
    if label == "bench":
        return w > 0.78 * h and 0.65 <= width <= 3.6 and 0.25 <= height <= 2.15
    if label == "trash_can":
        return 0.22 <= w / h <= 2.4 and 0.16 <= width <= 1.9 and 0.34 <= height <= 1.95
    return True


class LiveGeometry:
    """Rank whole views and prevent an ambiguous fragment overwriting an identity."""

    limits = {"traffic_cone": 0.32, "lamp_post": 1.3, "bench": 1.05, "trash_can": 0.52}

    def __init__(self, intrinsics):
        self.k = intrinsics
        self.published = defaultdict(list)
        self.reason = {}
        self.counts = Counter()

    def rank(self, tr):
        if tr.cls not in self.limits or not tr.observations:
            return
        view = tr.observations[-1]
        if not shape_ok(tr.cls, view, self.k):
            self.counts[tr.cls] += 1
            view["partial_or_wide"] = True
            view["quality"] -= 2
            if tr.best_frame == view["frame_idx"]:
                best = max(tr.observations, key=lambda o: o["quality"])
                tr.best_frame, tr.best_box = best["frame_idx"], best["box"]
                tr.best_score, tr.best_truncated = best["quality"], best["truncated"]

    def accept(self, tr):
        if tr.cls not in self.limits:
            return True
        good = [v for v in tr.observations if not v.get("partial_or_wide")]
        reason = None
        if len(good) < 3 or 2 * len(good) < len(tr.observations):
            reason = "insufficient_whole_views"
        else:
            for other in self.published[tr.cls]:
                if dist(tr.center[:2], other.center[:2]) > self.limits[tr.cls]:
                    continue
                # A persistent side-by-side view vetoes proximity-based suppression.
                boxes = {o["frame_idx"]: o["box"] for o in other.observations if not o.get("partial_or_wide")}
                separate = 0
                for v in good:
                    a = boxes.get(v["frame_idx"])
                    if a is not None:
                        b = v["box"]
                        separate += a[2] < b[0] or b[2] < a[0]
                        if separate >= 3:
                            break
                if separate < 3:
                    reason = "competing_fragment"
                    break
        if reason is not None:
            self.reason[tr.track_id] = reason
            return False
        self.reason.pop(tr.track_id, None)
        return True

    def record(self, tr):
        if tr.cls in self.limits:
            self.published[tr.cls].append(tr)
