"""End-of-pass RGB-D reconstruction of cones, reflective posts and A-frame signs.

All cues are measured in the current camera sequence. A row is a suggestion for
the memory layer, never a detection or an additional track. No reference-map
object, session name, track id or annotated frame is used for localization.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import combinations, pairwise
from math import dist
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

STRIPES = "striped_cone"
WARNING = "warning_cone"
POST = "reflective_post"
PARKING = "parking_a_frame"
CATEGORIES = {
    STRIPES: "traffic_cone",
    WARNING: "traffic_cone",
    POST: "temporary_sign",
    PARKING: "temporary_sign",
}
TARGETS = {"traffic_cone", "temporary_sign", "sign"}


@dataclass
class _View:
    frame: int
    kind: str
    box: tuple
    conf: float
    xyz: np.ndarray
    depth: float
    quality: float
    sharp: float
    method: str
    source: int | None = None


@dataclass
class _Member:
    kind: str
    xyz: np.ndarray
    views: dict[int, _View] = field(default_factory=dict)
    tid: int = 0


def _triples(mask, green, dark_limit=111, contrast=57):
    """Find three yellow runs separated and bordered by dark rubber.

    Use runs along individual columns. A single chevron can yield two or
    three *connected components* and neighboring chevrons can touch.
    """
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((2, 1), np.uint8), anchor=(0, 0)
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((2, 1), np.uint8), anchor=(0, 0)
    )
    edges = cv2.findNonZero(cv2.absdiff(mask[:-1, :].T, mask[1:, :].T))
    if edges is None:
        return []
    v, u = edges[:, 0, :].T
    starts = np.flatnonzero(mask[v, u] == 0)
    starts = starts[starts + 1 < len(v)]
    starts = starts[u[starts + 1] == u[starts]]
    # The two anchored morphology operations move each transition up 2 px.
    a, b, x = v[starts] + 3, v[starts + 1] + 3, u[starts]
    i = np.flatnonzero(x[:-2] == x[2:])
    if not len(i):
        return []
    j, k = i + 1, i + 2
    c, h = (a + b) // 2, b - a
    d, e = c[j] - c[i], c[k] - c[j]
    step = (d + e) * 0.5
    q = (
        (step >= 5)
        & (step < 80)
        & (abs(d - e) < 0.35 * step)
        & (np.minimum(np.minimum(h[i], h[j]), h[k]) >= 0.18 * step)
        & (np.maximum(np.maximum(h[i], h[j]), h[k]) <= 0.8 * step)
        & (a[i] - step * 0.4 > 0)
        & (b[k] + step * 0.4 < green.shape[0] - 1)
    )
    i, j, k, step = i[q], j[q], k[q], step[q]
    if not len(i):
        return []
    xx, margin = x[i], (step * 0.3).astype(int)
    dark = green[
        np.stack(
            [a[i] - margin, (b[i] + a[j]) // 2, (b[j] + a[k]) // 2, b[k] + margin]
        ),
        xx,
    ]
    bright = green[np.stack([c[i], c[j], c[k]]), xx]
    q = (np.max(dark, axis=0) <= dark_limit) & (
        np.mean(bright, axis=0) - np.mean(dark, axis=0) > contrast
    )
    return np.stack([2 * xx[q], c[j][q], step[q]], axis=1)


def _cones(b, g, r):
    yellow = cv2.inRange(
        cv2.merge([cv2.subtract(g, b), cv2.subtract(r, b), g]),
        (18, 13, 108),
        (255, 255, 255),
    ) & cv2.inRange(cv2.absdiff(r, g), 0, 46)
    points = _triples(yellow[:, ::2], g[:, ::2])
    while len(points):
        x, y, step = points[len(points) // 2]
        same = (
            (abs(points[:, 0] - x) <= 2.3 * step)
            & (abs(points[:, 1] - y) < 1.1 * step)
            & (abs(points[:, 2] - step) < 0.38 * step)
        )
        gp = points[same]
        points = points[~same]
        if len(gp) < max(2, 0.13 * step):
            continue
        x, y, step = np.median(gp, axis=0)
        # Center the box on the whole colored surface, not whichever face
        # happens to expose three unoccluded bands.
        a, u = max(0, round(x - 2 * step)), max(0, round(y - 1.7 * step))
        sl = yellow[u : round(y + 1.7 * step), a : round(x + 2 * step)]
        yy, xx = np.nonzero(sl)
        if not 1.1 * step**2 < len(xx) < 5.4 * step**2:
            continue
        x = a + np.median(xx)
        if abs(u + np.mean(yy) - y) > 0.5 * step:
            continue
        width = (1.88 + 0.32 * abs(2 * x / g.shape[1] - 1)) * step
        yield (
            STRIPES,
            (x - width, y - 3.08 * step, x + width, y + 2.56 * step),
            min(0.96, 0.64 + 0.35 * len(gp) / step),
        )


def _posts(b, g, r):
    red = cv2.inRange(
        cv2.merge([cv2.subtract(r, b), cv2.subtract(r, g), r]),
        (24, 32, 92),
        (255, 255, 255),
    )
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((3, 2), np.uint8))
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((3, 2), np.uint8))
    patches = []
    for contour in cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if 4 <= h <= 55 and 0.27 * h <= w < 1.5 * h:
            patches.append((x + w / 2 - 1, y + h / 2, h))
    for (x, y, h), (u, v, s) in combinations(sorted(patches, key=lambda p: p[1]), 2):
        step = v - y
        if (
            abs(u - x) > 0.4 * step
            or step < 10
            or not 0.31 * step <= min(h, s) <= max(h, s) <= 0.86 * step
        ):
            continue
        # Require white above, between and below the red reflectors.
        samples = [-0.53, 0.5, 1.65]
        if y - 0.55 * step < 0 or v + 0.7 * step >= g.shape[0] - 1:
            continue
        px = np.clip(
            np.rint([x + (u - x) * k for k in samples]).astype(int), 0, g.shape[1] - 1
        )
        py = np.rint([y + step * k for k in samples]).astype(int)
        if min(g[py, px]) < 130 or np.mean(g[py, px]) < 160 or np.mean(b[py, px]) < 142:
            continue
        cx = x + 2.7 * (u - x)
        yield POST, (cx - step, y - 1.45 * step, cx + step, y + 3.16 * step), 0.86


def _contrast_score(green, box):
    """Count independent vertical bright-dark-bright transitions.

    The conventional detector is allowed to propose saturated white or
    deeply shaded cones. Repeated bands are still required in the pixels.
    """
    x, y, u, v = box
    if v - y < 23 or not 0.39 <= (u - x) / (v - y) <= 0.91:
        return 0.0
    crop = cv2.resize(green[y:v, x:u], (32, 48), interpolation=cv2.INTER_LINEAR)
    panel = crop[:, 9:23].astype(np.float32)
    # Fit the vertical offset per column, since the tape forms chevrons.
    start = np.arange(10, 22)
    scores = []
    for step in (8, 9, 10):
        peaks = np.minimum.reduce([panel[start + j * step] for j in range(3)])
        dips = np.maximum.reduce(
            [panel[start + j * step - step // 2] for j in range(4)]
        )
        scores.append(float(np.mean((peaks - dips).max(axis=0) > 22)))
    return max(scores)


def striped_cone_supported(green, box, *, contrast=None):
    """Check the whole cone body before accepting a small patch of stripes.

    Slats and foliage can have three local bands and a plausible ground plane.
    Real cones have a dark rubber body and lower section, or broad, repeating
    contrast across the face even when sunshine washes out the black rubber.
    """
    if green is None or box is None or len(box) != 4:
        return False
    x, y, u, v = map(round, box)
    if not (0 <= x < u <= green.shape[1] and 0 <= y < v <= green.shape[0]):
        return False
    if v - y < 23 or not 0.35 <= (u - x) / (v - y) <= 1:
        return False
    if contrast is None:
        contrast = _contrast_score(green, (x, y, u, v))
    crop = cv2.resize(green[y:v, x:u], (24, 48))
    panel = crop[7:38, 8:16]
    spread = np.std(panel)
    if contrast >= 0.27 and spread >= 60:
        # A sunlit black stripe can register as gray. Enough of the panel
        # still alternates between strongly separated bright and dark runs.
        return True
    return bool(
        contrast >= 0.13
        and np.mean(panel < 74) >= 0.22
        and np.mean(crop[31:40, 8:16] < 76) >= 0.20
        and spread >= 21
    )


def _sign_kind(img, box, cls):
    x, y, u, v = box
    w, h = u - x, v - y
    if h < 34 or not 0.41 * h <= w <= 0.95 * h:
        return None
    crop = cv2.resize(img[y:v, x:u], (36, 48))
    b, g, r = cv2.split(crop)
    bright = cv2.inRange(
        cv2.merge([cv2.subtract(g, b), cv2.subtract(r, b), g]),
        (28, 12, 78),
        (240, 240, 255),
    )
    # Yellow-green text cone with solid black base.
    if (
        np.mean(cv2.subtract(g, r)[12:32, 13:23]) > 7
        and np.mean(bright[12:32, 13:23] > 0) > 0.43
        and np.mean(g[36:43, 8:28] < 80) > 0.55
        and np.mean(bright[:, :7] > 0) < 0.15
        and np.mean(bright[:, -7:] > 0) < 0.15
    ):
        return WARNING
    if cls == "traffic_cone":
        return None
    # A gray folding board with a top handle. Color and shape only create
    # candidates, accepted below only with repeated separate, aligned boards.
    delta = cv2.subtract(cv2.max(cv2.max(r, g), b), cv2.min(cv2.min(r, g), b))
    if np.mean(delta < 35) > 0.87 and np.std(g[2:35, 5:31]) >= 14:
        return PARKING
    return None


def _camera_box(raw, w, h):
    x, y, u, v = map(round, raw)
    return (
        (x, y, u, v)
        if x >= 2 and u <= w - 2 and y >= 2 and v <= h - 2 and u > x and v > y
        else None
    )


def _measure(frame, kind, box, conf, green, depth, pose, k, method, source=None):
    """Backproject a single physical footprint against its local ground patch."""
    x, y, u, v = box
    w, h = u - x, v - y
    cx = (x + u) / 2
    fx, fy, ox, oy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    rot, origin = pose[:3, :3], pose[:3, 3]
    if kind == STRIPES:
        crop = cv2.resize(green[y:v, x:u], (24, 48))
        panel = crop[7:38, 8:16]
        if method in {"contrast_detector", "view_template"}:
            if np.std(panel) < 21:
                return None
        elif (
            np.mean(panel < 74) < 0.22
            or np.mean(crop[31:40, 8:16] < 76) < 0.20
            or np.std(panel) < 31
        ):
            return None
    # Ground is estimated per view. Its global z varies over the route.
    stride = max(1, h // 30)
    yp, xp = np.mgrid[v : min(v + int(0.38 * h), depth.shape[0]) : stride, x:u:stride]
    dp = depth[yp, xp]
    valid = (dp > 0.3) & (dp < 23.0)
    if valid.sum() < 12:
        return None
    dz = (xp - ox) / fx * rot[2, 0] + (yp - oy) / fy * rot[2, 1] + rot[2, 2]
    heights = (dz * dp)[valid]
    z = np.median(heights)
    if not -2.0 < z < -0.92 or np.median(abs(heights - z)) > 0.085:
        return None
    # A box ends on the near rim of the foot. The post has a smaller,
    # circular base. Correct toward its center along the horizontal ray.
    foot = rot @ np.array([(cx - ox) / fx, (v - oy) / fy, 1.0])
    if foot[2] >= -0.05 or np.linalg.norm(foot[:2]) < 1e-6:
        return None
    rim = {STRIPES: 0.23, POST: 0.14, PARKING: 0.17, WARNING: 0.20}[kind]
    scale = z / foot[2] + rim / np.linalg.norm(foot[:2])
    if not 1 < scale < 20:
        return None
    height = h * scale / fy
    low, high = {
        STRIPES: (0.54, 1.05),
        POST: (0.57, 1.19),
        WARNING: (0.54, 1.18),
        PARKING: (0.52, 0.97),
    }[kind]
    if not low <= height <= high:
        return None
    mid = depth[
        round(y + 0.34 * h) : round(y + 0.72 * h),
        round(cx - 0.12 * w) : round(cx + 0.12 * w),
    ]
    mid = mid[(mid > 0.5) & (mid < 24)]
    if len(mid) < 5 and kind != POST:
        return None
    center = float(np.median(mid)) if len(mid) else scale
    if kind != POST and not 0.76 * scale <= center <= 1.38 * scale:
        return None
    # Stereo depths of small distant objects spill into the background.
    # Prefer the local ground beyond six meters and for thin hollow items.
    if kind == STRIPES and abs(center - scale) < 0.22 * scale:
        weight = np.clip((7 - scale) / 4, 0.03, 0.86)
        scale += weight * (center + 0.09 - scale)
    xyz = origin + foot * scale
    xyz[2] = origin[2] + z + (0.4 if kind == POST else 0.34)
    sharp = float(cv2.Laplacian(green[y:v, x:u], cv2.CV_32F).var())
    quality = 0.35 * conf + 0.50 * min(1.0, h / 200) + 0.15 * min(1.0, sharp / 1100)
    return _View(
        frame,
        kind,
        box,
        float(conf),
        xyz,
        float(scale),
        float(quality),
        sharp,
        method,
        source,
    )


def _frame(dataset, frame, pose, k, proposals):
    path = dataset / "rgb" / f"{frame:06d}.png"
    if not path.is_file():
        return None
    img = cv2.imread(str(path))
    if img is None:
        return None
    b, g, r = cv2.split(img)
    height, width = g.shape
    candidates = [
        (kind, box, conf, "rgb_stripes", None)
        for kind, box, conf in (*_cones(b, g, r), *_posts(b, g, r))
    ]
    for box, (conf, tid, cls) in proposals.items():
        if conf < 0.33 or _camera_box(box, width, height) is None:
            continue
        if cls == "traffic_cone" and _contrast_score(g, box) >= 0.27:
            candidates.append((STRIPES, box, conf, "contrast_detector", tid))
        kind = _sign_kind(img, box, cls)
        if kind:
            candidates.append((kind, box, conf, "rgbd_detector", tid))
    if not candidates:
        return []
    depth_path = dataset / "depth" / f"{frame:06d}.npy"
    if not depth_path.is_file():
        return None
    depth = np.load(depth_path, allow_pickle=False)
    if depth.shape != g.shape:
        raise ValueError(f"RGB and depth dimensions disagree at frame {frame}")
    results = []
    for kind, raw, conf, method, source in candidates:
        box = _camera_box(raw, width, height)
        if box:
            # Enclose the handle and base when a detector independently
            # agrees on one full cone. A strip spanning a row cannot pass.
            if kind == STRIPES and method == "rgb_stripes":
                a, b0, c, e = box
                h = e - b0
                matches = [
                    (score, obs, tid)
                    for obs, (score, tid, cls) in proposals.items()
                    for x, y, u, v in [obs]
                    if cls == "traffic_cone"
                    and score >= 0.50
                    and 0.46 * h <= u - x <= 0.93 * h
                    and 0.85 * h <= v - y <= 1.17 * h
                    and abs(x + u - a - c) < 0.2 * h
                    and abs(y + v - b0 - e) < 0.26 * h
                    and _camera_box(obs, width, height)
                ]
                if matches:
                    score, box, source = max(matches)
                    conf, method = max(conf, score), "rgb_stripes_detector"
            v = _measure(frame, kind, box, conf, g, depth, pose, k, method, source)
            if v:
                results.append(v)
    return results


def _scan(dataset, poses, k, rows, workers):
    proposals = defaultdict(dict)
    for row in rows:
        if row["class_name"] not in TARGETS:
            continue
        for obs in row.get("observations", []):
            key, box = obs["frame_idx"], tuple(obs["box"])
            value = (
                obs.get("conf", 0.0),
                obs.get("source_track_id", row["track_id"]),
                row["class_name"],
            )
            if value > proposals[key].get(box, (-1.0, 0)):
                proposals[key][box] = value

    def measure(frame):
        return _frame(dataset, frame, poses[frame], k, proposals.get(frame, {}))

    frames, views, unreadable = sorted(poses), [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for frame, items in zip(frames, pool.map(measure, frames)):
            if items is None:
                unreadable.append(frame)
            else:
                views.extend(items)
    return views, unreadable


def _distinct_footprints(center, other, seed, local):
    """Nearby anchors require repeated separate silhouettes on the same frames."""
    if dist(center[:2], other[:2]) > 1.25:
        return True
    if dist(center[:2], other[:2]) < 0.60:
        return False
    frames = {v.frame: v.box for v in seed if dist(v.xyz[:2], other[:2]) < 0.34}
    return (
        len(
            {
                v.frame
                for v in local
                if v.frame in frames and _disjoint(frames[v.frame], v.box, 0.53)
            }
        )
        >= 3
    )


def _anchors(views):
    """Local modes from resolvable views only. A chain of distant, noisy
    depth observations must not connect two adjacent physical instances."""
    members = []
    for kind in CATEGORIES:
        radius = {STRIPES: 7.3, POST: 8.0, PARKING: 7.5, WARNING: 11.0}[kind]
        seed = [v for v in views if v.kind == kind and v.depth <= radius]
        if not seed:
            continue
        xyz = np.array([v.xyz for v in seed])
        near = cKDTree(xyz).query_ball_point(xyz, 0.45)
        weight = np.asarray([max(2.5, v.depth) ** -2 for v in seed])
        # Stronger close views win before any large, distant component.
        centers = []
        for i in sorted(range(len(seed)), key=lambda i: -weight[near[i]].sum()):
            if any(dist(xyz[i][:2], other[:2]) < 0.58 for other in centers):
                continue
            local = [
                seed[j]
                for j in near[i]
                if not any(dist(xyz[j][:2], other[:2]) < 0.46 for other in centers)
            ]
            if len({v.frame for v in local}) < (3 if kind == PARKING else 5):
                continue
            if (
                kind == STRIPES
                and len({v.frame for v in local if v.source is not None}) < 2
                and len({v.frame for v in local if v.method == "rgb_stripes"}) < 10
            ):
                continue
            local = sorted(local, key=lambda v: v.depth)[: max(5, len(local) // 2)]
            center = np.median([v.xyz for v in local], axis=0)
            if not all(
                _distinct_footprints(center, other, seed, local) for other in centers
            ):
                continue
            centers.append(center)
            members.append(_Member(kind, center))
    return members


def _project(xyz, pose, k):
    cam = (xyz - pose[:3, 3]) @ pose[:3, :3]
    if cam[2] <= 0.6:
        return None
    u, v, z = k @ cam
    return u / z, v / z, z


def _disjoint(a, b, tolerance=0.15):
    x, y, u, v = a
    lft, top, right, bottom = b
    overlap = max(0, min(u, right) - max(x, lft)) * max(0, min(v, bottom) - max(y, top))
    return overlap <= tolerance * min((u - x) * (v - y), (right - lft) * (bottom - top))


def _attach(members, views, poses, k):
    """Depth and image reprojection jointly assign one view per object.
    Co-visible separated boxes cannot be consumed twice."""
    if not members:
        return
    index = cKDTree(np.array([m.xyz for m in members]))
    buckets = defaultdict(list)
    for view in views:
        options = []
        for idx in index.query_ball_point(
            view.xyz, min(2.1, 0.44 + view.depth * 0.105)
        ):
            m = members[idx]
            if m.kind != view.kind:
                continue
            projection = _project(m.xyz, poses[view.frame], k)
            if projection is None:
                continue
            x, y, u, v = view.box
            a, b, z = projection
            error = dist(((x + u) / 2, (y + v) / 2), (a, b)) / (v - y)
            scale_error = abs(view.depth / z - 1.0)
            if error <= 0.40 and scale_error <= 0.24:
                options.append((error + scale_error * 1.6, idx))
        if options:
            cost, i = min(options)
            buckets[view.frame].append((cost - 0.25 * view.quality, i, view))
    for items in buckets.values():
        assigned = []
        for _, i, v in sorted(items, key=lambda item: item[0]):
            if v.frame in members[i].views or any(
                not _disjoint(
                    u.box, v.box, 0.55 if abs(v.depth - u.depth) > 0.42 else 0.24
                )
                for u in assigned
            ):
                continue
            members[i].views[v.frame] = v
            assigned.append(v)
    members[:] = [m for m in members if len(m.views) >= (3 if m.kind == PARKING else 5)]


def _components(members, geometric=False):
    links = defaultdict(set)
    for i, j in combinations(range(len(members)), 2):
        a, b = members[i], members[j]
        if a.kind != b.kind or a.kind not in {STRIPES, PARKING}:
            continue
        if not 0.55 <= dist(a.xyz, b.xyz) <= (3.25 if a.kind == PARKING else 5.9):
            continue
        frames = a.views.keys() & b.views.keys()
        adjacent = (
            a.kind == STRIPES
            and geometric
            and max(min(a.views), min(b.views)) <= min(max(a.views), max(b.views)) + 20
        )
        if (
            adjacent
            or sum(_disjoint(a.views[f].box, b.views[f].box, 0.49) for f in frames) >= 3
        ):
            links[i].add(j)
            links[j].add(i)
    unseen = set(links)
    while unseen:
        component, active = set(), {min(unseen)}
        while active:
            i = active.pop()
            if i in component:
                continue
            component.add(i)
            active.update(links[i] - component)
        unseen -= component
        if len(component) >= 3:
            yield [members[i] for i in sorted(component)]


def _layout(component):
    points = np.array([m.xyz[:2] for m in component])
    center = points.mean(axis=0)
    axis, normal = np.linalg.svd(points - center, full_matrices=False)[2]
    if axis[np.argmax(abs(axis))] < 0:
        axis = -axis
    offsets = (points - center) @ normal
    if max(abs(offsets)) <= 0.24:
        return "line", np.argsort(points @ axis), offsets[:, None] * normal
    if len(points) == 4 and len(cv2.convexHull(points.astype(np.float32))) == 4:
        angle = np.arctan2(*(points - center).T[::-1])
        order = np.argsort(angle)
        edges = np.roll(points[order], -1, axis=0) - points[order]
        unit = edges / np.linalg.norm(edges, axis=1, keepdims=True)
        if max(abs(np.sum(unit * np.roll(unit, 1, axis=0), axis=1))) < 0.76:
            return "perimeter", order, None
    return None, None, None


def _extend_lines(members, dataset, poses, k):
    """Look for missing co-visibility across a *possible* straight run.

    A depth gap never suffices to join two components. Try to observe the
    two end members together, then rerun the same co-visibility test.
    """
    for comp in _components(members, geometric=True):
        if comp[0].kind != STRIPES:
            continue
        core = _straight_core(comp)
        layout, order, _ = _layout(core)
        if layout != "line":
            continue
        for i, j in pairwise(order):
            a, b = core[i], core[j]
            if len(a.views.keys() & b.views.keys()) < 3 and dist(a.xyz, b.xyz) <= 5.9:
                _complete([a, b], dataset, poses, k)


def _straight_core(component):
    """Retain a measured line at a junction, leaving branches independent."""
    if len(component) < 4 or _layout(component)[0] is not None:
        return component
    points = np.asarray([m.xyz[:2] for m in component])
    options = []
    for i, j in combinations(range(len(points)), 2):
        vector = points[j] - points[i]
        length = np.linalg.norm(vector)
        if length < 2:
            continue
        error = np.abs(
            (points - points[i]) @ np.array([-vector[1], vector[0]]) / length
        )
        ids = np.flatnonzero(error < 0.36)
        if (
            3 <= len(ids) < len(points)
            and _layout([component[q] for q in ids])[0] == "line"
        ):
            options.append((len(ids), length, tuple(ids)))
    if options:
        return [component[i] for i in max(options)[-1]]
    return component


def _complete(component, dataset, poses, k):
    """Search for missing small members in potential overview frames.

    A projection is only a search window. Each rectangle must match a real
    crop of that member, repeat the stripe pattern and have valid ground
    geometry. No new object or map position originates from this step.
    """
    counts = Counter(f for m in component for f in m.views)
    pair = len(component) == 2
    shape_hint = [k[1, 2] * 2, k[0, 2] * 2]
    candidates = []
    for f, count in counts.items():
        if count < (1 if pair else 2) or count == len(component):
            continue
        projections = [_project(m.xyz, poses[f], k) for m in component]
        if any(p is None for p in projections):
            continue
        predicted = [(x, y, 0.77 * k[1, 1] / z) for x, y, z in projections]
        if all(
            20 <= h and 0 < x < shape_hint[1] and 0 < y < shape_hint[0]
            for x, y, h in predicted
        ):
            candidates.append((count, min(p[2] for p in predicted), f, predicted))
    cache = {}
    for _, _, f, predicted in sorted(candidates, reverse=True)[:32]:
        if pair and len(component[0].views.keys() & component[1].views.keys()) >= 6:
            break
        img = cv2.imread(str(dataset / "rgb" / f"{f:06d}.png"))
        if img is None:
            continue
        g = img[:, :, 1]
        depth = np.load(dataset / "depth" / f"{f:06d}.npy", allow_pickle=False)
        shifts = []
        boxes = []
        for m, (a, b, h) in zip(component, predicted):
            if f in m.views:
                x, y, u, v = m.views[f].box
                shifts.append([((x + u) / 2 - a) / h, ((y + v) / 2 - b) / h])
                boxes.append(m.views[f].box)
        dx, dy = np.median(shifts, axis=0)
        for m, (a, b, h) in zip(component, predicted):
            if f in m.views:
                continue
            a += dx * h
            b += dy * h
            wy = 1.16 if pair else 0.85
            x0, y0 = max(0, round(a - 0.72 * h)), max(0, round(b - wy * h))
            window = g[y0 : round(b + wy * h), x0 : round(a + 0.72 * h)]
            matches = []
            source = [v for v in m.views.values() if v.method != "view_template"]
            seeds = sorted(source, key=lambda v: abs(v.frame - f))
            for seed in seeds[:6:2]:
                key = (seed.frame, seed.box)
                if key not in cache:
                    x, y, u, v = seed.box
                    src = cv2.imread(str(dataset / "rgb" / f"{seed.frame:06d}.png"))
                    cache[key] = src[y:v, x:u, 1]
                template = cache[key]
                for scale in (0.90, 1.0, 1.10):
                    hh, ww = round(scale * h), round(scale * h * 0.61)
                    if window.shape[0] < hh or window.shape[1] < ww:
                        continue
                    patch = cv2.resize(template, (ww, hh), interpolation=cv2.INTER_AREA)
                    result = cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED)
                    _, score, _, (x, y) = cv2.minMaxLoc(result)
                    x, y = x + x0, y + y0
                    box = (x, y, x + ww, y + hh)
                    if score >= 0.52 and all(_disjoint(box, other) for other in boxes):
                        matches.append((score, box))
            for score, box in sorted(matches, reverse=True):
                if (
                    not _camera_box(box, g.shape[1], g.shape[0])
                    or _contrast_score(g, box) < 0.13
                ):
                    continue
                v = _measure(
                    f, STRIPES, box, score, g, depth, poses[f], k, "view_template"
                )
                if v and dist(m.xyz, v.xyz) < 0.44 + v.depth * 0.12:
                    m.views[f] = v
                    boxes.append(box)
                    break


def _group_record(layout, ordered, original):
    frames = sorted(set().union(*(m.views for m in ordered)))
    evidence = {}
    for f in frames:
        present = [m for m in ordered if f in m.views]
        if len(present) >= 2 and all(
            _disjoint(a.views[f].box, b.views[f].box)
            for a, b in combinations(present, 2)
        ):
            evidence[f] = present
    references = []
    uncovered = {m.tid for m in ordered}
    while uncovered and evidence:
        frame = max(
            evidence,
            key=lambda f: (
                len(uncovered & {m.tid for m in evidence[f]}),
                len(evidence[f]),
                sum(m.views[f].quality for m in evidence[f]),
            ),
        )
        covered = uncovered & {m.tid for m in evidence[frame]}
        if not covered:
            break
        references.append(frame)
        uncovered -= covered
    return {
        "layout": layout,
        "class_name": CATEGORIES[ordered[0].kind],
        "subtype": ordered[0].kind,
        "track_ids": [m.tid for m in ordered],
        "gaps_m": [round(dist(a.xyz[:2], b.xyz[:2]), 3) for a, b in pairwise(ordered)],
        "reference_frames": references,
        "evidence_frames": sorted(evidence),
        "full_frames": [
            f for f, items in evidence.items() if len(items) == len(ordered)
        ],
        "measured_positions_m": [original[m.tid] for m in ordered],
        "positions_m": [m.xyz.round(4).tolist() for m in ordered],
        "max_adjustment_m": round(
            max(dist(original[m.tid], m.xyz) for m in ordered), 4
        ),
    }


def _trace(row, members, poses, k):
    """Trace a historical detection to supported members in its actual frames."""
    cls = row["class_name"]
    if cls not in TARGETS | {"barrier"}:
        return None
    direct, covered = Counter(), Counter()
    projected = Counter()
    rejected, total = 0, 0
    for obs in row.get("observations", []):
        f = obs["frame_idx"]
        if f not in poses:
            continue
        total += 1
        x, y, u, v = obs["box"]
        z = obs.get("position_m", row["position_m"])[2] - poses[f][2, 3]
        if u - x > (v - y) * 1.35 or not -2.1 < z < -0.45:
            rejected += 1
        for member in members:
            if f not in member.views:
                if (
                    (cls == "traffic_cone" and member.kind in {STRIPES, POST})
                    or (cls == "barrier" and member.kind == PARKING)
                ) and 0.21 * (v - y) < u - x < 0.99 * (v - y):
                    p = _project(member.xyz, poses[f], k)
                    if p is not None:
                        px, py, s = p
                        if (
                            dist((px, py), ((x + u) / 2, (y + v) / 2)) < 0.48 * (v - y)
                            and 0.52 < (v - y) * s / k[1, 1] < 1.08
                        ):
                            projected[member.tid] += 1
                continue
            if cls == "sign" and member.kind != PARKING:
                continue
            a, b, c, d = member.views[f].box
            area = max(0, min(u, c) - max(x, a)) * max(0, min(v, d) - max(y, b))
            if area / max(1, (u - x) * (v - y) + (c - a) * (d - b) - area) >= 0.37:
                direct[member.tid] += 1
            elif (
                x <= (a + c) / 2 <= u
                and y <= (b + d) / 2 <= v
                and area > 0.3 * (c - a) * (d - b)
            ):
                covered[member.tid] += 1
    direct_ids = sorted(tid for tid, n in direct.items() if n >= 2)
    covered_ids = sorted(
        tid for tid, n in covered.items() if n >= 2 and tid not in direct_ids
    )
    nearby = []
    if not direct_ids and not covered_ids and projected:
        tid, n = projected.most_common(1)[0]
        if n >= 3 and n >= 0.24 * total:
            nearby.append(tid)
    if not direct_ids and not covered_ids and not nearby:
        # A track seen from the side can straddle two boards without ever
        # containing either full independent frontal detection.
        for m in members:
            if cls == "sign" or (
                (cls == "traffic_cone") != (m.kind in {STRIPES, WARNING})
            ):
                continue
            if dist(row["position_m"], m.xyz) <= 0.81 and any(
                row["first_frame"] - 20 <= f <= row["last_frame"] + 20 for f in m.views
            ):
                nearby.append(m.tid)
    if direct_ids:
        reason = "single_view_matches"
    elif covered_ids and cls != "sign":
        reason = "multi_object_crop"
    elif nearby:
        reason = "nearby_fragment"
    elif cls == "traffic_cone" and total >= 3 and rejected >= 0.80 * total:
        reason = "invalid_height_or_extent"
    else:
        return None
    return {
        "track_id": row["track_id"],
        "class_name": cls,
        "reason": reason,
        "replaced_by": sorted(set(direct_ids + covered_ids + nearby)),
        "direct": direct_ids,
        "overview": covered_ids,
        "near": nearby,
    }


def _track(member, source_ids, original):
    observations = []
    cls = CATEGORIES[member.kind]
    for frame, v in sorted(member.views.items()):
        observations.append(
            {
                "frame_idx": frame,
                "box": list(v.box),
                "class_name": cls,
                "source": v.method,
                "conf": round(v.conf, 5),
                "quality": round(v.quality, 5),
                "sharpness": round(v.sharp, 2),
                "truncated": False,
                "occlusion": 0.0,
                "motion_ratio": 0.0,
                "parts": [],
                "position_m": v.xyz.round(4).tolist(),
                "depth_m": round(v.depth, 4),
                "source_track_id": v.source if v.source is not None else member.tid,
            }
        )
    best = max(observations, key=lambda o: o["quality"])
    dims = {
        STRIPES: [0.43, 0.43, 0.70],
        POST: [0.30, 0.30, 0.80],
        WARNING: [0.43, 0.43, 0.70],
        PARKING: [0.41, 0.31, 0.69],
    }[member.kind]
    frames = sorted(member.views)
    conf = [o["conf"] for o in observations]
    return {
        "track_id": member.tid,
        "class_name": cls,
        "original_class_name": cls,
        "mobility": "movable",
        "motion_state": "static",
        "observations": observations,
        "frames": frames,
        "num_obs": len(frames),
        "first_frame": frames[0],
        "last_frame": frames[-1],
        "best_frame": best["frame_idx"],
        "best_box": best["box"],
        "best_truncated": False,
        "best_score": best["quality"],
        "position_m": member.xyz.round(4).tolist(),
        "dimensions_m": dims,
        "matched_entity_id": None,
        "class_votes": {cls: round(sum(conf), 5)},
        "sources": sorted({o["source"] for o in observations}),
        "max_conf": max(conf),
        "mean_conf": round(float(np.mean(conf)), 5),
        "subtype": member.kind,
        "row_instance": {
            "subtype": member.kind,
            "source_track_ids": sorted(source_ids),
            "measured_position_m": original,
            "dimensions_source": "category_prior",
        },
        "merged_track_ids": sorted(source_ids),
        "part_track_ids": [],
        "parts": [],
    }


def _standalone(member, dataset):
    """A single folding parking board needs repeated visible handle slots.

    The lower panel must be dark, relatively uniform and bordered by the
    open side. This is a conservative fallback for backlit boards whose
    detector switched between a generic sign and a barrier.
    """
    if member.kind != PARKING or len(member.views) < 12:
        return False
    checked = sorted(member.views.values(), key=lambda v: -v.quality)[:15]
    hits = 0
    for view in checked:
        img = cv2.imread(str(dataset / "rgb" / f"{view.frame:06d}.png"))
        if img is None:
            continue
        x, y, u, v = view.box
        crop = cv2.resize(img[y:v, x:u, 1], (36, 48))
        slot = crop[3:8, 13:22].mean()
        face = crop[10:18, 13:22].mean()
        panel = crop[22:33, 13:22]
        edge = max(crop[22:33, :4].mean(), crop[22:33, -4:].mean())
        if slot > face + 32 and panel.std() < 14 and edge > panel.mean() + 22:
            hits += 1
    return hits >= 8


def _sign_handover(row, signs, poses, k):
    """Link a distant cone label to a close sign only across a short handoff.

    Restrict this to an actual image-plane continuation on both sides of
    the class change. It does not generate a new detection or group.
    """
    if row["class_name"] != "traffic_cone":
        return None
    matches = []
    for sign in signs:
        if not -15 <= sign["first_frame"] - row["last_frame"] <= 12:
            continue
        if dist(row["position_m"], sign["position_m"]) > 1.2:
            continue
        point = np.asarray(sign["position_m"])
        votes = 0
        for obs in row.get("observations", []):
            f = obs["frame_idx"]
            p = _project(point, poses[f], k) if f in poses else None
            if p is None:
                continue
            a, b, z = p
            x, y, u, v = obs["box"]
            if (
                dist((a, b), ((x + u) / 2, (y + v) / 2)) < 0.24 * (v - y)
                and 0.50 < (v - y) * z / k[1, 1] < 0.98
            ):
                votes += 1
        if votes >= max(6, 0.65 * row["num_obs"]):
            matches.append(sign["track_id"])
    if len(matches) == 1:
        return {
            "track_id": row["track_id"],
            "class_name": row["class_name"],
            "reason": "close_sign_handover",
            "replaced_by": matches,
            "direct": [],
            "overview": [],
            "near": matches,
        }
    return None


def reconstruct_rows(
    tracks,
    *,
    dataset,
    poses,
    camera_k,
    raw_tracks=None,
    previous_tracks=None,
    track_ids=None,
    workers=12,
):
    """Return independent tracks and JSON audit. Inputs and the dataset stay unchanged.

    `previous_tracks` is optional and consulted for the comparison report only.
    A call with no readable localized RGB-D observations is a no-op.
    """
    poses = {int(f): np.asarray(p, dtype=float) for f, p in poses.items()}
    k = np.asarray(camera_k, dtype=float)
    if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError(
            "Expected finite 3x3 camera intrinsics with positive focal lengths"
        )
    if any(p.shape != (4, 4) or not np.isfinite(p).all() for p in poses.values()):
        raise ValueError("Expected finite 4x4 camera-to-map poses")
    raw = list(raw_tracks or [])
    views, missing = _scan(Path(dataset), poses, k, tracks + raw, workers)
    members = _anchors(views)
    _attach(members, views, poses, k)
    groups = []
    _extend_lines(members, Path(dataset), poses, k)
    for component in _components(members):
        component = _straight_core(component)
        layout, order, adjustments = _layout(component)
        if layout is None:
            continue
        if component[0].kind == PARKING and (
            layout != "line"
            or len(set.intersection(*(set(m.views) for m in component))) < 3
        ):
            continue
        groups.append((layout, [component[i] for i in order], adjustments, component))
    accepted = {id(m) for _, ordered, _, _ in groups for m in ordered}
    single_boards = [
        m for m in members if id(m) not in accepted and _standalone(m, Path(dataset))
    ]
    members = [
        m
        for m in members
        if m.kind != PARKING
        or id(m) in accepted
        or any(m is candidate for candidate in single_boards)
    ]
    members.sort(key=lambda m: (min(m.views), m.kind, m.xyz[0]))
    if track_ids is None:
        from itertools import count
        track_ids = count(max((r["track_id"] for r in tracks + raw), default=0) + 1)
    original = {}
    for m in members:
        m.tid = next(track_ids)
        original[m.tid] = m.xyz.round(4).tolist()
    reports = []
    for layout, ordered, offsets, component in groups:
        if offsets is not None:
            for m, offset in zip(component, offsets):
                m.xyz[:2] -= offset
        if ordered[0].kind == STRIPES:
            _complete(ordered, Path(dataset), poses, k)
        group = _group_record(layout, ordered, original)
        if group["reference_frames"]:
            reports.append(group)

    signs = [
        row
        for row in tracks
        if row["class_name"] == "sign" and row.get("num_obs", 0) >= 8
    ]

    def links(rows):
        if len(missing) == len(poses):
            return []
        traced = []
        for row in rows:
            if row["class_name"] == "barrier":
                entry = _trace(row, single_boards, poses, k) if single_boards else None
            else:
                entry = _trace(row, members, poses, k) or _sign_handover(
                    row, signs, poses, k
                )
            if entry:
                traced.append(entry)
        return traced

    retired, raw_links = links(tracks), links(raw)
    retired_ids = {item["track_id"] for item in retired}
    sources = defaultdict(set)
    for item in retired + raw_links:
        for tid in item["replaced_by"]:
            sources[tid].add(item["track_id"])
    kept = [row for row in tracks if row["track_id"] not in retired_ids]
    reconstructed = [_track(m, sources[m.tid], original[m.tid]) for m in members]
    audit = {
        "groups": reports,
        "retired": retired,
        "raw": raw_links,
        "previous": links(previous_tracks or []),
        "counts": dict(Counter(m.kind for m in members)),
        "frames_scanned": len(poses) - len(missing),
        "missing_frames": missing,
        "members": [
            {
                k: t[k]
                for k in (
                    "track_id",
                    "class_name",
                    "subtype",
                    "position_m",
                    "num_obs",
                    "best_frame",
                    "best_box",
                    "row_instance",
                )
            }
            for t in reconstructed
        ],
    }
    return kept + reconstructed, audit
