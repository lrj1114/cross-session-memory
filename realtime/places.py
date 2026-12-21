"""Derive bounded, reusable places in the reference map's XY plane.

Only the first session seeds the partition. For later sessions restore
PlaceIndex(saved_places) and pass map-frame positions to assign() or locate().
The implementation is independent of the detector and uses only the stdlib.
"""
from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path

from workspace_paths import CROSS_SESSION, HERE

MANIFEST = HERE / "map_index/manifest.json"
FREE_SPACE = CROSS_SESSION / "viewer-backup/web-gdino-sam2/map-evidence-gdino-sam2.json"
REVIEWED = HERE / "backup/master_memory-reviewed.sqlite3"
SEED_RADIUS_M = 28.0
# Counterclockwise from the entrance, with the opposite long road at the top.
LOOP_ROLES = ("入口", "下方右段", "右下角", "右侧直路", "右上角", "上方右段",
              "上方左段", "左上角", "左侧直路", "左下角", "下方左段")
MIN_SPACING_M = 10.0
MAX_BORDER_SHIFT_M = 3.0
ROW_CLEARANCE_M = 0.25
FREE_MARGIN_M = 6.0
BORDER_M = 1.5
HEIGHT_M = 3.0
ANCHORS = {"reference_keyframe", "map_local_anchor", "map_global_reloc", "map_surface_anchor"}


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _translation(pose):
    return [pose[i][3] for i in range(3)]


def _valid_position(p):
    return (isinstance(p, (tuple, list)) and len(p) in (2, 3)
            and all(type(v) in (int, float) and math.isfinite(v) for v in p))


def _corner_seeds(route):
    """Detect the 4 extreme corners of a loop route via 2D PCA principal axes."""
    if len(route) < 8:
        return []
    mx = sum(p[0] for p in route) / len(route)
    my = sum(p[1] for p in route) / len(route)
    sxx = sum((p[0] - mx) ** 2 for p in route)
    syy = sum((p[1] - my) ** 2 for p in route)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in route)
    theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    ca, sa = math.cos(theta), math.sin(theta)
    uv = [((p[0] - mx) * ca + (p[1] - my) * sa,
           -(p[0] - mx) * sa + (p[1] - my) * ca) for p in route]
    u_min, u_max = min(x for x, _ in uv), max(x for x, _ in uv)
    v_min, v_max = min(y for _, y in uv), max(y for _, y in uv)
    if (u_max - u_min) < 20.0 or (v_max - v_min) < 20.0:
        return []
    corners = []
    for cu, cv in ((u_min, v_min), (u_max, v_min), (u_max, v_max), (u_min, v_max)):
        idx = min(range(len(route)), key=lambda i: math.hypot(uv[i][0] - cu, uv[i][1] - cv))
        if all(_distance(route[idx], route[c]) > MIN_SPACING_M for c in corners):
            corners.append(idx)
    return corners


def _loop_seeds(route):
    """Fit the entrance, four turns and six paired straights to real keyframes."""
    corners = _corner_seeds(route)
    if len(corners) != 4:
        return []

    def along(a, b, t):
        return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))

    # The PCA axes can flip sign. Orient the loop using the edge nearest the
    # entrance, retaining the counterclockwise winding of the corners.
    x, y = route[0][:2]
    edges = []
    for i, j in zip(corners, corners[1:] + corners[:1]):
        a, b = route[i], route[j]
        u = ((x - a[0]) * (b[0] - a[0]) + (y - a[1]) * (b[1] - a[1])) / _distance(a, b)**2
        foot = along(a, b, max(0., min(1., u)))
        edges.append((_distance(route[0], foot), u))
    start = min(range(4), key=lambda i: edges[i][0])
    distance, u = edges[start]
    left, right, far_right, far_left = corners[start:] + corners[:start]
    a, b, c, d = (route[i] for i in (left, right, far_right, far_left))
    base = _distance(a, b)
    short_approach = min(u, 1 - u)
    if (short_approach * base < 2 * MIN_SPACING_M
            or base < max(_distance(b, c), _distance(d, a)) or distance > base / 4):
        return []

    # Symmetric offsets from the projected entrance. Use half the longer
    # approach, leaving at least a quarter of the shorter one for its turn.
    offset = min((1 - short_approach) / 2, .75 * short_approach,
                 short_approach - MIN_SPACING_M / base)
    targets = [(a, b, u + offset), (b, c, .5), (c, d, 1/3),
               (c, d, 2/3), (d, a, .5), (a, b, u - offset)]
    mids = []
    for first, last, t in targets:
        target = along(first, last, t)
        idx = min(range(len(route)), key=lambda i: _distance(route[i], target))
        # A missing side (e.g. a U-shaped path) has no real road here.
        if _distance(route[idx], target) > min(10., _distance(first, last) / 5):
            return []
        mids.append(idx)
    seeds = [0, mids[0], right, mids[1], far_right, mids[2],
             mids[3], far_left, mids[4], left, mids[5]]
    if any(_distance(route[i], route[j]) < MIN_SPACING_M
           for n, i in enumerate(seeds) for j in seeds[:n]):
        return []
    return seeds


def _cluster(route):
    """Use geometry alone. Fall back to distance sampling on other routes."""
    seeds = _loop_seeds(route)
    if seeds:
        return seeds, LOOP_ROLES
    seeds = [0]
    while len(seeds) < len(LOOP_ROLES):
        nearest = [min(_distance(p, route[j]) for j in seeds) for p in route]
        if max(nearest) <= SEED_RADIUS_M:
            break
        seeds.append(max(range(len(route)), key=nearest.__getitem__))
    return sorted(seeds), (None,) * len(seeds)


def _distance2(p, c):
    return (p[0] - c[0])**2 + (p[1] - c[1])**2


def _owner(p, centers, weights):
    return min(range(len(centers)), key=lambda i: _distance2(p, centers[i]) - weights[i])


def _row_weights(centers, groups):
    """Expand only cells cut through a row. Power weights keep shared edges coincident."""
    weights = [0.] * len(centers)

    def owners(group, w):
        return {_owner(p, centers, w) for p in group}

    intact, split = [], []
    for group in groups:
        (intact if len(owners(group, weights)) == 1 else split).append(group)
    for group in split:
        current = owners(group, weights)
        if len(current) == 1:
            intact.append(group)
            continue
        candidates = []
        for i in sorted(current):
            # In a power diagram, increasing w_i by 2 * distance(i,j) * s
            # moves the shared boundary with j by s metres towards j.
            others = [(j, _distance(centers[i], c)) for j, c in enumerate(centers) if j != i]
            needed = max(_distance2(p, centers[i]) - _distance2(p, centers[j])
                         + weights[j] + 2 * dist * ROW_CLEARANCE_M
                         for p in group for j, dist in others)
            trial = weights.copy()
            trial[i] = max(weights[i], needed)
            shift = trial[i] / (2 * min(dist for _, dist in others))
            if shift <= MAX_BORDER_SHIFT_M and all(len(owners(g, trial)) == 1 for g in intact):
                candidates.append((shift, i, trial))
        if candidates:
            weights = min(candidates)[2]
            intact.append(group)
    return weights


def _cross(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _hull(points):
    def chain(seq):
        out = []
        for p in seq:
            while len(out) > 1 and _cross(out[-2], out[-1], p) <= 1e-9:
                out.pop()
            out.append(p)
        return out[:-1]

    pts = sorted({(p[0], p[1]) for p in points})
    return chain(pts) + chain(reversed(pts)) if len(pts) > 1 else pts


def _boundary(nodes, i, centers, weights):
    """Intersect the free-space hull plus roadside margin with its power cell."""
    center = centers[i]
    ring = [(FREE_MARGIN_M * math.cos(math.pi * n / 8),
             FREE_MARGIN_M * math.sin(math.pi * n / 8)) for n in range(16)]
    poly = _hull((x + dx, y + dy) for x, y in _hull(nodes) for dx, dy in ring)
    for j, c in enumerate(centers):
        if i == j:
            continue
        # Use exactly the same weighted distance comparison as _owner.
        nx, ny = c[0] - center[0], c[1] - center[1]
        k = ((center[0] + c[0]) * nx + (center[1] + c[1]) * ny + weights[i] - weights[j]) * .5
        clipped = []
        for a, b in zip(poly[-1:] + poly[:-1], poly):
            da = nx * a[0] + ny * a[1] - k
            db = nx * b[0] + ny * b[1] - k
            if (da > 0) != (db > 0):
                t = da / (da - db)
                clipped.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
            if db <= 0:
                clipped.append(b)
        poly = clipped
    return [list(p) for p in _hull(poly)]


def _gap(p, polygon):
    """Zero inside a closed CCW convex polygon, exact XY distance outside."""
    gap = math.inf
    for a, b in zip(polygon[-1:] + polygon[:-1], polygon):
        if _cross(a, b, p) >= -1e-8:
            continue
        dx, dy = b[0] - a[0], b[1] - a[1]
        t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)
        t = min(max(0.0, t), 1.0)
        gap = min(gap, _distance(p, (a[0] + t * dx, a[1] + t * dy)))
    return gap if gap < math.inf else 0.


def _describe(group):
    """Name places using first-session observations within their boundaries."""
    refs = defaultdict(list)
    for _, kind, desc, obs_id in group:
        refs[kind].append(obs_id)
        if kind in ("temporary_sign", "sign"):
            if "停车" in desc or '"P"' in desc or "“P”" in desc:
                refs["parking_sign"].append(obs_id)
            if "EXIT" in desc.upper():
                refs["exit_sign"].append(obs_id)
            if "入口左侧" in desc:
                refs["entrance_left"].append(obs_id)
        if kind == "door" and "玻璃" in desc:
            refs["glass"].append(obs_id)

    if "door" in refs:
        label = "玻璃门入口" if "glass" in refs else "门前区"
        aliases = ["入口", "门口"] + (["停车标牌"] if "parking_sign" in refs else [])
        return label, aliases, refs["door"] + refs["parking_sign"][:1]
    if "entrance_left" in refs:
        return "入口左侧停车标牌", ["入口左侧", "A字牌", "停车标牌"], refs["entrance_left"]
    if "exit_sign" in refs:
        return "出口指示牌路段", ["出口", "出口标牌"], refs["exit_sign"]

    # Prefer a distinctive pair of landmarks to invented street names.
    kinds = [
        ("bench", "长椅", ["长椅", "座椅"], ["parking_sign", "traffic_cone", "trash_can"]),
        ("car", "停车", ["停车区", "车位"], ["barrier", "building", "electrical_box", "sign"]),
        ("parking_sign", "停车标牌", ["停车标牌"], ["electrical_box"]),
        ("fire_cabinet", "消防柜", ["消防柜"], ["railing", "sign"]),
        ("traffic_cone", "路锥", ["路锥"], ["bench", "sign"]),
        ("sign", "标牌", ["标牌"], ["electrical_box", "barrier"]),
        ("drain_grate", "排水格栅", ["排水沟", "格栅"], []),
    ]
    prefix = {"parking_sign": "停车标牌", "tree": "树木", "trash_can": "垃圾桶",
              "traffic_cone": "路锥", "barrier": "围挡", "building": "墙边",
              "electrical_box": "配电箱", "lamp_post": "路灯", "sign": "标牌",
              "railing": "护栏"}
    # Choose the closest pair within each place. Co-occurrence in a road
    # segment is weaker than physical adjacency.
    positions = {obs_id: p for p, _, _, obs_id in group}
    for kind, title, aliases, modifiers in kinds:
        if kind not in refs:
            continue
        pairs = [(k, a, b) for k in modifiers for a in refs[kind] for b in refs[k]]
        if not pairs:
            return title + "段", aliases, refs[kind][:2]
        mod, a, b = min(pairs, key=lambda t: _distance(positions[t[1]], positions[t[2]]))
        aliases.append(prefix[mod])
        return prefix[mod] + "·" + title + "段", aliases, [a, b]
    return "巡检路段", [], []


class PlaceIndex:
    """One immutable partition per map version. The public rows are JSON-safe."""

    def __init__(self, places: Iterable[dict]):
        self.places = list(places)
        self.reference_poses = []
        if len({p["place_id"] for p in self.places}) != len(self.places):
            raise ValueError("duplicate place ID")
        if len({p["map_version"] for p in self.places}) > 1:
            raise ValueError("mixed map versions")
        self._cells = []
        for p in self.places:
            poly = p["polygon_xy"]
            if len(poly) < 3 or not all(_valid_position(v) for v in poly):
                raise ValueError("invalid place boundary")
            xs, ys = zip(*poly)
            self._cells.append((min(xs), max(xs), min(ys), max(ys), p))

    @classmethod
    def build(cls, manifest=MANIFEST, free_space=FREE_SPACE, reviewed=REVIEWED, names=None):
        """Build from the base session only. names maps place IDs to custom names."""
        data = json.loads(Path(manifest).read_text(encoding="utf-8"))
        session, version = data["source_session"], data["map_version"]
        indices, poses = data["keyframe_indices"], data["keyframe_poses"]
        route = [_translation(pose) for pose in poses]
        if not route or len(route) != len(indices) or not all(_valid_position(p) for p in route):
            raise ValueError("missing or invalid map keyframes")
        source = json.loads(Path(free_space).read_text(encoding="utf-8"))
        if source["meta"]["raw_session_id"] != session or source["meta"].get("map_version", version) != version:
            raise ValueError("free space and keyframes must share the reference map")
        nodes = source["places"]["xyz"]
        if not nodes or not all(_valid_position(p) for p in nodes):
            raise ValueError("missing or invalid free-space positions")
        with closing(sqlite3.connect(Path(reviewed).resolve().as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute("SELECT map_version FROM sessions WHERE session_id=?", (session,)).fetchone()
            if row != (version,):
                raise ValueError("ledger and keyframes must share the reference map")
            rows = db.execute("""
                SELECT o.position_m,e.class_name,e.desc_zh,o.obs_id
                FROM entity_observations o JOIN entities e USING(entity_id)
                WHERE o.session_id=? AND o.observation_kind='seen' AND e.status!='archived'
                  AND NOT EXISTS (
                    SELECT 1 FROM observation_box_reviews r
                    WHERE r.obs_id=o.obs_id AND json_extract(r.details_json,'$.status')!='verified'
                  )
                  AND (json_extract(o.evidence_json,'$.sign_review') IS NOT NULL OR NOT EXISTS (
                    SELECT 1 FROM entity_observations a WHERE a.entity_id=o.entity_id
                    AND a.session_id=o.session_id AND json_extract(a.evidence_json,'$.sign_review.role') IS NOT NULL
                  ))
                ORDER BY o.obs_id
            """, (session,))
            landmarks = [(json.loads(pos), kind, desc, obs) for pos, kind, desc, obs in rows]
            grp_map = defaultdict(list)
            for gid, pos in db.execute("""
                SELECT ge.dst_id, eo.position_m FROM graph_edges ge
                JOIN entity_observations eo ON eo.entity_id = ge.src_id
                JOIN entities g ON g.entity_id = ge.dst_id
                WHERE ge.edge_type='IN_GROUP' AND ge.session_id=eo.session_id AND eo.session_id=?
                  AND eo.observation_kind='seen' AND g.status!='archived'
                ORDER BY ge.dst_id, eo.obs_id
            """, (session,)):
                grp_map[gid].append(json.loads(pos)[:2])
            object_groups = [pts for pts in grp_map.values() if len(pts) >= 2]

        seeds, roles = _cluster(route)
        centers = [route[i] for i in seeds]
        weights = _row_weights(centers, object_groups)
        groups = [[c] for c in centers]
        for point in nodes:
            if min(_distance(point, p) for p in route) <= 8.0:
                groups[_owner(point, centers, weights)].append(point)

        places = []
        for i, (seed, center, group) in enumerate(zip(seeds, centers, groups)):
            pid = f"place:{version}:{i + 1:03d}"
            polygon = _boundary(group, i, centers, weights)
            members = [lm for lm in landmarks if _gap(lm[0], polygon) == 0]
            label, aliases, evidence = _describe(members)
            alias = f"区域{i + 1:02d}"
            role = roles[i]
            if role:
                aliases.append(role)
            title = f"{role} · {label}" if role and role not in label else label
            name = (names or {}).get(pid, label)
            refs = [f"view:{session}:{indices[seed]:06d}", *evidence]
            places.append({"place_id": pid, "name": name, "map_version": version,
                           "aliases": list(dict.fromkeys([alias, label, *aliases])),
                           "position_m": center, "polygon_xy": polygon,
                           "road_role": role,
                           "summary_zh": f"{alias} · {title}。首期参考帧 {indices[seed]}，"
                                         f"含 {len(group) - 1} 个自由空间采样点。",
                           "evidence_refs": refs})
        counts = Counter(p["name"] for p in places)
        for place in places:
            if counts[place["name"]] > 1:
                place["name"] += f"（{place['road_role'] or place['aliases'][0]}）"
        index = cls(places)
        index.reference_poses = [{"frame_idx": i, "pose": p, "method": "reference_keyframe", "status": "localized"}
                                 for i, p in zip(indices, poses)]
        return index

    def locate(self, position_m) -> dict:
        """Return the containing place plus candidates at uncertain boundaries."""
        result = {"place_id": None, "distance_m": None, "alternative_ids": [], "ambiguous": False,
                  "basis": "invalid_position"}
        if not _valid_position(position_m):
            return result
        x, y = position_m[:2]
        candidates = []
        for x0, x1, y0, y1, p in self._cells:
            if not (x0 - BORDER_M <= x <= x1 + BORDER_M and y0 - BORDER_M <= y <= y1 + BORDER_M):
                continue
            if len(position_m) == 3 and abs(position_m[2] - p["position_m"][2]) > HEIGHT_M:
                continue
            gap = _gap(position_m, p["polygon_xy"])
            if gap <= BORDER_M:
                candidates.append((gap, _distance(position_m, p["position_m"]), p["place_id"]))
        if not candidates or min(candidates)[0] > 0:
            result["basis"] = "outside_map"
            return result
        candidates.sort()
        _, distance, pid = candidates[0]
        return {"place_id": pid, "distance_m": round(distance, 3),
                "alternative_ids": [s[2] for s in candidates[1:]], "ambiguous": len(candidates) > 1,
                "basis": "polygon_xy"}

    def assign(self, position_m) -> str | None:
        return self.locate(position_m)["place_id"]

    def coverage(self, poses: Iterable[dict]) -> dict:
        """Count visits, not visibility. Exclude lost frames even with a pose."""
        stats = {p["place_id"]: {"frames": 0, "first_frame": None, "last_frame": None, "anchor_frames": 0}
                 for p in self.places}
        seen = set()
        for row in poses:
            frame = row.get("frame_idx")
            if (row.get("status") != "localized" or not isinstance(frame, int)
                    or frame < 0 or frame in seen):
                continue
            try:
                pid = self.assign(_translation(row["pose"]))
            except (IndexError, TypeError, KeyError):
                continue
            if pid is None:
                continue
            seen.add(frame)
            item = stats[pid]
            item["first_frame"] = min(frame, item["first_frame"]) if item["frames"] else frame
            item["last_frame"] = max(frame, item["last_frame"]) if item["frames"] else frame
            item["frames"] += 1
            item["anchor_frames"] += int(row.get("method") in ANCHORS)
        return stats
