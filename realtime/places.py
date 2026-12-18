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
from contextlib import closing
from pathlib import Path
from typing import Iterable

from workspace_paths import CROSS_SESSION, HERE

MANIFEST = HERE / "map_index/manifest.json"
FREE_SPACE = CROSS_SESSION / "viewer-backup/web-gdino-sam2/map-evidence-gdino-sam2.json"
REVIEWED = HERE / "backup/master_memory-reviewed.sqlite3"
SEED_RADIUS_M = 28.0
TARGET_PLACES = 9
FREE_MARGIN_M = 6.0
BORDER_M = 1.5
HEIGHT_M = 3.0
ANCHORS = {"reference_keyframe", "map_local_anchor", "map_global_reloc"}

# Nearby landmarks bias seed choice. Secondary background objects like trees
# and lamp posts are excluded so they cannot pull centers off main facilities.
WEIGHTS = {"door": 4, "bench": 3, "car": 2, "sign": 1, "temporary_sign": 1,
           "railing": 1.5, "fire_cabinet": 1.75, "electrical_box": 2,
           "barrier": 1}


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
        if all(_distance(route[idx], route[c]) > 10.0 for c in corners):
            corners.append(idx)
    return corners


def _split_groups(route, seeds, object_groups):
    if not object_groups:
        return 0
    centers = [route[i] for i in seeds]
    splits = 0
    for pts in object_groups:
        if len(pts) < 2:
            continue
        assigned = {min(range(len(centers)), key=lambda c: _distance(centers[c], p)) for p in pts}
        if len(assigned) > 1:
            splits += 1
    return splits


def _cluster(route, landmarks, object_groups=()):
    """Anchor entrance + 4 loop corners, fill to TARGET_PLACES, and avoid splitting object groups."""
    weight = [sum(WEIGHTS.get(kind, 0) * max(0, 1 - _distance(p, xy) / 10)
                  for xy, kind, _, _ in landmarks) for p in route]
    fixed = [0]
    for c in _corner_seeds(route):
        if all(_distance(route[c], route[f]) > 10.0 for f in fixed):
            fixed.append(c)
    seeds = list(fixed)
    while len(seeds) < TARGET_PLACES:
        nearest = [min(_distance(p, route[j]) for j in seeds) for p in route]
        if max(nearest) <= (10.0 if len(fixed) >= 4 else SEED_RADIUS_M):
            break
        seeds.append(max(range(len(route)),
                         key=lambda j: nearest[j] * (1 + min(.1 * weight[j], .35))))

    for _ in range(15):
        groups = defaultdict(list)
        for i, p in enumerate(route):
            groups[min(seeds, key=lambda j: _distance(route[j], p))].append(i)
        updated = []
        for idx_s, seed in enumerate(seeds):
            if idx_s < len(fixed):
                updated.append(seed)
                continue
            group = groups[seed]
            mean = [sum(route[j][k] for j in group) / len(group) for k in (0, 1)]
            updated.append(min(
                group,
                key=lambda j: _distance(route[j], mean)
                - min(1.5, .20 * weight[j])
                + 50.0 * _split_groups(route, seeds[:idx_s] + [j] + seeds[idx_s + 1:], object_groups),
            ))
        if updated == seeds:
            break
        seeds = updated
    # Number by first visit. A second pass on the same path yields no new IDs.
    return list(dict.fromkeys(min(seeds, key=lambda i: _distance(route[i], p)) for p in route))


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

    pts = sorted(set((p[0], p[1]) for p in points))
    return chain(pts) + chain(reversed(pts)) if len(pts) > 1 else pts


def _boundary(nodes, center, centers):
    """Intersect the free-space hull plus roadside margin with a Voronoi cell."""
    ring = [(FREE_MARGIN_M * math.cos(math.pi * i / 8),
             FREE_MARGIN_M * math.sin(math.pi * i / 8)) for i in range(16)]
    poly = _hull((x + dx, y + dy) for x, y in _hull(nodes) for dx, dy in ring)
    for c in centers:
        if c == center:
            continue
        # Clip by the perpendicular bisector, keeping the half nearer center.
        nx, ny = c[0] - center[0], c[1] - center[1]
        k = ((center[0] + c[0]) * nx + (center[1] + c[1]) * ny) * .5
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
        ("parking_sign", "停车标牌", ["停车标牌"], ["electrical_box", "sign"]),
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
                WHERE ge.edge_type='IN_GROUP' AND eo.session_id=? AND eo.observation_kind='seen'
            """, (session,)):
                grp_map[gid].append(json.loads(pos)[:2])
            object_groups = [pts for pts in grp_map.values() if len(pts) >= 2]

        seeds = _cluster(route, landmarks, object_groups)
        centers = [route[i] for i in seeds]
        groups = [[c] for c in centers]
        for point in nodes:
            if min(_distance(point, p) for p in route) <= 8.0:
                groups[min(range(len(centers)), key=lambda i: _distance(centers[i], point))].append(point)

        places = []
        for i, (seed, center, group) in enumerate(zip(seeds, centers, groups)):
            pid = f"place:{version}:{i + 1:03d}"
            polygon = _boundary(group, center, centers)
            members = [lm for lm in landmarks if _gap(lm[0], polygon) == 0]
            label, aliases, evidence = _describe(members)
            alias = f"区域{i + 1:02d}"
            name = (names or {}).get(pid, label)
            refs = [f"view:{session}:{indices[seed]:06d}", *evidence]
            places.append(dict(place_id=pid, name=name, map_version=version,
                               aliases=list(dict.fromkeys([alias, label, *aliases])),
                               position_m=center, polygon_xy=polygon,
                               summary_zh=f"{alias} · {label}。首期参考帧 {indices[seed]}，"
                                          f"含 {len(group) - 1} 个自由空间采样点。",
                               evidence_refs=refs))
        counts = Counter(p["name"] for p in places)
        for place in places:
            if counts[place["name"]] > 1:
                place["name"] += f"（{place['aliases'][0]}）"
        index = cls(places)
        index.reference_poses = [dict(frame_idx=i, pose=p, method="reference_keyframe", status="localized")
                                 for i, p in zip(indices, poses)]
        return index

    def locate(self, position_m) -> dict:
        """Return the containing place plus candidates at uncertain boundaries."""
        result = dict(place_id=None, distance_m=None, alternative_ids=[], ambiguous=False,
                      basis="invalid_position")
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
        return dict(place_id=pid, distance_m=round(distance, 3),
                    alternative_ids=[s[2] for s in candidates[1:]], ambiguous=len(candidates) > 1,
                    basis="polygon_xy")

    def assign(self, position_m) -> str | None:
        return self.locate(position_m)["place_id"]

    def coverage(self, poses: Iterable[dict]) -> dict:
        """Count visits, not visibility. Exclude lost frames even with a pose."""
        stats = {p["place_id"]: dict(frames=0, first_frame=None, last_frame=None, anchor_frames=0)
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
