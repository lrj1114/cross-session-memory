"""Fold current online person windows into scene observations without changing the raw tracks.

Only the most recent revision of each source event is required. The same function runs
during a patrol and on a replay. All boxes come from the exact frame being displayed.
"""

from __future__ import annotations

import math
import re
from copy import deepcopy
from dataclasses import dataclass


@dataclass(frozen=True)
class ActivitySite:
    """Site coordinates in the reference map, in metres. The raised figures are landmarks."""

    name: str
    bounds_xyxy: tuple[float, float, float, float]
    sculpture_xy: tuple[float, float]
    sculpture_radius: float = 1.8
    min_sculpture_z: float = 0.10


# Park-specific reference bounds estimated from depth observations around the
# known sculpture. Disable with sites=() on an unrelated base map.
DEFAULT_SITES = (ActivitySite("雕塑施工区", (2, -41, 12, -32), (4, -37)),)


def _action(m):
    tag = m.get("activity_tag") or ""
    if re.search("滑板|拥抱", tag) and len(m["evidence_views"]) == 1:
        return "unverified_motion"
    if re.search("提|拎|拿|走", tag) and re.search("袋|包|bag", tag + str(m.get("vlm", {}).get("object_class"))):
        return "carry"
    if re.fullmatch("行走|步行|走路|走动|步行经过|走过|路过|经过|行进", tag):
        return "walk"
    if re.fullmatch("站立|站着|原地站立|停留|交叉双臂", tag):
        return "stand"
    if re.fullmatch("坐|坐着|坐姿", tag):
        return "sit"
    if re.fullmatch("骑行|骑(?:自行|电动|三轮|电动三轮|摩托)?车(?:经过|通过)?", tag):
        return "ride"
    if re.fullmatch("推着?(?:手推|购物|垃圾|婴儿|行李)?车(?:行走|步行)?", tag):
        return "push_cart"
    if re.fullmatch("交谈|聊天|握手|交谈中|多人交谈", tag):
        return "social"
    if re.fullmatch("打电话|接电话|接听电话|看手机|使用手机|玩手机", tag):
        return "phone"
    if re.fullmatch("拍照|自拍|拍摄", tag):
        return "photo"
    if re.fullmatch("开门|推门|拉门", tag):
        return "door"
    return tag


@dataclass(eq=False)
class _Window:
    index: int
    event: dict

    def __post_init__(self):
        self.m = self.event["metadata"]
        self.tid = self.m["person_track_id"]
        self.action = _action(self.m)
        self.start = self.m["timestamp"]
        self.end = self.m["timestamp_end"]
        self.xy = self.event["position_m"] if self.m.get("position_source") == "depth_backprojection" else None
        self.views = self.m["evidence_views"]
        self.anchors = set()

    def gap(self, b):
        return max(self.start, b.start) - min(self.end, b.end)


def _extent(box):
    x, y, r, b = box
    return (x + r) / 2, (y + b) / 2, b - y


def _coverage(a, b):
    x, y, r, z = a
    return max(0, min(r, b[2]) - max(x, b[0])) * max(0, min(z, b[3]) - max(y, b[1])) / max(1, (r - x) * (z - y))


def _scooter(box, detections):
    # A rider's upper body extends above the saddle. Repeated low-confidence
    # "people" entirely inside several parked two-wheelers are usually helmets.
    bikes = [
        d.get("bbox_xyxy", d.get("bbox"))
        for d in detections
        if d.get("class_name") in ("motorcycle", "bicycle", "scooter")
        and d.get("confidence", d.get("score", 0)) >= 0.32
    ]
    return len(bikes) >= 2 and any(
        _coverage(box, b) >= 0.9 and box[1] >= b[1] - 3 and box[3] - box[1] >= 0.65 * (b[3] - b[1]) for b in bikes if b
    )


def _nearby(a, b, *, span=1.4, vertical=0.45, scale=0.58):
    x, y, h = _extent(a)
    u, v, k = _extent(b)
    return min(h, k) >= scale * max(h, k) and abs(x - u) <= span * max(h, k) and abs(y - v) <= vertical * max(h, k)


def _companions(box, detections, *, wide=False):
    x, y, _ = _extent(box)
    for p in sorted(detections, key=lambda p: math.dist(_extent(p["bbox_xyxy"])[:2], (x, y))):
        b = p["bbox_xyxy"]
        if (
            p.get("confidence", 0) >= (0.48 if wide else 0.53)
            and _nearby(box, b, span=2.5 if wide else 1.35, scale=0.46 if wide else 0.58)
            and max(_coverage(box, b), _coverage(b, box)) < 0.4
        ):
            yield p


def _translated_pair(first, second, dt):
    """A pan moves both visible subjects together, preserving their separation."""
    shifts = []
    heights = []
    for a, b in zip(first, second):
        x, y, h = _extent(a)
        u, v, k = _extent(b)
        if min(h, k) < 0.75 * max(h, k):
            return False
        shifts.append((u - x, v - y))
        heights.append(max(h, k))
    size = min(heights)
    return (
        math.dist(*shifts) <= 0.20 * size
        and max(math.hypot(*s) for s in shifts) <= min(2.7, 0.15 + 7 * dt) * size
    )


def _matches_view(candidate, view, other, people):
    """Match a neighbour directly or corroborate a pan using two actual pairs."""
    anchor = view["boxes"][0]["bbox_xyxy"]
    current = people.get(view["frame"], [])
    for v in other.views:
        dt = abs(v["timestamp"] - view["timestamp"])
        target = v["boxes"][0]["bbox_xyxy"]
        if dt <= 0.65 and _nearby(candidate, target, span=0.38, vertical=0.38, scale=0.7):
            return True
        if not 0 < dt <= 0.75:
            continue
        previous = people.get(v["frame"], [])
        peers = list(_companions(target, previous))
        for p in peers:
            peer = p["bbox_xyxy"]
            # Two distinct pairs visible at once cannot explain one another
            # by camera motion, even if they have the same size and spacing.
            if any(
                d.get("confidence", 0) >= 0.53 and d["bbox_xyxy"] not in pair
                and _nearby(d["bbox_xyxy"], subject, span=0.22, vertical=0.22, scale=0.75)
                for detections, pair, subject in (
                    (current, (anchor, candidate), target), (previous, (target, peer), anchor)
                )
                for d in detections
            ):
                continue
            if _translated_pair((anchor, candidate), (peer, target), dt):
                return True
            # After a track switch both peaks can mark the same member.
            # Only accept this scene match for an isolated, unambiguous pair.
            if (
                len(peers) == 1 and len(list(_companions(anchor, current))) == 1
                and _translated_pair((anchor, candidate), (target, peer), dt)
            ):
                return True
    return False


def _co_visible(a, b, people):
    common = {v["frame"] for v in a.views} & {w["frame"] for w in b.views}
    if common:
        # An unrelated third pedestrian must not connect subjects shown far
        # apart in the same image, even when both depths fall back to the camera.
        for v in a.views:
            for w in b.views:
                if v["frame"] == w["frame"]:
                    left, right = v["boxes"][0]["bbox_xyxy"], w["boxes"][0]["bbox_xyxy"]
                    if _nearby(left, right) and max(_coverage(left, right), _coverage(right, left)) < 0.4:
                        return True
        return False
    for p, q in ((a, b), (b, a)):
        for v in p.views:
            f, box = v["frame"], v["boxes"][0]["bbox_xyxy"]
            if not q.m["frame_start"] <= f <= q.m["frame_end"]:
                continue
            if any(
                (p.xy and q.xy) or _matches_view(c["bbox_xyxy"], v, q, people)
                for c in _companions(box, people.get(f, []))
            ):
                return True
    return False


def _sites(rows, sites, people):
    """Return grouped visits and raised landmark detections, never count figures as people."""
    groups = []
    figures = set()
    assigned = set()
    for site in sites:
        l, y, r, z = site.bounds_xyxy
        nearby = [
            a
            for a in rows
            if a.xy
            and a not in assigned
            and l <= a.xy[0] <= r
            and y <= a.xy[1] <= z
            and (a.action in {"stand", "walk", "social", "跑步"} or re.search("工具|施工|作业", a.action))
        ]
        context = {
            a
            for a in nearby
            if a.action == "stand"
            and a.xy[2] >= site.min_sculpture_z
            and math.dist(a.xy[:2], site.sculpture_xy) <= site.sculpture_radius
        }
        # At the edge of the depth range a short track may lack its own 3D point.
        # Require a nearby measured view, never use the camera position as the person's.
        for a in rows:
            if a.xy or a in assigned or a.action not in {"stand", "walk", "social"}:
                continue
            matches = [
                (abs(v["timestamp"] - w["timestamp"]), b)
                for b in nearby
                if b.xy and a.gap(b) <= 0
                for v in a.views
                for w in b.views
                if abs(v["timestamp"] - w["timestamp"]) <= 0.65
                and _nearby(v["boxes"][0]["bbox_xyxy"], w["boxes"][0]["bbox_xyxy"], vertical=1.15)
            ]
            if matches:
                if min(matches, key=lambda p: p[0])[1] in context:
                    context.add(a)
                nearby.append(a)
        figures.update(context)
        visits = []
        latest = -math.inf
        for a in sorted(nearby, key=lambda a: a.start):
            if a.start - latest > 1.6:
                visits.append([])
            visits[-1].append(a)
            latest = max(latest, a.end)
        for visit in visits:
            workers = [a for a in visit if a not in context]
            # Passing the site alone or in a walking pair does not establish construction.
            if any(a.xy and a.action not in {"walk", "跑步"} for a in workers) and any(
                a.xy and b.xy and a.tid != b.tid and a.gap(b) <= 0 and _co_visible(a, b, people)
                for i, a in enumerate(workers)
                for b in workers[:i]
            ):
                groups.append((visit, site))
                assigned.update(visit)
    return groups, figures


def _opposed(a, b):
    directions = []
    for item in (a, b):
        points = [v["position"] for v in item.views if v.get("position_source") == "depth_backprojection"]
        if len(points) < 2 or math.dist(points[0][:2], points[-1][:2]) < 1.0:
            return False
        directions.append((points[-1][0] - points[0][0], points[-1][1] - points[0][1]))
    p, q = directions
    return p[0] * q[0] + p[1] * q[1] <= 0


_MAX_BREAK_S = 1.35


def _continuous(a, b):
    """Allow brief tracking gaps, but reject a reused ID or an implausible jump."""
    if a.tid != b.tid or a.gap(b) > 0.9:
        return False
    if a.start > b.start:
        a, b = b, a
    left, right = a.views[-1], b.views[0]
    if left["position_source"] == right["position_source"] == "depth_backprojection":
        dt = abs(right["timestamp"] - left["timestamp"])
        # A rider can cover more ground between two representative frames
        # than a pedestrian. Keep the same track and time-gap tests for both.
        speed = 6 if a.action == b.action == "ride" else 3
        return math.dist(left["position"][:2], right["position"][:2]) <= 2 + speed * dt
    return True


def _motion_context(rows):
    """Keep a tentative view with its neighbours without letting it link unrelated actions."""
    by_track = {}
    for row in rows:
        by_track.setdefault(row.tid, []).append(row)
    for track in by_track.values():
        for i, row in enumerate(track):
            if row.action != "unverified_motion" or row.m.get("linked_objects"):
                continue
            neighbours = [
                track[j]
                for j in (i - 1, i + 1)
                if 0 <= j < len(track) and track[j].action != "unverified_motion" and _continuous(row, track[j])
            ]
            actions = {a.action for a in neighbours}
            # A single implausible pose between matching observations can
            # interrupt e.g. sweeping. Do not infer a new interaction from it.
            if actions <= {"walk", "stand"} or (len(neighbours) == 2 and len(actions) == 1):
                row.anchors.update(neighbours)
            else:
                row.anchors.update(a for a in neighbours if a.action == "walk")


def _vehicle_type(a):
    tag = a.m["activity_tag"]
    kinds = ("三轮车", "自行车", "电动车", "摩托车", "购物车", "婴儿车", "垃圾车", "行李车")
    return next((kind for kind in kinds if kind in tag), None)


def _conflicting_target(group, b):
    # A generic label cannot bridge different vehicles or known map identities.
    if b.action not in {"ride", "push_cart", "sit", "phone"}:
        return False
    kind = _vehicle_type(b)
    targets = {obj["entity_id"] for obj in b.m.get("linked_objects", ())}
    for a in group:
        if a.tid != b.tid or a.action != b.action:
            continue
        if kind and _vehicle_type(a) not in (None, kind):
            return True
        known = {obj["entity_id"] for obj in a.m.get("linked_objects", ())}
        if targets and known and targets.isdisjoint(known):
            return True
    return False


def _pair(a, b, people):
    """A shared track, a short break in a trajectory, or two co-visible companions."""
    gap = a.gap(b)
    pair = {a.action, b.action}
    if a.tid == b.tid:
        if not _continuous(a, b):
            return False
        if "unverified_motion" in pair:
            if len(pair) == 1:
                return a.m["activity_tag"] == b.m["activity_tag"] and not (a.anchors or b.anchors)
            return a in b.anchors or b in a.anchors
        if pair == {"push_cart", "walk"}:
            walk = a if a.action == "walk" else b
            verdict = walk.m.get("vlm") or {}
            return verdict.get("interacts_with_object") is True and verdict.get("object_class") in {
                "cart",
                "handcart",
                "trolley",
                "购物车",
                "手推车",
                "推车",
            }
        # Adjacent windows can describe either posture or what the person
        # holds. This compatibility applies only within one continuous track.
        if pair & {"walk", "stand"} and pair & {"phone", "photo"}:
            return True
        return len(pair) == 1 or pair <= {"walk", "stand", "carry"} or pair in ({"stand", "door"}, {"stand", "social"})
    dist = math.dist(a.xy[:2], b.xy[:2]) if a.xy and b.xy else None
    if gap <= 0:
        if not (pair <= {"walk", "carry"} or pair <= {"stand", "social"}):
            return False
        if dist is not None and dist > 2.25:
            return False
        if dist is None and (a.xy or b.xy):
            return False
        # A short second track may be contained within the first during an
        # occlusion. Retain its view without claiming a second participant.
        if (
            a.action == b.action
            and a.action in {"walk", "carry"}
            and dist is not None
            and dist <= 1.5
            and b.end <= a.end
            and b.m["frame_count"] <= min(5, a.m["frame_count"] / 4)
            and _coverage(b.m["boxes"][0]["bbox_xyxy"], a.m["boxes"][0]["bbox_xyxy"]) > 0.55
        ):
            return True
        return not _opposed(a, b) and _co_visible(a, b, people)
    # Broken track IDs. A plausible adjacent endpoint is required; without
    # depth only accept short breaks at almost the same image coordinates.
    if gap > _MAX_BREAK_S or a.action != b.action or a.action not in {"door", "carry", "walk", "social"}:
        return False
    if dist is None:
        return not (a.xy or b.xy) and _nearby(
            a.m["boxes"][0]["bbox_xyxy"], b.m["boxes"][0]["bbox_xyxy"], span=0.38, vertical=0.38, scale=0.7
        )
    if a.action in {"door", "social"}:
        return dist < 0.7
    va, vb = a.views[-1], b.views[0]
    dt = vb["timestamp"] - va["timestamp"]
    pair_reported = all(re.search("两人|两个人|并肩|多人", a.event["summary_zh"]) for a in (a, b))
    return (
        0 < dt <= (4 if pair_reported else 3.2)
        and dist <= min(5 if pair_reported else 4.5, 0.8 + 2.4 * dt)
        and _nearby(va["boxes"][0]["bbox_xyxy"], vb["boxes"][0]["bbox_xyxy"], span=1.1 + dt, vertical=1.2, scale=0.48)
    )


def _include_group_context(groups, people):
    """Attach a one-view phone guess only to its own participant's ongoing gathering.

    Find the gathering first so a phone label cannot break co-visible people
    apart or act as a bridge between two groups.
    """
    by_track = {}
    for group in groups:
        for a in group:
            if a.action == "social":
                by_track.setdefault(a.tid, []).append((a, group))
    for single in groups:
        if len(single) != 1:
            continue
        p = single[0]
        if p.action not in {"phone", "photo"} or len(p.views) != 1 or p.m.get("linked_objects"):
            continue
        matches = [
            group
            for a, group in by_track.get(p.tid, ())
            if abs(a.track_order - p.track_order) == 1 and _continuous(a, p) and any(
                b.action in {"stand", "social"} and b.tid != p.tid
                and b.gap(p) <= 0 and b.gap(a) <= 0 and _co_visible(a, b, people)
                for b in group
            )
        ]
        if matches and all(g is matches[0] for g in matches):
            matches[0].append(p)
            matches[0].sort(key=lambda a: (a.start, a.event["event_id"]))
            single.clear()
    return [g for g in groups if g]


def _regular(rows, people):
    groups = []
    active = []
    _motion_context(rows)
    last_by_track = {}
    for b in rows:
        active = [i for i in active if b.start - max(a.end for a in groups[i]) <= _MAX_BREAK_S]
        best, score = None, -math.inf
        previous = last_by_track.get(b.tid)
        last_by_track[b.tid] = b
        for i in reversed(active):
            group = groups[i]
            if _conflicting_target(group, b):
                continue
            # Do not reconnect across even a short intervening action or
            # use a companion to bypass the same-person continuity checks.
            if (
                previous
                and any(c.tid == b.tid for c in group)
                and (previous not in group or not _pair(previous, b, people))
            ):
                continue
            for a in reversed(group):
                if not _pair(a, b, people):
                    continue
                # Do not let a succession of neighbours join distant crowds.
                if any(c.xy and b.xy and c.gap(b) <= 0 and math.dist(c.xy[:2], b.xy[:2]) > 3.0 for c in group):
                    continue
                rank = (10 if a.tid == b.tid else 2 if a.gap(b) <= 0 else 0) - abs(a.gap(b)) * 0.1
                if rank > score:
                    best, score = group, rank
        if best is None:
            active.append(len(groups))
            groups.append([b])
        else:
            best.append(b)
    return _include_group_context(groups, people)


def _views(group, context, people, vehicles, site):
    """Build evidence per frame. Context frames show nearby people, never landmark boxes."""
    views = {}
    for a in group:
        if a in context:
            continue
        for v in a.views:
            view = views.setdefault(v["frame"], dict(v, boxes=[]))
            for box in v["boxes"]:
                if box not in view["boxes"]:
                    view["boxes"].append(box)
    for f, v in views.items():
        active = {a.tid: a for a in group if a not in context and a.m["frame_start"] <= f <= a.m["frame_end"]}
        limit = len(active) if not site else 8
        boxes = v["boxes"]
        if len(boxes) < limit:
            unmatched = {
                tid: a for tid, a in active.items() if not any(w["frame"] == f for w in a.views)
            }
            for p in _companions(boxes[0]["bbox_xyxy"], people.get(f, []), wide=bool(site)):
                b = p["bbox_xyxy"]
                if _scooter(b, vehicles.get(f, [])) or any(
                    max(_coverage(b, t["bbox_xyxy"]), _coverage(t["bbox_xyxy"], b)) > 0.4 for t in boxes
                ):
                    continue
                if not site and v["position_source"] != "depth_backprojection":
                    matching = [tid for tid, a in unmatched.items() if _matches_view(b, v, a, people)]
                    if len(matching) != 1:
                        continue
                    del unmatched[matching[0]]
                boxes.append(p)
                if len(boxes) >= limit:
                    break
    if site:
        for a in group:
            if a not in context:
                continue
            for v in a.views:
                f = v["frame"]
                box = v["boxes"][0]["bbox_xyxy"]
                h = box[3] - box[1]
                people_beside = [
                    p
                    for p in people.get(f, [])
                    if p.get("confidence", 0) >= 0.50
                    and 0.30 * h < _extent(p["bbox_xyxy"])[2] < 0.68 * h
                    and abs(p["bbox_xyxy"][3] - box[3]) < 0.26 * h
                    and abs(_extent(p["bbox_xyxy"])[0] - _extent(box)[0]) < 2.1 * h
                ]
                if f not in views and len(people_beside) >= 2:
                    views[f] = {
                        "frame": f,
                        "timestamp": v["timestamp"],
                        "evidence_path": v["evidence_path"],
                        "boxes": people_beside,
                        "position_source": "site_context",
                        "site_context": True,
                    }
    for view in views.values():
        if len(view["boxes"]) > 1:
            view.pop("crop_xyxy", None)
    return sorted(views.values(), key=lambda v: v["frame"])


def _describe(group, site, multi):
    group = [a for a in group if a.action != "unverified_motion"] or group
    actions = {a.action for a in group}
    if actions == {"unverified_motion"}:
        return "individual", "人员活动", "画面中可见人员，具体动作待核实。"
    if site:
        return "construction", site.name + "事件", f"{site.name}附近有多人聚集、停留。"
    if "push_cart" in actions:
        if multi:
            return "walking", "多人同行，有人推车", "多人一起行走，其中有人推车。"
        return "individual", "推车", "一人推车行走。"
    if "walk" in actions and actions & {"phone", "photo"}:
        # A single phone pose cannot establish a call or a selfie. Preserve
        # the original per-frame predictions in the evidence.
        phone = "phone" in actions or any((a.m.get("vlm") or {}).get("object_class") == "手机" for a in group)
        label = "使用手机" if phone else "拍照"
        if multi:
            return "walking", f"多人同行，有人{label}", f"多人一起行走，其中一人{label}。"
        if phone:
            return "individual", "手持手机行走", "一人手持手机行走。"
        return "individual", "行走与拍照", "一人在路上行走，期间有拍照动作。"
    if multi:
        if actions <= {"walk", "carry", "stand"} and actions & {"walk", "carry"}:
            carrying = sum(len(a.views) for a in group if a.action == "carry")
            return ("walking", "多人同行", "多人一起行走，其中有人提着袋子。" if carrying > 1 else "多人一起行走。")
        return "gathering", "多人聚集", "多人在同一处聚集、停留。"
    for key, label in (
        ("ride", "骑行"),
        ("sit", "坐着"),
        ("carry", "提袋行走"),
        ("door", "开门"),
        ("phone", "使用手机"),
        ("photo", "拍照"),
        ("walk", "行走"),
        ("social", "交谈"),
    ):
        if key in actions:
            return "individual", label, "一人" + label + "。"
    return "individual", group[0].m["activity_tag"], group[0].event["summary_zh"]


_RIDE_TARGETS = {
    "自行车": "bicycle", "bike": "bicycle", "bicycle": "bicycle",
    "电动车": "electric_bike", "电动自行车": "electric_bike", "electric_bike": "electric_bike",
    "e_bike": "electric_bike", "ebike": "electric_bike", "electric_bicycle": "electric_bike",
    "电动工具车": "utility_cart", "工具车": "utility_cart", "electric_utility_cart": "utility_cart",
    "utility_cart": "utility_cart", "三轮车": "tricycle", "电动三轮车": "tricycle", "tricycle": "tricycle",
    "摩托车": "motorcycle", "motorcycle": "motorcycle", "motorbike": "motorcycle",
    "电动滑板车": "electric_scooter", "electric_scooter": "electric_scooter",
}


def _review_ride(result, members):
    """Contradictory model labels do not establish a vehicle change or a ride."""
    if not any(a.action == "ride" for a in members):
        return result
    targets = set()
    for row in members:
        if row.action != "ride":
            continue
        for item in (row.m, *row.views):
            verdict = item.get("vlm") or {}
            if verdict.get("interacts_with_object") is True:
                key = re.sub(r"[ -]+", "_", str(verdict.get("object_class")).strip().lower())
                if key in _RIDE_TARGETS:
                    targets.add(_RIDE_TARGETS[key])
    if len(targets) > 1:
        m = result["metadata"]
        m.pop("vlm", None)
        m.update(
            activity_tag="骑行待核",
            ride_review={"reasons": ["vehicle_class_conflict"], "vehicle_classes": sorted(targets)},
            interaction_basis="none",
            interaction_source_event_ids=[],
            linked_objects=[],
        )
        result.update(summary_zh="画面中可见人员，是否骑行仍需核实。", event_type="human_activity", related_entity_ids=[])
    return result


def _episode(group, site, context, people, vehicles):
    members = [a for a in group if a not in context]
    result = deepcopy(group[0].event)
    m = result["metadata"]
    m.update(
        source_event_indices=sorted(a.index for a in group),
        source_event_ids=[a.event["event_id"] for a in sorted(group, key=lambda a: a.index)],
        context_event_indices=sorted(a.index for a in group if a in context),
        person_track_ids=list(dict.fromkeys(a.tid for a in members)),
        episode_kind="individual",
    )
    if len(group) == 1:
        if group[0].action == "unverified_motion":
            m.pop("vlm", None)  # The raw guess is preserved on its source view.
            m.update(activity_tag="人员活动", interaction_basis="none", linked_objects=[])
            result.update(
                summary_zh="画面中可见人员，具体动作待核实。", event_type="human_activity", related_entity_ids=[]
            )
        if group[0].action == "stand" and len(m["evidence_views"]) > 1:
            result["summary_zh"] = "一人在此停留。"
        return _review_ride(result, members)
    views = _views(group, context, people, vehicles, site)
    trusted = {v["frame"] for a in members if a.action != "unverified_motion" for v in a.views}
    tentative = [a.event["event_id"] for a in members if a.action == "unverified_motion"]
    if tentative:
        m["unverified_source_event_ids"] = tentative
    peak = max(
        (v for v in views if not v.get("site_context")),
        key=lambda v: (
            v["frame"] in trusted,
            v.get("position_source") == "depth_backprojection",
            len(v["boxes"]),
            max(p["confidence"] for p in v["boxes"]),
        ),
    )
    maximum = max(len(v["boxes"]) for v in views)
    kind, tag, text = _describe(members, site, maximum >= 2)
    if any(v.get("site_context") for v in views):
        text += "背景中被包裹的人形雕塑不计入人数。"
    owner = next(a for a in members if any(v["frame"] == peak["frame"] for v in a.views))
    paths = [v["evidence_path"] for v in views]
    first, last = min(a.start for a in members), max(a.end for a in members)
    covered = {f for a in members for f in range(a.m["frame_start"], a.m["frame_end"] + 1)}
    for v in views:
        covered.add(v["frame"])
    first, last = min(first, views[0]["timestamp"]), max(last, views[-1]["timestamp"])
    interactions = [
        a
        for a in members
        if a.event["event_type"] == "human_object_interaction"
        and a.action not in {"social", "unverified_motion"}
        and not (kind == "gathering" and a.action in {"phone", "photo"} and not a.m.get("linked_objects"))
        and not site
    ]
    linked = {obj["entity_id"]: obj for a in interactions for obj in a.m.get("linked_objects", [])}
    frame_count = sum(bool(people.get(f)) for f in covered) if people else len(covered)
    # A view's model output describes one person only, and may conflict
    # with other frames. Keep it on its frame, not as the episode verdict.
    m.pop("vlm", None)
    m.update(
        nearby_objects=owner.m.get("nearby_objects", []) if owner.m["frame"] == peak["frame"] else [],
        linked_objects=list(linked.values()),
        interaction_source_event_ids=[a.event["event_id"] for a in interactions],
    )
    m.update(
        episode_kind=kind,
        activity_tag=tag,
        frame=peak["frame"],
        frame_start=min(covered),
        frame_end=max(covered),
        timestamp=first,
        timestamp_end=last,
        duration_s=round(last - first, 3),
        frame_count=max(frame_count, len(views)),
        person_track_id=owner.tid,
        human_count=len(peak["boxes"]),
        max_people_in_ep=maximum,
        position=peak["position"],
        position_source=peak["position_source"],
        boxes=peak["boxes"],
        evidence_views=views,
        evidence_paths=paths,
        evidence_frames=[v["frame"] for v in views],
        max_conf=max(p["confidence"] for v in views for p in v["boxes"]),
        interaction_basis="source_windows" if interactions else "none",
    )
    result.update(
        summary_zh=text,
        event_time_s=first,
        position_m=peak["position"],
        evidence_paths=paths,
        confidence=m["max_conf"],
        event_type="human_object_interaction" if interactions else "human_activity",
        related_entity_ids=list(dict.fromkeys(e for a in interactions for e in a.event.get("related_entity_ids", []))),
    )
    return _review_ride(deepcopy(result), members)


def merge_activity_events(events, people=None, *, sites=DEFAULT_SITES, vehicles=None, excluded=None):
    """Fold the latest raw window revisions, retaining their input ordinals for audit.

    people and vehicles are indexed by frame number. An optional excluded list receives
    source IDs of non-person detections that have no useful group context.
    """
    people, vehicles = people or {}, vehicles or {}
    sessions, output = {}, []
    required = {
        "person_track_id",
        "frame",
        "frame_start",
        "frame_end",
        "frame_count",
        "timestamp",
        "timestamp_end",
        "boxes",
        "activity_tag",
        "max_conf",
    }
    for i, ev in enumerate(events, 1):
        m = ev.get("metadata") or {}
        if (
            ev.get("event_type") not in {"human_activity", "human_object_interaction"}
            or m.get("episode_kind")
            or not required.issubset(m)
            or not m.get("evidence_views")
            or any(
                not v.get("boxes")
                or "timestamp" not in v
                or "evidence_path" not in v
                or "position_source" not in v
                or "position" not in v
                for v in m["evidence_views"]
            )
        ):
            output.append((i, ev))
            continue
        a = _Window(i, ev)
        if a.m["max_conf"] < 0.78 and all(
            _scooter(v["boxes"][0]["bbox_xyxy"], vehicles.get(v["frame"], [])) for v in a.views
        ):
            if excluded is not None:
                excluded.append({"event_id": ev["event_id"], "source_event_index": i, "reason": "parked_two_wheeler"})
            continue
        sessions.setdefault(ev["session_id"], []).append(a)
    for rows in sessions.values():
        rows.sort(key=lambda a: (a.start, a.event["event_id"]))
        track_counts = {}
        for a in rows:
            a.track_order = track_counts.get(a.tid, 0)
            track_counts[a.tid] = a.track_order + 1
        grouped, context = _sites(rows, sites, people)
        occupied = {a for group, _ in grouped for a in group}
        if excluded is not None:
            excluded.extend(
                {"event_id": a.event["event_id"], "source_event_index": a.index, "reason": "raised_sculpture"}
                for a in rows
                if a in context and a not in occupied
            )
        others = [a for a in rows if a not in occupied and a not in context]
        grouped.extend((g, None) for g in _regular(others, people))
        output.extend((min(a.index for a in g), _episode(g, site, context, people, vehicles)) for g, site in grouped)
    return [ev for _, ev in sorted(output, key=lambda x: x[0])]
