"""Scene-level zone event detector (e.g. far-field construction / maintenance zones).

Designed from real failure analysis on 2026-08-13 frame 4901:
- Far-field construction areas (15-25 m away: sand piles, stacked bags, utility
  dump carts, barriers) are outside reliable RGB-D depth and closed-set YOLO classes.
- Stage 1 (2-5 ms / keyframe): 3x2 local grid OpenCLIP scoring against construction
  vs normal campus road prompts (does not rely on 3D object detection).
- Stage 2 (async VLM, no foreground person box): Qwen2.5-VL confirms construction
  activity and returns a 2D region box + Chinese description.
- Stage 3 (ground-plane ray projection + multi-view hull): intersects bottom-edge
  camera rays with the campus ground plane to estimate 3D location and a large
  area polygon `footprint_xy` + `area_m2` even when depth is missing.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import math
import queue
import re
import urllib.request
from bisect import bisect_left
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image

VLM_URL = "http://127.0.0.1:8799/v1/chat/completions"
logger = logging.getLogger(__name__)

POS_PROMPTS = [
    "a construction site with sand pile, stacked bags and utility cart",
    "outdoor road construction with barriers, traffic cones and building materials",
    "maintenance work area with dirt mound, cement bags and construction equipment",
    "campus construction zone with materials piled near trees and grass",
]
NEG_PROMPTS = [
    "a clean empty paved campus road with trees and buildings",
    "parked cars along a neat sidewalk in a business park",
    "pedestrians walking on a clean stone plaza with green lawn",
    "glass office building entrance with benches and plants",
]

EXTRA_ANOMALY_CATEGORIES: dict[str, dict] = {
    "fire_extinguisher_pile": {
        "event_type": "scene_anomaly",
        "activity_tag": "灭火器堆放",
        "label": "红色灭火器异常堆放",
        "pos_prompts": [
            "many red fire extinguishers lined up or piled on the ground outside a glass building entrance",
            "red fire extinguishers placed on the ground next to a metal fire cabinet",
        ],
        "neg_prompts": [
            "a clean empty stone plaza outside a glass office building entrance",
            "an empty paved campus road with trees and parked cars",
        ],
        "min_margin": 0.055,
        "max_vlm_checks": 4,
        "vlm_question": (
            "请仔细查看图片，判断画面中是否能清晰看到【摆放在地面上的红色灭火器（单个、多个或成排堆放）】。"
            "不要把红色交通锥、红色护栏、红色警示牌、红色垃圾桶或封闭金属消防柜误认为独立红色灭火器。"
            "只输出合法 JSON：{\"confirmed\": true/false, \"count_estimate\": 整数或null, "
            "\"summary_zh\": \"若confirmed为true，用一句简洁中文说明红色灭火器的位置（如玻璃门入口前/消防柜旁）与成排堆放情况；否则填空\"}"
        ),
    },
    "facility_blocked_or_open": {
        "event_type": "facility_blocked",
        "activity_tag": "消防设施遮挡",
        "label": "消防柜被遮挡或敞开",
        "pos_prompts": [
            "motorcycles and electric scooters tightly surrounding and blocking a metal fire cabinet",
            "an open metal fire cabinet door with a red fire extinguisher exposed inside",
        ],
        "neg_prompts": [
            "a clean unobstructed metal fire cabinet standing alone on a sidewalk",
            "a clean empty paved campus road with trees and buildings",
        ],
        "min_margin": 0.05,
        "max_vlm_checks": 4,
        "vlm_question": (
            "请仔细查看图片，判断画面中的【金属消防柜/消防栓】是否被多辆摩托车、电动车或杂物紧贴围堵遮挡，或柜门敞开露出内部灭火器。"
            "普通干净无遮挡的消防柜或普通停车场车辆不算异常。"
            "只输出合法 JSON：{\"confirmed\": true/false, \"change_type\": \"occluded\"|null, "
            "\"summary_zh\": \"若confirmed为true，用一句简洁中文说明消防柜/消防栓被遮挡围堵或柜门敞开的具体情况；否则填空\"}"
        ),
    },
    "unloading_or_cargo": {
        "event_type": "unloading_activity",
        "activity_tag": "物资搬运",
        "label": "物资搬运",
        "action_tags": {
            "unloading": "从车辆卸货",
            "unloading_blockage": "卸货堵塞通道",
            "cargo_cart": "载货推车",
            "cargo_transfer": "货物转移",
        },
        "pos_prompts": [
            "workers unloading cardboard boxes or cargo from the back of a delivery van on a campus road",
            "a worker pushing a handcart stacked with cardboard boxes or delivery supplies near an entrance",
            "a person pulling a loaded flatbed hand trolley outdoors",
            "a man carrying items on a small blue push cart",
        ],
        "neg_prompts": [
            "pedestrians walking empty-handed on a clean campus sidewalk",
            "parked passenger cars along a quiet road",
        ],
        "min_margin": 0.05,
        "max_vlm_checks": 3,
        "vlm_question": (
            "请检查画面中是否有人推拉载货推车或卸货，注意两侧和远处。"
            "unloading 须看清人从车辆或车厢向外卸下货物。"
            "unloading_blockage 还须看清正在卸下的货物或卸货车辆直接挡住通道，导致无法通行。"
            "cargo_cart 仅指人推拉载有物资的推车，写清车的颜色和货物。"
            "驻车、开车门、堆物、空车、运垃圾、搬运方向不明都不能据此推断卸货或堵塞。"
            "只输出 JSON，无直接证据时填 false 和 null。"
            '{"summary_zh":"一句中文写明可见的人、车辆、货物、动作和确有的通行影响，无则留空",'
            '"confirmed":true或false,"action_kind":"cargo_cart"或"unloading"或"unloading_blockage"或null}'
        ),
    },
    "gardening_maintenance": {
        "event_type": "gardening_activity",
        "activity_tag": "园艺养护",
        "label": "园丁草地养护作业",
        "action_tags": {"watering": "园丁浇水", "gardening": "园艺养护"},
        "pos_prompts": [
            "a gardener watering flowers or spraying water on grass lawn plants",
            "landscaping workers tending red potted flowers or trimming green hedges on a campus lawn",
            "a worker watering grass with a flexible hose",
            "a photo of workers planting the lawn",
            "landscapers working beside a hedge",
            "a group of workers wearing hats digging with tools on green grass",
        ],
        "neg_prompts": [
            "pedestrians walking on a clean paved road next to trees",
            "empty green grass lawn and hedges with no workers",
        ],
        "min_margin": 0.045,
        "max_vlm_checks": 3,
        "vlm_question": (
            "请检查画面中是否有人进行园艺作业，注意两侧和远处。"
            "watering 须看清人员向花木或草地浇水，写明水流和浇灌对象。"
            "gardening 指修剪绿篱、铺草皮、摆放盆花等其他明确的园艺养护动作。"
            "仅持水管、路面潮湿、路面喷水降尘、站在绿化带旁均不能证明浇水或园艺作业。"
            "只输出 JSON，无直接证据时填 false 和 null。"
            '{"summary_zh":"一句中文写明可见的园艺人员、工具、动作和植物，无则留空",'
            '"confirmed":true或false,"action_kind":"watering"或"gardening"或null}'
        ),
    },
}


def _vlm_object(content: str) -> dict:
    # Some local endpoints wrap the JSON in Markdown even with json_object.
    try:
        result = json.loads(content.removeprefix("```json").removeprefix("```").removesuffix("```").strip())
    except json.JSONDecodeError:
        return {}
    return result if isinstance(result, dict) else {}


_UNCERTAIN = re.compile("疑似|可能|似乎|不确定|无法(?!通行|通过)|未确认|未能|不清楚|不明|看不清|未见|没有|未发现")


def normalize_anomaly_verdict(category: str, parsed: dict) -> dict:
    """Validate the same visual evidence for live patrols and offline rescans."""
    if not isinstance(parsed, dict):
        return {"confirmed": False}
    summary = parsed.get("summary_zh")
    if parsed.get("confirmed") is not True or not isinstance(summary, str) or not summary.strip():
        return {"confirmed": False}
    summary = summary.strip()
    tags = EXTRA_ANOMALY_CATEGORIES[category].get("action_tags")
    kind = parsed.get("action_kind") if tags else None
    if tags:
        # A category-level hit alone cannot establish the specific action.
        if not isinstance(kind, str) or kind not in tags or _UNCERTAIN.search(summary):
            return {"confirmed": False}
        if kind in {"unloading", "unloading_blockage"}:
            if not (re.search("车厢|货车|面包车|卡车|车辆|车内|车上|车尾|后备箱", summary)
                    and re.search("卸货|卸下|卸出|搬出|搬下|取出|抬下|抬出", summary)
                    and not re.search("未.{0,4}卸|不在卸|待卸|等待卸", summary)):
                return {"confirmed": False}
            if kind == "unloading_blockage" and not (
                re.search("通道|道路|路口|过道|车道|出入口|通行", summary)
                and re.search("堵|阻断|挡住|封住|阻塞|无法通行|无法通过", summary)
                and not re.search("未|无阻|畅通|不影响", summary)
            ):
                return {"confirmed": False}
        elif kind == "cargo_cart":
            if not (re.search("推车|板车|拉车|拖车|推拉.{0,5}载货车", summary)
                    and re.search("载|装有|装着|运送|搬运|运货|堆满|堆放|货物|物资", summary)
                    and re.search("推(?!车)|拉(?!车)|运送|搬运|运货|行进", summary)
                    and not re.search("垃圾|空车|空的|停放|停在", summary)):
                return {"confirmed": False}
        elif kind == "watering":
            if not (re.search("花|草|树|绿篱|绿植|植物|灌木|绿化", summary)
                    and re.search("水流|水柱|喷水|洒水|浇水|浇花|浇灌|灌溉", summary.replace("浇水壶", ""))
                    and not re.search("降尘|冲洗|未浇|自动喷", summary)):
                return {"confirmed": False}
        elif kind == "gardening" and not re.search("修剪|剪枝|种植|栽|铺|摆放|养护|除草|整理|园艺作业|耙|松土", summary):
            return {"confirmed": False}
    return {
        "confirmed": True,
        "count_estimate": parsed.get("count_estimate"),
        "change_type": parsed.get("change_type"),
        "action_kind": kind,
        "summary_zh": summary,
    }


def confirm_anomaly_vlm(
    im: Image.Image,
    category: str,
    *,
    vlm_url: str = VLM_URL,
    timeout: float = 20.0,
) -> dict:
    """Confirm a non-construction park anomaly category via local Qwen2.5-VL."""
    cfg = EXTRA_ANOMALY_CATEGORIES[category]
    small = im.copy().convert("RGB")
    if max(small.size) > 896:
        small.thumbnail((896, 896))
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    payload = {
        "model": "Qwen2.5-VL-7B-Instruct-Q4_K_M",
        "temperature": 0.05,
        "max_tokens": 220,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": cfg["vlm_question"]},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        vlm_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"].strip()
    parsed = _vlm_object(content)
    if type(parsed.get("confirmed")) is not bool:
        raise ValueError("Missing boolean confirmation from scene reviewer")
    return normalize_anomaly_verdict(category, parsed)


def _tracked_crops(images, crop):
    """Stabilize the local scene. Reject windows lost to camera motion or occlusion."""
    import cv2

    left, top, right, bottom = crop
    base = np.asarray(images[0].convert("L"))
    points = cv2.goodFeaturesToTrack(base[top:bottom, left:right], 60, 0.01, 5)
    if points is None or len(points) < 6:
        return []
    points += np.float32([left, top])
    views = [images[0].crop(crop)]
    for im in images[1:]:
        current = np.asarray(im.convert("L"))
        nxt, valid, error = cv2.calcOpticalFlowPyrLK(base, current, points, None)
        good = (valid.ravel() > 0) & (error.ravel() < 15)
        deltas = (nxt - points).reshape(-1, 2)[good]
        if len(deltas) < 6:
            return []
        shift = np.median(deltas, axis=0)
        if np.count_nonzero(np.linalg.norm(deltas - shift, axis=1) < 5) < max(6, 0.3 * len(points)):
            return []
        dx, dy = map(round, shift)
        if not (0 <= left + dx < right + dx <= im.width and 0 <= top + dy < bottom + dy <= im.height):
            return []
        views.append(im.crop((left+dx, top+dy, right+dx, bottom+dy)))
    return [im.resize((576, 384)) for im in views]


_TRANSFER_PROMPT = (
    "同一现场三帧，按时间先后。仔细看人的手和货物，跟踪同一件货物。必须看清货物从一个位置移到另一个位置才确认搬运。"
    "人须贴近车辆，货物须相对原载具发生位移。仅人或推车靠近、车辆停靠、开车门或探身不能确认。输出 JSON。"
    '{"confirmed":true或false,"transfer_from":"handcart"或"bus"或"van"或"truck"或"ground"或null,'
    '"transfer_to":"handcart"或"bus"或"van"或"truck"或"ground"或null,'
    '"source_frame":货物原位的帧序号1到3或null,"target_frame":货物到位的帧序号1到3或null,'
    '"summary_zh":"一句中文写清楚人把什么货物从哪里搬到了哪里，无则为空"}'
)


def confirm_unloading_sequence(rgb_dir: Path, frame_idx: int, timestamps: list[float], *,
                               review=None, crop=None) -> dict:
    """Require ordered evidence of a transfer. A person crop anchors its first frame."""
    if not 0 <= frame_idx < len(timestamps):
        return {"confirmed": False, "reason": "missing_timestamps"}
    center = timestamps[frame_idx] + (1.5 if crop else 0.0)
    frames = [min(len(timestamps) - 1, bisect_left(timestamps, center + dt)) for dt in (-1.5, 0, 1.5)]
    if any(not 0.3 <= timestamps[b] - timestamps[a] <= 1.7 for a, b in pairwise(frames)):
        return {"confirmed": False, "reason": "incomplete_window"}
    if review is None:
        from landmark_diff import _vlm_dual_json
        review = _vlm_dual_json
    with ExitStack() as stack:
        images = [stack.enter_context(Image.open(Path(rgb_dir) / f"{f:06d}.png")) for f in frames]
        if crop:
            images = _tracked_crops(images, crop)
            if not images:
                return {"confirmed": False, "reason": "lost_crop", "evidence_frames": frames}
        raw = review(images, _TRANSFER_PROMPT)
        if not crop and isinstance(raw, dict) and raw.get("confirmed") is True:
            # The full-scene classifier sometimes mistakes a passing cart for
            # someone setting down cargo. Ask independently about relative motion.
            check = review(images, '三张连续截图，判断人物和货物变化。不要把推车靠近车辆直接当成装车。'
                            '输出 JSON {"action":"原地不动"或"推车移动"或"拿起货物并转移"或"未知",'
                            '"description":"简述人与货物相对位置改变"}')
            if not isinstance(check, dict) or not check.get("action"):
                raise ValueError("Missing independent motion verdict")
            if check.get("action") != "拿起货物并转移":
                return {"confirmed": False, "reason": "no_transfer", "evidence_frames": frames}
    if not isinstance(raw, dict) or type(raw.get("confirmed")) is not bool:
        raise ValueError("Missing transfer verdict from scene reviewer")
    src, dst = raw.get("transfer_from"), raw.get("transfer_to")
    first, last = raw.get("source_frame"), raw.get("target_frame")
    summary = raw.get("summary_zh")
    vehicles = ("bus", "van", "truck")
    endpoints = (*vehicles, "ground", "handcart")
    if (not raw["confirmed"] or src not in endpoints or dst not in endpoints or src == dst
            or type(first) is not int or type(last) is not int or not 1 <= first < last <= len(frames)
            or not isinstance(summary, str) or not summary.strip() or _UNCERTAIN.search(summary)
            or not re.search("搬|装|卸|移|抬|递|取出", summary)):
        reason = "unresolved_direction" if raw["confirmed"] else "no_transfer"
        return {"confirmed": False, "reason": reason, "evidence_frames": frames}
    kind = "unloading" if src in vehicles and dst not in vehicles else "cargo_transfer"
    # A close-up cannot prove a lane is impassable.
    if (kind == "unloading" and not crop and
            normalize_anomaly_verdict("unloading_or_cargo", {**raw, "action_kind": "unloading_blockage"})["confirmed"]):
        kind = "unloading_blockage"
    return {"confirmed": True, "action_kind": kind, "transfer_confirmed": True, "summary_zh": summary,
            "transfer_from": src, "transfer_to": dst, "evidence_frames": frames}


def extract_grid_crops(im: Image.Image) -> list[tuple[Image.Image, list[float]]]:
    """Return full frame + 3x2 overlapping mid/far-field tiles with normalized [x1,y1,x2,y2]."""
    w, h = im.size
    crops: list[tuple[Image.Image, list[float]]] = [(im, [0.0, 0.0, 1.0, 1.0])]
    # Focus vertical bands on horizon/mid-ground (15%-85% height) where far-field zones sit
    rows = [(0.15, 0.62), (0.38, 0.88)]
    cols = [(0.0, 0.42), (0.29, 0.71), (0.58, 1.0)]
    for y1, y2 in rows:
        for x1, x2 in cols:
            box = (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h))
            crops.append((im.crop(box), [x1, y1, x2, y2]))
    return crops


def _convex_hull_2d(points: list[list[float]]) -> list[list[float]]:
    pts = sorted({(round(float(p[0]), 3), round(float(p[1]), 3)) for p in points})
    if len(pts) <= 2:
        return [[p[0], p[1]] for p in pts]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return [[round(p[0], 2), round(p[1], 2)] for p in hull]


def polygon_area_m2(poly: list[list[float]]) -> float:
    if len(poly) < 3:
        return 0.0
    area = 0.0
    for a, b in zip(poly, poly[1:] + poly[:1]):
        area += a[0] * b[1] - b[0] * a[1]
    return round(abs(area) * 0.5, 2)


def clip_footprint_from_traversable_path(
    footprint_xy: list[list[float]],
    cam_xy: list[list[float]] | list[tuple[float, float]],
    *,
    road_half_width_m: float = 2.8,
    min_road_half_width_m: float = 1.6,
    min_area_m2: float = 6.0,
) -> tuple[list[list[float]], float, list[float] | None]:
    """Subtract the robot's traversed road corridor from a zone footprint polygon.

    A construction zone cannot include the paved road centerline that the robot
    physically walked along. Returns (clipped_xy, area_m2, centroid_xy_or_none).
    """
    if len(footprint_xy) < 3 or len(cam_xy) < 2:
        area = polygon_area_m2(footprint_xy)
        return footprint_xy, area, None
    try:
        from shapely.geometry import LineString, MultiPolygon, Polygon
    except ImportError:
        area = polygon_area_m2(footprint_xy)
        return footprint_xy, area, None

    poly = Polygon(footprint_xy)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        return footprint_xy, 0.0, None

    cam_line = LineString([(float(p[0]), float(p[1])) for p in cam_xy])
    best = None
    for width in (road_half_width_m, min_road_half_width_m):
        diff = poly.difference(cam_line.buffer(width))
        if diff.is_empty:
            continue
        parts = list(diff.geoms) if isinstance(diff, MultiPolygon) else [diff]
        polys = [g for g in parts if isinstance(g, Polygon) and g.area >= min_area_m2]
        if polys:
            best = max(polys, key=lambda g: g.area)
            break
    if best is None:
        area = polygon_area_m2(footprint_xy)
        return footprint_xy, area, None
    simp = best.simplify(0.35, preserve_topology=True)
    if not isinstance(simp, Polygon) or simp.is_empty:
        simp = best
    coords = [[round(float(x), 2), round(float(y), 2)] for x, y in list(simp.exterior.coords)[:-1]]
    ctr = simp.centroid
    return coords, round(float(simp.area), 2), [round(float(ctr.x), 2), round(float(ctr.y), 2)]


def project_box_to_ground_footprint(
    bbox_xyxy: list[float],
    K: np.ndarray,
    pose: np.ndarray,
    *,
    cam_height_m: float = 1.35,
    min_range_m: float = 3.0,
    max_range_m: float = 38.0,
    depth_pad_m: float = 4.0,
) -> dict | None:
    """Intersect camera rays from the 2D box bottom edge with the ground plane.

    Works reliably at 15-35 m even when RGB-D depth is noisy or completely missing.
    """
    if pose is None or not np.isfinite(pose).all() or len(bbox_xyxy) < 4:
        return None
    x1, _y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
    R = pose[:3, :3].astype(np.float64)
    cam = pose[:3, 3].astype(np.float64)
    ground_z = float(cam[2] - cam_height_m)
    K_inv = np.linalg.inv(K.astype(np.float64))

    def ray_ground(u: float, v: float) -> np.ndarray | None:
        d_cam = K_inv @ np.array([u, v, 1.0], dtype=np.float64)
        d_world = R @ d_cam
        if d_world[2] >= -1e-3:
            # Ray points above horizon; clamp slightly downward to estimate far-field direction
            d_world[2] = -0.055
        t = (ground_z - cam[2]) / d_world[2]
        if t <= 0:
            return None
        pt = cam + t * d_world
        horiz = math.hypot(pt[0] - cam[0], pt[1] - cam[1])
        if horiz < min_range_m:
            return None
        if horiz > max_range_m:
            scale = max_range_m / horiz
            pt[0] = cam[0] + (pt[0] - cam[0]) * scale
            pt[1] = cam[1] + (pt[1] - cam[1]) * scale
            pt[2] = ground_z
        return pt

    u_mid = 0.5 * (x1 + x2)
    # Bottom edge gives nearest ground boundary; slightly higher gives back depth estimate
    p_left = ray_ground(x1, y2)
    p_mid = ray_ground(u_mid, y2)
    p_right = ray_ground(x2, y2)
    valid = [p for p in (p_left, p_mid, p_right) if p is not None]
    if not valid:
        return None
    center = np.mean(valid, axis=0)
    # Build an oriented ground quad extending depth_pad_m away from camera
    view_dir = center[:2] - cam[:2]
    norm = float(np.linalg.norm(view_dir))
    if norm < 1e-3:
        return None
    fwd = view_dir / norm
    right_vec = np.array([-fwd[1], fwd[0]], dtype=np.float64)
    if p_left is not None and p_right is not None:
        half_w = max(2.0, min(12.0, 0.5 * float(np.linalg.norm(p_right[:2] - p_left[:2]))))
    else:
        half_w = 3.5
    front_c = center[:2]
    back_c = front_c + fwd * depth_pad_m
    quad = [
        (front_c - right_vec * half_w).tolist(),
        (front_c + right_vec * half_w).tolist(),
        (back_c + right_vec * half_w).tolist(),
        (back_c - right_vec * half_w).tolist(),
    ]
    hull = _convex_hull_2d(quad)
    return {
        "position_m": [round(float(center[0]), 2), round(float(center[1]), 2), round(ground_z, 2)],
        "footprint_xy": hull,
        "area_m2": polygon_area_m2(hull),
        "range_m": round(norm, 2),
    }


def confirm_construction_vlm(
    im: Image.Image,
    *,
    vlm_url: str = VLM_URL,
    timeout: int = 30,
) -> dict:
    """Ask local Qwen2.5-VL on an unboxed full frame whether a construction zone is visible."""
    img = im.convert("RGB").copy()
    w0, h0 = img.size
    img.thumbnail((896, 504), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    prompt = (
        "请仔细检查整张园区画面（包括中远景和草坪/绿篱后方的背景区域），"
        "只要能看清橙色施工围挡、挖掘机、工程设备或施工作业任一项，has_construction就填true。"
        "描述最清晰的一处实物或动作。禁止由围挡、设备、建材推断正在施工。不猜数量。"
        "施工围挡填 barrier，挖掘机填 excavator，其他施工设备或明确的建材堆填 equipment。"
        "若可见工人或机械具体施工维修动作才填 construction，并写明动作。"
        "普通路锥、保洁推车、宣传标语、园艺作业不足以证明有施工。无依据时填 null。"
        "只输出一个JSON对象："
        "{\"summary_zh\":\"一句中文描述看见的实物和位置，不要推测\","
        "\"has_construction\":true或false,"
        "\"action_kind\":\"construction\"或\"barrier\"或\"excavator\"或\"equipment\"或null,"
        "\"bbox_norm\":[x1,y1,x2,y2](0到1归一化坐标，无施工则为空数组)}"
    )
    payload = {
        "model": "qwen2.5-vl-7b",
        "temperature": 0.1,
        "max_tokens": 220,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        vlm_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"].strip()
    parsed = _vlm_object(content)
    if type(parsed.get("has_construction")) is not bool:
        raise ValueError("Missing construction verdict from scene reviewer")
    box_px = None
    bn = parsed.get("bbox_norm")
    if isinstance(bn, list) and bn and isinstance(bn[0], list):
        bn = bn[0]
    if isinstance(bn, list) and len(bn) == 4 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in bn):
        # Local Qwen also returns pixel boxes on the resized input (e.g. 896 x 504).
        if max(bn) <= 1.05:
            scale_x, scale_y = w0, h0
        elif max(bn[0::2]) <= img.width and max(bn[1::2]) <= img.height:
            scale_x, scale_y = w0 / img.width, h0 / img.height
        else:
            scale_x, scale_y = w0 / 1000.0, h0 / 1000.0
        x1, y1, x2, y2 = bn[0] * scale_x, bn[1] * scale_y, bn[2] * scale_x, bn[3] * scale_y
        if min(w0, x2) > max(0, x1) + 10 and min(h0, y2) > max(0, y1) + 10:
            box_px = [round(max(0.0, x1), 1), round(max(0.0, y1), 1), round(min(w0, x2), 1), round(min(h0, y2), 1)]
    return {
        "has_construction": parsed.get("has_construction") is True,
        "action_kind": parsed.get("action_kind"),
        "bbox_xyxy": box_px,
        "summary_zh": parsed["summary_zh"].strip() if isinstance(parsed.get("summary_zh"), str) else "",
        "raw": content,
    }


def _visible_orange_barrier(im):
    """Require a continuous orange panel, rather than a cone or painted line."""
    import cv2
    hsv = cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 130, 80), (14, 255, 255))
    components = cv2.connectedComponentsWithStats(mask)[2][1:]
    return any(w >= 2*h and area >= 0.0015 * im.width * im.height
               and area >= 0.3 * w * h for _, _, w, h, area in components)


def _construction_summary(verdict: dict) -> str:
    """Retain an observed barrier or machine without inferring that work is underway."""
    summary = verdict.get("summary_zh")
    if verdict.get("has_construction") is not True or not isinstance(summary, str):
        return ""
    kind = verdict.get("action_kind")
    if kind not in ("construction", "barrier", "equipment", "excavator"):
        return ""
    if kind != "construction":
        # Qwen often appends a speculative clause after a factual observation.
        summary = re.split(r"[，。；,](?=[^，。；,]*(?:似乎|可能|表明|推测|正在施工|未见施工))", summary)[0]
    if not summary.strip() or _UNCERTAIN.search(summary):
        return ""
    if kind == "construction" and not re.search(
        "正在施工|施工中|进行施工|作业|挖掘中|开挖|挖沟|铺设|浇筑|切割|焊接|维修中|修路", summary
    ):
        return ""
    if kind == "barrier" and not re.search("围挡|围栏|护栏|隔离栏", summary):
        return ""
    if kind == "excavator" and not re.search("挖掘机|挖机", summary):
        return ""
    if kind == "excavator":
        # A single machine can yield overlapping boxes. This pass detects presence only.
        summary = re.sub(r"[一二三四五六七八九十两几多\d]+[辆台部](?=.{0,4}挖掘机)", "", summary)
    return summary.strip()


@dataclass
class ZoneObservation:
    frame_idx: int
    timestamp_s: float
    position_m: list[float]
    footprint_xy: list[list[float]]
    bbox_xyxy: list[float]
    clip_margin: float
    summary_zh: str
    confirmed: bool = False
    action_kind: str | None = None


def _polygons_overlap_or_near(poly_a: list[list[float]], poly_b: list[list[float]], margin_m: float = 4.0) -> bool:
    if not poly_a or not poly_b:
        return False
    ax0, ax1 = min(p[0] for p in poly_a) - margin_m, max(p[0] for p in poly_a) + margin_m
    ay0, ay1 = min(p[1] for p in poly_a) - margin_m, max(p[1] for p in poly_a) + margin_m
    bx0, bx1 = min(p[0] for p in poly_b), max(p[0] for p in poly_b)
    by0, by1 = min(p[1] for p in poly_b), max(p[1] for p in poly_b)
    return not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0)


class SceneZoneEventDetector:
    """Stateful keyframe detector that merges multi-view far-field construction sightings into 1 zone event."""

    def __init__(
        self,
        session_id: str,
        *,
        device: str = "cuda:0",
        clip_model=None,
        clip_preprocess=None,
        clip_tokenizer=None,
        margin_threshold: float = 0.015,
        keyframe_dist_m: float = 3.5,
        merge_radius_m: float = 16.0,
    ):
        self.session_id = session_id
        self.device = device
        self.margin_threshold = margin_threshold
        self.keyframe_dist_m = keyframe_dist_m
        self.merge_radius_m = merge_radius_m
        self._model = clip_model
        self._preprocess = clip_preprocess
        self._tokenizer = clip_tokenizer
        self._pos_feats = None
        self._neg_feats = None
        self._extra_feats: dict[str, tuple] = {}
        self._recent_reviews = {}
        self.review_log = []
        self.pending_transfers = []
        self._last_kf_xy: tuple[float, float] | None = None
        self.observations: list[ZoneObservation] = []
        self.extra_events: list[dict] = []

    def _ensure_clip(self):
        import torch
        if self._model is None:
            from memory_visual import Clip
            clip_wrap = Clip(device=self.device)
            self._model = clip_wrap.model
            self._preprocess = clip_wrap.transform
            self._tokenizer = clip_wrap.tokenize
        if self._pos_feats is None:
            with torch.inference_mode():
                p_tok = self._tokenizer(POS_PROMPTS).to(self.device)
                n_tok = self._tokenizer(NEG_PROMPTS).to(self.device)
                pf = self._model.encode_text(p_tok).float()
                nf = self._model.encode_text(n_tok).float()
                self._pos_feats = pf / pf.norm(dim=-1, keepdim=True)
                self._neg_feats = nf / nf.norm(dim=-1, keepdim=True)
                for cname, cfg in EXTRA_ANOMALY_CATEGORIES.items():
                    ep = self._model.encode_text(self._tokenizer(cfg["pos_prompts"]).to(self.device)).float()
                    en = self._model.encode_text(self._tokenizer(cfg["neg_prompts"]).to(self.device)).float()
                    self._extra_feats[cname] = (
                        ep / ep.norm(dim=-1, keepdim=True),
                        en / en.norm(dim=-1, keepdim=True),
                    )

    def should_scan(self, pose: np.ndarray) -> bool:
        if pose is None or not np.isfinite(pose).all():
            return False
        xy = (float(pose[0, 3]), float(pose[1, 3]))
        if self._last_kf_xy is None or math.hypot(xy[0] - self._last_kf_xy[0], xy[1] - self._last_kf_xy[1]) >= self.keyframe_dist_m:
            self._last_kf_xy = xy
            return True
        return False

    def score_frame_all(self, im: Image.Image) -> tuple[float, list[float], dict[str, tuple[float, list[float]]]]:
        """Run 3x2 grid OpenCLIP once for construction + all extra anomaly categories."""
        import torch
        self._ensure_clip()
        w, h = im.size
        crops = extract_grid_crops(im)
        batch = torch.stack([self._preprocess(c) for c, _ in crops]).to(self._model.visual.conv1.weight)
        with torch.inference_mode():
            feats = self._model.encode_image(batch).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            pos_sim = (feats @ self._pos_feats.T).max(dim=-1).values
            neg_sim = (feats @ self._neg_feats.T).max(dim=-1).values
            margins = (pos_sim - neg_sim).detach().cpu().tolist()
            extra_scores: dict[str, tuple[float, list[float]]] = {}
            full_feat = feats[0:1]
            for cname, (ep, en) in self._extra_feats.items():
                # Use full-frame + max tile margin for robust recall of both piles and blocked cabinets
                ep_sim = (feats @ ep.T).max(dim=-1).values
                en_sim = (feats @ en.T).max(dim=-1).values
                e_margins = (ep_sim - en_sim).detach().cpu().tolist()
                # Full frame score is index 0; weight full-frame strongly to avoid false tile triggers
                em_full = float((full_feat @ ep.T).max().item() - (full_feat @ en.T).max().item())
                best_ei = 0 if em_full >= max(e_margins) - 0.02 else max(range(len(e_margins)), key=lambda i: e_margins[i])
                ex1, ey1, ex2, ey2 = crops[best_ei][1]
                extra_scores[cname] = (
                    max(em_full, float(e_margins[best_ei]) * 0.85),
                    [round(ex1 * w, 1), round(ey1 * h, 1), round(ex2 * w, 1), round(ey2 * h, 1)],
                )
        best_i = max(range(len(margins)), key=lambda i: margins[i])
        nx1, ny1, nx2, ny2 = crops[best_i][1]
        return float(margins[best_i]), [round(nx1 * w, 1), round(ny1 * h, 1), round(nx2 * w, 1), round(ny2 * h, 1)], extra_scores

    def score_frame(self, im: Image.Image) -> tuple[float, list[float]]:
        """Run 3x2 grid OpenCLIP screening (2-5 ms on GPU). Returns (best_margin, best_tile_box_px)."""
        margin, box, _ = self.score_frame_all(im)
        return margin, box

    def _log_review(self, frame, category, outcome, score=None, error=None):
        row = {"frame": int(frame), "category": category, "outcome": outcome}
        if score is not None:
            row["margin"] = round(float(score), 4)
        if error is not None:
            row["error"] = str(error)[:200]
        self.review_log.append(row)

    def _review_extra(self, frame_idx, timestamp_s, im, pose, category, score, box, use_vlm):
        cfg = EXTRA_ANOMALY_CATEGORIES[category]
        if score < cfg["min_margin"]:
            return
        if not use_vlm:
            self._log_review(frame_idx, category, "disabled", score)
            return
        # Suppress only closely spaced, weaker views of the same scene. An early
        # false trigger must not use up all checks for the rest of the patrol.
        prev_t, prev_score = self._recent_reviews.get(category, (-math.inf, 0))
        if timestamp_s - prev_t < 2.5 and score <= prev_score + 0.015:
            self._log_review(frame_idx, category, "nearby_weaker", score)
            return
        self._recent_reviews[category] = timestamp_s, score
        try:
            verdict = confirm_anomaly_vlm(im, category)
        except Exception as exc:  # noqa: BLE001 - isolate failed checks by category
            self._log_review(frame_idx, category, "vlm_failed", score, exc)
            self._recent_reviews.pop(category, None)
            if category != "unloading_or_cargo":
                return
            # Still run the temporal check once later frames become available.
            verdict = {"confirmed": False}
        event = {
            "id": f"event:anomaly:{self.session_id}:{category}:f{frame_idx:06d}",
            "session_id": self.session_id,
            "event_type": cfg["event_type"],
            "anomaly_category": category,
            "frame": frame_idx, "frame_start": frame_idx, "frame_end": frame_idx,
            "timestamp": float(timestamp_s), "timestamp_end": float(timestamp_s),
            "position": pose[:3, 3].round(3).tolist(),
            "position_source": "camera_pose",
            "best_bbox_xyxy": box,
            "evidence_frames": [frame_idx],
            "clip_margin": round(score, 4),
            "sightings": 1,
        }
        # One-frame snapshots can show a box but cannot establish its direction
        # of transfer. Revisit the full scene once later frames have been saved.
        if category == "unloading_or_cargo" and verdict.get("action_kind") != "cargo_cart":
            event["single_frame_signal"] = bool(verdict.get("confirmed"))
            self.pending_transfers.append(event)
            self._log_review(frame_idx, category, "awaiting_sequence", score)
            return
        if not verdict.get("confirmed"):
            self._log_review(frame_idx, category, "negative", score)
            return
        if category == "gardening_maintenance":
            from landmark_diff import _vlm_dual_json
            try:
                check = _vlm_dual_json([im], '请只描述能看清的人员手部动作和工具。无法看清则填空。'
                                      '输出 JSON {"action":"具体动作","tool":"手中的具体工具"}')
                if not isinstance(check, dict) or "action" not in check:
                    raise ValueError("Missing gardener activity verdict")
            except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError) as exc:
                self._log_review(frame_idx, category, "vlm_failed", score, exc)
                return
            if not re.search("剪|剪枝|种植|栽|铺|摆放|养护|除草|整理|园艺|耙|松土|浇|灌|喷|洒", str(check["action"])):
                self._log_review(frame_idx, category, "unverified_activity", score)
                return
        self._accept_extra(event, verdict)

    def _accept_extra(self, event, verdict):
        category = event["anomaly_category"]
        cfg = EXTRA_ANOMALY_CATEGORIES[category]
        kind = verdict.get("action_kind")
        label = cfg.get("action_tags", {}).get(kind, cfg["activity_tag"])
        event.update(
            status="observed", confirmed=True, action_kind=kind,
            activity_tag=label, label=label, summary_zh=verdict["summary_zh"],
            change_type=verdict.get("change_type"), count_estimate=verdict.get("count_estimate"),
            transfer_confirmed=verdict.get("transfer_confirmed"),
        )
        self._log_review(event["frame"], category, "confirmed", event["clip_margin"])
        if category in {"fire_extinguisher_pile", "facility_blocked_or_open"}:
            for i in range(len(self.extra_events) - 1, -1, -1):
                prev = self.extra_events[i]
                if (prev["anomaly_category"] == category and 0 <= event["timestamp"]-prev["timestamp_end"] <= 4
                        and math.dist(prev["position"][:2], event["position"][:2]) < 8):
                    merged = {**(event if event["clip_margin"] > prev["clip_margin"] else prev),
                              "frame_start": prev["frame_start"], "timestamp": prev["timestamp"],
                              "frame_end": event["frame_end"], "timestamp_end": event["timestamp_end"],
                              "evidence_frames": prev["evidence_frames"] + event["evidence_frames"],
                              "sightings": prev["sightings"] + 1}
                    self.extra_events[i] = merged
                    return
        self.extra_events.append(event)

    def review_person_crop(self, frame, ts, im, pose, crop):
        """A small person and their cart can occupy much less than one scene tile."""
        category = "unloading_or_cargo"
        score = self.score_frame_all(im.crop(crop))[2][category][0]
        if score < 0.09:
            return
        self.pending_transfers.append({
            "id": f"event:anomaly:{self.session_id}:{category}:f{frame:06d}:x{crop[0]}",
            "session_id": self.session_id, "event_type": "unloading_activity",
            "anomaly_category": category, "frame": frame, "frame_start": frame, "frame_end": frame,
            "timestamp": float(ts), "timestamp_end": float(ts), "position_source": "camera_pose",
            "position": pose[:3, 3].round(3).tolist(), "evidence_frames": [frame],
            "clip_margin": round(score, 4), "review_crop": crop, "sightings": 1,
        })
        self._log_review(frame, category, "awaiting_sequence", score)

    def finish_transfers(self, rgb_dir, timestamps):
        accepted = []
        for event in self.pending_transfers:
            idx = event["frame"]
            score = event["clip_margin"]
            category = event["anomaly_category"]
            if rgb_dir is None or timestamps is None:
                verdict = {"reason": "missing_sequence"}
            else:
                try:
                    verdict = confirm_unloading_sequence(rgb_dir, idx, timestamps, crop=event.get("review_crop"))
                except Exception as exc:  # noqa: BLE001 - preserve pending evidence for retry
                    self._log_review(idx, category, "sequence_failed", score, exc)
                    verdict = {"reason": "sequence_failed"}
            if frames := verdict.get("evidence_frames"):
                event.update(evidence_frames=frames, frame_start=frames[0], frame_end=frames[-1],
                             timestamp=timestamps[frames[0]], timestamp_end=timestamps[frames[-1]])
            if verdict.get("transfer_confirmed") is True:
                event.update(transfer_from=verdict["transfer_from"], transfer_to=verdict["transfer_to"])
                accepted.append((event, verdict))
            else:
                if verdict["reason"] != "sequence_failed":
                    self._log_review(idx, category, verdict["reason"], score)
                if verdict["reason"] in ("no_transfer", "lost_crop") and not event.get("single_frame_signal"):
                    continue
                event.update(status="candidate", confirmed=False, event_type="scene_review",
                             review_subject="unloading_check", review_reason=verdict["reason"],
                             summary_zh="装卸候选画面待核实，尚未确认货物转移。", transfer_confirmed=False)
                self.extra_events.append(event)
        kept = []
        for event, verdict in sorted(accepted, key=lambda pair: -pair[0]["clip_margin"]):
            if any(
                (prev["transfer_from"], prev["transfer_to"]) == (event["transfer_from"], event["transfer_to"])
                and prev["timestamp"] <= event["timestamp_end"] and event["timestamp"] <= prev["timestamp_end"]
                and math.dist(prev["position"][:2], event["position"][:2]) < 4 for prev in kept
            ):
                self._log_review(event["frame"], event["anomaly_category"], "overlapping_transfer")
                continue
            self._accept_extra(event, verdict)
            kept.append(event)
        self.pending_transfers.clear()

    def process_keyframe(
        self,
        frame_idx: int,
        timestamp_s: float,
        im: Image.Image,
        K: np.ndarray,
        pose: np.ndarray,
        *,
        use_vlm: bool = True,
        force: bool = False,
        skip_scan_gate: bool = False,
    ) -> ZoneObservation | None:
        if not force and not skip_scan_gate and not self.should_scan(pose):
            return None
        margin, tile_box, extra_scores = self.score_frame_all(im)

        for cname, (emargin, ebox) in extra_scores.items():
            self._review_extra(frame_idx, timestamp_s, im, pose, cname, emargin, ebox, use_vlm)

        if not force and margin < self.margin_threshold:
            return None
        box = tile_box
        confirmed = False
        kind = None
        summary = "中远景区域检测到疑似施工与建材堆放场景。"
        if use_vlm:
            try:
                verdict = confirm_construction_vlm(im)
            except Exception as exc:
                self._log_review(frame_idx, "construction", "vlm_failed", margin, exc)
                # Retain a CLIP-only candidate for review, isolated from confirmed sightings.
                logger.debug("Construction check failed at frame %s", frame_idx, exc_info=True)
            else:
                summary = _construction_summary(verdict)
                if verdict.get("action_kind") == "barrier" and "橙色" in summary and not _visible_orange_barrier(im):
                    self._log_review(frame_idx, "construction", "unverified_barrier", margin)
                    return None
                if not summary:
                    self._log_review(frame_idx, "construction", "negative", margin)
                    return None
                self._log_review(frame_idx, "construction", "confirmed", margin)
                kind = verdict["action_kind"]
                confirmed = True
                box = verdict.get("bbox_xyxy") or tile_box
        proj = project_box_to_ground_footprint(box, K, pose)
        if proj is None:
            return None
        obs = ZoneObservation(
            frame_idx=frame_idx,
            timestamp_s=timestamp_s,
            position_m=proj["position_m"],
            footprint_xy=proj["footprint_xy"],
            bbox_xyxy=box,
            clip_margin=round(margin, 4),
            summary_zh=summary,
            confirmed=confirmed,
            action_kind=kind,
        )
        self.observations.append(obs)
        return obs

    def build_zone_events(self) -> list[dict]:
        """Cluster multi-view sightings into deduplicated large-area construction_zone events.

        Performs iterative transitive merging so overlapping or nested zone polygons
        (e.g. a 16 m² sub-sighting inside a 220 m² convex hull) are always unified.
        """
        clusters: list[list[ZoneObservation]] = [[o] for o in sorted(self.observations, key=lambda o: o.frame_idx)]
        changed = True
        while changed and len(clusters) > 1:
            changed = False
            i = 0
            while i < len(clusters):
                hull_i = _convex_hull_2d([pt for o in clusters[i] for pt in o.footprint_xy])
                cxi = sum(o.position_m[0] for o in clusters[i]) / len(clusters[i])
                cyi = sum(o.position_m[1] for o in clusters[i]) / len(clusters[i])
                j = i + 1
                while j < len(clusters):
                    # A nearby barrier or unverified tile cannot extend a worker's
                    # time interval or be selected as proof of active construction.
                    a, b = clusters[i][0], clusters[j][0]
                    if (a.confirmed, a.action_kind) != (b.confirmed, b.action_kind):
                        j += 1
                        continue
                    hull_j = _convex_hull_2d([pt for o in clusters[j] for pt in o.footprint_xy])
                    cxj = sum(o.position_m[0] for o in clusters[j]) / len(clusters[j])
                    cyj = sum(o.position_m[1] for o in clusters[j]) / len(clusters[j])
                    if math.hypot(cxi - cxj, cyi - cyj) <= self.merge_radius_m or _polygons_overlap_or_near(hull_i, hull_j, margin_m=3.0):
                        clusters[i].extend(clusters.pop(j))
                        hull_i = _convex_hull_2d([pt for o in clusters[i] for pt in o.footprint_xy])
                        cxi = sum(o.position_m[0] for o in clusters[i]) / len(clusters[i])
                        cyi = sum(o.position_m[1] for o in clusters[i]) / len(clusters[i])
                        changed = True
                    else:
                        j += 1
                i += 1

        events = []
        for idx, cl in enumerate(clusters, 1):
            all_pts = [pt for o in cl for pt in o.footprint_xy]
            hull = _convex_hull_2d(all_pts)
            cx = round(sum(p[0] for p in hull) / max(1, len(hull)), 2)
            cy = round(sum(p[1] for p in hull) / max(1, len(hull)), 2)
            cz = round(sum(o.position_m[2] for o in cl) / len(cl), 2)
            best = max(cl, key=lambda o: o.clip_margin)
            events.append({
                "id": f"event:zone:{self.session_id}:construction:{idx:02d}",
                "session_id": self.session_id,
                "event_type": "construction_zone",
                "status": "observed" if best.confirmed else "candidate",
                "confirmed": best.confirmed,
                "action_kind": best.action_kind,
                "activity_tag": "施工场景" if best.confirmed else "施工候选",
                "label": f"区域施工场景（约 {polygon_area_m2(hull):.0f} m²）" if best.confirmed else "待核查施工候选",
                "summary_zh": best.summary_zh,
                "frame": best.frame_idx,
                "frame_start": min(o.frame_idx for o in cl),
                "frame_end": max(o.frame_idx for o in cl),
                "timestamp": min(o.timestamp_s for o in cl),
                "timestamp_end": max(o.timestamp_s for o in cl),
                "position": [cx, cy, cz],
                "footprint_xy": hull,
                "area_m2": polygon_area_m2(hull),
                "best_bbox_xyxy": best.bbox_xyxy.copy(),
                "evidence_frames": sorted({o.frame_idx for o in cl})[:8],
                "sightings": len(cl),
            })
        events.extend(self.extra_events)
        return events


def verify_scene_windows(zones, rgb_dir, timestamps, reviews, *, review=None):
    """Apply temporal checks to final one-view proposals, preserving every rejection in the audit."""
    from cart_review import _PROMPT
    from landmark_diff import _vlm_dual_json

    ask = review or _vlm_dual_json
    for event in zones:
        if not event.get("confirmed") or event.get("sightings") != 1:
            continue
        frame = event["frame"]
        kind = event.get("action_kind")
        outcome = None
        if kind in {"barrier", "equipment"}:
            # Persistent objects should survive more than one sampled viewpoint.
            # One weak sighting remains searchable in the review artifact only.
            outcome = "single_view_only"
        elif kind == "cargo_cart":
            a, b = (min(len(timestamps)-1, bisect_left(timestamps, timestamps[frame]+dt))
                    for dt in (-0.5, 0.5))
            if not a < frame < b or timestamps[b]-timestamps[a] > 1.5:
                outcome = "incomplete_window"
            else:
                try:
                    with ExitStack() as stack:
                        images = [stack.enter_context(Image.open(Path(rgb_dir) / f"{i:06d}.png")) for i in (a, b)]
                        result = ask(images, _PROMPT)
                    if not isinstance(result, dict) or type(result.get("handcart")) is not bool:
                        raise ValueError("Missing independent handcart verdict")
                    if not result["handcart"]:
                        outcome = "no_cart"
                    else:
                        event.update(evidence_frames=[a, frame, b], frame_start=a, frame_end=b,
                                     timestamp=timestamps[a], timestamp_end=timestamps[b])
                        if result.get("load") in {None, "empty", "garbage"}:
                            event.update(action_kind="handcart", activity_tag="推拉手推车",
                                         label="推拉手推车", summary_zh="画面中有人推拉手推车。")
                except (OSError, ValueError, RuntimeError, TypeError, KeyError, IndexError) as exc:
                    outcome = "cart_failed"
                    event["review_error"] = str(exc)[:200]
        if outcome:
            event.update(status="candidate", confirmed=False, review_reason=outcome)
            reviews.append({"frame": frame, "category": event.get("anomaly_category", "construction"),
                            "outcome": outcome})


class AsyncSceneZoneWorker:
    """Non-blocking background thread wrapper for SceneZoneEventDetector in run_realtime.py."""

    def __init__(
        self,
        session_id: str,
        camera_k: np.ndarray,
        *,
        device: str = "cuda:0",
        use_vlm: bool = True,
        keyframe_dist_m: float = 3.5,
        rgb_dir=None, timestamps=None, max_interval_s=None,
    ):
        import threading

        self.detector = SceneZoneEventDetector(
            session_id, device=device, keyframe_dist_m=keyframe_dist_m
        )
        self.camera_k = camera_k
        self.use_vlm = use_vlm
        self.rgb_dir = Path(rgb_dir) if rgb_dir is not None else None
        self.timestamps = timestamps
        self.max_interval_s = max_interval_s
        self._last_scan = -math.inf
        self._recent_people = []
        self.deferred_keyframes = 0
        self.failed_keyframes = 0
        self.checked_crops = 0
        self._queue: queue.Queue = queue.Queue(maxsize=0 if self.rgb_dir is not None else 16)
        self._stop = object()
        self._snapshot_lock = threading.Lock()
        self._zones: list[dict] = []
        self.scanned_keyframes = 0
        self.dropped_keyframes = 0
        self._thread = threading.Thread(target=self._loop, name="scene-zone-worker", daemon=True)
        self._thread.start()

    def _loop(self):
        while True:
            item = self._queue.get()
            try:
                if item is self._stop:
                    return
                fidx, ts, rgb_arr, pose, scan, crops = item
                if rgb_arr is None:
                    with Image.open(self.rgb_dir / f"{fidx:06d}.png") as raw:
                        im = raw.convert("RGB")
                else:
                    im = Image.fromarray(rgb_arr)
                if scan:
                    count = len(self.detector.extra_events)
                    observation = self.detector.process_keyframe(
                        fidx, ts, im, self.camera_k, pose, use_vlm=self.use_vlm, skip_scan_gate=True
                    )
                    if observation is not None or count != len(self.detector.extra_events):
                        zones = self.detector.build_zone_events()
                        with self._snapshot_lock:
                            self._zones = zones
                    self.scanned_keyframes += 1
                for crop in crops:
                    self.detector.review_person_crop(fidx, ts, im, pose, crop)
                    self.checked_crops += 1
            except Exception as exc:
                self.failed_keyframes += 1
                self.detector._log_review(fidx, "keyframe", "failed", error=exc)
                logger.exception("Failed to process scene frame %s", fidx)
            finally:
                self._queue.task_done()

    def _person_crops(self, ts, people, shape):
        height, width = shape[:2]
        self._recent_people = [(t, x, y) for t, x, y in self._recent_people if ts - t < 0.6]
        for person in people:
            if not isinstance(person, dict) or not person.get("bbox_xyxy"):
                continue
            x1, y1, x2, y2 = person["bbox_xyxy"]
            if not 0.045 * height < y2 - y1 < 0.16 * height:
                continue
            x, y = int((x1+x2)/2), int((y1+y2)/2)
            size = int((y2-y1)*1.25)
            if not size <= x < width-size or not size <= y < height-size:
                continue
            if any(math.hypot(x-px, y-py) < 0.5 * size for _, px, py in self._recent_people):
                continue
            self._recent_people.append((ts, x, y))
            yield [x-size, y-size*2//3, x+size, y+size*2//3]

    def submit(self, frame_idx: int, timestamp_s: float, rgb: np.ndarray, pose: np.ndarray, people=()) -> bool:
        if pose is None or not np.isfinite(pose).all():
            return False
        scan = self.detector.should_scan(pose) or (
            self.max_interval_s is not None and timestamp_s - self._last_scan >= self.max_interval_s)
        crops = list(self._person_crops(timestamp_s, people, rgb.shape)) if people and self.use_vlm else []
        if not scan and not crops:
            return False
        if scan:
            self._last_scan = timestamp_s
        # When VLM is slower than ingestion, queue only a reference to the
        # already saved dataset frame. Keep full image memory bounded.
        deferred = self.rgb_dir is not None and self._queue.qsize() >= 16
        if deferred:
            self.deferred_keyframes += 1
        try:
            self._queue.put_nowait((frame_idx, timestamp_s, None if deferred else rgb.copy(), pose.copy(), scan, crops))
            return True
        except queue.Full:
            self.dropped_keyframes += 1
            self.detector._log_review(frame_idx, "keyframe", "queue_full")
            return False

    def review_report(self):
        from collections import Counter
        return {"stats": {"scanned": self.scanned_keyframes, "person_crops": self.checked_crops,
                          "deferred": self.deferred_keyframes, "failed": self.failed_keyframes,
                          "dropped": self.dropped_keyframes,
                          "failed_categories": sorted({r["category"] for r in self.detector.review_log
                                                       if r["outcome"].endswith("_failed")}),
                          "outcomes": dict(Counter(r["outcome"] for r in self.detector.review_log))},
                "reviews": self.detector.review_log}

    def snapshot(self) -> list[dict]:
        """Read the latest completed zones without waiting for detection or clustering."""
        with self._snapshot_lock:
            zones = self._zones
        # The worker replaces the entire list. Callers can clip their own copy.
        return deepcopy(zones)

    def flush(self, person_candidates=()) -> list[dict]:
        self._queue.put(self._stop)
        self._queue.join()
        self._thread.join(timeout=30.0)
        for view in person_candidates:
            frame = view["frame"]
            sid = self.detector.session_id
            self.detector.pending_transfers.append({
                "id": f"event:anomaly:{sid}:person:{view['person_id']}:f{frame:06d}",
                "session_id": sid, "event_type": "unloading_activity", "anomaly_category": "unloading_or_cargo",
                "frame": frame, "frame_start": frame, "frame_end": frame, "evidence_frames": [frame],
                "timestamp": view["timestamp"], "timestamp_end": view["timestamp"],
                "position": view["position"], "position_source": view["position_source"],
                "single_frame_signal": True, "sightings": 1, "clip_margin": 0.0,
            })
        self.detector.finish_transfers(self.rgb_dir, self.timestamps)
        zones = self.detector.build_zone_events()
        if self.use_vlm and self.rgb_dir is not None and self.timestamps:
            verify_scene_windows(zones, self.rgb_dir, self.timestamps, self.detector.review_log)
        with self._snapshot_lock:
            self._zones = zones
        return self.snapshot()

