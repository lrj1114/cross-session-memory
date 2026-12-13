"""Low-level screening and model proposals for static-map picture curation.

Texture and generated captions do not establish whole-object visibility. The
effective layer requires an explicit persisted visual review of the actual final
thumbnail. Model-only decisions are proposals, never final picture admission.
"""
from __future__ import annotations

import re

import cv2
import numpy as np


VERSION = "explicit-whole-target-review-v2-20261117"
POLICY = {
    "min_crop_short_side_px": 64, "min_crop_long_side_px": 96,
    "min_crop_area_px": 6000, "min_contrast_std": 18,
    "min_percentile_span": 45, "min_laplacian_variance": 45,
    "source_frame_border_px": 2,
    "min_whole_object_clip_score": .25,
    "min_whole_vs_fragment_margin": .025,
    "min_cone_height_width_ratio": .70,
    "min_cone_source_box_height_m": .35,
    "uncertainty": "reject; no fabricated/upsampled thumbnail substitutes",
    "accepted_scope": "recognizable representative image; not surveyed identity or semantic ground truth",
    "final_admission": "explicit visual review of the final real-source thumbnail",
    "model_outputs": "candidate generation only; visual review may correct model false positives and false negatives",
}

TARGETS = {
    "cone": ["A clear photo of a complete traffic cone, with its tip, striped body and entire base visible.",
             "A photo showing a whole black and yellow traffic cone standing upright."],
    "bollard": ["A clear photo of a complete short roadside bollard standing upright."],
    "sign": ["A clear photo of an entire signboard with a complete outer border and legible symbol or writing.",
             "A clear photo of a complete freestanding warning sign."],
    "ground-arrow": ["A clear photo of a complete painted directional arrow on a paved road."],
    "fence": ["A clear photo of a complete section of a fence or road barricade."],
    "turnstile": ["A clear photo of an entire turnstile or entrance gate with its whole frame visible."],
    "door": ["A clear photo of a whole building door or entrance visible from its top to its bottom."],
    "extinguisher": ["A clear photo of a complete fire extinguisher, with handle, cylinder and base visible."],
    "hydrant": ["A clear photo of a complete fire hydrant."],
    "lamp": ["A clear photo of a complete street light with its lamp head and pole visible."],
    "camera": ["A clear photo of a complete security camera with its lens and mounting bracket visible."],
    "car": ["A clear photo of an entire car with the whole body and wheels visible."],
    "bicycle": ["A clear photo of an entire bicycle with both wheels, frame and handlebars visible."],
    "motorcycle": ["A clear photo of an entire motorcycle or scooter with both wheels visible."],
    "person": ["A clear photo of a whole person from head to feet, fully inside the picture."],
}
FRAGMENTS = [
    "A photo of unrecognizable object fragments.",
    "A photo showing only the base or bottom fragment of a traffic cone.",
    "A photo of a traffic cone with its top or bottom cut off.",
    "A photo of an incomplete broken patch of a black and yellow striped object.",
    "A photo of plain pavement, road texture or shadows with no recognizable object.",
    "A photo of a tiny triangular patch of road.",
    "A photo of a blurry dark fragment.",
    "A photo of leaves, grass or a bush.",
    "A photo showing only a small fragment of a door frame or metal slats.",
    "A photo showing only a car door or a small part of a vehicle.",
    "A photo of a pole without a visible light fixture.",
    "A photo of the underside or edge of a building canopy or roof.",
]
DERIVED = {
    "cone": ("隔离与施工", "交通锥"), "bollard": ("隔离与施工", "隔离柱"),
    "sign": ("交通与警示标识", "标志牌"), "ground-arrow": ("交通与警示标识", "地面导向箭头"),
    "fence": ("隔离与施工", "围栏／隔离设施"), "turnstile": ("门与出入口", "闸机／入口"),
    "door": ("门与出入口", "门／出入口"), "extinguisher": ("消防设施", "灭火器"),
    "hydrant": ("消防设施", "消火栓"), "lamp": ("照明设施", "照明灯具"),
    "camera": ("安防监控", "监控摄像头"), "car": ("车辆", "汽车"),
    "bicycle": ("车辆", "自行车"), "motorcycle": ("车辆", "摩托车／踏板车"),
    "person": ("人员", "人员"),
}


def image_metrics(image):
    array = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    lo, hi = np.percentile(gray, [10, 90])
    return dict(width=width, height=height, area_px=width * height,
                contrast_std=float(gray.std()), percentile_span=float(hi - lo),
                laplacian_variance=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                dark_fraction=float((gray < 16).mean()))


def basic_reasons(metrics, manifest):
    reasons = []
    if (min(metrics["width"], metrics["height"]) < POLICY["min_crop_short_side_px"]
            or max(metrics["width"], metrics["height"]) < POLICY["min_crop_long_side_px"]
            or metrics["area_px"] < POLICY["min_crop_area_px"]):
        reasons.append("insufficient_target_resolution")
    if (metrics["contrast_std"] < POLICY["min_contrast_std"]
            or metrics["percentile_span"] < POLICY["min_percentile_span"]
            or metrics["dark_fraction"] > .70):
        reasons.append("low_visibility")
    if metrics["laplacian_variance"] < POLICY["min_laplacian_variance"]:
        reasons.append("blurred_target")
    # Recovered boxes tightly enclose the actual depth component. A component
    # meeting the sensor-frame border is truncated. Existing context crops can
    # meet a border merely because their background reaches the image edge.
    box = manifest.get("pixel_bbox")
    if manifest.get("kind") == "depth_supported_saved_box_crop" and box:
        margin = POLICY["source_frame_border_px"]
        if box[0] <= margin or box[1] <= margin or box[2] >= 640 - margin or box[3] >= 360 - margin:
            reasons.append("target_truncated_by_source_frame")
    return reasons


def described_type(text):
    text = (text or "").lower()
    checks = [
        ("cone", r"traffic cone|road cone"), ("extinguisher", r"fire extinguisher"),
        ("hydrant", r"fire hydrant|hydrant"), ("camera", r"security camera|cctv|surveillance camera"),
        ("ground-arrow", r"(?:arrow.*(?:road|pavement|ground))|(?:(?:road|pavement|ground).*arrow)"),
        ("turnstile", r"turnstile|entrance gate"),
        ("sign", r"signboard|sign board|signage|\bsign\b|placard"),
        ("bollard", r"bollard"), ("bicycle", r"bicycle|\bbike\b"),
        ("motorcycle", r"motorcycle|scooter"), ("car", r"\bcar\b|sedan|\bsuv\b|\bvan\b|\btruck\b|\bbus\b"),
        ("door", r"\bdoor\b|entrance"), ("fence", r"\bfence\b|barricade|\bbarrier\b"),
        ("lamp", r"lamp|streetlight|street light|light fixture"), ("person", r"\bperson\b|\bman\b|\bwoman\b"),
    ]
    for subtype, pattern in checks:
        if re.search(pattern, text):
            return subtype
    return None


def final_decision(observation, manifest, metrics, visual, caption):
    reasons = basic_reasons(metrics, manifest)
    subtype = described_type(caption)
    top = visual["subtype"]
    reference = visual.get("reference_similarity", 0)
    if subtype is None:
        reasons.append("no_recognizable_supported_object")
    elif subtype != top:
        reasons.append("visual_models_disagree_on_target")
    if visual["whole_score"] < POLICY["min_whole_object_clip_score"]:
        reasons.append("weak_whole_object_evidence")
    if visual["whole_margin"] < POLICY["min_whole_vs_fragment_margin"] and reference < .97:
        reasons.append("fragment_or_background_more_plausible")
    if subtype == "cone":
        if metrics["height"] / metrics["width"] < POLICY["min_cone_height_width_ratio"]:
            reasons.append("cone_whole_silhouette_missing")
        dims = (manifest.get("source_box") or {}).get("dimensions")
        if dims and dims[2] < POLICY["min_cone_source_box_height_m"]:
            reasons.append("cone_source_geometry_only_thin_fragment")
    if re.search(r"\b(fragment|portion|part of|partial|cut off|cropped|unrecognizable)\b", (caption or "").lower()):
        reasons.append("description_reports_partial_object")
    accepted = not reasons
    quality_score = min(1., .3 * min(1., min(metrics["width"], metrics["height"]) / 180)
                        + .25 * min(1., visual["whole_score"] / .4)
                        + .3 * min(1., max(0., visual["whole_margin"]) / .15)
                        + .15 * min(1., metrics["laplacian_variance"] / 350))
    derived = DERIVED.get(subtype)
    return dict(observation_id=observation["id"], source_entity_id=observation["entity_id"],
                accepted=accepted, reason_codes=reasons or ["recognizable_whole_target"],
                quality_score=round(quality_score, 5),
                thumbnail_path=manifest.get("crop_path") if accepted else None,
                source_frame=manifest.get("source_frame", observation.get("representative_frame")),
                kind=manifest.get("kind"), metrics={**metrics, **visual},
                visual_subtype=subtype if accepted else None,
                derived_category=derived[0] if accepted and derived else None,
                derived_name_zh=derived[1] if accepted and derived else None,
                image_only_description=caption,
                original_category=observation.get("category"), original_name_zh=observation.get("name_zh"),
                original_description=observation.get("description"),
                source_crop_path=manifest.get("crop_path"))
