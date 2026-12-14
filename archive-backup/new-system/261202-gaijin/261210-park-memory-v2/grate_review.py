"""Carry forward the two-view physical grate gate from the backed-up reviewed workflow."""
from dataclasses import dataclass
import base64
import io
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw

from ledger import PROJECT, evidence_paths, position

REVIEW_VERSION = 'grate-context-rgb-v2'
BRIGHT_FRACTION = .28
MIN_VISIBLE_PAINT_FRACTION = .02
MIN_BASELINE_M = .45


def path_ref(path):
    return path.relative_to(PROJECT).as_posix()
@dataclass
class GrateView:
    frame: int
    box: list[int]
    path: Path
    anchor: tuple[float, float]
    source: str

    def image(self):
        with Image.open(self.path) as image:
            return image.convert("RGB")

    def record(self, session, fraction):
        return {"session_id": session, "frame": self.frame, "box": self.box, "path": path_ref(self.path),
                "anchor_uv": self.anchor, "box_source": self.source, "bright_paint_fraction": fraction}

def bright_fraction(image, box):
    pixels = np.asarray(image.crop(box), dtype=np.int16)
    low, high = pixels.min(axis=-1), pixels.max(axis=-1)
    white = (low >= 185) & (high - low <= 42)
    r, g, b = (pixels[..., i] for i in range(3))
    yellow = (r >= 190) & (g >= 155) & (r - b >= 65) & (g - b >= 45) & (abs(r - g) <= 65)
    return round(float((white | yellow).mean()), 4)

def clip_box(box, w, h):
    if not isinstance(box, (tuple, list)) or len(box) != 4 or not np.isfinite(box).all():
        return None
    x0, y0, x1, y1 = [round(value) for value in box]
    clipped = [max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)]
    return clipped if clipped[2]-clipped[0] >= 18 and clipped[3]-clipped[1] >= 14 else None

def image_message(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=91)
    uri = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": uri}}

def ask_grate_frame(wide, detail, endpoint="http://127.0.0.1:8799/v1/chat/completions"):
    prompt = (
        "Inspect only the target outlined in orange in the first, wide image and enlarged in the second image. "
        "White or yellow paint on pavement includes parking numbers, letters, lines, symbols or arrows. "
        "A rounded zero aligned with adjacent digits is paint. A physical cover or drain grate has visible "
        "hardware such as a separate rim, plate edge, cover seam, drain slots or perforations. "
        "A real cover can have a painted line crossing it: if hardware is visible, report physical_cover. "
        "A nearby object, shadows, joints and a rounded shape alone do not count. "
        "If you cannot see the precise object or cannot tell, report unclear. Return JSON with surface "
        "(physical_cover, painted_marking or unclear), detail (specific visible feature), "
        "paint_feature (specific visible paint feature or null), hardware_feature (specific visible hardware or null)."
    )
    payload = {"model": "qwen2.5-vl-7b", "temperature": 0, "max_tokens": 230,
               "response_format": {"type": "json_object"},
               "messages": [{"role": "user", "content": [image_message(wide), image_message(detail),
                                                         {"type": "text", "text": prompt}]}]}
    request = Request(endpoint, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=60) as response:
        content = json.load(response)["choices"][0]["message"]["content"]
    for match in re.finditer(r"\{", content):
        try:
            value, _ = json.JSONDecoder().raw_decode(content[match.start():])
        except ValueError:
            continue
        if isinstance(value, dict) and "surface" in value:
            return value
    return {"raw": content}

def crop_for_review(view, image, factor, mark):
    left, top, right, bottom = view.box
    x, y = (left+right)/2, (top+bottom)/2
    dx, dy = max(30, (right-left)*factor/2), max(30, (bottom-top)*factor/2)
    x0, y0 = max(0, round(x-dx)), max(0, round(y-dy))
    crop = image.crop((x0, y0, min(image.width, round(x+dx)), min(image.height, round(y+dy))))
    if mark:
        ImageDraw.Draw(crop).rectangle((left-x0, top-y0, right-x0, bottom-y0), outline="#ff6c00", width=3)
    crop.thumbnail((700, 580), Image.Resampling.LANCZOS)
    return crop

def paired_review(panels, ask_frame):
    observations = []
    for view, im in panels:
        raw = ask_frame(crop_for_review(view, im, 3.8, True), crop_for_review(view, im, 1.25, False))
        if not isinstance(raw, dict):
            return {"raw": raw}
        observations.append(validate_surface({**raw, "frame": view.frame}))
    return {"same_location": True, "location_basis": "shared_3d_projection", "observations": observations}

def validate_surface(raw):
    def evidence(key):
        value = raw.get(key)
        return value.strip() if isinstance(value, str) and value.strip().lower() not in {
            "", "null", "none", "n/a", "unknown", "not visible",
        } and not re.match(r"^\s*(?:no\b|without\b|not\b)", value, re.I) else ""

    hardware, paint, detail = (evidence(k) for k in ("hardware_feature", "paint_feature", "detail"))
    surface = raw.get("surface")
    # A short term such as 'rim' is meaningful. Bare colors and generic bay context are not paint evidence.
    physical_cue = re.compile(r"\b(?:rim|slots?|holes?|perforations?|seam|hinge|bolts?|panel edge|metal plate|separate plate)\b", re.I)
    paint_cue = re.compile(r"\b(?:digits?|zero|numerals?|letters?|number(?:s|ing)?|line|stripe|arrow|stencil|painted symbol)\b", re.I)
    if surface == "physical_cover" and (physical_cue.search(hardware) or (
        physical_cue.search(detail) and not re.search(r"\b(?:no|not|without)\b", detail, re.I)
    )):
        return raw
    if surface == "painted_marking" and not hardware and (
        paint_cue.search(paint) or (
            paint_cue.search(detail) and not re.search(r"\b(?:no|not|without)\b", detail, re.I)
        )
    ):
        return raw
    return {**raw, "surface": "unclear", "raw_surface": surface}

def decide_grate_review(result, decision):
    result = {**result, "model": decision}
    observations = decision.get("observations") if isinstance(decision, dict) else None
    if not isinstance(observations, list) or not all(isinstance(obs, dict) for obs in observations):
        return {**result, "reason": "invalid_review_reply"}
    indices = [obs.get("frame") for obs in observations]
    frames = [view["frame"] for view in result["views"]]
    if sorted(i for i in indices if type(i) is int) != sorted(frames) or len(indices) != len(frames):
        return {**result, "reason": "invalid_review_reply"}
    if decision.get("same_location") is not True or not all(
        isinstance(obs.get("detail"), str) and len(obs["detail"].strip()) >= 5 for obs in observations
    ):
        return {**result, "reason": "ambiguous_location_or_evidence"}
    surfaces = {obs.get("surface") for obs in observations if isinstance(obs.get("surface"), str)}
    if surfaces == {"painted_marking"} and all(obs.get("surface") == "painted_marking" for obs in observations):
        if result["bright_paint_fraction"] < MIN_VISIBLE_PAINT_FRACTION:
            return {**result, "reason": "paint_prediction_without_visible_paint_color"}
        return {**result, "verdict": "rejected_paint", "reason": "paint_confirmed_in_two_views"}
    if surfaces == {"physical_cover"} and all(obs.get("surface") == "physical_cover" for obs in observations):
        if result["bright_paint_fraction"] > BRIGHT_FRACTION:
            return {**result, "reason": "bright_surface_requires_review"}
        if all(view["box_source"] == "projection_for_review" for view in result["views"]):
            return {**result, "reason": "no_observed_target_box"}
        return {**result, "verdict": "verified", "reason": "physical_cover_confirmed_in_two_views"}
    return {**result, "reason": "surface_unclear_or_disagrees"}


def review_views(session_id, views, ask_frame=ask_grate_frame):
    pair = next(((first, second) for i, first in enumerate(views) for second in views[i + 1:]
                 if first['frame'] != second['frame'] and first['image_path'] != second['image_path'] and
                 np.linalg.norm(np.array(position(first['camera_position_m'])) -
                                position(second['camera_position_m'])) >= MIN_BASELINE_M), None)
    if pair is None:
        return {'verdict':'pending','reason':'independent_views_missing','version':REVIEW_VERSION}
    panels = []
    for row in pair:
        ref, = evidence_paths([row['image_path']])
        path = PROJECT / ref
        with Image.open(path) as source:
            image = source.convert('RGB')
        box = clip_box(row['bbox_2d'],*image.size)
        if box is None:
            return {'verdict':'pending','reason':'invalid_box','version':REVIEW_VERSION}
        center = ((box[0]+box[2])/2,(box[1]+box[3])/2)
        panels.append((GrateView(row['frame'],box,path,center,row.get('box_source','projection_for_review')),image))
    result = {'verdict':'pending','version':REVIEW_VERSION,'views':[
        view.record(session_id,bright_fraction(image,view.box)) for view,image in panels]}
    result['bright_paint_fraction'] = max(view['bright_paint_fraction'] for view in result['views'])
    return decide_grate_review(result, paired_review(panels,ask_frame))
