"""Blind, context-first review of physical ground covers before entity admission."""
from __future__ import annotations

from dataclasses import dataclass
import base64
import io
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw

from memory_inputs import path_ref

REVIEW_VERSION = "grate-context-rgb-v2"
BRIGHT_FRACTION = .28
MIN_VISIBLE_PAINT_FRACTION = .02
MIN_BASELINE_M = .45

PROMPT = (
    "Inspect only the location outlined in orange. Each numbered row is a different original RGB frame. "
    "The left image is the entire scene, the middle image is an expanded view, and the right image is the local detail. "
    "Use the entire scene and expanded view first. Check whether the mark is part of a number or lettering and whether "
    "it lies in a painted parking bay. Paint includes white or yellow digits, letters, parking numbers, stripes, arrows, "
    "outlines and other road symbols. A ring or a pale shape alone is not a physical object. "
    "A physical_cover requires visible hardware such as a plate with a separate physical edge or seam, grate slots, "
    "or a structural rim distinct from the surrounding road. A cover with real hardware can have paint on it. "
    "A nearby object does not count. "
    "Report unclear if the precise target is missing, obscured, or has no distinguishable evidence. "
    "Return only a JSON object with same_location (boolean) and observations (one entry per numbered frame). "
    "Each entry has frame (integer matching the label), surface (physical_cover, painted_marking, or unclear), "
    "and detail (a short piece of visible evidence specific to that image)."
)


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


def evidence_views(dataset, item, refined):
    u, v, z = dataset.project(item.p)
    w, h = dataset.width, dataset.height
    known = []
    for proposal in (refined, {"frame": item.box_frame, "box": item.box, "box_source": "snapshot"}):
        index, box = proposal.get("frame"), clip_box(proposal.get("box"), w, h)
        if type(index) is not int or not 0 <= index < len(z) or not box:
            continue
        if not z[index] > 1 or not (box[0]-12 <= u[index] <= box[2]+12 and box[1]-12 <= v[index] <= box[3]+12):
            continue
        path = dataset.rgb(index)
        if path.is_file() and all(view.frame != index for view in known):
            known.append(GrateView(index, box, path, (float(u[index]), float(v[index])), proposal.get("box_source") or "snapshot"))
    # Projection supplies the viewing window, never a positive detection.
    frames = sorted({int(f) for f in item.frames if 0 <= f < len(z) and 1.5 <= z[f] <= 13
                     and .10*w < u[f] < .90*w and .13*h < v[f] < .90*h},
                    key=lambda f: abs(z[f]-4.5) + 2*abs(u[f]/w-.5))
    first = known[0] if known else None
    if first:
        index = first.frame
        size = np.array([first.box[2]-first.box[0], first.box[3]-first.box[1]]) * z[index]
    else:
        size = np.array([520, 360])
    views = [first] if first else []
    projected = []
    for f in frames:
        path = dataset.rgb(f)
        if not path.is_file():
            continue
        bw, bh = np.clip(size/z[f], [34, 25], [250, 205])
        box = clip_box([u[f]-bw/2, v[f]-bh/2, u[f]+bw/2, v[f]+bh/2], w, h)
        if box:
            projected.append(GrateView(f, box, path, (float(u[f]), float(v[f])), "projection_for_review"))
    for candidate in known[1:] + projected:
        if not views or all(candidate.frame != p.frame and
                            np.linalg.norm(dataset.origins[candidate.frame]-dataset.origins[p.frame]) >= MIN_BASELINE_M
                            for p in views):
            views.append(candidate)
        if len(views) == 2:
            break
    return views


def review_montage(panels):
    canvas = Image.new("RGB", (1456, 352*len(panels)), "#14232c")
    draw = ImageDraw.Draw(canvas)
    for i, (view, image) in enumerate(panels):
        left, top, right, bottom = view.box
        cx, cy = (left+right)/2, (top+bottom)/2
        dw, dh = max(180, 3*(right-left)), max(135, 3*(bottom-top))
        context = (max(0, round(cx-dw/2)), max(0, round(cy-dh/2)),
                   min(image.width, round(cx+dw/2)), min(image.height, round(cy+dh/2)))
        marked = image.copy()
        ImageDraw.Draw(marked).rectangle(view.box, outline="#ff6c00", width=3)
        for x, label, tile, dims in ((8, "full scene", marked, (600, 332)),
                                     (616, "wide context", marked.crop(context), (516, 332)),
                                     (1140, "target detail", image.crop(view.box), (308, 332))):
            tile.thumbnail(dims)
            if x != 8 and tile.width < dims[0]:
                tile = tile.resize((dims[0], round(tile.height*dims[0]/tile.width)))
                tile.thumbnail(dims)
            canvas.paste(tile, (x, i*352+17))
            draw.text((x, i*352+2), f"Frame {view.frame}  {label}", fill="white")
    return canvas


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


def assess_grate(dataset, item, refined, ask=None, *, ask_frame=ask_grate_frame):
    panels = [(view, view.image()) for view in evidence_views(dataset, item, refined)]
    fractions = [bright_fraction(image, view.box) for view, image in panels]
    result = {"verdict": "pending", "version": REVIEW_VERSION,
              "views": [view.record(dataset.session_id, fraction) for (view,_), fraction in zip(panels, fractions)],
              "bright_paint_fraction": max(fractions, default=0), "model": None}
    if len(panels) < 2:
        return {**result, "reason": "independent_views_missing"}
    try:
        decision = ask(review_montage(panels), PROMPT) if ask else paired_review(panels, ask_frame)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {**result, "reason": "review_unavailable", "review_error": type(error).__name__}
    return decide_grate_review(result, decision)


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
