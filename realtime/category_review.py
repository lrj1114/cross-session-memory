"""Recheck high-confusion classes on several independent localized RGB-D views."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from static_observations import TWO_WHEELERS, area, overlap

# Nearest alternatives include the *surfaces* that produce spurious boxes.
# Treat a patterned drain and a solid manhole cover as separate positives.
PROMPTS = {
    "grate": "a slotted metal storm drain grate in the road",
    "cover": "a round manhole cover on the ground",
    "curb": "a concrete curb at the edge of a road",
    "paint": "painted lines and arrows on the road",
    "asphalt": "a patch of asphalt pavement or wet road",
    "tiles": "flat paving stones and tile joints",
    "wall": "a building facade, windows or a doorway",
    "tree": "a tree trunk",
    "hedge": "a row of shrubs and a hedge beside a road",
    "grass": "a grassy lawn",
    "lamp": "a short outdoor garden lamp post",
    "cart": "a wheeled utility trolley or hand cart with a handle",
    "sign": "a signboard with words or symbols",
    "parking": "a roadside parking sign",
    "car": "a parked car",
    "motorcycle": "a parked motorcycle",
    "scooter": "a motor scooter",
    "bicycle": "a pedal bicycle",
    "wheel": "a close up of a motorcycle wheel and tire",
    "case": "a close up of a motorcycle top box for luggage",
}


def _views(row):
    """Prefer well exposed, independent detections to a burst of neighboring frames."""
    observations = row["observations"]
    stride = min(6, max(len(observations) // 4, 2))
    chosen = []
    for obs in sorted(observations, key=lambda o: (o["frame_idx"] != row["best_frame"], -o["quality"])):
        if obs.get("occlusion", 0) > 0.22 or obs.get("motion_ratio", 0) > 0.25:
            continue
        if any(abs(obs["frame_idx"] - f) < stride for f in chosen):
            continue
        chosen.append(obs["frame_idx"])
        yield obs
        if len(chosen) == 4:
            return


def _height(depth, box, pose, k):
    """Estimate the patch height relative to this camera in the map's up direction."""
    x, y, r, b = box
    dx, dy = max((r - x) // 7, 1), max((b - y) // 7, 1)
    ys, xs = np.mgrid[y + dy : b - dy : max(dy // 4, 1), x + dx : r - dx : max(dx // 4, 1)]
    z = depth[ys, xs]
    a, b, c = pose[2, :3]
    h = z * ((xs - k[0, 2]) / k[0, 0] * a + (ys - k[1, 2]) / k[1, 1] * b + c)
    valid = h[np.isfinite(z) & (z > 0.45) & (z < 15)]
    if len(valid) < 8:
        return None, None
    low, mid, high = np.percentile(valid, [15, 50, 85])
    return round(float(mid), 3), round(float(high - low), 3)


def _rectify(image, box, height, pose, k):
    """Sample a 2.3 m square centered on the ground intersection of the box's central ray."""
    x, y, r, b = box
    rays = np.array([[x, y, 1], [r, y, 1], [r, b, 1], [x, b, 1], [(x + r) / 2, (y + b) / 2, 1]])
    rays = rays @ np.linalg.inv(k).T @ pose[:3, :3].T
    if max(rays[:, 2]) > -0.025 or np.linalg.norm(pose[:2, 0]) < 1e-3:
        return None
    ground = rays[:, :2] * height / rays[:, 2:3]
    u, v = pose[:2, 0] / np.linalg.norm(pose[:2, 0])
    corners = (ground[:4] - ground[4]) @ [[u, -v], [v, u]] * 160 / 2.3 + 80
    h = cv2.getPerspectiveTransform(np.float32(corners), np.float32([[x, y], [r, y], [r, b], [x, b]]))
    return cv2.warpPerspective(image, h, (160, 160), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def _round_cover(flat):
    """Check circularity and metric diameter after correcting oblique perspective."""
    kernel = np.ones((5, 5), np.uint8)
    smooth = cv2.GaussianBlur(flat, (5, 5), 0)
    base = np.median(smooth[71:89:2, 71:89:2], axis=(0, 1))
    contrast = np.max(np.abs(smooth - base), axis=-1)
    for cut in (12, 26, 42, 60, 86):
        mask = cv2.morphologyEx((contrast <= cut).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(c)
            if not 1080 <= area <= 7450:  # diameter about 0.53–1.40 m at 160 px / 2.3 m
                continue
            (u, v), (x, y), _ = cv2.minAreaRect(c)
            if np.hypot(u - 80, v - 80) > 19 or min(x, y) < 0.6 * max(x, y):
                continue
            if 0.6 <= area / (x * y) <= 0.87 and 4 * np.pi * area / cv2.arcLength(c, True) ** 2 >= 0.70:
                return True
    return False


def _image_evidence(row, obs, dataset, poses, k, transform):
    from PIL import Image

    f = obs["frame_idx"]
    image = cv2.imread(str(dataset / "rgb" / f"{f:06d}.png"))
    if image is None:
        raise OSError(f"Missing category review image {f}")
    x, y, r, b = box = obs["box"]
    dx, dy = (r - x) * 2 // 5, (b - y) * 2 // 5
    patch = image[y:b, x:r]
    crops = [patch, image[max(0, y - dy) : b + dy, max(0, x - dx) : r + dx]]
    hue, sat, val = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    warm = (sat > 48) & (val > 85) & ((hue > 142) | (hue < 8))
    pink = warm & (sat < 160) & (val > 105)
    view = {
        "frame": f,
        "box": box,
        "pink": round(float(pink.mean()), 3),
        "red": round(float((warm & (sat >= 160)).mean()), 3),
        "value": int(np.median(val)),
    }
    if row["class_name"] in {"cart", "tree", "drain_grate"}:
        path = dataset / "depth" / f"{f:06d}.npy"
        height, spread = _height(np.load(path, mmap_mode="r"), box, poses[f], k)
        view.update(height_m=height, spread_m=spread)
        if row["class_name"] == "drain_grate" and height is not None and height < -0.45:
            flat = _rectify(image, box, height, poses[f], k)
            if flat is not None:
                view["round_cover"] = _round_cover(flat)
                crops.append(flat[18:-18, 18:-18])
    return view, [transform(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops]


def _classify(rows, dataset, poses, k, device):
    """Local CLIP, bounded image batches. Never use reviewed labels or a site coordinate."""
    from memory_visual import Clip

    samples = [(r, o) for r in rows for o in _views(r)]
    views = defaultdict(list)
    if not samples:
        return views
    model = Clip(device)
    with model.torch.inference_mode():
        tokens = model.tokenize(["a photo of " + p for p in PROMPTS.values()])
        vectors = model.model.encode_text(tokens.to(device))
        text = model.torch.nn.functional.normalize(vectors.float(), dim=-1).cpu().numpy()

    def load(pair):
        return _image_evidence(*pair, dataset, poses, k, model.transform)

    def scores(vector):
        return {key: round(float(v), 5) for key, v in zip(PROMPTS, vector)}

    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(samples), 24):
            batch = samples[start : start + 24]
            features = list(pool.map(load, batch))
            image = model.encode(images=[x for _, parts in features for x in parts])
            logits = iter(image @ text.T)
            for (row, _), (view, parts) in zip(batch, features):
                view["scores"] = scores(0.7 * next(logits) + 0.3 * next(logits))
                if len(parts) == 3:
                    view["rectified"] = scores(next(logits))
                views[row["track_id"]].append(view)
    return views


def _ground(v):
    return v.get("height_m") is not None and v["height_m"] < -0.5 and v["spread_m"] < 0.28


def _drain_vote(v):
    s = v["scores"]
    negative = max(s[k] for k in ("curb", "paint", "asphalt", "tiles", "tree", "wall", "grass", "lamp", "car"))
    return max(s["grate"], s["cover"]) - negative


def _drain(row, views):
    ground = [v for v in views if _ground(v)]
    covers = [
        v
        for v in ground
        if v.get("round_cover")
        or (v.get("rectified") and max(v["rectified"], key=v["rectified"].get) == "cover")
    ]
    if len(covers) >= 2:
        return "keep", "round_cover"
    if len(ground) < 2:
        return "hold", "insufficient_horizontal_support"
    # A grate just outside the crop can win on the rectified context of a curb.
    # Demand independent evidence inside the detection itself for slotted grates.
    positive = [v for v in ground if _drain_vote(v) >= 0]
    if len(positive) >= 2 or (row["max_conf"] >= 0.7 and any(_drain_vote(v) > 0.02 for v in positive)):
        return "keep", "grate_views"
    if row["max_conf"] >= 0.7 and np.median([v["value"] for v in ground]) < 50:
        return "keep", "low_light_uncertain"
    return "hold", "ground_texture_without_grate"


def _set_best(row, obs):
    row.update(
        best_box=obs["box"],
        best_frame=obs["frame_idx"],
        best_score=obs["quality"],
        best_truncated=obs.get("truncated", False),
    )


def _tree(row, views):
    def trunk(o):
        x, y, r, b = o["box"]
        return b - y >= 1.8 * (r - x) and not o.get("truncated") and o.get("motion_ratio", 0.0) < 0.2

    obs = row["observations"]
    candidates = [o for o in obs if trunk(o)]
    if len(candidates) >= 2:
        best = max(candidates, key=lambda o: o["quality"])
        if best["frame_idx"] != row["best_frame"]:
            _set_best(row, best)
            return "refine", "prefer_trunk"
    if (
        not candidates
        and sum(
            v.get("height_m") is not None
            and v["height_m"] < -0.45
            and max(v["scores"], key=v["scores"].get) in {"curb", "hedge", "paint"}
            for v in views
        )
        >= 2
    ):
        return "hold", "curb_or_hedge_without_trunk"
    return "keep", "tree"


def _lamp_trunk_candidate(row):
    """The first review already compares against a full-size street lamp."""
    checks = (row.get("semantic_review") or {}).get("views", [])
    return (
        row["class_name"] == "lamp_post"
        and len({v.get("frame") for v in checks}) >= 3
        and all(v.get("visual_top") == "tree" for v in checks)
    )


def _correct_trunk(row, views, k, rec):
    """A tall crop alone could be a sign support or garden light."""
    if k is None or row.get("motion_state", "static") != "static":
        return False
    lamp = row["class_name"] == "lamp_post"

    def upright(o):
        x, y, r, b = o["box"]
        width = (r - x) * o["depth_m"] / k[0, 0]
        if lamp:
            # A close trunk can continue above the image. Its apparent
            # width includes the horizontal displacement as the camera rolls.
            top_cut = y <= 0.04 * k[1, 1] and x > 0 and r < 2 * k[0, 2]
            return (top_cut or not o.get("truncated")) and b - y >= 2 * (r - x) and 0.12 <= width <= 1.2
        return not o.get("truncated") and b - y >= 2.5 * (r - x) and 0.08 <= width <= 0.8

    obs = row["observations"]
    trunks = {o["frame_idx"]: o for o in obs if upright(o)}
    if len(trunks) < 0.7 * len(obs):
        return False
    votes = []
    for view in views:
        scores = view["scores"]
        margin = scores["tree"] - max(s for c, s in scores.items() if c != "tree")
        if view["frame"] in trunks and margin > (0.007 if lamp else 0.025):
            votes.append(view["frame"])
        if max(scores["sign"], scores["parking"]) >= scores["tree"]:
            return False
    if len(set(votes)) < 3:
        return False
    # Check the horizontal location rather than the center of a clipped
    # trunk, whose height changes as the camera gets closer.
    center = np.median([trunks[f]["position_m"][:2] for f in votes], axis=0)
    trunks = {f: o for f, o in trunks.items() if np.linalg.norm(o["position_m"][:2] - center) <= 0.75}
    if len(set(votes) & trunks.keys()) < 3 or len(trunks) < 0.4 * len(obs):
        return False

    from instance_fusion import _rebuild

    rejected = [o for o in obs if o["frame_idx"] not in trunks]
    row.update(_rebuild(row, trunks.values()))
    row.setdefault("original_class_name", row["class_name"])
    if lamp and row.get("structure_family"):
        rec["original_structure_family"] = row.pop("structure_family")
    row.update(
        class_name="tree",
        class_correction="multi_view_tree_trunk",
        mobility="immovable",
        duplicate_observations=[*row.get("duplicate_observations", []), *rejected],
    )
    rec.update(supported_frames=[f for f in votes if f in trunks], excluded_frames=[o["frame_idx"] for o in rejected])
    return True


def _overlap_support(row, candidates, *, wide=False, oversized=False):
    """Require sustained simultaneous containment, with a depth check for vehicle parts."""
    supports = []
    for parent in candidates:
        if row is parent:
            continue
        by_frame = {o["frame_idx"]: o for o in parent["observations"]}
        shared, hits = 0, []
        for v in row["observations"]:
            other = by_frame.get(v["frame_idx"])
            if other is None:
                continue
            shared += 1
            a, b = v["box"], other["box"]
            if wide:
                if area(a) < 3 * area(b) or overlap(a, b) < (0.72 if oversized else 0.85) * area(b):
                    continue
            elif area(a) > 1.4 * area(b) or overlap(a, b) < 0.7 * area(a):
                continue
            if abs(v["depth_m"] - other["depth_m"]) < (1.25 if oversized else 2.4 if wide else 0.9):
                hits.append(v["frame_idx"])
        if len(hits) >= max(3, (0.4 if oversized else 0.55) * shared):
            supports.append((len(hits), parent, hits))
    if supports:
        supports.sort(key=lambda x: -x[0])
        if not wide and len(supports) > 1 and supports[1][0] >= 0.8 * supports[0][0]:
            return None, []
        _, parent, hits = supports[0]
        return parent, hits
    return None, []


def _motor_vote(view):
    s = view["scores"]
    m = max(s["motorcycle"], s["scooter"])
    return m > 0.26 and m - max(s["bicycle"], s["sign"], s["parking"], s["car"]) > 0.025


def _parked(row):
    from static_observations import motion_state

    obs = row["observations"]
    for stop in range(8, len(obs) + 1):
        window = obs[max(0, stop - 16) : stop]
        if (
            motion_state([o["frame_idx"] for o in window], [o["position_m"] for o in window], window)
            == "parked"
        ):
            return True
    return False


def _vehicle(row, views, bikes, record):
    n = sum(map(_motor_vote, views))
    if row["class_name"] == "sign":
        parent, hits = _overlap_support(row, bikes)
        if parent is not None:
            case = sum(v["scores"]["case"] - v["scores"]["sign"] > 0.035 for v in views)
            if n >= 2 or case >= 3:
                record.update(parent_id=parent["track_id"], supported_frames=hits)
                parent["part_track_ids"] = sorted(
                    set(parent["part_track_ids"]) | set(row.get("merged_track_ids", [row["track_id"]]))
                )
                parent["parts"] = [
                    *parent.get("parts", []),
                    dict(row, reason="vehicle_part_or_duplicate", supported_frames=hits),
                ]
                return "part", "vehicle_part_or_duplicate"
        if n < max(2, 0.66 * len(views)):
            if n >= 2 and all(
                max(v["scores"]["car"], v["scores"]["motorcycle"])
                > max(v["scores"]["sign"], v["scores"]["parking"])
                for v in views
            ):
                return "hold", "vehicle_without_sign_support"
            return "keep", "sign"
        if not _parked(row):
            # Depth drift can split two observations of one vehicle. Only
            # retain such a fragment with a parked, overlapping witness.
            witnesses = []
            for bike in bikes:
                reference = {o["frame_idx"]: o for o in bike["observations"]}
                overlaps = []
                for o in row["observations"]:
                    other = reference.get(o["frame_idx"])
                    if other and abs(o["depth_m"] - other["depth_m"]) < 1.5:
                        a, b = o["box"], other["box"]
                        if overlap(a, b) > 0.6 * max(area(a), area(b)):
                            overlaps.append(o["frame_idx"])
                if len(overlaps) >= 3:
                    witnesses.append((bike["track_id"], overlaps))
            if len(witnesses) != 1:
                return "hold", "vehicle_fragment_without_parked_support"
            record["parked_witness"], record["supported_frames"] = witnesses[0]
    if row["class_name"] != "motorcycle" and n >= max(2, 0.66 * len(views)):
        row.setdefault("original_class_name", row["class_name"])
        row.update(
            class_name="motorcycle",
            class_correction="multi_view_motorcycle",
            mobility="movable",
            motion_state="parked",
        )
    if row["class_name"] == "motorcycle":
        colors = Counter(
            "粉色"
            if v["pink"] >= 0.055 and v["pink"] > 2 * v["red"]
            else "红色"
            if v["red"] > 0.035 and v["red"] > v["pink"]
            else None
            for v in views
        )
        for color in ("粉色", "红色"):
            if colors[color] > len(views) / 2:
                row["appearance"] = {"color": color, "description": color + "摩托车"}
    return (
        ("correct", "multi_view_motorcycle") if row["class_name"] != record["original"] else ("keep", "vehicle")
    )


def review_categories(tracks, *, dataset, poses, camera_k, device="cpu", raw_tracks=None):
    """Return reviewed tracks and a replayable audit. All original observations remain in the input run."""
    reviewable = {"drain_grate", "cart", "tree", "sign"} | TWO_WHEELERS
    rows = [dict(t, part_track_ids=list(t.get("part_track_ids", []))) for t in tracks]
    targets = [
        t for t in rows if (t["class_name"] in reviewable or _lamp_trunk_candidate(t)) and t.get("observations")
    ]
    evidence = _classify(targets, dataset, poses, camera_k, device)
    bikes = [t for t in rows if t["class_name"] in TWO_WHEELERS and t.get("motion_state") == "parked"]
    records = {}
    for row in targets:
        tid, cls = row["track_id"], row["class_name"]
        views = evidence[tid]
        rec = {"track_id": tid, "original": cls, "views": views, "original_best_frame": row["best_frame"]}
        if row.get("pending_asset_review") and cls == "sign":
            action, reason = "hold", "unresolved_asset_label"
        elif len(views) < 2:
            action, reason = "keep", "insufficient_evidence"
        elif cls == "drain_grate":
            action, reason = _drain(row, views)
            if reason == "round_cover":
                # Faded red paint has lower saturation than the red bodywork
                # cue. Require several views and independently verified shape.
                warm = sum(v["red"] + v["pink"] > .08 for v in views)
                if warm > len(views) / 2:
                    row["appearance"] = {"color": "红色", "description": "红色圆形井盖"}
        elif cls == "tree":
            action, reason = _tree(row, views)
        elif cls in {"sign", "lamp_post"} and _correct_trunk(row, views, camera_k, rec):
            action, reason = "correct", "multi_view_tree_trunk"
        elif cls == "lamp_post":
            action, reason = "keep", "insufficient_trunk_consensus"
        elif cls == "cart":
            ground = sum(_ground(v) and v["spread_m"] < 0.1 for v in views)
            background = sum(
                max(v["scores"][key] for key in ("lamp", "tiles", "curb", "paint", "asphalt", "tree"))
                > v["scores"]["cart"] + 0.015
                for v in views
            )
            action, reason = (
                ("hold", "flat_or_background_cart")
                if max(ground, background) > len(views) / 2
                else ("keep", "cart")
            )
        else:
            action, reason = _vehicle(row, views, bikes, rec)
        records[tid] = dict(
            rec, action=action, reason=reason, target=row["class_name"], best_frame=row["best_frame"]
        )

    # The image crop may be positive solely because it includes a small
    # grate. A repeated metric width >2.5 m plus direct containment of a
    # much smaller validated instance identifies the context-only box.
    grates = [r for r in targets if records[r["track_id"]]["reason"] == "grate_views"]
    oversized = {
        r["track_id"]
        for r in grates
        if np.median([(v["box"][2] - v["box"][0]) * v["depth_m"] / camera_k[0, 0] for v in r["observations"]])
        > 2.5
    }
    grates = [r for r in grates if r["track_id"] not in oversized]
    result = []
    for row in rows:
        rec = records.get(row["track_id"])
        if rec is not None:
            very_wide = row["track_id"] in oversized
            if rec["original"] == "drain_grate" and (rec["action"] == "hold" or very_wide):
                parent, hits = _overlap_support(row, grates, wide=True, oversized=very_wide)
                if parent:
                    rec.update(
                        action="fragment",
                        reason="wide_context",
                        parent_id=parent["track_id"],
                        supported_frames=hits,
                    )
            if rec["action"] in {"hold", "part"}:
                rec["track"] = row
                continue
            row["category_review"] = {
                k: rec[k] for k in ("action", "reason", "parent_id", "supported_frames") if k in rec
            }
            if rec["original"] == "drain_grate":
                row["category_review"]["shape"] = "cover" if rec["reason"] == "round_cover" else "grate"
        result.append(row)
    return result, {
        "summary": dict(Counter(r["action"] for r in records.values())),
        "rows": list(records.values()),
    }
