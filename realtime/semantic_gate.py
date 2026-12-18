"""Visual checks for independent objects, before any persistent identity is allocated."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

# Competing hypotheses: a high detector score alone is not sufficient to add an object.
PROMPTS = {
    "display": "a white freestanding exhibition panel or a tall white poster stand",
    "plant": "a leafy green potted plant in a planter",
    "pillar": "an architectural structural pillar supporting a ceiling",
    "glass": "the frame of a revolving glass entrance door or storefront window",
    "strip": "a close up of decals and safety stripes on a glass entrance door",
    "letter": "one single large printed Chinese character or symbol on a sign",
    "plate": "a closeup of a Chinese license plate on a car",
    "body": "part of a vehicle, a car window, wheel, headlight or a door handle",
    "human": "a close-up of a pedestrian or their clothing and bags",
    "ground": "bare ground, pavement, floor tiles or road markings",
    "wall": "a patch of a blank wall or a piece of building facade",
    "sign": "an outdoor sign with a symbol or text on it",
    "temporary_sign": "a portable parking sign on a stand",
    "lamp_post": "a street lamp post",
    "drain_grate": "a drain grate or manhole cover",
    "car": "the whole of a parked automobile",
    "bus": "a full size passenger coach bus",
    "barrier": "a temporary construction fence",
    "traffic_cone": "a traffic cone or red and white bollard",
    "trash_can": "a waste bin or a trash can",
    "bicycle": "a pedal bicycle",
    "motorcycle": "a motorcycle or motor scooter",
    "cart": "a wheeled hand cart with a handle",
    "bench": "a park bench",
    "fire_cabinet": "a full red or silver metal fire extinguisher cabinet with a red fire safety sticker on its door",
    "electrical_box": "a metal electrical box",
    "tree": "an outdoor tree trunk",
}


class SemanticGate:
    def __init__(self, dataset, device):
        from memory_visual import Clip

        self.clip = Clip(device)
        self.dataset = Path(dataset)
        t = self.clip.torch
        with t.inference_mode():
            tokens = self.clip.tokenize(["a photograph of " + v for v in PROMPTS.values()])
            texts = self.clip.model.encode_text(tokens.to(device))
            self.texts = t.nn.functional.normalize(texts.float(), dim=-1).cpu().numpy()
        self.examples = None
        self.checks = {}
        self.recent = {}

    def remember(self, frame, bgr):
        self.recent[frame] = bgr
        if len(self.recent) > 18:
            self.recent.pop(next(iter(self.recent)))

    def features(self, image, box):
        from PIL import Image

        x, y, r, b = (int(v) for v in box)
        h, w = image.shape[:2]
        dx, dy = r - x, b - y
        for extra in [0, 0.38]:
            padx, pady = int(extra * dx), int(extra * dy)
            crop = image[max(y - pady, 0) : min(b + pady, h), max(x - padx, 0) : min(r + padx, w)]
            if not crop.size:
                raise ValueError("invalid semantic evidence box")
            yield self.clip.transform(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))

    def classify(self, batch):
        images = [c for image, box in batch for c in self.features(image, box)]
        scores = (self.clip.encode(images=images) @ self.texts.T).reshape(len(batch), 2, -1)
        return [dict(zip(PROMPTS, map(float, 0.68 * a + 0.32 * b))) for a, b in scores]

    def vectorize(self, batch):
        images = [c for image, box in batch for c in self.features(image, box)]
        v = self.clip.encode(images=images).reshape(len(batch), 2, -1)
        return 0.68 * v[:, 0] + 0.32 * v[:, 1]

    def load_calibration(self, path=None):
        self.examples = None
        path = path or Path(__file__).parent / "models/semantic_examples.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as examples:
                self.examples = {k: examples[k] for k in examples.files}

    def decide(self, vector, cls, box):
        scores = dict(zip(PROMPTS, map(float, vector @ self.texts.T)))
        label = max(scores, key=scores.get)
        meta = {"visual_top": label, "visual_score": round(scores[label], 4)}
        if self.examples is not None:
            similarities = self.examples["vectors"] @ (vector / max(np.linalg.norm(vector), 1e-6))
            group = self.examples["original"] == cls
            if group.any():
                best = int(np.where(group, similarities, -1).argmax())
                new = str(self.examples["corrected"][best])
                similarity = similarities[best]
                others = group & (self.examples["corrected"] != new)
                margin = similarity - max(similarities[others], default=0.0)
                if similarity >= 0.895 and margin >= 0.035:
                    meta.update(example_similarity=round(float(similarity), 4))
                    if new == "background":
                        return dict(meta, action="hold", reason="与人工标注的背景相似")
                    return dict(
                        meta,
                        action="accept" if new == cls else "correct",
                        target=new,
                        reason="与人工确认的同类证据一致" if new == cls else "依据已纠错的视觉样本改类",
                    )
        return dict(meta, **decide_patch(cls, box, scores))

    def inspect(self, paths):
        batch = []
        cache = dict(self.recent)
        for frame, box in paths:
            if frame not in cache:
                path = self.dataset / "rgb" / f"{frame:06d}.png"
                cache[frame] = cv2.imread(str(path))
                if cache[frame] is None:
                    raise OSError(path)
            batch.append((cache[frame], box))
        return self.vectorize(batch)

    def filter_live(self, candidates):
        pending = []
        for tr in candidates:
            seen = self.checks.get(tr.track_id, [])
            if seen and (
                len(seen) >= 3
                or tr.best_frame == seen[-1]["frame"]
                or len(tr.frames) < seen[-1]["support"] + 6
            ):
                continue
            pending.append(tr)
        if not pending:
            return []
        result = []
        for tr, vector in zip(pending, self.inspect([(t.best_frame, t.best_box) for t in pending])):
            verdict = self.decide(vector, tr.cls, tr.best_box)
            if tr.cls == "sign" and any(o.get("possible_fire_label") for o in tr.observations):
                verdict.update(action="defer_category", reason="红色标贴待消防柜投影复核")
            elif verdict["action"] == "accept":
                reason = _defer_live(tr, verdict["visual_top"])
                if reason:
                    verdict.update(action="defer_category", reason=reason)
            verdict.update(frame=tr.best_frame, box=tr.best_box, support=len(tr.frames), detected=tr.cls)
            self.checks.setdefault(tr.track_id, []).append(verdict)
            if verdict["action"] in {"accept", "correct"}:
                result.append(tr)
        return result


def _defer_live(track, visual_top):
    """A conflicted first crop stays available to the multi-view post-pass."""
    if track.cls == "sign" and visual_top in {"motorcycle", "bicycle", "fire_cabinet"}:
        return "车辆或消防设施与牌面竞争，等待多帧复核"
    if track.cls == "drain_grate":
        heights = [v["camera_relative_height_m"] for v in track.observations if "camera_relative_height_m" in v]
        if heights and (np.median(heights) > -.5 or track.dimensions[2] > .35):
            return "格栅缺少水平地面支持，等待深度复核"
        boxes = [v["box"] for v in track.observations if "box" in v]
        if boxes and np.median([(r-x)/max(1,b-y) for x,y,r,b in boxes]) > 5:
            return "窄长地面条带，等待正射复核"
        if visual_top in {"ground", "wall", "tree", "glass", "body", "lamp_post", "plate", "barrier"}:
            return "地面纹理、构件与格栅竞争，等待正射复核"
    return None


def decide_patch(cls, box, scores):
    """Strong negative evidence holds a proposal. A weak CLIP vote cannot relabel it."""
    w, h = box[2] - box[0], box[3] - box[1]

    def part(parent, label):
        return {"action": "part", "part_of_class": parent, "part_label": label, "reason": label}

    def hold(reason):
        return {"action": "hold", "reason": reason}

    top = max(scores, key=scores.get)
    gap = scores[top] - scores.get(cls, scores[top])
    if top == "human" and gap > 0.014:
        return hold("行人或随身物品")
    if cls in {
        "sign",
        "temporary_sign",
        "pillar",
        "trash_can",
        "lamp_post",
        "barrier",
        "traffic_cone",
        "bicycle",
        "motorcycle",
        "cart",
    }:
        if top == "ground" and gap > 0.014:
            return hold("地面或路面纹理")
        if (
            cls == "trash_can"
            and scores["letter"] > 0.264
            and scores["letter"] - scores["trash_can"] > 0.028
            and max(w, h) < 130
        ):
            return part("sign", "牌面文字")
        if cls in {"sign", "temporary_sign"}:
            if max(scores["strip"], scores["glass"]) - max(
                scores["sign"], scores["temporary_sign"]
            ) > 0.012 and (top in {"strip", "glass"} or h > 3.3 * w):
                return part("door", "玻璃或门框局部")
            if cls == "sign" and h > 3.5 * w and top in {"wall", "letter", "plate"} and gap > 0.02:
                return hold("窄边框，缺少独立牌面")
            if (
                top in {"body", "plate"}
                and gap > 0.025
                and max(scores["sign"], scores["temporary_sign"]) < scores[top] - 0.015
            ):
                if scores["body"] > scores["sign"] + 0.012 or (
                    scores["car"] > scores["sign"] + 0.01 and scores["plate"] > 0.30
                ):
                    return part("car", "车体局部")
                return hold("疑似局部，缺少完整标牌证据")
        if top == "wall" and gap > 0.025 and cls != "pillar":
            return hold("单一表面或背景")
        if (
            max(w, h) < 62
            and min(w, h) < 44
            and gap > 0.02
            and top not in {"temporary_sign", "sign", "traffic_cone"}
        ):
            return hold("小框缺乏可辨认主体")
    if (
        cls == "car"
        and w < 240
        and h < 96
        and w >= 1.8 * h
        and scores["plate"] > 0.285
        and scores["plate"] - scores["car"] > 0.042
    ):
        return part("car", "车牌局部")
    return {"action": "accept", "target": cls, "reason": "保留检测类别"}


def calibrate(run, dataset, reviews, out, device):
    """Fit a small prototype set from explicit user corrections and confirmed crops."""
    import hashlib
    import sqlite3

    raw = (run / "tracks.json").read_bytes()
    prefix = hashlib.sha256(raw).hexdigest()[:16]
    tracks = {f"{prefix}:{t['track_id']}": t for t in json.loads(raw)}
    gate = SemanticGate(dataset, device)
    choices = []
    with sqlite3.connect(reviews.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for key, status, kind, note, correction in db.execute(
            "SELECT id,status,error_type,note,correction FROM v4_reviews WHERE kind='track' ORDER BY id"
        ):
            if key not in tracks:
                continue
            t = tracks[key]
            label = t["class_name"] if status == "correct" else None
            if status == "error" and kind == "wrong_name":
                for word, value in {"展示牌": "sign", "绿植": "potted_plant", "地面": "background"}.items():
                    if word in (correction or note):
                        label = value
                if correction.strip() in PROMPTS:
                    label = correction.strip()
            if label:
                choices.append((key, t, label))
    if not choices:
        raise ValueError("No matching examples with explicit classes")
    vectors = np.vstack(
        [
            gate.inspect([(t["best_frame"], t["best_box"]) for _, t, _ in choices[i : i + 24]])
            for i in range(0, len(choices), 24)
        ]
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(1e-6)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        vectors=vectors,
        source=[k for k, _, _ in choices],
        original=[t["class_name"] for _, t, _ in choices],
        corrected=[l for _, _, l in choices],
    )
    print("calibration", len(choices), [k for k, _, _ in choices])


def separate_window_visits(rows):
    """Keep an apparent sign seen through glass separate from its unobstructed revisit.

    A depth measurement beyond a vehicle is not proof of ownership. Quarantine
    only a short, repeatedly occluded visit and retain the later clean track.
    """
    from collections import defaultdict

    from instance_fusion import _area, _overlap, _rebuild

    vehicles = defaultdict(list)
    removed = []
    for t in rows:
        if t["class_name"] in {"car", "bus"}:
            for o in t["observations"]:
                vehicles[o["frame_idx"]].append(o["box"])
    cleaned = []
    for t in rows:
        obs = t["observations"]
        if t["class_name"] not in {"sign", "temporary_sign"} or len(obs) < 8:
            cleaned.append(t)
            continue
        visits = [[]]
        for o in obs:
            if visits[-1] and o["frame_idx"] - visits[-1][-1]["frame_idx"] > 50:
                visits.append([])
            visits[-1].append(o)
        kept = []
        suspects = []
        for visit in visits:
            votes = 0
            for o in visit:
                box = o["box"]
                area = max(_area(box), 1.0)
                if any(
                    area <= 0.18 * _area(v) and _overlap(box, v) >= 0.65 * area
                    for v in vehicles[o["frame_idx"]]
                ):
                    votes += 1
            if votes >= 3 and votes >= 0.5 * len(visit) and not any(o.get("possible_fire_label") for o in visit):
                suspects.extend(visit)
            else:
                kept.extend(visit)
        if suspects and len(kept) >= 8:
            cleaned.append(_rebuild(t, [dict(o, source_track_id=t["track_id"]) for o in kept]))
            removed.append(
                {
                    "track_id": t["track_id"],
                    "reason": "跨次观测中车窗遮挡，另存原框",
                    "observations": suspects,
                }
            )
        else:
            cleaned.append(t)
    return cleaned, removed


def prepare_fusion(tracks, input_dir, dataset, *, review_deferred=False):
    """Validate final evidence again, retaining unresolved proposals outside the ledger."""
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    import torch

    from perception_tracker import class_mobility

    gate = SemanticGate(dataset, "cuda:0" if torch.cuda.is_available() else "cpu")
    gate.load_calibration()
    rows = list(tracks)
    held_ids = set()
    for row in json.loads((input_dir / "tentative_tracks.json").read_text()):
        if (row.get("semantic") or row.get("geometry_hold")) and row.get("motion_state", "static") in {"static", "parked"}:
            rows.append(row)
            deferred = review_deferred and any(v.get("action") == "defer_category" for v in row.get("semantic") or [])
            if row.get("semantic") and not row.get("geometry_hold") and not deferred:
                held_ids.add(row["track_id"])
    rows, window_views = separate_window_visits(rows)
    samples = []
    votes = {row["track_id"]: [] for row in rows}
    for row in rows:
        cls = row.get("original_class_name") or row["class_name"]
        if cls not in {
            "sign",
            "temporary_sign",
            "pillar",
            "trash_can",
            "lamp_post",
            "barrier",
            "traffic_cone",
            "bicycle",
            "motorcycle",
            "cart",
            "car",
        }:
            continue
        choices = [(row["best_frame"], row["best_box"])]
        for o in sorted(row["observations"], key=lambda x: -x["quality"]):
            if (
                o["occlusion"] > 0.18
                or o["motion_ratio"] > 0.25
                or any(abs(f - o["frame_idx"]) < 5 for f, _ in choices)
            ):
                continue
            choices.append((o["frame_idx"], o["box"]))
            if len(choices) >= 3:
                break
        samples.extend((f, b, cls, row["track_id"]) for f, b in choices)

    def load(item):
        f, box, _, _ = item
        image = cv2.imread(str(dataset / "rgb" / f"{f:06d}.png"))
        if image is None:
            raise OSError(f"missing frame {f}")
        x, y, r, b = box
        hue, sat, value = cv2.split(cv2.cvtColor(image[y:b, x:r], cv2.COLOR_BGR2HSV))
        green = ((hue > 29) & (hue < 76) & (sat > 69) & (value > 35)).mean()
        return list(gate.features(image, box)), round(float(green), 4)

    with ThreadPoolExecutor(4) as workers:
        for i in range(0, len(samples), 40):
            batch = samples[i : i + 40]
            views = list(workers.map(load, batch))
            tensors = [t for pair, _ in views for t in pair]
            v = gate.clip.encode(images=tensors).reshape(len(batch), 2, -1)
            for (frame, box, cls, tid), vector, (_, green) in zip(
                batch, 0.68 * v[:, 0] + 0.32 * v[:, 1], views
            ):
                votes[tid].append(dict(frame=frame, box=box, green=green, **gate.decide(vector, cls, box)))
    result = []
    log = []
    for row in rows:
        tid = row["track_id"]
        checks = votes[tid]
        best = checks[0] if checks else {}
        neg = [v for v in checks if v["action"] in ("part", "hold")]
        calibrated = [v for v in checks if "example_similarity" in v]
        category = row["class_name"]
        reason = "保留跨帧主体"
        disposition = "keep"
        if calibrated:
            vote = max(calibrated, key=lambda v: v["example_similarity"])
            if vote["action"] == "hold":
                disposition = "hold"
                reason = vote["reason"]
            elif vote["action"] == "correct":
                row["class_name"] = vote["target"]
                row["mobility"] = class_mobility(row["class_name"])
                reason = vote["reason"]
                row["class_correction"] = "visual_example"
                disposition = "correct"
        elif neg and (len(neg) * 2 > len(checks) or (best in neg and tid in held_ids)):
            vote = next((v for v in neg if v["action"] == "part"), neg[0])
            disposition = vote["action"]
            reason = vote["reason"]
            if disposition == "part":
                row.update(part_of_class=vote["part_of_class"], part_label=vote["part_label"])
        elif tid in held_ids:
            disposition = "hold"
            reason = "在线证据有疑点，缺少可靠独立主体"
        elif category in {"sign", "pillar", "temporary_sign", "lamp_post", "trash_can", "barrier"} and checks:
            # Do not promote edge fragments, tiny unreadable textures or multiple votes for glass markings.
            w = row["best_box"][2] - row["best_box"][0]
            h = row["best_box"][3] - row["best_box"][1]
            distinct = Counter(v["visual_top"] for v in checks)
            glass = distinct["glass"] + distinct["strip"]
            if (
                category == "pillar"
                and glass >= 2
                and sum(c["green"] > 0.20 for c in checks) >= 2
                and row["dimensions_m"][2] < 1.9
            ):
                disposition = "correct"
                row.update(class_name="potted_plant", class_correction="greenery_context", mobility=class_mobility("potted_plant"))
                reason = "多帧绿植外观，缺少建筑立柱主体支持"
            elif (
                category == "temporary_sign"
                and row["num_obs"] < 8
                and row["max_conf"] < 0.45
                and not distinct["temporary_sign"]
            ):
                disposition = "hold"
                reason = "短轨迹缺少持续独立牌面支持"
            elif (
                category == "barrier"
                and h < 32
                and w > 2 * h
                and row["dimensions_m"][2] < 0.25
                and not distinct["barrier"]
            ):
                disposition = "hold"
                reason = "低矮条形地面纹理，缺少围挡主体"
            elif category in {"pillar", "sign"} and (
                glass >= max(2, len(checks) * 0.66)
                or (category == "sign" and glass and distinct["letter"] + glass == len(checks))
                or (category == "sign" and glass and min(w, h) < 40 and distinct["plate"])
            ):
                disposition = "part"
                reason = "多视角指向玻璃门部件"
                row.update(part_of_class="door", part_label="门面局部")
            elif category == "sign" and h > 5 * w and not (distinct["sign"] or distinct["temporary_sign"]):
                disposition = "hold"
                reason = "细长门边框，缺少完整标牌证据"
            elif category == "sign" and distinct["glass"] + distinct["strip"] >= max(1, len(checks) * 0.66):
                disposition = "part"
                reason = "多视角指向玻璃门部件"
                row.update(part_of_class="door", part_label="门面局部")
            elif (
                category == "sign"
                and (row["best_truncated"] or (min(w, h) < 38 and max(w, h) < 110))
                and not any(v["visual_top"] in {"sign", "temporary_sign"} for v in checks)
            ):
                disposition = "hold"
                reason = "边缘或小目标缺乏完整标牌证据"
        if (review_deferred and category == "sign" and disposition in {"hold", "part"}
                and any(o.get("possible_fire_label") for o in row["observations"])):
            # A rejected sign is eligible for a cabinet claim only. If that
            # fails, the category review must still withhold the sign.
            row["pending_asset_review"] = True
            row.pop("part_of_class", None)
            row.pop("part_label", None)
            disposition, reason = "defer_category", "保留红色标贴用于安全设施复核"
        if disposition == "keep" and best in neg:
            # The primary frame was ambiguous but other frames show a clear subject.
            clear = next((v for v in checks if v["action"] == "accept"), None)
            if clear:
                alt = next(o for o in row["observations"] if o["frame_idx"] == clear["frame"])
                row.update(
                    best_box=alt["box"],
                    best_frame=alt["frame_idx"],
                    best_score=alt["quality"],
                    best_truncated=alt["truncated"],
                )
                reason = "改用无遮挡的主体证据"
        record = {
            "track_id": tid,
            "action": disposition,
            "reason": reason,
            "views": checks,
            "original": category,
            "target": row["class_name"],
        }
        log.append(record)
        if disposition != "hold":
            row["semantic_review"] = record
            result.append(row)
    return result, {
        "counts": dict(Counter(r["action"] for r in log)),
        "window_views": window_views,
        "rows": log,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    for name in ("run", "dataset", "reviews", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    calibrate(**vars(parser.parse_args()))
