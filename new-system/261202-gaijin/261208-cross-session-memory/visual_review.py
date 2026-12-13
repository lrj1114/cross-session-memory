"""Use the existing GroundingDINO, Qwen2.5-VL and RGB-D visibility gates."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import sys
import threading
import time

from PIL import Image, ImageDraw
import numpy as np

from memory_inputs import HERE, PROJECT, path_ref, xy

sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE / "reused_modules"))


@dataclass(frozen=True)
class View:
    dataset: object
    frame: int
    box: list | None = None
    anchor_uv: tuple | None = None

    def record(self):
        return {"session_id": self.dataset.session_id, "frame": int(self.frame),
                "path": path_ref(self.dataset.rgb(self.frame)), "box": self.box,
                "anchor_uv": self.anchor_uv}

    @property
    def image(self):
        return rgb(str(self.dataset.rgb(self.frame)))


@lru_cache(maxsize=48)
def rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


class Reviewer:
    def __init__(self, datasets, cache, device, vlm_url=None, hints=None):
        self.datasets = datasets
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.vlm_url = vlm_url
        self.hints = hints or {}
        self.detector = None
        self.stats = {"detector_calls": 0, "vlm_calls": 0, "cache_hits": 0}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=3)
        from build_cross_session_changes import call_vlm, GDINO_PROMPTS, project_det_to_world
        from change_visibility import clear_location_frames
        self.call_vlm = call_vlm
        self.prompts = GDINO_PROMPTS
        self.depth_project = project_det_to_world
        self.clear_frames = clear_location_frames
        if vlm_url:
            call_vlm.__globals__["VLM_URL"] = vlm_url

    def close(self):
        self.pool.shutdown(wait=True)

    @lru_cache(maxsize=700)
    def detections(self, session_id, frame, cls):
        dataset = self.datasets[session_id]
        prompt, threshold = self.prompts.get(cls, ({
            "sign": "sign. signboard. traffic sign. sign plate. notice board.",
            "electrical_box": "electrical cabinet. electrical box. metal utility box.",
            "motorcycle": "motorcycle. motorbike. electric scooter.",
            "shelf": "shelf. shelving unit. storage rack.",
            "furniture": "chair. outdoor bench. table. cabinet.",
            "tree": "tree trunk. tree.",
            "building": "building. doorway. facade.",
            "railing": "railing. fence. guardrail.",
            "lamp_post": "streetlight. light pole. lamp post.",
            "drain_grate": "manhole cover. floor grate. drain cover.",
            "pillar": "pillar. column. bollard.",
            "door": "door. entrance door.",
        }.get(cls, "object."), 0.29))
        if self.detector is None:
            from build_cross_session_changes import GDINODetector
            self.detector = GDINODetector(PROJECT / "daaam-runtime/models/grounding-dino-tiny", self.device)
        self.stats["detector_calls"] += 1
        return tuple(self.detector.detect(rgb(str(dataset.rgb(frame))), prompt, thresh=threshold))

    def anchor_view(self, item, include_source=True):
        dataset = self.datasets[item.session_id]
        hint = self.hints.get(item.key, {}).get("present")
        if hint:
            return View(dataset, hint["frame"], hint["box"])
        if include_source and item.box and item.box_frame is not None:
            return View(dataset, item.box_frame, item.box)
        u, v, z = dataset.project(item.p)
        window = item.frames
        if not window:
            return None
        candidates = [
            i for i in window if 1.7 <= z[i] <= 16 and
            -0.03 * dataset.width < u[i] < 1.03 * dataset.width and
            0.02 * dataset.height < v[i] < 0.98 * dataset.height
        ]
        candidates.sort(key=lambda i: (
            abs(z[i] - 5.5) / 9 + abs(u[i] / dataset.width - .5) + abs(v[i] / dataset.height - .5) / 2
        ))
        n = 0
        tried = []
        for index in candidates:
            if any(abs(index - k) < 8 for k in tried):
                continue
            tried.append(index)
            detection = self.location_detection(dataset, index, item, present=True)
            if detection:
                return View(dataset, index, detection["box"])
            n += 1
            if n == 3:
                break
        if candidates:
            return View(dataset, candidates[0])
        return View(dataset, window[len(window) // 2])

    def location_detection(self, dataset, frame, item, present=False):
        u, v, z = dataset.project(item.p)
        radius_px = max(24, dataset.k[0, 0] * (0.95 if present else 0.65) / max(2, z[frame]))
        found = []
        for det in self.detections(dataset.session_id, frame, item.cls):
            x0, y0, x1, y1 = det["box"]
            du = max(x0 - u[frame], 0, u[frame] - x1)
            dv = max(y0 - v[frame], 0, v[frame] - y1)
            if np.hypot(du, dv) > radius_px:
                continue
            p = self.depth_project(dataset.root, frame, det["box"], dataset.k, dataset.poses[frame])
            dist = xy(p, item.p) if p is not None else None
            if not present and dist is None:
                continue
            if dist is not None and dist > (3.0 if present else 2.0):
                continue
            if dist is None and not (x0 <= u[frame] <= x1 and y0 <= v[frame] <= y1):
                continue
            box_center = np.hypot(u[frame] - (x0 + x1) / 2, v[frame] - (y0 + y1) / 2)
            found.append((float(box_center / radius_px + 0.4 * (dist or 0.7)),
                          {**det, "distance_xy_m": dist}))
        return min(found, key=lambda row: row[0])[1] if found else None

    def nearby_views(self, item, dataset, present):
        u, v, z = dataset.project(item.p)
        old, i = present.dataset, present.frame
        same_direction = dataset.directions @ old.directions[i] > 0.78
        delta = np.linalg.norm(dataset.origins[:, :2] - old.origins[i, :2], axis=1)
        z_prior = old.project(item.p)[2][i]
        ok = same_direction & (delta < 5) & (z >= 2) & (z < 14.5)
        ok &= (u > .08 * dataset.width) & (u < .92 * dataset.width)
        ok &= (v > .08 * dataset.height) & (v < .92 * dataset.height)
        score = delta + .2 * abs(z - z_prior) + abs(u / dataset.width - .5)
        indices = sorted(np.flatnonzero(ok), key=score.__getitem__)
        view_hints = self.hints.get(item.key, {}).get("absence_candidates", {}).get(dataset.session_id, [])
        seeds = list(dict.fromkeys(view_hints))
        for fi in indices:
            if all(abs(fi - other) > 22 for other in seeds):
                seeds.append(int(fi))
            if len(seeds) >= 6:
                break
        clear = []
        for index in seeds:
            for j in self.clear_frames(dataset.root, index, item.p, dataset.poses, dataset.k):
                if not ok[j] or (
                    view_hints and j != index and min(abs(j - f) for f in view_hints) > 20
                ):
                    continue
                if any(np.linalg.norm(dataset.origins[j] - dataset.origins[k]) < .3 for k in clear):
                    continue
                clear.append(j)
            if len(clear) >= 2:
                break
        matched = [View(dataset, j, anchor_uv=(float(u[j]), float(v[j]))) for j in clear[:2]]
        if matched or not indices:
            return matched, ("no_clear_depth_window" if not matched else None), []
        backup = [View(dataset, indices[0], anchor_uv=(float(u[indices[0]]), float(v[indices[0]])))]
        return [], "occluded_or_invalid_depth", backup

    def ask(self, views, prompt, output):
        montage = make_montage(views)
        encoded = montage.tobytes()
        key = hashlib.sha256(encoded + prompt.encode()).hexdigest()
        path = self.cache / f"{key}.json"
        if path.exists():
            with self.lock:
                self.stats["cache_hits"] += 1
            response = json.loads(path.read_text())
        else:
            with self.lock:
                self.stats["vlm_calls"] += 1
            for attempt in range(3):
                try:
                    response = self.call_vlm(montage, prompt)
                    break
                except (OSError, ValueError, KeyError) as exc:
                    if attempt == 2:
                        raise RuntimeError(f"Qwen review failed for {[v.record() for v in views]}") from exc
                    time.sleep(0.5 * (attempt + 1))
            path.write_text(json.dumps(response, ensure_ascii=False, indent=2))
        return {**output, "vlm": response, "views": [v.record() for v in views], "review_cache": path_ref(path)}

    def identity(self, old, current, criteria):
        v1, v2 = self.anchor_view(old), self.anchor_view(current)
        output = {"kind": "identity", "comparison": criteria, "views": [v.record() for v in (v1, v2) if v]}
        if not v1 or not v2 or not v1.box or not v2.box:
            return ready({**output, "verdict": "pending_identity", "reason": "target_box_missing"})
        prompt = (
            f"这是同一园区两期的原始照片和各自局部裁剪。目标类别是{current.label}。"
            "左边旧，右边新。目标由橙框标出。按画面真实证据判断，不用位置近或同类别推定是同一件。"
            "只有稳定外观细节一致时才判同一件。用目标颜色、款式、标志、划痕或形状比较，注意灯光视角。"
            "只有能用路沿、车位线、标牌、固定背景定位到同一个具体位置，才填 same_slot=true。"
            "如果是相邻位置、框错、看不清或只同类但无法确认，判 uncertain。"
            '输出JSON {"box_is_target": true或false, "same_slot": true或false, '
            '"identity": "same"或"different"或"uncertain", "confidence": "high"或"medium"或"low", '
            '"summary_zh": "一条中文观察"}。'
        )

        def infer():
            result = self.ask([v1, v2], prompt, output)
            v = result["vlm"]
            verdict = "pending_identity"
            if v.get("box_is_target") is True:
                if v.get("identity") == "same" and v.get("confidence") in {"high", "medium"}:
                    verdict = "same"
                if v.get("identity") == "different" and v.get("confidence") == "high" and v.get("same_slot") is True:
                    verdict = "replaced"
            return {**result, "verdict": verdict}

        return self.pool.submit(infer)

    def absence(self, item, absent_dataset, action):
        known = self.anchor_view(item)
        output = {"kind": action, "views": [known.record()] if known else []}
        if not known or not known.box:
            return ready({**output, "verdict": "insufficient", "reason": "target_box_missing"})
        views, reason, backup = self.nearby_views(item, absent_dataset, known)
        if len(views) < (1 if action == "appeared" else 2):
            return ready({**output, "views": output["views"] + [v.record() for v in (*views, *backup)],
                          "verdict": "insufficient", "reason": reason or "fewer_than_two_clear_views"})
        measured = [v.record() for v in (known, *views)]
        for view in views:
            hit = self.location_detection(view.dataset, view.frame, item)
            if hit:
                return ready({**output, "views": measured, "verdict": "not_empty",
                              "reason": "same_class_detected_at_location",
                              "redetection": {**view.record(), **hit}})
        if action == "appeared":
            prompt = (
                f"图A橙框是本期的{item.label}。其他图是上一期，青色十字标出近似主坐标位置。"
                "用道路边线、长椅、固定建筑和物体底座核对目标所在位置。"
                "附近同类物体只有在其底座占据这个具体位置时才算已存在；不同外观也需明确区分。"
                "只输出 JSON。字段 box_is_target 表示本期框出指定的目标，same_place 表示能使用固定参照物对应同一个位置，"
                "position_clear 表示每张历史照片均清楚拍到了该位置，empty 表示每张历史照片均证实同一点没有物体。"
                "这四个字段填写布尔值；看不清或位置不确定填 false。confidence 取 high、medium、low。"
                "summary_zh 写出本期物体的外观、你用来定位的固定参照物、历史照片该位置实际看到了什么。"
            )
            def infer_appearance():
                result = self.ask([known, *views], prompt, output)
                verdict = result["vlm"]
                clear = all(verdict.get(k) is True for k in ("box_is_target", "same_place", "position_clear", "empty"))
                if clear and len(views) == 2 and verdict.get("confidence") == "high":
                    return {**result, "verdict": "appeared"}
                plausible = clear or (
                    verdict.get("box_is_target") is True and verdict.get("same_place") is True and
                    verdict.get("position_clear") is True and verdict.get("confidence") in {"high", "medium"}
                )
                return {**result, "verdict": "review_appeared" if plausible else "insufficient",
                        "reason": ("one_clear_view" if len(views) == 1 else
                                   "vlm_prior_target_without_redetection" if plausible and not clear else
                                   "vlm_could_not_confirm_empty")}
            return self.pool.submit(infer_appearance)
        prompt = (
            f"图 A 有橙框，标出了要核查的{item.label}。B、C 是另一巡检期在附近拍摄的两张照片，"
            "青色十字是估计的位置，可能受约一米配准误差而偏移。看固定参照物，必须能在 B 和 C 里定位到 A 的具体位置。"
            "判断该位置在 B、C 中是否清楚地空出。前车、行人、树木、墙等遮挡、同类物体仍在该位置或位置无法确定时，"
            "不要填 empty=true。位置边缘和背景中的其他同类物体应区分。"
            '输出JSON {"box_is_target": true或false, "same_place": true或false, '
            '"both_views_clear": true或false, "empty": true或false, "confidence": "high"或"medium"或"low", '
            '"summary_zh": "描述目标、固定参照物和该位置在B、C的实际情况"}。'
        )

        def infer():
            result = self.ask([known, *views], prompt, output)
            v = result["vlm"]
            ok = all(v.get(key) is True for key in ("box_is_target", "same_place", "both_views_clear", "empty"))
            verdict = action if ok and v.get("confidence") == "high" else "insufficient"
            return {**result, "verdict": verdict, "reason": None if verdict == action else "vlm_could_not_confirm_empty"}

        return self.pool.submit(infer)

    def group(self, old, new):
        views = []
        output = {"kind": "group", "counts": [len(old.group), len(new.group)]}
        for group in (old, new):
            dataset = self.datasets[group.session_id]
            candidates = sorted(group.group, key=lambda member: np.median(member.frames))
            members = [candidates[i] for i in sorted({0, len(candidates) // 2, len(candidates) - 1})]
            found = [self.anchor_view(member) for member in members]
            available = [v for v in found if v]
            # For singleton or small groups, use adjacent native observations as distinct viewpoints.
            for frame in (group.frames[0], group.frames[len(group.frames) // 2], group.frames[-1]):
                if len(available) >= 3:
                    break
                if all(abs(frame - v.frame) >= 7 for v in available):
                    available.append(View(dataset, frame))
            views.extend(sorted(available, key=lambda v: v.frame))
        output["views"] = [v.record() for v in views]
        if sum(view.dataset.session_id == old.session_id for view in views) < 2 or sum(
            view.dataset.session_id == new.session_id for view in views
        ) < 2:
            return ready({**output, "verdict": "group_unresolved", "reason": "fewer_than_two_views_in_one_session"})
        prompt = (
            f"照片按编号和日期来自同一园区两次巡检，核查的是附近成组的{new.label}。"
            "每期有多个视角。相机角度和可见数量可能不同，微调、被挡、只拍了一部分不算组搬走／更换。"
            "只有确认是同一区域并且整组换成外观明显不同的物品，才判 replaced。"
            '输出JSON {"same_place": true或false, "group": "same"或"replaced"或"uncertain", '
            '"confidence": "high"或"medium"或"low", "summary_zh": "一句中文观察"}。'
        )

        def infer():
            result = self.ask(views, prompt, output)
            v = result["vlm"]
            verdict = "group_unresolved"
            if v.get("same_place") is True and v.get("confidence") in ("medium", "high") and v.get("group") == "same":
                verdict = "group_same"
            if v.get("same_place") is True and v.get("confidence") == "high" and v.get("group") == "replaced":
                verdict = "replaced"
            return {**result, "verdict": verdict}

        return self.pool.submit(infer)


def ready(value):
    from concurrent.futures import Future
    result = Future()
    result.set_result(value)
    return result


def make_montage(views):
    # The model sees both scene geometry and the crop. The audit keeps links to original frames.
    cols = min(3, len(views))
    rows = (len(views) + cols - 1) // cols
    width, height = 440, (385 if len(views) <= 3 else 264)
    montage = Image.new("RGB", (cols * width, rows * height), "#152731")
    for idx, view in enumerate(views):
        im = view.image
        panel = im.copy()
        draw = ImageDraw.Draw(panel)
        if view.box:
            draw.rectangle(view.box, outline="#ff6d26", width=6)
        if view.anchor_uv:
            x, y = view.anchor_uv
            draw.line((x - 19, y, x + 19, y), fill="#00e7db", width=5)
            draw.line((x, y - 19, x, y + 19), fill="#00e7db", width=5)
        x, y = idx % cols * width, idx // cols * height
        scene_h = round(im.height * width / im.width)
        montage.paste(panel.resize((width, scene_h)), (x, y + 16))
        ImageDraw.Draw(montage).text((x + 6, y + 1), f"{chr(65 + idx)}  {view.dataset.session_id[:8]}   frame {view.frame}", fill="white")
        if view.box and len(views) <= 3:
            x0, y0, x1, y1 = view.box
            b, h = max(12, (x1 - x0) // 9), max(12, (y1 - y0) // 9)
            crop = im.crop((max(0, x0-b), max(0, y0-h), min(im.width, x1+b), min(im.height, y1+h)))
            crop.thumbnail((width, height - scene_h - 18))
            montage.paste(crop, (x + (width - crop.width) // 2, y + scene_h + 18))
    return montage
