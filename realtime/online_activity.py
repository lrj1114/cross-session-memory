"""Review short person tracks in parallel with localization and emit event revisions."""

from __future__ import annotations

import math
import re
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from queue import Full, Queue
from threading import Thread

import numpy as np
from activity.build_rich_events import call_vlm_json
from activity.common import rgb_path, workspace_path
from activity.human_events import human_event
from activity.object_quality import _iou, filter_human_event_boxes
from PIL import Image, ImageDraw

_PROMPT = (
    "以紫框内的真人为核心，结合其紧邻手边或身旁的物体，依据当前画面判断。只输出一个JSON对象。"
    "has_person 为是否看清真人的布尔值，倒影、雕塑、影子、停放的电动车和头盔不算人。"
    "判定骑行需看清骑车人及车身，判定滑板需看清脚下的滑板。不可只按姿势猜测。"
    "若清楚看见推着装有黑色垃圾袋的蓝色手推车，请描述为“保洁人员推蓝色垃圾推车”，不要误判为购物车或电动三轮车；"
    "同时检查人身后及脚边的带轮平板手推车。若推拉手推车，说明车身颜色、可见载物；"
    "仅当看见物资从车厢向外转移才说卸货，推车运送或停着的货车不能证明卸货；"
    "若清楚看见在草地/花坛持水管浇水、修剪植物或摆放盆花，请包含“园丁”或“园艺养护”。"
    "activity_tag 填实际看见的简短中文动作。summary_zh 用一句中文说明此人的姿态和动作。"
    "interacts_with_object 为是否看清主动接触或使用物品的布尔值。"
    "只有看清接触时 object_class 才填物品的英文类别。"
    "不猜测被遮挡的细节，不提框。各项不能确认时填 null。"
)
_MAX_GAP_S = 0.75
# A burst of simultaneous track closures can exceed one review interval.
# Keep the waiting crops bounded (at most 31.7 MiB of RGB at 1280 x 720).
_DEFAULT_PENDING = 12
_WALK = re.compile(r"(?:正在)?(?:步行|行走|走路|走动|走过|路过|经过|行进|走)(?:经过|通过|前行)?")
_CARRY = re.compile(r"(?:手|双手|左手|右手)?(?:提|拿|拎|持|携带)(?:着)?[^，。；、]{0,8}袋(?:子)?")


def _normalize_verdict(raw):
    """Use explicit evidence to match adjacent reviews, retaining the raw output per view."""
    if not isinstance(raw, dict) or raw.get("has_person") is not True:
        return None
    tag = raw.get("activity_tag")
    tag = tag.strip(" ，。") if isinstance(tag, str) else ""
    if tag.lower() in {
        "",
        "unknown",
        "none",
        "null",
        "n/a",
        "无",
        "人物",
        "人物活动",
        "有人",
        "简洁中文动作",
        "简短中文动作",
    } or re.search(r"无法|不清|不明|不确定|未知|待核|看不|疑似", tag):
        return None
    summary = raw.get("summary_zh")
    summary = summary.strip() if isinstance(summary, str) else ""
    if summary.rstrip("。") in {
        "仅描述可见的动作和接触证据",
        "用一句中文说明此人的姿态和动作",
        "null",
        "None",
    }:
        summary = ""
    obj = raw.get("object_class")
    obj = obj.strip().lower() if isinstance(obj, str) else ""
    if obj in {"", "none", "null", "unknown", "无", "未知"}:
        obj = None
    elif obj in {"handbag", "plastic_bag", "trash_bag", "garbage_bag", "袋", "袋子", "塑料袋", "垃圾袋"}:
        obj = "bag"
    interaction = raw.get("interacts_with_object")
    action = "步行" if _WALK.fullmatch(tag) else tag
    # Keep standing, picking up and putting down a bag distinct from carrying it.
    # Neither a nearby bag nor an ambiguous contact is positive evidence.
    carry = _CARRY.fullmatch(_WALK.sub("", tag))
    if obj in (None, "bag") and (
        carry or (action == "步行" and interaction is True and (obj == "bag" or _CARRY.search(summary)))
    ):
        action, obj = "提袋", "bag"
        if carry and "interacts_with_object" not in raw:
            interaction = True
    elif tag in {"站立", "站着", "原地站立"}:
        action = "站立"
    verdict = {
        **raw,
        "activity_tag": tag,
        "summary_zh": summary or tag,
        "object_class": obj,
        "interacts_with_object": interaction is True,
    }
    return (action, interaction is True, obj), verdict


@dataclass
class _Track:
    seen: float
    box: list
    source_id: object
    world_ray: np.ndarray

    def predicted_box(self, rotation, camera_k):
        """Remove camera rotation when matching. Evidence always uses the actual box."""
        u, v, z = camera_k @ (rotation.T @ self.world_ray)
        if z <= 0:
            return None
        x, y, right, bottom = self.box
        dx, dy = u / z - (x + right) / 2, v / z - (y + bottom) / 2
        return [x + dx, y + dy, right + dx, bottom + dy]


def _project(box, depth, pose, camera_k):
    """Use only the depth and localized pose associated with this detection."""
    x, y, right, bottom = box
    dx, dy = (right - x) // 4, (bottom - y) // 4
    if depth is not None:
        patch = depth[y + dy : bottom - dy, x + dx : right - dx]
        if patch.dtype == np.uint16:
            patch = patch.astype(float) / 1000
        valid = patch[np.isfinite(patch) & (patch > 0.5) & (patch < 15)]
        if valid.size >= 10:
            z = float(np.percentile(valid, 35))
            u = ((x + right) / 2 - camera_k[0, 2]) / camera_k[0, 0]
            v = ((y + bottom) / 2 - camera_k[1, 2]) / camera_k[1, 1]
            point = pose @ [u * z, v * z, z, 1.0]
            return point[:3].round(3).tolist(), "depth_backprojection"
    return pose[:3, 3].round(3).tolist(), "camera_pose_fallback"


@dataclass
class _Window:
    person_id: int
    start: int
    start_s: float
    end: int = 0
    end_s: float = 0
    count: int = 0
    score: float = -math.inf
    view: dict | None = None
    crop: np.ndarray | None = None

    def observe(self, frame, ts, person, rgb, depth, pose, camera_k):
        self.count += 1
        self.end, self.end_s = frame, ts
        x, y, right, bottom = person["bbox_xyxy"]
        h, w = rgb.shape[:2]
        width, height = right - x, bottom - y
        margin = min(x, y, w - right, h - bottom)
        score = person["confidence"] + 0.25 * min(1, 8 * width * height / (w * h))
        score -= 0.3 * max(0, 1 - margin / (0.05 * min(w, h)))
        if score <= self.score:
            return
        position, source = _project(person["bbox_xyxy"], depth, pose, camera_k)
        if source == "camera_pose_fallback":
            score -= 0.25
        if score <= self.score:
            return
        # Preserve wider context around the person so handcarts, cargo boxes, and tools are clearly visible.
        px, py = max(120, int(width * 0.9)), max(70, int(height * 0.45))
        crop = [max(0, x - px), max(0, y - py), min(w, right + px), min(h, bottom + py)]
        self.score = score
        self.crop = rgb[crop[1] : crop[3], crop[0] : crop[2]].copy()
        self.view = {
            "frame": frame,
            "timestamp": ts,
            "boxes": [person],
            "crop_xyxy": crop,
            "position": position,
            "position_source": source,
        }


class OnlineActivityWorker:
    """Single frame producer, bounded background reviewer, and one callback per upsert.

    Call submit for every localized live frame, including frames with no people.
    The callback runs on the review thread. Call flush outside database locks.
    Tests can inject review(image, prompt) to avoid running a local model.
    """

    def __init__(
        self,
        session_id,
        dataset,
        camera_k,
        on_event=None,
        *,
        enable_vlm=True,
        interval_s=2.5,
        max_pending=_DEFAULT_PENDING,
        review=None,
    ):
        if not math.isfinite(interval_s) or interval_s <= 0 or not isinstance(max_pending, int) or max_pending < 1:
            raise ValueError("Expected a positive window duration and queue size")
        self.session_id = session_id
        self.dataset = Path(dataset)
        self.camera_k = np.asarray(camera_k, dtype=float)
        self._inv_k = np.linalg.inv(self.camera_k)
        self.on_event = on_event
        self._review = review or (lambda image, prompt: call_vlm_json(image, prompt, timeout=12))
        self.interval_s = interval_s
        self._pending = Queue(maxsize=max_pending)
        self._recent_drops = deque(maxlen=32)
        self._windows = {}
        self._tracks = {}
        self._last_frame = -1
        self._last_ts = -math.inf
        self._next_id = 1
        self._latest = {}
        self._events = {}
        self.transfer_candidates = []
        self._closed = False
        self._error = None
        self._stats = {
            "enabled": enable_vlm,
            "queue_capacity": max_pending,
            "peak_pending_sampled": 0,
            "submitted": 0,
            "dropped": 0,
            "vlm_calls": 0,
            "failed": 0,
            "rejected": 0,
            "updates": 0,
            "events": 0,
        }
        self._thread = None
        if enable_vlm:
            self._thread = Thread(target=self._run, name="online-activity", daemon=True)
            self._thread.start()

    @property
    def stats(self):
        return {**self._stats, "pending": self._pending.qsize(), "recent_drops": list(self._recent_drops)}

    def _enqueue(self, tid, *, drain=False):
        window = self._windows.pop(tid, None)
        if window is None or window.count < 3 or window.end_s - window.start_s < 0.15:
            return
        try:
            self._pending.put(window, block=drain)
            self._stats["submitted"] += 1
            self._stats["peak_pending_sampled"] = max(self._stats["peak_pending_sampled"], self._pending.qsize())
        except Full:
            self._stats["dropped"] += 1
            self._recent_drops.append(
                {
                    "person_track_id": tid,
                    "frame_start": window.start,
                    "frame_end": window.end,
                    "frame_count": window.count,
                    "submit_frame": self._last_frame,
                }
            )

    def submit(self, frame_idx, timestamp, rgb, depth, pose, people):
        if self._closed:
            raise RuntimeError("Cannot submit frames after flush")
        if self._thread is None or pose is None:
            return
        pose = np.asarray(pose, dtype=float)
        frame, ts = int(frame_idx), float(timestamp)
        if (
            frame <= self._last_frame
            or ts < self._last_ts
            or not math.isfinite(ts)
            or pose.shape != (4, 4)
            or not np.isfinite(pose).all()
        ):
            return
        self._last_frame, self._last_ts = frame, ts
        for tid, track in list(self._tracks.items()):
            if ts - track.seen > _MAX_GAP_S:
                self._enqueue(tid)
                del self._tracks[tid]
            elif tid in self._windows and ts - self._windows[tid].start_s >= self.interval_s:
                self._enqueue(tid)

        # A detector ID, when supplied, must agree. Otherwise associate by unique
        # overlap between adjacent frames, never by action text or nearby objects.
        rotation = pose[:3, :3]
        available = {tid: track.predicted_box(rotation, self.camera_k) for tid, track in self._tracks.items()}
        h, w = rgb.shape[:2]
        for raw in filter_human_event_boxes(people):
            box = [round(float(q)) for q in raw["bbox_xyxy"]]
            if not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
                continue
            source_id = raw.get("track_id")
            matches = sorted(
                (
                    (_iou(box, predicted), t)
                    for t, predicted in available.items()
                    if predicted is not None and source_id == self._tracks[t].source_id
                ),
                reverse=True,
            )
            if (
                matches
                and matches[0][0] >= 0.22
                and (len(matches) == 1 or matches[0][0] - matches[1][0] > 0.1)
            ):
                tid = matches[0][1]
                del available[tid]
            else:
                tid = self._next_id
                self._next_id += 1
            center = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, 1.0]
            self._tracks[tid] = _Track(ts, box, source_id, rotation @ self._inv_k @ center)
            person = {"class_name": "person", "bbox_xyxy": box, "confidence": float(raw["confidence"])}
            window = self._windows.setdefault(tid, _Window(tid, frame, ts))
            window.observe(frame, ts, person, rgb, depth, pose, self.camera_k)

    def _run(self):
        while (window := self._pending.get()) is not None:
            if self._error is not None:
                continue
            try:
                self._process(window)
            except Exception as exc:  # noqa: BLE001 - re-raised after draining
                # A broken persistence callback must surface on flush. Continue
                # consuming queued jobs so the producer can always shut down.
                self._error = exc

    def _process(self, window):
        view = window.view
        image = Image.fromarray(window.crop)
        x, y = view["crop_xyxy"][:2]
        left, top, right, bottom = view["boxes"][0]["bbox_xyxy"]
        ImageDraw.Draw(image).rectangle(
            [left - x, top - y, right - x, bottom - y], outline=(147, 51, 234), width=2
        )
        self._stats["vlm_calls"] += 1
        try:
            raw = self._review(image, _PROMPT)
        except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as exc:
            self._stats["failed"] += 1
            self._stats["last_error"] = str(exc)[:200]
            self._latest.pop(window.person_id, None)
            return
        result = _normalize_verdict(raw)
        if result is None:
            self._stats["rejected"] += 1
            self._latest.pop(window.person_id, None)
            return
        if re.search(r"卸货|装卸|卸下|卸出|装车|从.{0,6}车.{0,5}(?:搬出|搬下|取出|抬下|抬出)",
                     result[1]["activity_tag"] + result[1]["summary_zh"]):
            # A window's best view is only one image. Route the evidence to the
            # temporal reviewer before a human activity can assert a transfer.
            self.transfer_candidates.append({**view, "person_id": window.person_id})
            self._stats["transfer_candidates"] = len(self.transfer_candidates)
            self._latest.pop(window.person_id, None)
            return
        view["evidence_path"] = workspace_path(rgb_path(self.dataset, view["frame"]))
        view["vlm"] = raw
        signature, verdict = result
        previous = self._latest.get(window.person_id)
        if (
            previous
            and signature == previous[0]
            and window.start_s - previous[1]["timestamp_end"] <= _MAX_GAP_S
        ):
            _, meta, score = previous
            meta["frame_count"] += window.count
        else:
            score = -math.inf
            meta = {
                "id": f"online-person:{window.start:06d}:{window.person_id}",
                "person_track_id": window.person_id,
                "frame_start": window.start,
                "timestamp": window.start_s,
                "frame_count": window.count,
                "human_count": 1,
                "max_people_in_ep": 1,
                "displacement_m": None,
                "evidence_views": [],
                "evidence_frames": [],
                "evidence_paths": [],
            }
        meta.update(
            frame_end=window.end,
            timestamp_end=window.end_s,
            duration_s=round(window.end_s - meta["timestamp"], 2),
        )
        meta["evidence_views"].append(view)
        meta["evidence_frames"].append(view["frame"])
        meta["evidence_paths"].append(view["evidence_path"])
        if window.score > score:
            score = window.score
            meta.update(
                frame=view["frame"],
                position=view["position"],
                position_source=view["position_source"],
                boxes=view["boxes"],
                max_conf=view["boxes"][0]["confidence"],
                vlm=verdict,
            )
        self._latest[window.person_id] = (signature, meta, score)
        event = human_event(self.session_id, meta, [])
        self._events[event["event_id"]] = event
        self._stats["events"] = len(self._events)
        self._stats["updates"] += 1
        if self.on_event is not None:
            self.on_event(deepcopy(event))

    def flush(self):
        """Finish pending windows and return the latest version of each activity."""
        if not self._closed and self._thread is not None:
            for tid in list(self._windows):
                self._enqueue(tid, drain=True)
            self._pending.put(None)
            self._thread.join()
        self._closed = True
        if self._error is not None:
            raise RuntimeError("Online activity processing failed") from self._error
        return list(self._events.values())
