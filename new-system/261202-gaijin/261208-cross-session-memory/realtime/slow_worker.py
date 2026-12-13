#!/usr/bin/env python3
"""Step 4: Asynchronous slow worker for VLM blind review, Chinese archiving, and Tier-2 alerts.

Runs in a background thread consuming change candidates without blocking the 10 FPS main loop.
Uses local Qwen2.5-VL-7B on 127.0.0.1:8799 to:
  1. Verify suspected appeared / replaced / departed candidates with side-by-side imagery
  2. Generate Chinese semantic description (desc_zh) for newly confirmed entities
  3. Emit Tier-2 confirmed anomaly alerts & commit into the isolated run SQLite
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
import queue
import re
import sqlite3
import threading
import time
from urllib.request import Request, urlopen

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PROJECT = BASE.parents[2]


def _draw_box_or_point(img: np.ndarray, box=None, uv=None, color=(0, 255, 0), label: str = "") -> np.ndarray:
    out = img.copy()
    if box and len(box) == 4:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        if label:
            cv2.putText(out, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    elif uv and len(uv) == 2:
        u, v = int(round(uv[0])), int(round(uv[1]))
        cv2.circle(out, (u, v), 22, color, 3)
        cv2.drawMarker(out, (u, v), color, cv2.MARKER_CROSS, 28, 2)
        if label:
            cv2.putText(out, label, (max(10, u - 40), max(24, v - 28)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return out


def make_comparison_image(cand: dict, out_path: Path) -> Path | None:
    """Create a 1280x360 side-by-side JPEG: left=Phase1 history, right=Phase2 current."""
    ctype = cand["change_type"]
    hviews = cand.get("history_views") or []
    left_path = hviews[0].get("rgb_path") if hviews else None
    if ctype == "departed":
        qviews = cand.get("query_views") or []
        right_path = qviews[0].get("rgb_path") if qviews else None
    else:
        right_path = cand.get("query_rgb_path")

    if not left_path or not right_path:
        return None
    if not Path(left_path).is_file() or not Path(right_path).is_file():
        return None

    left = cv2.imread(str(left_path))
    right = cv2.imread(str(right_path))
    if left is None or right is None:
        return None

    left = _draw_box_or_point(
        left,
        box=hviews[0].get("box"),
        uv=hviews[0].get("proj_uv"),
        color=(0, 220, 255),
        label="Phase1 History",
    )
    if ctype == "departed":
        qviews = cand.get("query_views") or []
        right = _draw_box_or_point(right, uv=qviews[0].get("proj_uv"), color=(0, 80, 255), label="Current Empty?")
    else:
        right = _draw_box_or_point(right, box=cand.get("best_box"), color=(0, 255, 80), label=f"Current {cand['class_name']}")

    left_s = cv2.resize(left, (640, 360), interpolation=cv2.INTER_AREA)
    right_s = cv2.resize(right, (640, 360), interpolation=cv2.INTER_AREA)
    canvas = np.concatenate([left_s, right_s], axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return out_path


def call_qwen_vlm(endpoint: str, img_path: Path, prompt: str, timeout: float = 25.0) -> dict:
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    payload = {
        "model": "Qwen2.5-VL-7B-Instruct-Q4_K_M",
        "temperature": 0.0,
        "max_tokens": 256,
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
    req = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = data["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {"raw_text": text, "confidence": "low"}


def build_prompt(cand: dict) -> str:
    ctype = cand["change_type"]
    cls = cand["class_name"]
    if ctype == "appeared":
        return (
            f"左图是园区历史画面（黄圈标出对应位置），右图是本次巡检画面（绿框标出疑似新增的 {cls}）。"
            "请严格依据像素证据回答，只输出 JSON："
            '{"same_place":true/false,"box_is_target":true/false,"history_empty":true/false,'
            '"confidence":"high"/"medium"/"low","desc_zh":"用简短中文描述右图绿框内物体的颜色、样式和位置"}'
        )
    if ctype == "replaced":
        return (
            f"左图是园区历史画面（黄框标出旧 {cls}），右图是本次巡检画面（绿框标出当前位置的 {cls}）。"
            "判断是否为同一具体位置的物体发生了更换（注意区分相邻车位）。只输出 JSON："
            '{"same_place":true/false,"same_slot":true/false,"same_object":true/false,'
            '"confidence":"high"/"medium"/"low","desc_zh":"用简短中文描述右图绿框内新物体的颜色与外观特征"}'
        )
    return (
        f"左图是园区历史画面（黄框标出旧 {cls}），右图是本次巡检画面（红圈标出该旧位置）。"
        "判断该位置在右图是否清晰可见且原物体已离开。只输出 JSON："
        '{"same_place":true/false,"position_clear":true/false,"object_gone":true/false,'
        '"confidence":"high"/"medium"/"low","summary_zh":"简短中文说明"}'
    )


class AsyncSlowWorker:
    def __init__(
        self,
        con: sqlite3.Connection,
        db_lock: threading.Lock,
        session_id: str,
        out_dir: Path,
        vlm_endpoint: str = "http://127.0.0.1:8799/v1/chat/completions",
        enable_vlm: bool = True,
        max_vlm_calls: int = 40,
    ):
        self.con = con
        self.db_lock = db_lock
        self.session_id = session_id
        self.out_dir = out_dir
        self.img_dir = out_dir / "alert_images"
        self.vlm_endpoint = vlm_endpoint
        self.enable_vlm = enable_vlm
        self.max_vlm_calls = max_vlm_calls

        self._pq: queue.PriorityQueue = queue.PriorityQueue()
        self._seq = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self.vlm_calls = 0
        self.all_candidates: list[dict] = []
        self.confirmed_alerts: list[dict] = []
        self.rejected_candidates: list[dict] = []
        self.vlm_latencies_s: list[float] = []

    def start(self):
        self._thread = threading.Thread(target=self._run, name="SlowVLMWorker", daemon=True)
        self._thread.start()

    def put(self, cand: dict):
        self._seq += 1
        self.all_candidates.append(cand)
        prio = int(cand.get("priority", 2))
        self._pq.put((prio, self._seq, cand))

    def stop_and_drain(self, timeout_s: float = 120.0):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)

    def _is_confirmed(self, ctype: str, verdict: dict) -> bool:
        conf = str(verdict.get("confidence", "")).lower()
        if conf != "high":
            return False
        if ctype == "appeared":
            return bool(verdict.get("same_place")) and bool(verdict.get("box_is_target")) and bool(verdict.get("history_empty"))
        if ctype == "replaced":
            return bool(verdict.get("same_place")) and bool(verdict.get("same_slot")) and (verdict.get("same_object") is False)
        if ctype == "departed":
            return bool(verdict.get("same_place")) and bool(verdict.get("position_clear")) and bool(verdict.get("object_gone"))
        return False

    def _commit_confirmed(self, cand: dict, verdict: dict, comp_img: Path | None):
        ctype = cand["change_type"]
        pos_json = json.dumps(cand["position_m"])
        ev_paths = [str(comp_img)] if comp_img else []
        desc_zh = verdict.get("desc_zh") or verdict.get("summary_zh") or f"在线检出{cand['class_name']}{ctype}"

        with self.db_lock:
            if ctype == "appeared":
                new_eid = f"entity:rt:{self.session_id}:t{cand['track_id']:05d}"
                self.con.execute(
                    """INSERT OR IGNORE INTO entities (entity_id, class_name, mobility, status, position_m,
                       first_seen_seq, last_seen_seq, desc_zh, entity_kind)
                       VALUES (?, ?, 'movable', 'live', ?, 2, 2, ?, 'object')""",
                    (new_eid, cand["class_name"], pos_json, desc_zh),
                )
                self.con.execute(
                    """INSERT OR IGNORE INTO entity_observations (obs_id, entity_id, session_id, valid_interval,
                       source_frame_path, bbox_2d, native_dsg_id, vlm_verdict, position_m,
                       observation_kind, status_after, evidence_json)
                       VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, 'seen', 'live', ?)""",
                    (
                        f"obs:rt:new:{cand['track_id']:05d}",
                        new_eid,
                        self.session_id,
                        json.dumps([cand["first_frame"], cand["detected_frame"]]),
                        cand.get("query_rgb_path"),
                        json.dumps(cand.get("best_box")),
                        json.dumps(verdict, ensure_ascii=False),
                        pos_json,
                        json.dumps({"mode": "online_realtime_vlm", "dimensions_m": cand.get("dimensions_m")}, ensure_ascii=False),
                    ),
                )
                self.con.execute(
                    """INSERT OR IGNORE INTO events (event_id, session_id, event_type, change_type, position_m,
                       summary_zh, evidence_paths, confidence, human_review, entity_id, related_entity_id,
                       event_time_s, details_json)
                       VALUES (?, ?, 'object_change', 'appeared', ?, ?, ?, 0.9, 'vlm_confirmed', ?, NULL, ?, ?)""",
                    (
                        f"event:rt:appeared:{cand['track_id']:05d}",
                        self.session_id,
                        pos_json,
                        desc_zh,
                        json.dumps(ev_paths),
                        new_eid,
                        cand["detected_frame"] / 10.0,
                        json.dumps(verdict, ensure_ascii=False),
                    ),
                )
            elif ctype == "replaced":
                old_eid = cand["entity_id"]
                new_eid = f"entity:rt:{self.session_id}:rep{cand['track_id']:05d}"
                self.con.execute("UPDATE entities SET status = 'replaced' WHERE entity_id = ?", (old_eid,))
                self.con.execute(
                    """INSERT OR IGNORE INTO entities (entity_id, class_name, mobility, status, position_m,
                       first_seen_seq, last_seen_seq, desc_zh, entity_kind)
                       VALUES (?, ?, 'movable', 'live', ?, 2, 2, ?, 'object')""",
                    (new_eid, cand["class_name"], pos_json, desc_zh),
                )
                self.con.execute(
                    """INSERT OR IGNORE INTO graph_edges (src_id, dst_id, edge_type, session_id, weight)
                       VALUES (?, ?, 'REPLACED_BY', ?, 1.0)""",
                    (old_eid, new_eid, self.session_id),
                )
                self.con.execute(
                    """INSERT OR IGNORE INTO events (event_id, session_id, event_type, change_type, position_m,
                       summary_zh, evidence_paths, confidence, human_review, entity_id, related_entity_id,
                       event_time_s, details_json)
                       VALUES (?, ?, 'object_change', 'replaced', ?, ?, ?, 0.9, 'vlm_confirmed', ?, ?, ?, ?)""",
                    (
                        f"event:rt:replaced:{cand['track_id']:05d}",
                        self.session_id,
                        pos_json,
                        desc_zh,
                        json.dumps(ev_paths),
                        old_eid,
                        new_eid,
                        cand["detected_frame"] / 10.0,
                        json.dumps(verdict, ensure_ascii=False),
                    ),
                )
            elif ctype == "departed":
                old_eid = cand["entity_id"]
                self.con.execute("UPDATE entities SET status = 'departed' WHERE entity_id = ?", (old_eid,))
                self.con.execute(
                    """INSERT OR IGNORE INTO events (event_id, session_id, event_type, change_type, position_m,
                       summary_zh, evidence_paths, confidence, human_review, entity_id, related_entity_id,
                       event_time_s, details_json)
                       VALUES (?, ?, 'object_change', 'departed', ?, ?, ?, 0.85, 'vlm_confirmed', ?, NULL, ?, ?)""",
                    (
                        f"event:rt:departed:{old_eid[-10:]}",
                        self.session_id,
                        pos_json,
                        desc_zh,
                        json.dumps(ev_paths),
                        old_eid,
                        cand["detected_frame"] / 10.0,
                        json.dumps(verdict, ensure_ascii=False),
                    ),
                )
            self.con.commit()

    def _run(self):
        while not (self._stop.is_set() and self._pq.empty()):
            try:
                _, seq, cand = self._pq.get(timeout=0.1)
            except queue.Empty:
                continue

            ctype = cand["change_type"]
            comp_img = make_comparison_image(
                cand, self.img_dir / f"{seq:03d}_{ctype}_{cand['class_name']}_f{cand['detected_frame']}.jpg"
            )
            t0 = time.perf_counter()
            if self.enable_vlm and comp_img is not None and self.vlm_calls < self.max_vlm_calls:
                try:
                    verdict = call_qwen_vlm(self.vlm_endpoint, comp_img, build_prompt(cand))
                    self.vlm_calls += 1
                except Exception as exc:
                    verdict = {"error": str(exc), "confidence": "low"}
            else:
                verdict = {"skipped": True, "confidence": "low"}
            vlm_s = time.perf_counter() - t0
            self.vlm_latencies_s.append(vlm_s)

            record = {
                "seq": seq,
                "change_type": ctype,
                "class_name": cand["class_name"],
                "entity_id": cand.get("entity_id"),
                "track_id": cand.get("track_id"),
                "position_m": cand["position_m"],
                "first_frame": cand.get("first_frame"),
                "detected_frame": cand["detected_frame"],
                "vlm_latency_s": round(vlm_s, 2),
                "total_alert_latency_s": round(time.perf_counter() - cand.get("enqueued_at", t0) + (cand["detected_frame"] - cand.get("first_frame", cand["detected_frame"])) / 10.0, 2),
                "comparison_image": str(comp_img) if comp_img else None,
                "verdict": verdict,
            }
            if self._is_confirmed(ctype, verdict):
                self._commit_confirmed(cand, verdict, comp_img)
                self.confirmed_alerts.append(record)
            else:
                self.rejected_candidates.append(record)
            self._pq.task_done()
