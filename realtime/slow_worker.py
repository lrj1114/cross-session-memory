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
import queue
import re
import sqlite3
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np


def _draw_box_or_point(img: np.ndarray, box=None, uv=None, color=(0, 255, 0), label: str = "") -> np.ndarray:
    out = img.copy()
    if box and len(box) == 4:
        x1, y1, x2, y2 = [round(v) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        if label:
            cv2.putText(out, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    elif uv and len(uv) == 2:
        u, v = round(uv[0]), round(uv[1])
        cv2.circle(out, (u, v), 22, color, 3)
        cv2.drawMarker(out, (u, v), color, cv2.MARKER_CROSS, 28, 2)
        if label:
            cv2.putText(out, label, (max(10, u - 40), max(24, v - 28)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return out


def _cabinet_comparison(cand, out_path):
    """One historical and two independent current views, preserving context."""
    history = cand.get("history_views") or []
    current = cand.get("query_views") or []
    if not history or len(current) < 2:
        return None
    tiles = []
    for view in [history[0], *current[:2]]:
        img = cv2.imread(view["rgb_path"])
        if img is None:
            return None
        x, y, r, b = view["box"]
        side = min(*img.shape[:2], round(2.4 * max(r-x, b-y)))
        if side <= 0:
            return None
        u = min(img.shape[1]-side, max(0, (x+r-side)//2))
        v = min(img.shape[0]-side, max(0, (y+b-side)//2))
        detail = img[y:b, x:r].copy()
        if "depth_m" in view:
            path = Path(view["rgb_path"]).parent.parent / "depth" / f"{view['frame_idx']:06d}.npy"
            depth = np.load(path, mmap_mode="r")[y:b, x:r]
            z = view["depth_m"]
            mask = (depth > .3) & (depth < z - max(.60, .10 * z))
            detail[mask] = .7 * detail[mask] + np.array([0, 65, 0])
        cv2.rectangle(img, (x, y), (r, b), (0, 220, 255), 2)
        tiles.append(np.vstack([cv2.resize(img[v:v+side, u:u+side], (392, 392)),
                                cv2.resize(detail, (392, 448))]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), np.hstack(tiles)):
        raise OSError(f"Failed to write comparison image {out_path}")
    return out_path


def make_comparison_image(cand: dict, out_path: Path) -> Path | None:
    """Show history vs query in columns, including independent visibility probes."""
    ctype = cand["change_type"]
    if ctype == "occluded":
        return _cabinet_comparison(cand, out_path)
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
        right = _draw_box_or_point(
            right, box=cand.get("best_box"), color=(0, 255, 80), label=f"Current {cand['class_name']}"
        )

    left_s = cv2.resize(left, (640, 360), interpolation=cv2.INTER_AREA)
    right_s = cv2.resize(right, (640, 360), interpolation=cv2.INTER_AREA)
    if ctype in ("appeared", "departed"):
        views = hviews if ctype == "appeared" else qviews
        if len(views) < 2 or not views[1].get("rgb_path"):
            return None
        alt = cv2.imread(views[1]["rgb_path"])
        if alt is None:
            return None
        alt = _draw_box_or_point(
            alt, uv=views[1]["proj_uv"], color=(0, 220, 255) if ctype == "appeared" else (0, 80, 255)
        )
        alt = cv2.resize(alt, (640, 360), interpolation=cv2.INTER_AREA)
        # Fit the two independent views in one column, with a contextual zoom
        # of the single object view alongside the second image.
        obj = right if ctype == "appeared" else left
        box = cand.get("best_box") if ctype == "appeared" else hviews[0].get("box")
        if not box:
            return None
        x1, y1, x2, y2 = map(int, box)
        x, y = (x1 + x2) // 2, (y1 + y2) // 2
        r = int(max(70, 0.7 * (y2 - y1), 0.4 * (x2 - x1)))
        zoom = obj[max(0, y - r) : y + r, max(0, x - round(16 * r / 9)) : x + round(16 * r / 9)]
        if not zoom.size:
            return None
        zoom = cv2.resize(zoom, (640, 360))
        left_s = np.vstack([left_s, alt if ctype == "appeared" else zoom])
        right_s = np.vstack([right_s, zoom if ctype == "appeared" else alt])
    canvas = np.concatenate([left_s, right_s], axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88]):
        raise OSError(f"Failed to write comparison image {out_path}")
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
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {"raw_text": text, "confidence": "low"}


def departure_reference_issue(cand: dict) -> str | None:
    """Veto an unsupported legacy detection before looking for its disappearance."""
    if cand["change_type"] != "departed" or cand["class_name"] != "traffic_cone":
        return None
    history = cand.get("history_views") or []
    if not history:
        return "missing_reference"
    view = history[0]
    if view.get("subtype") != "striped_cone" and "黄黑路锥" not in str(cand.get("old_desc_zh")):
        return None
    from row_instances import striped_cone_supported

    path = view.get("rgb_path")
    image = cv2.imread(str(path)) if path and Path(path).is_file() else None
    if image is None or not view.get("box"):
        return "missing_reference"
    if not striped_cone_supported(image[:, :, 1], view["box"]):
        return "unverified_historical_cone"
    return None


def build_prompt(cand: dict) -> str:
    ctype = cand["change_type"]
    cls = cand.get("target_hint") or cand["class_name"]
    if ctype == "occluded":
        return (
            "第一列是历史画面，第二、三列是本期两个视角。上排黄框是待核位置，下排是对应框的局部放大。"
            "本期下排绿色半透明区域是实测深度比历史箱体更近的前景，需核实是否真的挡住了箱体。"
            "核对周边地标。历史框内是否清楚可见贴红色说明的银灰金属灭火器箱？"
            "中、右两列是否都有前景物体挡住箱体或箱门的一部分？贴纸可见时也要检查柜门下半部。"
            "仅在旁边、未挡住箱体不算。无法确认填 low。仅输出 JSON："
            '{"summary_zh":"简述灭火器箱可见性与遮挡物","same_place":true/false,'
            '"cabinet_visible_before":true/false,"foreground_blocks":true/false,"confidence":"high"/"medium"/"low"}'
        )
    if ctype == "appeared":
        return (
            f"右列为本期画面和放大图，检查绿框内是否为 {cls}。左列为两个历史视角。"
            "依据地标判断同一地点。两张左图的黄圈位置是否都清楚可见？左图任一黄圈处能否看到该类目标？"
            "仅判断黄圈对应位置，不计邻近物体。看不清或无法对齐时填 low。只输出 JSON："
            '{"same_place":true/false,"box_is_target":true/false,"history_visible":true/false,"history_has_target":true/false,'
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
        f"左列为历史画面和放大图，先判断黄框内能否明确看清一个独立的 {cls}。"
        "不要把附近同类物体或背景误当成黄框里的目标。类别不符或无法确认时填 low。"
        "右列红圈标出本期对应位置。仅当旧框类别正确、两张右图都清楚看到同一位置且目标确实不在，才判定离开。"
        '只输出 JSON：{"history_is_target":true/false,"same_place":true/false,'
        '"position_clear":true/false,"object_gone":true/false,'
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
        self.img_dir = out_dir.resolve() / "alert_images"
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
        # The updater may report a revisit both during and after inference.
        # It already holds db_lock, so never acquire that lock inside this one.
        self._departure_lock = threading.Lock()
        self._provisional: dict[str, tuple[dict, dict, Path | None]] = {}
        self._departure_conflicts: dict[str, dict] = {}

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
            if self._thread.is_alive():
                raise TimeoutError("VLM worker did not stop, refusing to close its database")
            if self._pq.unfinished_tasks:
                raise RuntimeError("VLM worker failed before finishing the review queue")
        # The input and its positive associations have now ended. Only here
        # can we append an irreversible 'departed' state to the session ledger.
        for eid, (cand, record, image) in list(self._provisional.items()):
            self._commit_confirmed(cand, record["verdict"], image)
            record.pop("provisional")
            self._provisional.pop(eid)

    def provisional_departures(self) -> list[dict]:
        """Current model-confirmed departures still subject to a later sighting."""
        with self._departure_lock:
            return [dict(record) for _, record, _ in self._provisional.values()]

    def _reject_departure(self, record: dict):
        record.pop("provisional", None)
        record.update(self._departure_conflicts[record["entity_id"]])
        self.rejected_candidates.append(record)

    def cancel_departure(self, entity_id: str, current_frame: int | None, *, contested=None):
        """Withdraw a staged result or prevent its in-flight review from publishing."""
        with self._departure_lock:
            self._departure_conflicts[entity_id] = (
                {"conflict": "contested_slot", "contested": contested} if contested is not None
                else {"conflict": "entity_reobserved", "reobserved_frame": int(current_frame)}
            )
            staged = self._provisional.pop(entity_id, None)
            if staged:
                _, record, _ = staged
                self.confirmed_alerts.remove(record)
                self._reject_departure(record)
            else:
                for record in self.rejected_candidates:
                    if record["change_type"] == "departed" and record["entity_id"] == entity_id:
                        record.update(self._departure_conflicts[entity_id])

    def _stage_departure(self, cand: dict, record: dict, image: Path | None):
        eid = cand["entity_id"]
        with self._departure_lock:
            if eid in self._departure_conflicts:
                self._reject_departure(record)
            elif self._is_confirmed("departed", record["verdict"]):
                record.update(provisional=True, new_entity_id=None)
                self._provisional[eid] = (cand, record, image)
                self.confirmed_alerts.append(record)
            else:
                self.rejected_candidates.append(record)

    def _is_confirmed(self, ctype: str, verdict: dict) -> bool:
        # JSON strings such as "false" are truthy in Python. Only accept
        # explicit booleans and a complete, high-confidence decision.
        if verdict.get("confidence") != "high" or verdict.get("same_place") is not True:
            return False
        if ctype == "appeared":
            return (
                verdict.get("box_is_target") is True
                and verdict.get("history_visible") is True
                and verdict.get("history_has_target") is False
            )
        if ctype == "replaced":
            return verdict.get("same_slot") is True and verdict.get("same_object") is False
        if ctype == "occluded":
            return verdict.get("cabinet_visible_before") is True and verdict.get("foreground_blocks") is True
        if ctype == "departed":
            return all(verdict.get(k) is True for k in ("history_is_target", "position_clear", "object_gone"))
        return False

    def _commit_confirmed(self, cand: dict, verdict: dict, comp_img: Path | None) -> str | None:
        ctype, sid = cand["change_type"], self.session_id
        old_eid, tid = cand.get("entity_id"), cand.get("track_id")
        pos = json.dumps(cand["position_m"])
        desc = verdict.get("desc_zh") or verdict.get("summary_zh") or f"在线检出{cand['class_name']}{ctype}"
        details = {
            "mode": "online_realtime_vlm",
            "track_id": tid,
            "dimensions_m": cand.get("dimensions_m"),
            "history_views": cand["history_views"],
            "query_views": cand.get("query_views"),
            "best_frame": cand.get("best_frame"),
            "verdict": verdict,
            **{key: cand[key] for key in ("review_stage", "submitted_frame") if key in cand},
        }
        info = json.dumps(details, ensure_ascii=False)
        verdict_json = json.dumps(verdict, ensure_ascii=False)
        new_eid = None
        # Commit event, observations, state and relation as a unit. Never
        # attach a replacement's current image as a sighting of the old entity.
        with self.db_lock, self.con:
            seq = self.con.execute("SELECT seq_no FROM sessions WHERE session_id=?", (sid,)).fetchone()[0]
            if ctype in ("replaced", "departed"):
                old = self.con.execute(
                    "SELECT status,position_m FROM entities WHERE entity_id=?", (old_eid,)
                ).fetchone()
                if not old or old[0] != "live":
                    raise ValueError(f"Conflicting transition for {old_eid}")
                self.con.execute("UPDATE entities SET status=? WHERE entity_id=?", (ctype, old_eid))
                self.con.execute(
                    """INSERT INTO entity_observations
                       (obs_id,entity_id,session_id,vlm_verdict,position_m,observation_kind,status_after,evidence_json)
                       VALUES (?,?,?,?,?,'state',?,?)""",
                    (f"state:rt:{sid}:{ctype}:{old_eid}", old_eid, sid, verdict_json, old[1], ctype, info),
                )
            if ctype in ("appeared", "replaced"):
                kind = "rep" if ctype == "replaced" else "t"
                new_eid = f"entity:rt:{sid}:{kind}{tid:05d}"
                self.con.execute(
                    """INSERT INTO entities (entity_id,class_name,mobility,status,position_m,
                       first_seen_seq,last_seen_seq,desc_zh,entity_kind)
                       VALUES (?,?,?,'live',?,?,?,?,'object')""",
                    (new_eid, cand["class_name"], cand["mobility"], pos, seq, seq, desc),
                )
                self.con.execute(
                    """INSERT INTO entity_observations (obs_id,entity_id,session_id,valid_interval,
                       source_frame_path,bbox_2d,vlm_verdict,position_m,observation_kind,status_after,evidence_json)
                       VALUES (?,?,?,?,?,?,?,?,'seen','live',?)""",
                    (
                        f"obs:rt:new:{sid}:{tid:05d}",
                        new_eid,
                        sid,
                        json.dumps([cand["first_frame"], cand.get("last_frame", cand["detected_frame"])]),
                        cand["query_rgb_path"],
                        json.dumps(cand.get("best_box")),
                        verdict_json,
                        pos,
                        info,
                    ),
                )
                if ctype == "replaced":
                    self.con.execute(
                        "INSERT INTO graph_edges VALUES (?,?,'REPLACED_BY',?,1.0)", (old_eid, new_eid, sid)
                    )
            self.con.execute(
                """INSERT INTO events (event_id,session_id,event_type,change_type,position_m,
                   summary_zh,evidence_paths,confidence,human_review,entity_id,related_entity_id,
                   event_time_s,details_json)
                   VALUES (?,?,'object_change',?,?,?,?,?,'vlm_confirmed',?,?,?,?)""",
                (
                    f"event:rt:{sid}:{ctype}:{old_eid or tid}",
                    sid,
                    ctype,
                    pos,
                    desc,
                    json.dumps([str(comp_img)] if comp_img else []),
                    0.85 if ctype == "departed" else 0.9,
                    old_eid or new_eid,
                    new_eid if ctype == "replaced" else None,
                    cand["detected_frame"] / 10.0,
                    info,
                ),
            )
        return new_eid

    def _record_same_vehicle(self, cand: dict, verdict: dict):
        """Only an explicit identity decision should clear a replacement hold."""
        sid, eid, tid = self.session_id, cand["entity_id"], cand["track_id"]
        with self.db_lock, self.con:
            self.con.execute(
                """INSERT INTO entity_observations (obs_id,entity_id,session_id,valid_interval,
                   source_frame_path,bbox_2d,vlm_verdict,position_m,observation_kind,status_after,evidence_json)
                   VALUES (?,?,?,?,?,?,?,?,'seen','live',?)""",
                (
                    f"obs:rt:same:{sid}:{tid:05d}",
                    eid,
                    sid,
                    json.dumps([cand["first_frame"], cand.get("last_frame", cand["detected_frame"])]),
                    cand["query_rgb_path"],
                    json.dumps(cand["best_box"]),
                    json.dumps(verdict, ensure_ascii=False),
                    json.dumps(cand["position_m"]),
                    json.dumps(
                        {"mode": "same_vehicle", "track_id": tid, "dimensions_m": cand.get("dimensions_m")}
                    ),
                ),
            )
            self.con.execute(
                "UPDATE entities SET last_seen_seq=(SELECT seq_no FROM sessions WHERE session_id=?) WHERE entity_id=?",
                (sid, eid),
            )

    def _run(self):
        while not (self._stop.is_set() and self._pq.empty()):
            try:
                _, seq, cand = self._pq.get(timeout=0.1)
            except queue.Empty:
                continue

            ctype = cand["change_type"]
            issue = departure_reference_issue(cand)
            comp_img = None if issue else make_comparison_image(
                cand, self.img_dir / f"{seq:03d}_{ctype}_{cand['class_name']}_f{cand['detected_frame']}.jpg"
            )
            t0 = time.perf_counter()
            if issue:
                verdict = {"skipped": True, "reason": issue, "confidence": "low"}
            elif self.enable_vlm and comp_img is not None and self.vlm_calls < self.max_vlm_calls:
                try:
                    self.vlm_calls += 1
                    verdict = call_qwen_vlm(self.vlm_endpoint, comp_img, build_prompt(cand))
                except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                    verdict = {"error": str(exc), "confidence": "low"}
            else:
                verdict = {"skipped": True, "confidence": "low"}
            vlm_s = time.perf_counter() - t0
            if not verdict.get("skipped"):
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
                "total_alert_latency_s": round(
                    time.perf_counter()
                    - cand.get("enqueued_at", t0)
                    + (cand.get("submitted_frame", cand["detected_frame"])
                       - cand.get("first_frame", cand["detected_frame"])) / 10.0,
                    2,
                ),
                "comparison_image": str(comp_img) if comp_img else None,
                "verdict": verdict,
            }
            for key in ("review_stage", "submitted_frame", "best_frame", "best_box"):
                if key in cand:
                    record[key] = cand[key]
            if ctype == "departed" and cand.get("review_stage") == "local":
                self._stage_departure(cand, record, comp_img)
            elif self._is_confirmed(ctype, verdict):
                record["new_entity_id"] = self._commit_confirmed(cand, verdict, comp_img)
                self.confirmed_alerts.append(record)
            else:
                if (
                    ctype == "replaced"
                    and verdict.get("confidence") == "high"
                    and all(verdict.get(k) is True for k in ("same_place", "same_slot", "same_object"))
                ):
                    self._record_same_vehicle(cand, verdict)
                    record["continued_entity_id"] = cand["entity_id"]
                self.rejected_candidates.append(record)
            self._pq.task_done()
