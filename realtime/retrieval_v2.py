#!/usr/bin/env python3
"""Extended analytical & multimodal retrieval tools built on top of retrieval.py (P01-P11).

Adds three high-level tool families for multi-session QA:
1. Time-window & relative-time retrieval (date ranges, same-day multiple patrols, HH:MM windows)
2. Cross-session aggregation (lifecycle, deduplicated counting, frequency, time/route patterns)
3. Image-intent routing (map_region -> P04, scene_to_place -> P10/View CLIP, object_to_class -> P09/Entity count)
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from build_memory import LABEL
from current_state import has_state
from retrieval import Memory, polygon_contains
from workspace_paths import HERE, PROJECT, patrol_qa_db

PARK_TZ = timezone(timedelta(hours=8))
WEEKDAYS_ZH = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
DEFAULT_MULTI_DB = patrol_qa_db(HERE / "runs/memory-multi-dev.sqlite3")

CLASS_SYNONYMS: dict[str, str] = {
    **{v: k for k, v in LABEL.items()},
    "大巴车": "bus",
    "公交车": "bus",
    "巴士": "bus",
    "客车": "bus",
    "白色汽车": "car",
    "汽车": "car",
    "小汽车": "car",
    "轿车": "car",
    "小推车": "cart",
    "蓝色小推车": "cart",
    "推车": "cart",
    "手推车": "cart",
    "垃圾车": "cart",
    "电动车停车区": "two_wheeler_parking",
    "摩托车停车区": "two_wheeler_parking",
    "非机动车停车区": "two_wheeler_parking",
    "交通锥": "traffic_cone",
    "锥桶": "traffic_cone",
    "路锥": "traffic_cone",
    "消防柜": "fire_cabinet",
    "灭火器箱": "fire_cabinet",
    "灭火器": "fire_extinguisher",
    "消防栓": "fire_hydrant",
    "玻璃门": "door",
    "长椅": "bench",
    "长凳": "bench",
    "座椅": "bench",
    "休息椅": "bench",
    "围挡": "barrier",
    "配电箱": "electrical_box",
    "垃圾桶": "trash_can",
    "标牌": "sign",
    "警示牌": "temporary_sign",
}


def _fmt_dt(unix_s: float | None) -> str | None:
    if unix_s is None:
        return None
    return datetime.fromtimestamp(unix_s, PARK_TZ).strftime("%Y-%m-%d %H:%M:%S")


def _fmt_date(unix_s: float | None) -> str | None:
    if unix_s is None:
        return None
    return datetime.fromtimestamp(unix_s, PARK_TZ).strftime("%Y-%m-%d")


def _time_bucket(hour: int) -> str:
    if hour < 11:
        return "上午(06:00-11:00)"
    if hour < 14:
        return "中午(11:00-14:00)"
    if hour < 18:
        return "下午(14:00-18:00)"
    return "傍晚/夜间(18:00-24:00)"


def _parse_hhmm(value: str | None) -> int | None:
    if not value:
        return None
    m = re.match(r"^\s*(\d{1,2}):(\d{2})\s*$", value)
    if not m:
        return None
    h, mn = int(m.group(1)), int(m.group(2))
    if not (0 <= h <= 24 and 0 <= mn <= 59):
        return None
    return h * 60 + mn


KEYWORD_SYNONYMS: dict[str, list[str]] = {
    "人群聚集": ["聚集", "人群"],
    "大巴车": ["大巴", "公交", "客车"],
    "大巴": ["大巴", "公交", "客车"],
    "小推车": ["推车", "手推车"],
    "蓝色小推车": ["蓝色手推车", "蓝色的推车", "蓝色的手推车", "蓝色平板车", "蓝色推车", "蓝色平板手推车", "蓝色垃圾推车"],
    "垃圾车": ["垃圾车", "装有垃圾", "黑色垃圾袋", "垃圾推车"],
    "保洁员": ["保洁", "清扫", "垃圾车", "装有垃圾"],
    "行人": ["行人", "步行", "行走", "路人"],
    "灭火器": ["灭火器"],
    "消防栓": ["消防栓", "消防柜"],
    "施工": ["施工", "工地", "施工作业"],
    "卸货": ["卸货", "装卸", "卸下货物", "卸载货物"],
    "园丁": ["园丁", "浇花", "浇水", "修剪植物", "园艺", "盆花"],
    "浇花": ["浇花", "浇水", "浇灌", "灌溉"],
    "雕塑": ["雕塑", "雕像"],
    "遮挡": ["遮挡", "围堵", "堵塞"],
}

PARK_WIDE_PLACE_TERMS = {"园区", "全园", "整个园区", "公园", "园内", "园区内", "所有区域", "全部区域"}


def _expand_keywords(keyword: str | None) -> list[str]:
    if not keyword:
        return []
    raw_terms = [t.strip() for t in re.split(r"[|｜,，、\s]+", keyword) if t.strip()]
    expanded: list[str] = []
    for t in raw_terms:
        if t not in expanded:
            expanded.append(t)
        for k, syns in KEYWORD_SYNONYMS.items():
            if k in t or t == k:
                for s in syns:
                    if s not in expanded:
                        expanded.append(s)
    return expanded


def _normalize_class(name: str | None) -> str | None:
    if not name:
        return None
    s = name.strip()
    if s in LABEL:
        return s
    if s in CLASS_SYNONYMS:
        return CLASS_SYNONYMS[s]
    for k, v in CLASS_SYNONYMS.items():
        if k in s:
            return v
    return s


class MemoryV2:
    """Read-only multi-session memory with P01-P11 plus analytical & multimodal tools."""

    def __init__(self, db_path: Path | str = DEFAULT_MULTI_DB, device: str = "cpu"):
        import sqlite3

        self.db_path = Path(db_path).resolve()
        self.mem = Memory(self.db_path, device=device)
        # Reopen read-only connection with check_same_thread=False for ThreadingHTTPServer
        self.mem.db.close()
        self.db = sqlite3.connect(self.db_path.as_uri() + "?mode=ro", uri=True, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA query_only=ON")
        self.mem.db = self.db
        self.device = device
        self._clip = None
        self._view_matrix = None
        self._view_rows = None
        self._obs_matrix = None
        self._obs_rows = None
        self._obs_class = None
        self._load_metadata()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.mem.db.close()

    def _load_metadata(self):
        self.recordings: list[dict[str, Any]] = []
        self.rec_by_sid: dict[str, dict[str, Any]] = {}
        for row in self.db.execute("SELECT * FROM recordings ORDER BY seq_no").fetchall():
            dt = datetime.fromisoformat(row["captured_at"]).astimezone(PARK_TZ)
            # Get actual start/end unix_s from nodes in this session
            t_min, t_max = self.db.execute(
                "SELECT min(start_s), max(end_s) FROM nodes WHERE session_id=? AND start_s IS NOT NULL",
                (row["session_id"],),
            ).fetchone()
            clock = self.db.execute("SELECT value FROM metadata WHERE key=?",
                                    ("capture_bounds:" + row["session_id"],)).fetchone()
            if clock:
                t_min, t_max = json.loads(clock[0])
            incomplete = self.db.execute("SELECT value FROM metadata WHERE key=?",
                                         ("scene_review_incomplete:" + row["session_id"],)).fetchone()
            obs_cnt = self.db.execute(
                "SELECT count(*) FROM nodes WHERE kind='Observation' AND session_id=?", (row["session_id"],)
            ).fetchone()[0]
            ep_cnt = self.db.execute(
                "SELECT count(*) FROM nodes WHERE kind='Episode' AND session_id=?", (row["session_id"],)
            ).fetchone()[0]
            info = {
                "session_id": row["session_id"],
                "seq_no": row["seq_no"],
                "captured_at": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "date": dt.strftime("%Y-%m-%d"),
                "hhmm": dt.strftime("%H:%M"),
                "hour": dt.hour,
                "weekday": WEEKDAYS_ZH[dt.weekday()],
                "time_bucket": _time_bucket(dt.hour),
                "start_s": t_min if t_min is not None else dt.timestamp(),
                "end_s": t_max if t_max is not None else dt.timestamp(),
                "observations": obs_cnt,
                "episodes": ep_cnt,
                "scene_review_incomplete": bool(incomplete),
                "scene_review_issues": json.loads(incomplete[0]) if incomplete else [],
            }
            self.recordings.append(info)
            self.rec_by_sid[row["session_id"]] = info

        self.places: dict[str, dict[str, Any]] = {}
        for row in self.db.execute("SELECT * FROM nodes WHERE kind='Place' ORDER BY id").fetchall():
            attrs = json.loads(row["attributes"])
            p = attrs.get("place", {})
            self.places[row["id"]] = {
                "place_id": row["id"],
                "name": p.get("name", row["id"]),
                "aliases": p.get("aliases", []),
                "polygon_xy": p.get("polygon_xy", []),
                "position_m": [row["x"], row["y"], row["z"]],
                "summary_zh": p.get("summary_zh", ""),
                "text": row["text"],
            }

    # ------------------------------------------------------------------
    # Basic discovery & place resolution
    # ------------------------------------------------------------------
    def list_sessions(self) -> dict[str, Any]:
        return {
            "total_sessions": len(self.recordings),
            "date_range": [self.recordings[0]["date"], self.recordings[-1]["date"]] if self.recordings else [],
            "latest_session": self.recordings[-1] if self.recordings else None,
            "sessions": self.recordings,
        }

    def resolve_place(self, query: str) -> dict[str, Any]:
        if not query or not query.strip():
            return {"matched": [], "all_places": [{"place_id": k, "name": v["name"], "aliases": v["aliases"]} for k, v in self.places.items()]}
        q = re.sub(r"[\s·，。！？,!?、]", "", query)
        if q in self.places:
            p = self.places[q]
            return {"query": query, "matched": [p]}
        # Check P01..P11 or 区域01..11
        m = re.search(r"(?:P|区域|地点|地区)0*(\d{1,2})", q, re.IGNORECASE)
        if m:
            pid = f"place:map_v1:{int(m.group(1)):03d}"
            if pid in self.places:
                return {"query": query, "matched": [self.places[pid]]}

        scored: list[tuple[int, dict[str, Any]]] = []
        for pid, p in self.places.items():
            score = 0
            candidates = [p["name"], *p["aliases"]]
            for c in candidates:
                c_clean = re.sub(r"[\s·，。！？,!?、]", "", c)
                if not c_clean:
                    continue
                if q == c_clean:
                    score = max(score, 100)
                elif c_clean in q:
                    score = max(score, 60 + len(c_clean))
                elif q in c_clean:
                    score = max(score, 50 + len(q))
            if score > 0:
                scored.append((score, p))
        scored.sort(key=lambda x: -x[0])
        if scored:
            top_score = scored[0][0]
            # Keep all places with exact/top-tier match (e.g. "停车场" matches multiple parking segments)
            matched = [p for s, p in scored if s >= top_score - 5]
            return {"query": query, "matched": matched}
        return {
            "query": query,
            "matched": [],
            "hint": "未直接匹配到固定区域名，可从 all_places 中选择或改用关键词/坐标检索。",
            "all_places": [{"place_id": k, "name": v["name"], "aliases": v["aliases"]} for k, v in self.places.items()],
        }

    # ------------------------------------------------------------------
    # Tool Family 1: Time-window & relative-time retrieval
    # ------------------------------------------------------------------
    def _resolve_time_bounds(
        self,
        date_start: str | None = None,
        date_end: str | None = None,
        relative_time: str | None = None,
        time_of_day_start: str | None = None,
        time_of_day_end: str | None = None,
        session_ids: list[str] | None = None,
        reference_time: str | None = None,
    ) -> dict[str, Any]:
        """Resolve relative expressions, date ranges, and HH:MM windows into concrete filters."""
        if not self.recordings:
            return {"session_ids": [], "date_start": date_start, "date_end": date_end, "reference_time": None,
                    "start_s": None, "end_s": None, "tod_start": None, "tod_end": None, "note": "无巡逻记录"}

        if reference_time:
            ref_dt = datetime.fromisoformat(reference_time)
            if ref_dt.tzinfo is None:
                ref_dt = ref_dt.replace(tzinfo=PARK_TZ)
        else:
            ref_dt = datetime.fromtimestamp(self.recordings[-1]["end_s"], PARK_TZ)

        start_s: float | None = None
        end_s: float | None = None
        tod_start = _parse_hhmm(time_of_day_start)
        tod_end = _parse_hhmm(time_of_day_end)
        note_parts: list[str] = []
        missing_day = None
        if tod_start is not None and tod_end is not None and tod_start == tod_end:
            # Single-point time query (e.g. "16:00"): expand by ±60 min for discrete patrol sampling
            orig_h, orig_m = divmod(tod_start, 60)
            tod_start = max(0, tod_start - 60)
            tod_end = min(24 * 60, tod_end + 60)
            note_parts.append(
                f"单时刻 {orig_h:02d}:{orig_m:02d} 按离散巡逻容差自动扩展为 {tod_start // 60:02d}:{tod_start % 60:02d}-{tod_end // 60:02d}:{tod_end % 60:02d}"
            )

        if relative_time:
            rt = relative_time.strip()
            note_parts.append(f"相对时间“{rt}”按最新巡逻时间 {ref_dt.strftime('%Y-%m-%d %H:%M:%S')} 锚定")
            if "上午" in rt and tod_start is None:
                tod_start, tod_end = 6 * 60, 12 * 60
            elif "中午" in rt and tod_start is None:
                tod_start, tod_end = 11 * 60, 14 * 60
            elif "下午" in rt and tod_start is None:
                tod_start, tod_end = 12 * 60, 18 * 60
            elif ("晚上" in rt or "傍晚" in rt) and tod_start is None:
                tod_start, tod_end = 18 * 60, 24 * 60

            m_min = re.search(r"(\d+)\s*分钟前", rt)
            m_days = re.search(r"(?:过去|最近)\s*([一二两三四五六七八九十\d]+)\s*天", rt)
            if "半小时前" in rt or m_min:
                mins = 30 if "半小时前" in rt else int(m_min.group(1))
                center = ref_dt.timestamp() - mins * 60
                start_s = center - 15 * 60
                end_s = min(center + 15 * 60, ref_dt.timestamp())
                note_parts.append(f"目标时刻 {_fmt_dt(center)}，前后各容差 15 分钟")
            elif "今天" in rt or "今日" in rt:
                date_start = date_end = ref_dt.strftime("%Y-%m-%d")
            elif "昨天" in rt or "昨日" in rt:
                # Use calendar yesterday; also note the previous patrol day if no patrol on calendar yesterday
                y_dt = ref_dt - timedelta(days=1)
                y_str = y_dt.strftime("%Y-%m-%d")
                if any(r["date"] == y_str for r in self.recordings):
                    date_start = date_end = y_str
                else:
                    prior_dates = sorted({r["date"] for r in self.recordings if r["date"] < ref_dt.strftime("%Y-%m-%d")})
                    if prior_dates:
                        missing_day = y_str
                        date_start = date_end = prior_dates[-1]
                        note_parts.append(f"日历昨天({y_str})无巡逻，自动回退到上一巡逻日 {date_start}")
                    else:
                        date_start = date_end = y_str
            elif "前天" in rt:
                p_str = (ref_dt - timedelta(days=2)).strftime("%Y-%m-%d")
                date_start = date_end = p_str
            elif m_days:
                zh_map = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
                raw = m_days.group(1)
                if raw.isdigit():
                    n_days = int(raw)
                elif raw in zh_map:
                    n_days = zh_map[raw]
                elif "十" in raw:
                    tens, units = raw.split("十",1)
                    n_days = 10*zh_map.get(tens,1) + zh_map.get(units,0)
                else:
                    raise ValueError("无法识别天数")
                start_s = (ref_dt - timedelta(days=n_days)).timestamp()
                end_s = ref_dt.timestamp()
                date_start = _fmt_date(start_s)
                date_end = ref_dt.strftime("%Y-%m-%d")
            elif "本周一到周五" in rt or "这周一到周五" in rt or "本周" in rt or "这周" in rt:
                monday = ref_dt - timedelta(days=ref_dt.weekday())
                friday = monday + timedelta(days=4)
                date_start = monday.strftime("%Y-%m-%d")
                date_end = friday.strftime("%Y-%m-%d")
            elif "这个月" in rt or "本月" in rt:
                date_start = ref_dt.strftime("%Y-%m-01")
                date_end = ref_dt.strftime("%Y-%m-%d")
            elif "最近一次" in rt or "最新" in rt:
                session_ids = [self.recordings[-1]["session_id"]]

        # Filter sessions by date_start / date_end / session_ids
        matched_sessions = []
        for r in self.recordings:
            if session_ids is not None and r["session_id"] not in session_ids:
                continue
            if date_start and r["date"] < date_start:
                continue
            if date_end and r["date"] > date_end:
                continue
            if start_s is not None and r["end_s"] < start_s:
                continue
            if end_s is not None and r["start_s"] > end_s:
                continue
            if not self._row_matches_tod(r["start_s"], r["end_s"], tod_start, tod_end):
                continue
            matched_sessions.append(r["session_id"])

        return {
            "session_ids": matched_sessions,
            "missing_calendar_day": missing_day,
            "date_start": date_start,
            "date_end": date_end,
            "start_s": start_s,
            "end_s": end_s,
            "tod_start": tod_start,
            "tod_end": tod_end,
            "reference_time": ref_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "note": "；".join(note_parts),
        }

    def _row_matches_tod(self, start_s: float | None, end_s: float | None, tod_start: int | None, tod_end: int | None) -> bool:
        if tod_start is None and tod_end is None:
            return True
        if start_s is None:
            return False
        dt0 = datetime.fromtimestamp(start_s, PARK_TZ)
        dt1 = datetime.fromtimestamp(end_s if end_s is not None else start_s, PARK_TZ)
        m0 = dt0.hour * 60 + dt0.minute
        m1 = dt1.hour * 60 + dt1.minute
        lo = tod_start if tod_start is not None else 0
        hi = tod_end if tod_end is not None else 24 * 60
        return m0 <= hi and m1 >= lo

    def _format_node(self, row: dict[str, Any]) -> dict[str, Any]:
        sid = row.get("session_id")
        pid = row.get("place_id")
        rec = self.rec_by_sid.get(sid) if sid else None
        attrs = row.get("attributes") or {}
        if isinstance(attrs, str):
            attrs = json.loads(attrs)
        ev = row.get("evidence_refs") or []
        if isinstance(ev, str):
            ev = json.loads(ev)
        return {
            "id": row["id"],
            "kind": row["kind"],
            "session_id": sid,
            "seq_no": rec["seq_no"] if rec else None,
            "date": rec["date"] if rec else _fmt_date(row.get("start_s")),
            "start_time": _fmt_dt(row.get("start_s")),
            "end_time": _fmt_dt(row.get("end_s")),
            "place_id": pid,
            "place_name": self.places[pid]["name"] if pid in self.places else None,
            "class_name": row.get("class_name"),
            "class_zh": LABEL.get(row.get("class_name", ""), row.get("class_name")),
            "entity_id": row.get("entity_id"),
            "status": row.get("status"),
            "change_type": attrs.get("change_type"),
            "activity_tag": attrs.get("activity_tag"),
            **{key: attrs[key] for key in ("position_source", "area_id", "area_status", "map_revision",
                                          "frame", "frame_start", "frame_end", "sculpture_state",
                                          "anomaly_category", "action_kind", "observed_member_ids",
                                          "entity_kind", "vehicle_type", "max_visible", "cart_count",
                                          "person_track_id", "count_estimate", "encounter_id", "review_subject",
                                          "transfer_confirmed", "transfer_from", "transfer_to", "evidence_frames",
                                          "observed_count", "state", "landmark", "lower_bound_count", "visible_count", "visible_bus_count")
               if key in attrs},
            "position_m": [round(row["x"], 2), round(row["y"], 2), round(row["z"], 2)],
            "text": row["text"],
            "evidence_refs": ev[:3],
        }

    def search_time_window(
        self,
        collection: str = "episodes",
        date_start: str | None = None,
        date_end: str | None = None,
        relative_time: str | None = None,
        time_of_day_start: str | None = None,
        time_of_day_end: str | None = None,
        session_ids: list[str] | None = None,
        place_query: str | None = None,
        place_ids: list[str] | None = None,
        class_name: str | None = None,
        keyword: str | None = None,
        change_type: str | None = None,
        event_type: str | None = None,
        reference_time: str | None = None,
        limit: int | None = 30,
        dates: list[str] | None = None,
        subject: str | None = None,
        entity_id: str | None = None,
    ) -> dict[str, Any]:
        kind_map = {"episodes": "Episode", "observations": "Observation", "entities": "Entity", "views": "View"}
        kind = kind_map.get(collection, collection)
        tb = self._resolve_time_bounds(
            date_start, date_end, relative_time, time_of_day_start, time_of_day_end, session_ids, reference_time
        )

        if dates is not None:
            tb["session_ids"] = [sid for sid in tb["session_ids"] if self.rec_by_sid[sid]["date"] in dates]
        # If change_type is requested on observations, redirect to episodes where change_type is stored
        if change_type and kind == "Observation":
            kind = "Episode"
            collection = "episodes"
            tb["note"] = (tb["note"] + "；" if tb["note"] else "") + "变更类型(change_type)仅存在于事件表，已自动切换检索 episodes"

        def effective_filter():
            # Trace the resolved conditions even for an empty search. A subject
            # matcher replaces the keyword filter, and a fallback can change kind.
            return {
                **tb,
                "collection": collection,
                "matched_sessions_count": len(tb["session_ids"]),
                "time_of_day": [time_of_day_start, time_of_day_end],
                "dates": dates,
                "subject": subject,
                "place_ids": resolved_places,
                "class_name": _normalize_class(class_name) if kind in ("Observation", "Entity") else None,
                "keyword": None if subject else keyword,
                "change_type": change_type,
                "event_type": event_type,
            }

        def no_matches():
            return {"collection": collection, "filter": effective_filter(),
                    "matched_count": 0, "returned_count": 0, "records": []}

        resolved_places = list(place_ids or [])
        if place_query and not resolved_places:
            pq_clean = re.sub(r"[\s·，。！？,!?、]", "", place_query)
            if pq_clean not in PARK_WIDE_PLACE_TERMS:
                res = self.resolve_place(place_query)
                resolved_places = [p["place_id"] for p in res.get("matched", [])]
                if not resolved_places:
                    tb["note"] = (tb["note"] + "；" if tb["note"] else "") + f"地点“{place_query}”未匹配到任何园区固定区域，未放开全园检索"
                    return no_matches()

        sql = ["SELECT * FROM nodes WHERE kind=?"]
        params: list[Any] = [kind]
        if entity_id:
            sql.append("entity_id=?")
            params.append(entity_id)

        if kind == "Episode":
            sql.append("json_extract(attributes,'$.superseded_by') IS NULL")
            if not subject and not event_type:
                sql.append("class_name != 'scene_review'")
        if kind != "Entity":
            if not tb["session_ids"]:
                return no_matches()
            placeholders = ",".join("?" for _ in tb["session_ids"])
            sql.append(f"session_id IN ({placeholders})")
            params.extend(tb["session_ids"])

        if tb["start_s"] is not None:
            sql.append("(end_s IS NULL OR end_s >= ?)")
            params.append(tb["start_s"])
        if tb["end_s"] is not None:
            sql.append("(start_s IS NULL OR start_s <= ?)")
            params.append(tb["end_s"])

        if resolved_places:
            placeholders = ",".join("?" for _ in resolved_places)
            sql.append(f"place_id IN ({placeholders})")
            params.extend(resolved_places)

        norm_cls = _normalize_class(class_name)
        if norm_cls and kind in ("Observation", "Entity"):
            sql.append("class_name=?")
            params.append(norm_cls)
        elif event_type and kind == "Episode":
            sql.append("class_name=?")
            params.append(event_type)
        elif class_name and kind == "Episode" and not keyword:
            keyword = class_name

        if change_type and kind == "Episode":
            sql.append("json_extract(attributes,'$.change_type')=?")
            params.append(change_type)

        if subject:
            from qa_evidence import matches_subject
        if keyword and not subject:
            terms = _expand_keywords(keyword)
            if terms:
                or_clause = " OR ".join("instr(lower(text), lower(?)) > 0" for _ in terms)
                sql.append(f"({or_clause})")
                params.extend(terms)

        query_sql = " AND ".join(sql) + " ORDER BY session_id, start_s, id"
        rows = [dict(r) for r in self.db.execute(query_sql, params).fetchall()]

        # Post-filter by time-of-day HH:MM
        if tb["tod_start"] is not None or tb["tod_end"] is not None:
            rows = [r for r in rows if self._row_matches_tod(r["start_s"], r["end_s"], tb["tod_start"], tb["tod_end"])]

        if subject:
            rows = [r for r in rows if matches_subject(subject, r["text"], json.loads(r["attributes"]), r["class_name"], r["status"])]

        # If Observation search for a moving vehicle/class (like bus/cart) yields 0, also check Episodes
        if not rows and kind == "Observation" and norm_cls in {"bus", "cart", "car"} and not event_type and not entity_id:
            fb_kw = keyword or class_name
            fb = self.search_time_window(
                collection="episodes",
                date_start=date_start,
                date_end=date_end,
                relative_time=relative_time,
                time_of_day_start=time_of_day_start,
                time_of_day_end=time_of_day_end,
                session_ids=session_ids,
                place_query=place_query,
                place_ids=resolved_places or None,
                keyword=fb_kw,
                dates=dates, subject=subject,
                reference_time=reference_time,
                limit=limit,
            )
            if fb["matched_count"] > 0:
                fb["filter"]["note"] = (fb["filter"].get("note") or "") + "（静态物体观测中无该类记录，已自动回退检索动态事件 episodes）"
                return fb

        total = len(rows)
        formatted = [self._format_node(r) for r in rows[:max(1, limit) if limit is not None else None]]
        return {
            "collection": collection,
            "filter": effective_filter(),
            "matched_count": total,
            "returned_count": len(formatted),
            "records": formatted,
        }

    # ------------------------------------------------------------------
    # Tool Family 2: Cross-session aggregation
    # ------------------------------------------------------------------
    def _inventory(self, class_name, place_query, place_ids, polygon_xy):
        """Query live physical identities at their map positions; cite their latest frames."""
        category = _normalize_class(class_name)
        regions = list(place_ids or [])
        unknown = False
        if not regions and place_query and place_query.strip() not in PARK_WIDE_PLACE_TERMS:
            regions = [p["place_id"] for p in self.resolve_place(place_query)["matched"]]
            unknown = not regions
        if polygon_xy is not None and len(polygon_xy) < 3:
            raise ValueError("地图多边形至少需要三个顶点")
        seq = self.recordings[-1]["seq_no"]
        records = []
        adjacent = 0
        if category == "two_wheeler_parking":
            source = self.db.execute(
                """SELECT o.*, o.place_id AS map_place, o.x AS mx, o.y AS my, o.z AS mz
                   FROM nodes o WHERE kind='Observation' AND class_name=? AND session_id=?""",
                (category,self.recordings[-1]["session_id"]))
        else:
            source = self.db.execute(
            """SELECT o.*, c.place_id AS map_place, c.x AS mx, c.y AS my, c.z AS mz
               FROM current_objects c JOIN nodes o ON o.id=c.observation_id
               WHERE (? IS NULL OR o.class_name=?) ORDER BY c.entity_id""", (category, category)
            )
        for r in source:
            if unknown or regions and r["map_place"] not in regions:
                continue
            if polygon_xy and not polygon_contains((r["mx"], r["my"]), polygon_xy):
                continue
            adjacent += int(json.loads(r["attributes"]).get("location", {}).get("basis") == "reviewed_adjacent")
            records.append(self._format_node(dict(r, place_id=r["map_place"], x=r["mx"], y=r["my"], z=r["mz"])))
        note = f"截至第 {seq} 期，每件实物只计一次。固定设施沿用已确认的位置，可移动物体只计本期已观测的单体。"
        if category == "two_wheeler_parking":
            note = f"第 {seq} 期只统计集中停放的位置，无法按组内轨迹确定车辆数量。"
        if regions and adjacent:
            note += f"含分区旁复核确认的 {adjacent} 个物体，地图框选仍按实际位置。"
        if unknown:
            note = f"地点“{place_query}”未匹配到园区区域。"
        return records, dict(collection="observations", current_state=True, seq_no=seq,
                             observed_this_visit=sum(r["seq_no"] == seq for r in records),
                             place_ids=regions, class_name=category, adjacent_count=adjacent if regions else 0, note=note)

    def aggregate_memory(
        self,
        mode: str,
        collection: str = "episodes",
        entity_id: str | None = None,
        class_name: str | None = None,
        keyword: str | None = None,
        place_query: str | None = None,
        place_ids: list[str] | None = None,
        date_start: str | None = None,
        date_end: str | None = None,
        relative_time: str | None = None,
        time_of_day_start: str | None = None,
        time_of_day_end: str | None = None,
        change_type: str | None = None,
        event_type: str | None = None,
        reference_time: str | None = None,
        dates: list[str] | None = None,
        subject: str | None = None,
        session_ids: list[str] | None = None,
        polygon_xy: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        """Cross-session aggregation: mode in ('lifecycle', 'count', 'frequency', 'pattern')."""
        if mode not in ("lifecycle", "count", "frequency", "pattern"):
            raise ValueError(f"Unsupported aggregation mode: {mode}")

        current = (mode == "count" and collection == "observations" and session_ids is None
                   and not any((entity_id, keyword, date_start, date_end, relative_time, time_of_day_start,
                                time_of_day_end, change_type, event_type, dates, subject, reference_time))
                   and has_state(self.db))
        if polygon_xy is not None and not current:
            raise ValueError("历史空间查询请使用地图框选检索")
        if current:
            records, filt_meta = self._inventory(class_name, place_query, place_ids, polygon_xy)
        elif entity_id:
            obs_rows = [
                self._format_node(dict(r))
                for r in self.db.execute(
                    "SELECT * FROM nodes WHERE kind='Observation' AND entity_id=? ORDER BY session_id, start_s",
                    (entity_id,),
                ).fetchall()
            ]
            ep_rows = [
                self._format_node(dict(r))
                for r in self.db.execute(
                    "SELECT * FROM nodes WHERE kind='Episode' AND (entity_id=? OR json_extract(attributes,'$.related_entity_id')=?) ORDER BY session_id, start_s",
                    (entity_id, entity_id),
                ).fetchall()
            ]
            records = obs_rows if collection == "observations" else (ep_rows or obs_rows)
            filt_meta = {"entity_id": entity_id}
        else:
            res = self.search_time_window(
                collection=collection,
                date_start=date_start,
                date_end=date_end,
                relative_time=relative_time,
                time_of_day_start=time_of_day_start,
                time_of_day_end=time_of_day_end,
                place_query=place_query,
                place_ids=place_ids,
                class_name=class_name,
                keyword=keyword,
                change_type=change_type,
                event_type=event_type,
                reference_time=reference_time,
                limit=None, dates=dates, subject=subject, session_ids=session_ids,
            )
            records = res["records"]
            filt_meta = res["filter"]

        if mode == "count":
            if collection == "observations" and _normalize_class(class_name) != "two_wheeler_parking" and not entity_id:
                records = [r for r in records if r["class_name"] != "two_wheeler_parking"]
            unique_entities: dict[str, dict[str, Any]] = {}
            by_session_entities: dict[str, set[str]] = defaultdict(set)
            by_place_entities: dict[str, set[str]] = defaultdict(set)
            by_date_entities: dict[str, set[str]] = defaultdict(set)
            members = {(r["session_id"], k) for r in records for k in r.get("observed_member_ids", [])}
            included = set(filt_meta.get("place_ids", []))
            # A group center can be inside a polygon while an end member is outside.
            outside = {}
            if members and included:
                for row in self.db.execute("SELECT * FROM nodes WHERE kind='Observation'"):
                    key = (row["session_id"], row["entity_id"])
                    if key in members and row["place_id"] and row["place_id"] not in included:
                        outside[key] = self._format_node(dict(row))
            for r in records:
                # A group can include members with separate observations in the same frame.
                keys = r.get("observed_member_ids") or [r["entity_id"] or r["id"]]
                for key in keys:
                    if (r["session_id"], key) in outside:
                        continue
                    unique_entities.setdefault(key, r)
                    if r["session_id"]:
                        by_session_entities[r["session_id"]].add(key)
                    if r["place_name"]:
                        by_place_entities[r["place_name"]].add(key)
                    if r["date"]:
                        by_date_entities[r["date"]].add(key)
            return {
                "mode": "count",
                "filter": filt_meta,
                "total_records": len(records),
                "unique_entity_count": len(unique_entities),
                "including_group_neighbors": len(unique_entities.keys() | {k for _, k in outside}),
                "outside_members": list(outside.values())[:8],
                "by_session": {sid: len(s) for sid, s in sorted(by_session_entities.items())},
                "by_date": {d: len(s) for d, s in sorted(by_date_entities.items())},
                "by_place": dict(Counter({p: len(s) for p, s in by_place_entities.items()}).most_common()),
                "sample_entities": list({v["id"]: v for v in unique_entities.values()}.values())[:32 if current else 15],
                "unlinked_episodes": sum(r["kind"] == "Episode" and not r["entity_id"] for r in records),
                "peak_visible": max((r.get("max_visible") or r.get("cart_count") or 0 for r in records), default=0),
            }

        if mode == "lifecycle":
            if not records:
                return {"mode": "lifecycle", "filter": filt_meta, "found": False, "record_count": 0}
            dates = sorted({r["date"] for r in records if r["date"]})
            sessions = sorted({r["session_id"] for r in records if r["session_id"]})
            span_days = None
            if len(dates) >= 2:
                d0 = datetime.strptime(dates[0], "%Y-%m-%d")
                d1 = datetime.strptime(dates[-1], "%Y-%m-%d")
                span_days = (d1 - d0).days + 1
            elif len(dates) == 1:
                span_days = 1
            changes = [r for r in records if r.get("change_type")]
            per_session_counts = Counter(r["session_id"] for r in records if r["session_id"])
            return {
                "mode": "lifecycle",
                "filter": filt_meta,
                "found": True,
                "record_count": len(records),
                "unique_entities": len({r["entity_id"] or r["id"] for r in records}),
                "first_seen": records[0],
                "last_seen": records[-1],
                "observed_dates": dates,
                "present_dates": sorted({r["date"] for r in records if r["date"] and r.get("change_type") != "departed"}),
                "first_present": next((r for r in records if r.get("change_type") != "departed"), None),
                "first_finished": next((r for r in records if r.get("sculpture_state") == "finished_unwrapped"
                                       or "已拆膜" in r["text"]), None),
                "observed_days_count": len(dates),
                "span_days_inclusive": span_days,
                "observed_sessions_count": len(sessions),
                "total_patrols_in_db": len(self.recordings),
                "per_session_counts": dict(sorted(per_session_counts.items())),
                "change_events": changes[:15],
                "samples": records[:15],
            }

        if mode == "frequency":
            # Reviews of the same encounter use a common ID, even if seen in multiple crops.
            encounters = {}
            for r in records:
                key = r.get("encounter_id") or r["id"]
                encounters.setdefault((r["session_id"], key), r)
            records = list(encounters.values())
            by_session = Counter(r["session_id"] for r in records if r["session_id"])
            by_date = Counter(r["date"] for r in records if r["date"])
            by_place = Counter(r["place_name"] or "未定区域" for r in records)
            dates = sorted(by_date)
            span_days = (
                (datetime.strptime(dates[-1], "%Y-%m-%d") - datetime.strptime(dates[0], "%Y-%m-%d")).days + 1
                if dates
                else 0
            )
            return {
                "mode": "frequency",
                "filter": filt_meta,
                "total_occurrences": len(records),
                "distinct_sessions": len(by_session),
                "total_patrols_in_db": len(self.recordings),
                "distinct_days": len(by_date),
                "span_days_inclusive": span_days,
                "first_occurrence": records[0] if records else None,
                "last_occurrence": records[-1] if records else None,
                "by_date": dict(sorted(by_date.items())),
                "by_session": dict(sorted(by_session.items())),
                "by_place": dict(by_place.most_common()),
                "samples": records[:12],
            }

        # mode == "pattern"
        if not records:
            return {
                "mode": "pattern",
                "filter": filt_meta,
                "total_records": 0,
                "note": "在当前检索范围内未找到任何匹配记录，因此无法总结规律。",
            }
        by_hour = Counter()
        by_bucket = Counter()
        by_weekday = Counter()
        by_place = Counter()
        session_routes: dict[str, list[str]] = defaultdict(list)
        for r in records:
            if r["start_time"]:
                dt = datetime.strptime(r["start_time"], "%Y-%m-%d %H:%M:%S")
                by_hour[f"{dt.hour:02d}:00-{dt.hour + 1:02d}:00"] += 1
                by_bucket[_time_bucket(dt.hour)] += 1
                by_weekday[WEEKDAYS_ZH[dt.weekday()]] += 1
            pname = r["place_name"] or "未定区域"
            by_place[pname] += 1
            if r["session_id"]:
                seq_list = session_routes[r["session_id"]]
                if not seq_list or seq_list[-1] != pname:
                    seq_list.append(pname)

        # Normalize against patrol schedule distribution so LLM knows baseline sampling hours!
        scope = [r for r in self.recordings if r["session_id"] in filt_meta.get("session_ids", self.rec_by_sid)]
        patrol_hours = Counter(f"{r['hour']:02d}:00-{r['hour'] + 1:02d}:00" for r in scope)
        patrol_buckets = Counter(r["time_bucket"] for r in scope)
        # Split actual footage at hour boundaries (e.g. a patrol starting at 10:59).
        seconds = Counter()
        for session in scope:
            t = session["start_s"]
            while t < session["end_s"]:
                hour = datetime.fromtimestamp(t, PARK_TZ).replace(minute=0, second=0, microsecond=0)
                end = min(session["end_s"], (hour + timedelta(hours=1)).timestamp())
                seconds[f"{hour.hour:02d}:00-{hour.hour+1:02d}:00"] += end - t
                t = end
        # Provide exemplars for each time bucket and place instead of only day one.
        samples = []
        for bucket, _ in by_hour.most_common(4):
            samples.append(next(r for r in records if r["start_time"] and r["start_time"][11:13] == bucket[:2]))
        for area, _ in by_place.most_common(5):
            samples.append(next(r for r in records if (r["place_name"] or "未定区域") == area))


        return {
            "mode": "pattern",
            "filter": filt_meta,
            "total_records": len(records),
            "distinct_sessions_with_hits": len(session_routes),
            "total_patrols_in_db": len(self.recordings),
            "by_hour": dict(sorted(by_hour.items())),
            "patrol_baseline_by_hour": dict(sorted(patrol_hours.items())),
            "minutes_by_hour": {h:round(n/60, 2) for h,n in seconds.items()},
            "by_time_bucket": dict(by_bucket.most_common()),
            "patrol_baseline_by_bucket": dict(patrol_buckets.most_common()),
            "by_weekday": dict(by_weekday.most_common()),
            "by_place": dict(by_place.most_common()),
            "routes_per_session": {sid: " -> ".join(route) for sid, route in sorted(session_routes.items())},
            "motion_by_place": dict(Counter(r["place_name"] for r in records if r["class_name"] == "dynamic_object_motion").most_common()),
            "by_kind": dict(Counter(r["class_name"] for r in records)),
            "samples": samples,
        }

    # ------------------------------------------------------------------
    # Entity timeline & spatial neighborhood helpers
    # ------------------------------------------------------------------
    def get_entity_history(self, entity_id: str) -> dict[str, Any]:
        ent = self.db.execute("SELECT * FROM nodes WHERE id=? AND kind='Entity'", (entity_id,)).fetchone()
        obs = [
            self._format_node(dict(r))
            for r in self.db.execute(
                "SELECT * FROM nodes WHERE kind='Observation' AND entity_id=? ORDER BY session_id, start_s",
                (entity_id,),
            ).fetchall()
        ]
        eps = [
            self._format_node(dict(r))
            for r in self.db.execute(
                "SELECT * FROM nodes WHERE kind='Episode' AND (entity_id=? OR json_extract(attributes,'$.related_entity_id')=?) ORDER BY session_id, start_s",
                (entity_id, entity_id),
            ).fetchall()
        ]
        return {
            "entity": self._format_node(dict(ent)) if ent else None,
            "observations_count": len(obs),
            "observations": obs,
            "linked_episodes": eps,
        }

    def search_nearby(
        self,
        center_xy: list[float],
        radius_m: float = 8.0,
        collection: str = "episodes",
        session_id: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        res = self.mem.call(
            "P03",
            {"center": [float(center_xy[0]), float(center_xy[1])], "radius_m": float(radius_m)},
            {"collection": collection},
            {"limit": 200},
        )
        rows = res["records"]
        if session_id:
            rows = [r for r in rows if r["session_id"] == session_id]
        return {
            "center_xy": center_xy,
            "radius_m": radius_m,
            "matched_count": len(rows),
            "records": [{**self._format_node(r), "distance_m": round(r["distance_m"], 2)} for r in rows[:limit]],
        }

    # ------------------------------------------------------------------
    # Tool Family 3: Image-intent routing
    # ------------------------------------------------------------------
    def _ensure_clip(self):
        if self._clip is None:
            from memory_visual import Clip

            dev = os.environ.get("DAAAM_QA_CLIP_DEVICE", self.device)
            self._clip = Clip(dev)
        return self._clip

    def _build_clip_cache(self, kind: str, class_name: str | None = None):
        import numpy as np

        clip = self._ensure_clip()
        rows_out = []
        vecs = []
        batch = []

        def flush():
            if batch:
                vecs.extend(clip.encode(images=[img for _, img in batch]))
                rows_out.extend(r for r, _ in batch)
                batch.clear()

        if kind == "View":
            # Dense trajectory samples are for route display and coverage, not CLIP reference imagery.
            rows = self.db.execute(
                """SELECT * FROM nodes WHERE kind='View'
                   AND json_extract(attributes,'$.source') IS NOT 'session_poses' ORDER BY id"""
            ).fetchall()[::3]
            # Reuse localized camera views from later patrols. A position assigned
            # to a landmark, object or zone centroid is not a camera pose.
            for row in self.db.execute(
                """SELECT * FROM nodes WHERE kind='Episode' AND place_id IS NOT NULL
                   AND json_extract(attributes,'$.position_source')='camera_pose'
                   AND json_extract(attributes,'$.frame') IS NOT NULL ORDER BY id"""
            ):
                stem = f"{json.loads(row['attributes'])['frame']:06d}"
                frames = [ref for ref in json.loads(row["evidence_refs"]) if Path(ref).stem == stem]
                if frames:
                    rows.append({**dict(row), "evidence_refs": json.dumps(frames[:1])})
        else:
            rows = self.db.execute(
                "SELECT * FROM nodes WHERE kind='Observation' AND (? IS NULL OR class_name=?) ORDER BY id",
                (class_name, class_name),
            ).fetchall()

        for row in rows:
            ev = json.loads(row["evidence_refs"])
            if not ev:
                continue
            p = (PROJECT / ev[-1]).resolve()
            if not p.is_file():
                continue
            attrs = json.loads(row["attributes"])
            box = attrs.get("bbox_2d") if kind == "Observation" else None
            try:
                img = clip.image(p, box)
            except Exception:
                continue
            batch.append((dict(row), img))
            if len(batch) >= 16:
                flush()
        flush()
        if not vecs:
            return None, []
        mat = np.asarray(vecs, dtype=np.float32)
        mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
        return mat, rows_out

    def search_by_image(
        self,
        intent: str,
        image_path: str | None = None,
        polygon_xy: list[list[float]] | None = None,
        place_query: str | None = None,
        class_name: str | None = None,
        keyword: str | None = None,
        collection: str = "episodes",
        top_k: int = 5,
        subject: str | None = None,
        relative_time: str | None = None, date_start: str | None = None, date_end: str | None = None,
        time_of_day_start: str | None = None, time_of_day_end: str | None = None,
        session_ids: list[str] | None = None, dates: list[str] | None = None,
    ) -> dict[str, Any]:
        """Route image queries by intent:
        - 'map_region': spatial P04 polygon search (or landmark place_query fallback)
        - 'scene_to_place': CLIP visual localization over reference Views -> place_id
        - 'object_to_class': CLIP over Observation crops + park-wide class deduplicated count
        """
        if intent == "map_region":
            if polygon_xy:
                # Flatten extra nesting if model passed [[[x,y],...]]
                if len(polygon_xy) == 1 and isinstance(polygon_xy[0], list) and polygon_xy[0] and isinstance(polygon_xy[0][0], list):
                    polygon_xy = polygon_xy[0]
                clean_poly = [[float(pt[0]), float(pt[1])] for pt in polygon_xy if isinstance(pt, (list, tuple)) and len(pt) >= 2]
                if len(clean_poly) >= 3:
                    recs = []
                    offset = 0
                    scoped = None
                    if any((relative_time,date_start,date_end,time_of_day_start,time_of_day_end,session_ids,dates)):
                        scoped = self.search_time_window(
                            collection=collection, subject=subject, relative_time=relative_time,
                            date_start=date_start, date_end=date_end, session_ids=session_ids, dates=dates,
                            time_of_day_start=time_of_day_start,time_of_day_end=time_of_day_end,limit=None)
                        selected_ids = {r["id"] for r in scoped["records"]}
                    while True:
                        res = self.mem.call("P04", {"polygon_xy": clean_poly}, {"collection": collection},
                                            {"limit": 500, "offset": offset})
                        for row in res["records"]:
                            if scoped is not None and row["id"] not in selected_ids:
                                continue
                            if subject:
                                from qa_evidence import matches_subject
                                if not matches_subject(subject, row["text"], row["attributes"], row["class_name"], row.get("status")):
                                    continue
                            elif keyword and not any(t in row["text"] for t in _expand_keywords(keyword)):
                                continue
                            recs.append(self._format_node(row))
                        offset += len(res["records"])
                        if offset >= res["matched_count"] or not res["records"]:
                            break
                    recs.sort(key=lambda r: r["start_time"] or "", reverse=True)
                    return {
                        "intent": "map_region",
                        "method": "P04_polygon",
                        "matched_count": len(recs),
                        "filter": scoped["filter"] if scoped else None,
                        "records": recs if subject else recs[:25],
                    }
            if polygon_xy is not None:
                raise ValueError("地图多边形至少需要三个有效顶点")
            if place_query:
                return {
                    "intent": "map_region",
                    "method": "place_alias",
                    "result": self.search_time_window(collection=collection, place_query=place_query, keyword=keyword),
                }
            raise ValueError("map_region requires polygon_xy or place_query")

        if not image_path or not Path(image_path).is_file():
            if intent == "object_to_class" and class_name:
                return {
                    "intent": "object_to_class",
                    "method": "class_only",
                    "park_wide_count": self.aggregate_memory("count", collection="observations", class_name=class_name),
                }
            raise ValueError(f"Image file not found: {image_path}")

        import numpy as np
        from PIL import Image

        clip = self._ensure_clip()
        img = Image.open(image_path).convert("RGB")
        qvec = clip.encode(images=[clip.transform(img)])[0]
        qvec = qvec / max(float(np.linalg.norm(qvec)), 1e-12)

        if intent == "scene_to_place":
            if self._view_matrix is None:
                self._view_matrix, self._view_rows = self._build_clip_cache("View")
            if self._view_matrix is None:
                return {"intent": "scene_to_place", "matched_places": [], "note": "无可用参考视角图"}
            scores = np.einsum("ij,j->i", self._view_matrix, qvec)
            order = np.argsort(-scores)[: max(top_k * 3, 10)]
            by_place: dict[str, dict[str, Any]] = {}
            for idx in order:
                row = self._view_rows[int(idx)]
                pid = row["place_id"]
                sim = round(float(scores[int(idx)]), 4)
                if pid and pid not in by_place:
                    by_place[pid] = {
                        "place_id": pid,
                        "place_name": self.places[pid]["name"],
                        "similarity": sim,
                        "best_view_id": row["id"],
                        "position_m": [round(row["x"], 2), round(row["y"], 2), round(row["z"], 2)],
                        "evidence_ref": json.loads(row["evidence_refs"])[0],
                    }
                if len(by_place) >= top_k:
                    break
            return {"intent": "scene_to_place", "matched_places": list(by_place.values())}

        if intent == "object_to_class":
            wanted = _normalize_class(class_name)
            if self._obs_matrix is None or self._obs_class != wanted:
                self._obs_matrix, self._obs_rows = self._build_clip_cache("Observation", wanted)
                self._obs_class = wanted
            matches = []
            cls_votes = Counter()
            if self._obs_matrix is not None:
                scores = np.einsum("ij,j->i", self._obs_matrix, qvec)
                order = np.argsort(-scores)[: max(top_k * 4, 20)]
                seen_eids = set()
                for idx in order:
                    row = self._obs_rows[int(idx)]
                    eid = row["entity_id"]
                    if eid in seen_eids:
                        continue
                    seen_eids.add(eid)
                    sim = round(float(scores[int(idx)]), 4)
                    cls_votes[row["class_name"]] += sim
                    matches.append({**self._format_node(row), "similarity": sim})
                    if len(matches) >= top_k:
                        break
            inferred_cls = _normalize_class(class_name) or (cls_votes.most_common(1)[0][0] if cls_votes else None)
            park_count_full = (
                self.aggregate_memory("count", collection="observations", class_name=inferred_cls)
                if inferred_cls
                else None
            )
            park_count_compact = None
            if isinstance(park_count_full, dict):
                park_count_compact = {
                    "unique_entity_count": park_count_full.get("unique_entity_count", 0),
                    "total_records": park_count_full.get("total_records", 0),
                    "by_place": park_count_full.get("by_place", {}),
                }
            compact_matches = [
                {
                    "id": m["id"],
                    "kind": m["kind"],
                    "session_id": m["session_id"],
                    "start_time": m["start_time"],
                    "place_name": m["place_name"],
                    "class_name": m["class_name"],
                    "class_zh": m["class_zh"],
                    "similarity": m["similarity"],
                    "text": (m.get("text") or "")[:70],
                    "evidence_refs": m.get("evidence_refs", [])[:1],
                }
                for m in matches[:5]
            ]
            return {
                "intent": "object_to_class",
                "inferred_class": inferred_cls,
                "inferred_class_zh": LABEL.get(inferred_cls, inferred_cls) if inferred_cls else None,
                "unique_entity_count": park_count_compact["unique_entity_count"] if park_count_compact else 0,
                "filter": park_count_full.get("filter") if park_count_full else None,
                "park_wide_count": park_count_compact,
                "sample_entities": park_count_full["sample_entities"] if park_count_full else [],
                "top_visual_matches": compact_matches,
            }

        raise ValueError(f"Unsupported image intent: {intent}")
