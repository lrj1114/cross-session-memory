"""Local, append-only question, answer and correction log for the park viewer."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import sqlite3
import sys
import tempfile
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from qa_image import MAX_ENCODED, ImageSearch, decode_upload
from v4_review import same_local_origin

ALLOWED_EVIDENCE_ROOTS = (
    Path(__file__).resolve().parents[2],
    Path("/nvme/jialianzheng/park-memory").resolve(),
)

MULTI_EXAMPLES = [
    # 一、精确时间检索（Exact Time）
    {"category": "一、精确时间检索", "question": "玻璃门前的大量灭火器是什么时候出现的？玻璃门前的大量灭火器是什么时候清理走的？"},
    {"category": "一、精确时间检索", "question": "哪一天哪个时段，你路过草地的时候看到园丁在浇花？"},
    {"category": "一、精确时间检索", "question": "停在雕塑对面停车位白色汽车，今天什么时候开走的？"},
    {"category": "一、精确时间检索", "question": "升旗广场旁边的雕塑，哪一天建完的？"},
    # 二、搜索时间段（Time Window / Period）
    {"category": "二、搜索时间段", "question": "玻璃门口的卸货作业，一般是在哪个时间段进行的？"},
    {"category": "二、搜索时间段", "question": "昨天上午，升旗广场是否出现过人群聚集？"},
    {"category": "二、搜索时间段", "question": "草地岔路这个区域，最近一次进行施工是在什么时间段？"},
    # 三、搜索地点（Spatial / Location Search）
    {"category": "三、搜索地点", "question": "半小时前你看到的那个蓝色小推车，现在停在园区的哪里？"},
    {"category": "三、搜索地点", "question": "今天上午有人在推小推车运送物资，他们最后是在哪条路上停下来的？"},
    {"category": "三、搜索地点", "question": "昨天巡逻时发现有一个消防栓周围存在物体聚集（被杂物遮挡），具体是在哪个位置？"},
    {"category": "三、搜索地点", "question": "最近的施工地点在哪里？"},
    # 四、计数能力（Counting）
    {"category": "四、计数能力", "question": "昨天下午 16:00，升旗广场西侧的草地岔路口一共摆放了多少个交通锥？"},
    {"category": "四、计数能力", "question": "今天上午 08:00 到 12:00，园区停车场里一共停进来过几辆大巴车？"},
    {"category": "四、计数能力", "question": "你今天在这条路上看到多少辆蓝色小推车？"},
    {"category": "四、计数能力", "question": "8月14日、8月18日、8月27日，玻璃门入口放了多少个灭火器？"},
    {"category": "四、计数能力", "question": "园区有多少个这样的消防柜？"},
    # 五、记频次/时长能力（Frequency Tracking）
    {"category": "五、记频次/时长能力", "question": "本周一到周五，小卖部卸了几次货？"},
    {"category": "五、记频次/时长能力", "question": "所有巡逻中，碰到过多少次推垃圾车的保洁员？"},
    {"category": "五、记频次/时长能力", "question": "过去三天里，小花园和雕塑之间的小路上，出现过几次人群聚集？"},
    {"category": "五、记频次/时长能力", "question": "这个月以来，玻璃门前的消防栓附近，发生过几次因为卸货导致的临时通道堵塞？"},
    {"category": "五、记频次/时长能力", "question": "玻璃门入口处的大量消防栓，堆积了多少天？"},
    {"category": "五、记频次/时长能力", "question": "雕塑建成施工了多久？"},
    # 六、总结规律（Pattern & Routine Summarization）
    {"category": "六、总结规律", "question": "根据你所有巡逻的观察，大巴车在园区内的出现有什么时间规律？"},
    {"category": "六、总结规律", "question": "根据你所有巡逻的观察，大巴车在园区内的出现有什么路线规律？"},
    {"category": "六、总结规律", "question": "路上行人比较多的时段是什么时段？"},
    {"category": "六、总结规律", "question": "玻璃门入口处通常什么时段会碰到卸货？"},
]

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from workspace_paths import patrol_qa_db  # noqa: E402

DB = ROOT / "runs/memory-v41.sqlite3"
if not DB.is_file():
    DB = ROOT / "runs/memory-v4.sqlite3"
PUBLISHED_DB = patrol_qa_db(DB)
LOG = ROOT / "runs/qa-history.sqlite3"
CATEGORIES = {
    "place": "地点归属有误",
    "time": "前后顺序或日期有误",
    "relation": "物体与事件关系有误",
    "missing": "漏掉了记录",
    "evidence": "证据不符",
    "intent": "理解错了问题",
    "other": "其他问题",
}
GUIDANCE = {
    "place": "核对观测时的坐标和相邻分区，检查地点别名。",
    "time": "核对录制期次和起止时间，区分先后关系与时间重叠。",
    "relation": "核对实体 ID 和原始关系边，检查是否把附近出现误作直接参与。",
    "missing": "用事件或物体编号回查原始记录，检查日期筛选、同义词与分页。",
    "evidence": "逐张核对原帧、框和复核状态，必要时修订来源记录后重建索引。",
    "intent": "检查问题中的指代、上轮编号和实际执行的检索步骤。",
    "other": "对照原问题、检索步骤和引用，复测后再标记已解决。",
}


def packed(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)


def now():
    return datetime.now(UTC).isoformat()


def string_field(data, key, limit, required=False):
    text = data.get(key, "")
    if not isinstance(text, str) or len(text) > limit or (required and not text.strip()):
        raise ValueError(f"{key} 格式或长度无效")
    return text.strip()


def _patrol_scope(filt, seq):
    """Only label the sessions selected by this call, including an empty selection."""
    sessions = filt.get("session_ids")
    if sessions is None:
        n = filt.get("matched_sessions_count")
        return f"符合时间条件的巡逻 {n} 期" if n is not None else ""
    if not sessions:
        return "无符合时间条件的巡逻"
    if not all(s in seq for s in sessions):
        return f"符合时间条件的巡逻 {len(set(sessions))} 期"
    spans = []
    for n in sorted({seq[s] for s in sessions}):
        if spans and spans[-1][1] + 1 == n:
            spans[-1][1] = n
        else:
            spans.append([n, n])
    nums = "、".join(str(a) if a == b else f"{a}–{b}" for a, b in spans)
    return f"第 {nums} 期巡逻"


def _trace_time(args, filt, seq):
    """Separate the user's clock expression from the time bounds used by the query."""
    from retrieval_v2 import PARK_TZ

    lines = []
    start, end = args.get("time_of_day_start"), args.get("time_of_day_end")
    point = start if start and start == end else ""
    relative = args.get("relative_time")
    ref = filt.get("reference_time")
    if relative or point:
        request = " ".join(str(item) for item in (relative, point) if item)
        if ref and relative:
            anchor = "指定参考时间" if args.get("reference_time") else "参考时间为最新巡逻结束时间"
            request += f"  ·  {anchor} {ref}"
        lines.append("查询时间  " + request)

    bounds = []
    dates = filt.get("dates")
    a, b = filt.get("date_start"), filt.get("date_end")
    if dates:
        bounds.append("、".join(dates))
    elif a or b:
        bounds.append(a if a == b else f"{a or '不限'} 至 {b or '不限'}")
    window = (filt.get("start_s"), filt.get("end_s"))
    if any(value is not None for value in window):
        stamps = [
            datetime.fromtimestamp(value, PARK_TZ).strftime("%Y-%m-%d %H:%M:%S")
            if value is not None else "不限" for value in window
        ]
        bounds.append(" 至 ".join(stamps))

    lo, hi = filt.get("tod_start"), filt.get("tod_end")
    if lo is not None or hi is not None:
        limits = (0 if lo is None else lo, 1440 if hi is None else hi)
        bounds.append("–".join(f"{m // 60:02d}:{m % 60:02d}" for m in limits))
    # Older tools may echo the original clock in time_of_day. It is not the applied range.
    notes = []
    for text in (filt.get("note") or "").split("；"):
        if not text or (relative and ref and text.startswith("相对时间") and text.endswith("锚定")):
            continue
        if point and lo is not None and hi is not None and text.startswith("单时刻"):
            continue
        notes.append(text.replace("动态事件 episodes", "动态事件"))
    if notes:
        lines.append("。".join(notes))
    patrols = _patrol_scope(filt, seq)
    if patrols:
        bounds.append(patrols)
    if bounds:
        lines.append("实际检索  " + "  ·  ".join(bounds))
    return lines


def _trace_totals(summary, collection, scoped):
    """A record, a distinct physical object and a citation can have different counts."""
    items = []
    for field in ("matched_count", "total_records", "record_count", "total_occurrences"):
        if summary.get(field) is not None:
            kind = {"observations": "物体观测", "episodes": "事件记录", "entities": "物体档案"}.get(collection, "记录")
            items.append(f"{kind} {summary[field]} 条")
            break
    unique = summary.get("unique_entity_count")
    if collection == "episodes":
        # Unlinked episodes have distinct record IDs, not distinct vehicles or people.
        if summary.get("peak_visible"):
            items.append(f"同框最多可见 {summary['peak_visible']} 个")
    elif unique is not None:
        items.append(("区内" if scoped else "") + f"去重后 {unique} 个")
        group = summary.get("including_group_neighbors")
        if group is not None and group > unique:
            items.append(f"含相邻分区的同组物体共 {group} 个")
    if summary.get("total_sessions") is not None:
        items.append(f"巡逻 {summary['total_sessions']} 期")
    return "  ·  ".join(items)


class QAService:
    def __init__(self, db_path=PUBLISHED_DB, log=LOG):
        self.db_path = Path(db_path).resolve()
        self.log = Path(log).resolve()
        if self.db_path == self.log:
            raise ValueError("问答日志与记忆索引必须分开")
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as con:
            con.executescript("""
            CREATE TABLE IF NOT EXISTS answers(
                id TEXT PRIMARY KEY, asked TEXT NOT NULL, question TEXT NOT NULL,
                parent TEXT REFERENCES answers, input TEXT NOT NULL,
                snapshot TEXT NOT NULL, result TEXT NOT NULL, signature TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS qa_matching ON answers(signature);
            CREATE TABLE IF NOT EXISTS feedback(
                seq INTEGER PRIMARY KEY, answer_id TEXT NOT NULL REFERENCES answers,
                saved TEXT NOT NULL, status TEXT NOT NULL, category TEXT NOT NULL,
                note TEXT NOT NULL, correction TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS qa_revisions ON feedback(answer_id,seq);
            """)
        self.filekey = None
        self.images = ImageSearch()
        self.catalog = None
        self._vlm_agent = None
        self._vlm_snap = None
        self._codes_cache = None
        self._codes_snap = None

    def _get_codes(self, snap):
        if self._codes_snap != snap or self._codes_cache is None:
            from park_qa import _Question
            from retrieval import Memory

            with Memory(self.db_path) as mem:
                q = _Question(mem, {})
                self._codes_cache = (q.codes, q.places, q.seq)
                self._codes_snap = snap
        return self._codes_cache

    def _get_vlm_agent(self, snap):
        if self._vlm_snap != snap or self._vlm_agent is None:
            from vlm_qa import VLMQAAgent

            clip_dev = os.environ.get("DAAAM_QA_CLIP_DEVICE", "cpu")
            self._vlm_agent = VLMQAAgent(db_path=self.db_path, clip_device=clip_dev)
            self._vlm_snap = snap
        return self._vlm_agent

    def _use_vlm(self):
        if os.environ.get("PARK_QA_ENGINE") == "legacy":
            return False
        try:
            with closing(sqlite3.connect(self.db_path.as_uri() + "?mode=ro", uri=True)) as con:
                cnt = con.execute("SELECT count(*) FROM recordings").fetchone()[0]
                return cnt > 2 or os.environ.get("PARK_QA_ENGINE") == "vlm"
        except Exception:
            return False

    def _enrich_vlm_result(self, raw_res, snap):
        from park_qa import CHANGE, LABEL, STATUS, _name, _title
        from retrieval_v2 import CLASS_SYNONYMS

        codes, places, seq = self._get_codes(snap)
        citations = []
        with closing(sqlite3.connect(self.db_path.as_uri() + "?mode=ro", uri=True)) as con:
            con.row_factory = sqlite3.Row
            for c in raw_res.get("citations", []):
                cid = c.get("id")
                if not cid:
                    continue
                row = con.execute("SELECT * FROM nodes WHERE id=?", (cid,)).fetchone()
                if row is None:
                    continue
                r = dict(row)
                attrs = json.loads(r["attributes"])
                ev_refs = json.loads(r["evidence_refs"])
                r["attributes"] = attrs
                r["evidence_refs"] = ev_refs
                is_ep = r["kind"] == "Episode"
                code = codes.get(r["id"] if is_ep else r["entity_id"]) or ("E?" if is_ep else "O?")
                title_body = _title(r) if is_ep else _name(r)
                relation = c.get("relation", "检索证据")
                if relation == "卸货线索（未确认）":
                    title_body = "待核线索"
                elif relation == "货物转移":
                    title_body = "货物转移"
                pname = places[r["place_id"]]["name"] if r["place_id"] in places else "区域未定"
                if (attrs.get("location") or {}).get("basis") == "reviewed_adjacent":
                    pname += "旁"
                s_no = seq.get(r["session_id"], "?")
                t_label = f"第 {s_no} 次巡逻 · {c.get('start_time') or ''}".strip(" ·")
                st_label = STATUS.get(r["status"], r["status"])
                citations.append(
                    {
                        "id": r["id"],
                        "kind": r["kind"],
                        "entity_id": r["entity_id"],
                        "place_id": r["place_id"],
                        "session_id": r["session_id"],
                        "code": code,
                        "title": f"{code} · {title_body}",
                        "place_name": pname,
                        "time_label": t_label,
                        "status_label": st_label,
                        "relation": relation,
                        "text": r["text"],
                        "evidence_refs": ev_refs,
                        "attributes": attrs,
                    }
                )
        TOOL_ZH = {
            "list_sessions": "列出巡逻期次",
            "resolve_place": "地名别名解析",
            "search_time_window": "时间窗与条件检索",
            "aggregate_memory": "跨期聚合统计",
            "get_entity_history": "实体跨期追踪",
            "patrol_patterns": "跨期规律与原始证据",
            "search_nearby": "空间半径检索",
            "search_by_image": "图像意图分流",
        }
        MODE_ZH = {
            "lifecycle": "核对首末观测时间", "count": "去重计数",
            "frequency": "统计出现频次", "pattern": "分析时间与路线规律",
        }
        COLL_ZH = {"episodes": "事件记录", "observations": "物体观测记录", "entities": "物体档案", "views": "巡逻画面"}
        INTENT_ZH = {
            "map_region": "地图选区", "scene_to_place": "按场景定位", "object_to_class": "识别物体并计数",
        }

        def _fmt_args_zh(args, filt, collection):
            parts = []
            if collection:
                parts.append("检索类型  " + COLL_ZH.get(collection, str(collection)))
            if args.get("intent"):
                parts.append(INTENT_ZH.get(args["intent"], str(args["intent"])))
            if args.get("place_query"):
                parts.append(f"地点  {args['place_query']}")
            if args.get("query"):
                parts.append(f"查询地名  {args['query']}")
            requested = args.get("class_name")
            category = filt.get("class_name", requested)
            if category:
                name = requested if CLASS_SYNONYMS.get(requested) == category else LABEL.get(category, category)
                parts.append(f"物体类别  {name}")
            subject = filt.get("subject", args.get("subject"))
            if subject:
                from qa_evidence import TRANSFER_LABELS
                subjects = {
                    **TRANSFER_LABELS,
                    "watering": "浇花", "garden_check": "园艺复核", "sculpture": "雕塑建造",
                    "sculpture_site": "雕塑所在位置的早期作业",
                    "construction": "施工", "construction_check": "施工复核", "blue_cart": "蓝色手推车",
                    "cargo_cart": "推车运货", "waste_cart": "推拉垃圾车", "gathering": "人群聚集",
                    "extinguisher": "灭火器", "hydrant_pile": "消防栓堆放", "obstruction": "消防设施遮挡",
                    "white_departure": "白车驶离", "parking_check": "车位复核", "walking": "行人",
                    "bus": "大巴", "parked_buses": "停放的大巴", "bus_turn": "大巴转弯",
                    "shop_check": "店面复核", "van_check": "面包车卸货线索",
                    "unloading_check": "卸货待核线索",
                    "entrance_check": "入口复核", "delivery_vehicle": "配送车辆线索",
                }
                parts.append("检索对象  " + subjects.get(subject, subject))
            keyword = filt.get("keyword", args.get("keyword"))
            if keyword:
                parts.append(f"关键词  {keyword}")
            change = filt.get("change_type", args.get("change_type"))
            if change:
                parts.append(f"变化类型  {CHANGE.get(change, change)}")
            if args.get("entity_id"):
                parts.append(f"物体编号  {args['entity_id']}")
            if args.get("center_xy"):
                parts.append(f"中心坐标 {args['center_xy']}，半径 {args.get('radius_m', 8)} 米")
            pids = filt.get("place_ids")
            if pids:
                names = [places[p]["name"] if p in places else p for p in pids]
                parts.append("匹配区域  " + "、".join(names))
            return "  ·  ".join(parts)

        actions = []
        tool_calls = raw_res.get("tool_calls", [])
        for idx, tc in enumerate(tool_calls, 1):
            tname = tc.get("tool", "tool")
            args = tc.get("args") or {}
            summary = tc.get("summary") or {}
            filt = tc.get("filter") or {}
            hl = tc.get("highlights") or {}
            collection = filt.get("collection") or args.get("collection")
            operation = MODE_ZH.get(args.get("mode"), TOOL_ZH.get(tname, tname))
            if filt.get("current_state"):
                operation = "当前地图实物计数"
            if args.get("mode") == "count" and collection == "episodes":
                operation = "按事件记录统计"
            tlabel = f"步骤 {idx} · {operation}"
            details_parts = [_fmt_args_zh(args, filt, collection)]
            details_parts.extend(_trace_time(args, filt, seq))
            error = hl.get("error") or summary.get("error")
            if error:
                details_parts.append("检索出错  " + str(error))
            else:
                details_parts.append(_trace_totals(summary, collection, bool(filt.get("place_ids"))))
            if hl.get("matched_places"):
                details_parts.append("命中区域  " + "、".join(filter(None, hl["matched_places"])))
            if hl.get("inferred_class_zh"):
                details_parts.append(f"识别类别  {hl['inferred_class_zh']}")
            if hl.get("first_seen") or hl.get("last_seen"):
                details_parts.append(f"首见 {hl.get('first_seen', '—')} / 末见 {hl.get('last_seen', '—')}")
            if summary.get("span_days_inclusive"):
                days = summary.get("distinct_days", summary.get("observed_days_count"))
                details_parts.append(f"跨度 {summary['span_days_inclusive']} 天"
                                     + (f"（涉及 {days} 天）" if days is not None else ""))
            if hl.get("by_hour"):
                hr_str = "、".join(f"{k}({v}条)" for k, v in hl["by_hour"].items())
                details_parts.append("时段分布  " + hr_str)
            if hl.get("by_place") and args.get("mode") != "count":
                pl_str = "、".join(f"{k}({v})" for k, v in list(hl["by_place"].items())[:4])
                details_parts.append("高频区域  " + pl_str)
            if hl.get("note"):
                details_parts.append(str(hl["note"]))
            actions.append({"tool": tlabel, "detail": "\n".join(filter(None, details_parts))})

        elapsed = raw_res.get("elapsed_s")
        engine = ("按时间、地点及证据类型核对" if raw_res.get("model") == "evidence"
                  else f"由本地 VLM（{raw_res.get('model', 'Qwen2.5-VL')}）生成回答")
        actions.append(
            {
                "tool": f"步骤 {len(actions) + 1} · 证据归纳",
                "detail": f"{engine}，共 {len(citations)} 条引用"
                + (f"（耗时 {elapsed}s）" if elapsed is not None else ""),
            }
        )
        return {
            "status": raw_res.get("status", "ok"),
            "intent": "vlm_tool_agent",
            "engine": raw_res.get("model"),
            "tool_calls": tool_calls,
            "trace_version": 2,
            "answer": raw_res.get("answer", ""),
            "actions": actions,
            "citations": citations,
            "choices": [],
            "followups": [],
            "context": {},
        }

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.log, timeout=10)) as con, con:
            con.row_factory = sqlite3.Row
            con.execute("pragma foreign_keys=on")
            yield con

    def snapshot(self):
        stat = self.db_path.stat()
        key = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if self.filekey != key:
            self.digest = hashlib.sha256(self.db_path.read_bytes()).hexdigest()
            self.filekey = key
        return self.digest

    def fetch(self, ident):
        with self.connect() as con:
            row = con.execute("SELECT * FROM answers WHERE id=?", (ident,)).fetchone()
            if row is None:
                raise ValueError("找不到原问题，请重新提问")
            review = con.execute(
                "SELECT * FROM feedback WHERE answer_id=? ORDER BY seq DESC LIMIT 1", (ident,)
            ).fetchone()
        return {
            **json.loads(row["result"]),
            "id": ident,
            "asked": row["asked"],
            "question": row["question"],
            "input": json.loads(row["input"]),
            "parent": row["parent"],
            "snapshot": row["snapshot"],
            "review": dict(review) if review else None,
        }

    def ask(self, data):
        from park_qa import ask, route_question

        snap = self.snapshot()
        requested = string_field(data, "snapshot", 64)
        if requested and requested != snap:
            raise ValueError("地图与当前记忆索引的版本不同，请刷新页面再提问")
        parent = string_field(data, "parent", 32)
        replay = string_field(data, "replay", 32)
        if replay:
            old = self.fetch(replay)
            question, context, parent = old["question"], old["input"], old["parent"]
            if "image_match" in context and old["snapshot"] != snap:
                raise ValueError("索引已更新，原图未保存，请重新上传图片以检索当前记忆")
            if old["snapshot"] != snap:
                raise ValueError("旧版编号可能已变更，请在当前地图重新选择目标后提问")
        else:
            question = string_field(data, "question", 512)
            image = string_field(data, "image", MAX_ENCODED + 32)
            selection = {}
            for key in ("place_id", "session_id", "entity_id"):
                value = string_field(data, key, 256)
                if value:
                    selection[key] = value
            context = {}
            if parent:
                prev = self.fetch(parent)
                if prev["snapshot"] != snap:
                    raise ValueError("索引版本已变更，请新建对话")
                context = prev["context"]
            # A newly picked target replaces the previous turn's implicit referents.
            if selection or image:
                context = dict(selection, selected=True)
                if image and not self._use_vlm():
                    context["image_match"] = self.images.match(image, self.db_path, snap, selection)
                    question = question or "图中有哪些相关的巡逻记录？"
                elif image:
                    question = question or "图中有哪些相关的巡逻记录？"
                elif not question:
                    question = "这个物体关联哪些事件？" if "entity_id" in selection else "发生过哪些事件？"
        if not question.strip():
            raise ValueError("请填写问题或从地图选择目标")
        signature = hashlib.sha256(packed([snap, question, context]).encode()).hexdigest()
        direct_route = (route_question(question) and not context.get("entity_id")
                        and not data.get("polygon_xy") and not data.get("image"))
        if not direct_route and self._use_vlm():
            tmp_img = None
            try:
                q_text = question
                codes, places, seq = self._get_codes(snap)
                if context.get("session_id") and context["session_id"] not in seq:
                    raise ValueError("所选巡逻期次不在当前索引中，请刷新地图")
                if context.get("entity_id") and not codes.get(context["entity_id"], "").startswith("O"):
                    raise ValueError("所选物体不在当前索引中，请刷新地图")
                if context.get("place_id") and context["place_id"] not in places:
                    raise ValueError("所选地点不在当前索引中，请刷新地图")
                if context.get("place_id"):
                    q_text = f"（限定区域：{places[context['place_id']]['name']}，place_id={context['place_id']}）{q_text}"
                if context.get("entity_id"):
                    q_text = f"（限定物体 entity_id={context['entity_id']}）{q_text}"
                if context.get("session_id"):
                    q_text = f"（限定巡逻 session_id={context['session_id']}）{q_text}"
                if not replay and image:
                    pil_img = decode_upload(image)
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                        tmp_img = Path(tf.name)
                    pil_img.save(tmp_img, format="PNG")
                poly = data.get("polygon_xy") if isinstance(data.get("polygon_xy"), list) else None
                agent = self._get_vlm_agent(snap)
                raw_res = agent.ask(q_text, image_path=str(tmp_img) if tmp_img else None, polygon_xy=poly)
                result = self._enrich_vlm_result(raw_res, snap)
            finally:
                if tmp_img and tmp_img.exists():
                    tmp_img.unlink(missing_ok=True)
        else:
            result = ask(question, context=dict(context), db_path=self.db_path)
        if self.snapshot() != snap:
            raise ValueError("记忆索引正在更新，请重试")
        ident = uuid4().hex
        with self.connect() as con:
            # Never promote a user suggestion to an observed fact.
            note = con.execute(
                """SELECT f.correction FROM answers a JOIN feedback f ON a.id=f.answer_id
                WHERE a.signature=? AND f.seq=(SELECT MAX(seq) FROM feedback WHERE answer_id=a.id)
                ORDER BY f.seq DESC LIMIT 1""",
                (signature,),
            ).fetchone()
            if note and note[0]:
                result["human_suggestion"] = note[0]
            con.execute(
                "INSERT INTO answers VALUES(?,?,?,?,?,?,?,?)",
                (ident, now(), question, parent or None, packed(context), snap, packed(result), signature),
            )
        return self.fetch(ident)

    def review(self, data):
        ident = string_field(data, "id", 32, True)
        status = string_field(data, "status", 16, True)
        category = string_field(data, "category", 20)
        if status not in {"correct", "error", "uncertain", "resolved"} or (
            status == "error" and category not in CATEGORIES
        ):
            raise ValueError("请指定评价和错因")
        old = self.fetch(ident)["review"]
        if status == "resolved" and (not old or old["status"] != "error"):
            raise ValueError("仅能关闭待复查的错答")
        note = string_field(data, "note", 2000)
        fix = string_field(data, "correction", 2000)
        if status == "resolved":
            category = old["category"]
            fix = fix or old["correction"]
            note = note or old["note"]
        with self.connect() as con:
            con.execute(
                "INSERT INTO feedback(answer_id,saved,status,category,note,correction) VALUES(?,?,?,?,?,?)",
                (ident, now(), status, category, note, fix),
            )
        return self.fetch(ident)["review"]

    def errors(self):
        with self.connect() as con:
            rows = con.execute("""SELECT f.*,a.question,a.asked,a.snapshot FROM feedback f
            JOIN answers a ON f.answer_id=a.id WHERE f.seq IN (SELECT MAX(seq) FROM feedback GROUP BY answer_id)
            AND f.status='error' ORDER BY f.seq DESC""").fetchall()
        return [dict(r, guidance=GUIDANCE[r["category"]]) for r in rows]

    def evidence(self, ident, index, frame):
        if min(index, frame) < 0:
            raise ValueError("无此证据")
        ref = self.fetch(ident)["citations"][index]["evidence_refs"][frame]
        path = Path(ref).resolve() if str(ref).startswith("/") else (ROOT.parent / ref).resolve()
        if (
            not any(path.is_relative_to(root) for root in ALLOWED_EVIDENCE_ROOTS)
            or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}
            or not path.is_file()
        ):
            raise ValueError("本地证据图暂不可用")
        return path

    def handle(self, handler, write=False):
        def send(value, status=200):
            return handler.send(value, status=status, no_store=True)

        headers = handler.headers
        if not same_local_origin(headers.get("Host"), headers.get("Origin"), headers.get("Sec-Fetch-Site")):
            return send({"error": "请使用本机问答页面"}, 403)
        url = urlsplit(handler.path)
        op = url.path.removeprefix("/api/qa/")
        try:
            if write:
                lengths = headers.get_all("Content-Length", [])
                if (
                    headers.get_content_type() != "application/json"
                    or headers.get("Transfer-Encoding")
                    or len(lengths) != 1
                    or not re.fullmatch(r"[0-9]{1,7}", lengths[0])
                    or not 0 < int(lengths[0]) <= (MAX_ENCODED + 32000 if op == "ask" else 32000)
                ):
                    raise ValueError("请求需要有效的 JSON 长度")
                body = handler.rfile.read(int(lengths[0]))
                data = json.loads(body.decode())
                if len(body) != int(lengths[0]) or not isinstance(data, dict):
                    raise ValueError("请求内容无效")
                if op == "ask":
                    return send(self.ask(data))
                if op == "review":
                    return send(self.review(data))
            else:
                args = parse_qs(url.query)
                ident = args.get("id", [""])[0]
                if op == "catalog":
                    from park_qa import examples

                    snap = self.snapshot()
                    if self.catalog is None or self.catalog["snapshot"] != snap:
                        items = MULTI_EXAMPLES if self._use_vlm() else examples(self.db_path)
                        if self.snapshot() != snap:
                            raise ValueError("记忆索引正在更新，请刷新页面")
                        self.catalog = {"examples": items, "categories": CATEGORIES, "snapshot": snap}
                    return send(self.catalog)
                if op == "map":
                    from qa_map import build_map

                    snap = self.snapshot()
                    result = build_map(self.db_path, snap)
                    if self.snapshot() != snap:
                        raise ValueError("记忆索引正在更新，请刷新页面")
                    return send(result)
                if op == "answer":
                    return send(self.fetch(ident))
                if op == "errors":
                    return send({"items": self.errors()})
                if op == "evidence":
                    path = self.evidence(ident, int(args["citation"][0]), int(args["frame"][0]))
                    return handler.file(path, mimetypes.guess_type(path)[0])
            return send({"error": "未知问答请求"}, 404)
        except (IndexError, TypeError, ValueError, KeyError) as exc:
            return send({"error": str(exc)[:240]}, 400)
        except (sqlite3.Error, OSError, RuntimeError, ImportError) as exc:
            handler.log_error("QA: %r", exc)
            return send({"error": "问答服务暂不可用，请检查本机检索库和服务日志"}, 503)
