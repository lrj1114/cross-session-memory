#!/usr/bin/env python3
"""Read-only Chinese questions over the reviewed park graph. No model or network."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

from build_memory import DEFAULT_READ_DB as DEFAULT_DB
from build_memory import LABEL
from retrieval import Memory

_EXAMPLES = {
    "地点与记录": (
        "玻璃门入口发生过哪些事件？",
        "8月27日出口指示牌路段有哪些物体？",
        "哪些地点有人坐过长椅？",
        "8月27日有人扶门吗？",
        "两次巡检之间，哪些地点记录了变化？",
    ),
    "事件前后": (
        "大巴新增之前和之后发生了什么？",
        "清扫广场前后一分钟有什么事件？",
        "E26 前后有哪些事件？",
        "反光立柱新增之前和之后发生了什么？",
        "8月13日工程翻斗车行驶前后有其他事件吗？",
    ),
    "事件关联物体": (
        "大巴新增事件关联了哪些物体？",
        "「红色大众」的换车事件涉及哪两辆车？",
        "反光立柱新增关联了哪些物体？",
        "E04 附近 5 米内有哪些物体？",
        "E10 关联了哪些物体？",
    ),
    "物体关联事件": (
        "这辆蓝白大巴发生过什么事件？",
        "O081 和哪些事件有关？",
        "O168 附近发生过什么？",
        "O023 涉及过哪些事件？",
        "O014 有哪些关联事件？",
    ),
}
EXAMPLES = [{"category": k, "question": q} for k, queries in _EXAMPLES.items() for q in queries]
PARK_TIME = timezone(timedelta(hours=8))
STATUS = {
    "pending": "待核",
    "legacy_import": "历史导入",
    "evidence_rechecked": "已复核",
    "prior_human_correction": "人工更正",
    "observed": "已有观测",
}
RELATIONS = {
    "INTERACTED_WITH": "直接交互",
    "INVOLVES": "直接涉及",
    "RESULTS_IN": "替换后物体",
    "NEAR": "仅空间邻近",
}
CHANGE = {"appeared": "新增", "replaced": "换车", "departed": "离开", "occluded": "遮挡"}
FURNITURE_TYPES = {"办公椅": "chair", "椅子": "chair", "折叠桌": "table", "桌子": "table"}
OBJECT_WORDS = {
    **{v: k for k, v in LABEL.items()},
    **dict.fromkeys(FURNITURE_TYPES, "furniture"),
    "公交车": "bus",
    "巴士": "bus",
    "客车": "bus",
    "小汽车": "car",
    "轿车": "car",
    "小轿车": "car",
    "手推车": "cart",
    "推车": "cart",
    "玻璃门": "door",
    "长凳": "bench",
    "座椅": "bench",
    "垃圾箱": "trash_can",
    "电箱": "electrical_box",
    "灭火器箱": "fire_cabinet",
    "指示牌": "sign",
    "停车标牌": "sign",
    "反光立柱": "temporary_sign",
    "临时标牌": "temporary_sign",
    "隔离栏": "barrier",
    "井盖": "drain_grate",
    "格栅": "drain_grate",
    "锥桶": "traffic_cone",
}
# Query synonyms point to recorded descriptions or activity tags, never to
# particular events. Use longest matches first for overlapping expressions.
ACTIVITY = {
    "扶门": "扶住玻璃门",
    "开门": "扶住玻璃门",
    "扶着玻璃门": "扶住玻璃门",
    "打扫": "清扫",
    "扫地": "清扫",
    "扫地的人": "清扫",
    "清洁": "清扫",
    "坐过长椅": "坐在长椅上",
    "坐长椅": "坐在长椅上",
    "坐在长椅": "坐在长椅上",
    "骑车": "骑车通过",
    "聊天": "交谈",
    "推着手推车": "推车",
    "推手推车": "推车",
    "手推车移动": "推车移动",
    "工程车": "工程",
    "翻斗车": "翻斗车",
    "清扫": "清扫",
    "交谈": "交谈",
    "推车": "推车",
    "长杆": "长杆",
    "垃圾袋": "垃圾袋",
    "行李箱": "行李箱",
    "旋转门": "旋转门",
    "骑行": "骑",
}
DATE = re.compile(r"(?<![A-Z\d])(?:(20\d{2})[-/.年]?)?(\d{1,2})[月./-](\d{1,2})[日号]?(?![\d米秒])")
BEFORE = re.compile(r"之前|以前|上一|前(?=后|一|面|发生|有|是|的|还|又|\d|$)")
AFTER = re.compile(r"之后|以后|下一|随后|接下来|紧接着|后(?=一|面|发生|有|是|的|还|又|续|\d|$)")
LINK = re.compile(r"关联|涉及|联系|相关|有关|交互|互动|牵涉")
EVENT = re.compile(r"事件|活动|事情|件事|发生|干了|做了|变化|改变|换车|新增|更换|换了|记录|出现过什么")
EXPLORATION = re.compile(r"新(?:增|的|发现的)?(?:区域|片区|路段|路线|支路)|(?:底图|地图)(?:之|以)?外|扩图|地图扩展|底图扩展")
VISIT = re.compile(r"到访|经过|到过|去过|去到|走到|走过|走遍|没去|未去|覆盖|途经|漏走|访问")
THING = re.compile(r"物体|物品|物件|东西|设施|对象|设备|哪辆|哪两辆|什么车|哪些车")


def route_question(question):
    """Prefer ledger evidence for map extensions and visits. Leave object questions to the usual engine."""
    q = _compact(question)
    if THING.search(q) or re.search(r"车辆|大巴|行人|人物|多少人|几个人", q):
        return False
    return bool(EXPLORATION.search(q) or
                (VISIT.search(q) and re.search(r"区域|地点|P\d+|分区", q)))


NEAR = re.compile(r"附近|周围|旁边|多远|周边|米内")
HERE = re.compile(
    r"这里|这儿|那里|那儿|此处|该地|这个地方|同一(?:个)?(?:地点|地区|区域)|这(?:个|一)?(?:地点|地区|区域|片区)"
)
NUMBERS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def examples(db_path=DEFAULT_DB):
    """Only offer prompts that resolve to evidence in the configured snapshot."""
    return [dict(item) for item in EXAMPLES if ask(item["question"], db_path=db_path)["status"] == "ok"]


def _number(text):
    if text.isdigit():
        return int(text)
    if "十" in text:
        a, b = text.split("十", 1)
        return NUMBERS.get(a, 1) * 10 + NUMBERS.get(b, 0)
    return NUMBERS.get(text, -1)


def _compact(text):
    text = unicodedata.normalize("NFKC", text)
    # Preserve the boundary between a numeric short label and e.g. 08-27.
    text = re.sub(r"(?<=\d)[\s,、]+(?=\d)", "|", text)
    return re.sub(r"[\s·，。！？,!?、]", "", text).upper()


def _short(text, limit=64):
    text = text.strip().rstrip("。")
    if len(text) <= limit:
        return text
    last = text.rfind("。", 0, limit)
    return text[:last] if last > 12 else text[:limit] + "…"


def _match(words, text):
    return max((word for word in words if word in text), key=len, default="")


def _name(o):
    return o["attributes"].get("name") or LABEL.get(o["class_name"], o["class_name"] or "物体")


def _title(e):
    if e.get("class_name") == "new_area":
        return "新区域复访" if e["attributes"]["area_status"] == "revisit" else "新区域探索"
    if e["attributes"].get("review_subject") == "unloading_check":
        return "卸货线索（未确认）"
    if e["attributes"].get("transfer_confirmed") is True:
        return e["attributes"].get("activity_tag") or "货物转移"
    return e["attributes"].get("activity_tag") or CHANGE.get(e["attributes"].get("change_type"), "事件")


class _Question:
    """One connection, one snapshot, and one trace per turn."""

    def __init__(self, mem, previous):
        self.mem = mem
        self.prev = previous
        self.context = {}
        self.actions = []
        self.citations = {}
        self.choices = []
        self.followups = []
        self.pid = self.sid = None
        self.photo_note = ""
        self.intent = "unknown"
        recordings = mem.db.execute("SELECT * FROM recordings ORDER BY seq_no").fetchall()
        self.seq = {r["session_id"]: r["seq_no"] for r in recordings}
        self.recordings = {
            r["session_id"]: datetime.fromisoformat(r["captured_at"]).astimezone(PARK_TIME)
            for r in recordings
        }
        self.places = {
            r["id"]: r["attributes"]["place"] for r in self.search("places", "P01", {}, "读取地点名与别名")
        }
        # The short labels are display handles for this snapshot only. Carry
        # full IDs in follow-up context and always resolve them against this DB.
        ordered = {
            "P": list(self.places),
            "E": [
                r[0]
                for r in mem.db.execute(
                    """SELECT id FROM nodes WHERE kind='Episode'
                       ORDER BY class_name IS 'new_area',session_id,start_s,id"""
                )
            ],
            "O": [
                r[0]
                for r in mem.db.execute(
                    "SELECT DISTINCT entity_id FROM nodes WHERE kind='Observation' AND entity_id IS NOT NULL ORDER BY entity_id"
                )
            ],
        }
        # Keep retired slots reserved. Old questions resolve to the consolidated
        # object without changing every subsequent display number.
        history = mem.db.execute("SELECT value FROM metadata WHERE key='history_physical'").fetchone()
        aliases = json.loads(history[0])["aliases"] if history else {}
        if aliases:
            ordered["O"] = sorted(set(ordered["O"]).union(aliases))
            old = previous.get("object_id")
            if old in aliases:
                self.prev = dict(previous, object_id=aliases[old])
        projection = mem.db.execute("SELECT value FROM metadata WHERE key='event_projection'").fetchone()
        if projection:
            retired = json.loads(projection[0])
            ordered["E"] = retired["slots"]
            aliases.update(retired["aliases"])
            old = previous.get("event_id")
            if old in retired["aliases"]:
                self.prev = dict(self.prev, event_id=retired["aliases"][old])
        self.codes = {
            ref: f"{prefix}{i:0{3 if prefix == 'O' else 2}d}"
            for prefix, refs in ordered.items()
            for i, ref in enumerate(refs, 1)
        }
        self.ids = {v: aliases.get(k, k) for k, v in self.codes.items() if aliases.get(k, k) in self.codes}
        for old in aliases:
            self.codes.pop(old)

    def search(self, collection, tool, query, detail, rows=None):
        scope = {"collection": collection}
        if rows is not None:
            if not rows:
                return []
            scope = {"record_type": rows[0]["kind"], "record_refs": [r["id"] for r in rows]}
        result = []
        while True:
            page = self.mem.call(tool, query, scope, {"limit": 500, "offset": len(result)})
            result.extend(page["records"])
            if len(result) >= page["matched_count"] or not page["records"]:
                break
        self.actions.append({"tool": tool, "detail": detail, "count": len(result)})
        return result

    def field(self, collection, field, value, detail, rows=None):
        where = {"field": field, "value": value, "op": "in" if isinstance(value, list) else "eq"}
        return self.search(collection, "P02", where, detail, rows)

    def result(self, message, status="ok"):
        if self.choices:
            self.context["options"] = [[v["code"], v["question"]] for v in self.choices]
        return {
            "status": status,
            "intent": self.intent,
            "answer": message,
            "actions": self.actions,
            "citations": list(self.citations.values()),
            "choices": self.choices,
            "followups": self.followups,
            "context": self.context,
        }

    def day(self, sid):
        return self.recordings[sid].strftime("%m-%d")

    def time(self, row):
        sid, timestamp = row["session_id"], row["start_s"]
        if timestamp is None:
            label = self.recordings[sid].strftime("%Y-%m-%d 时间未记录")
        else:
            label = datetime.fromtimestamp(timestamp, PARK_TIME).strftime("%Y-%m-%d %H:%M:%S")
        return f"第 {self.seq[sid]} 次巡逻 · {label}"

    def place(self, pid):
        if not pid:
            return "全园区"
        return self.places[pid]["name"]

    def cite(self, row, relation):
        event = row["kind"] == "Episode"
        code = self.codes[row["id"] if event else row["entity_id"]]
        status = STATUS.get(row["status"], row["status"])
        if not event and row["status"] == "pending":
            status = "身份待核"
        self.citations.setdefault(
            row["id"],
            dict(
                row,
                code=code,
                title=code + " · " + (_title(row) if event else _name(row)),
                place_name=self.place(row["place_id"]) if row["place_id"] else (
                    "新区域 " + row["attributes"]["area_id"] if row["class_name"] == "new_area" else "区域未定"
                ),
                time_label=self.time(row),
                status_label=status,
                relation=relation,
            ),
        )
        return code

    def event_line(self, e, relation="事件记录"):
        code = self.cite(e, relation)
        c = self.citations[e["id"]]
        return f"{code} {c['time_label']}，{c['place_name']}（{c['status_label']}）{_short(e['text'], 110)}。"

    def clarify(self, noun, options):
        if self.intent == "unknown":
            self.intent = "clarify"
        self.choices = [{"code": c, "label": l, "question": q} for c, l, q in options[:12]]
        if not options:
            return self.result(f"没有找到匹配的{noun}记录。可以改用地点名、日期或记录短号。", "empty")
        more = "先列出 12 个，可用日期或区域缩小范围。" if len(options) > 12 else ""
        return self.result(f"找到了 {len(options)} 个可能的{noun}。{more}请选择一项，或回复短号。", "ambiguous")

    def select(self, question):
        q = _compact(question)
        options = self.prev.get("options", [])
        if options:
            ordinal = re.fullmatch(r"(?:就|选)?第?([一二两三四五六七八九十\d]{1,3})(?:个|条|项)?", q)
            i = _number(ordinal[1]) if ordinal else -1
            for n, (code, full) in enumerate(options, 1):
                if n == i or q in (code, "选" + code, _compact(full)):
                    # A click submits the full question, while typing a short
                    # code or an ordinal resolves the same photo candidate.
                    if self.prev.get("choice_scope"):
                        self.prev = dict(self.prev, selected=True, **self.prev["choice_scope"])
                    q = _compact(full)
                    break
        previous = self.prev.get("event_codes", [])
        order = re.match(r"第([一二两三四五六七八九十\d]{1,3})(条|件)(?:事件|事)?", q)
        if order and previous:
            i = _number(order[1])
            if not 1 <= i <= len(previous):
                raise LookupError("上轮没有这个序号的记录。请改用事件短号。")
            q = previous[i - 1] + q[order.end() :]
        return q

    def resolve_date(self, q):
        date = DATE.search(q)
        phase = re.search(r"(?<![哪每同])第?([一二两三四五六七八九十\d]{1,3})(?:期|次巡[逻检])", q)
        sids = list(self.recordings)
        if "两期" in q or "两次" in q or len(DATE.findall(q)) > 1:
            return DATE.sub("", q)
        if date:
            year, m, d = date.groups()
            found = [
                sid
                for sid, dt in self.recordings.items()
                if (dt.month, dt.day) == (int(m), int(d)) and (not year or dt.year == int(year))
            ]
            if len(found) != 1:
                raise LookupError("没有找到唯一匹配的录制日期。可查日期为 " + "、".join(map(self.day, sids)) + "。")
            self.sid = found[0]
            q = q.replace(date[0], "")
        elif "最新" in q or re.search("最近(?:一次|一期|发生|有|记录)", q):
            self.sid = sids[-1]
        elif phase:
            i = _number(phase[1])
            self.sid = next((sid for sid in sids if self.seq[sid] == i), None)
            if self.sid is None:
                raise LookupError("这期录制尚未收录。")
            q = q.replace(phase[0], "")
        elif "首期" in q:
            self.sid = sids[0]
        elif (
            self.prev.get("selected")
            or (HERE.search(q) and not re.search(r"[EO]\d", q))
            or "同一期" in q
            or "这期" in q
        ):
            self.sid = self.prev.get("session_id")
            if self.sid not in self.recordings:
                self.sid = None
        return q

    def resolve_place(self, q):
        numeric = re.search(
            r"(?:地点|区域|地区|地段|P)(?:编号|第|#)?([一二两三四五六七八九十\d]{1,4})号?"
            r"|(?<!同)第?([一二两三四五六七八九十\d]{1,4})(?:号|个)?(?:区域|地点|地区)",
            q,
        )
        if numeric:
            code = f"P{_number(numeric[1] or numeric[2]):02d}"
            if code not in self.ids:
                raise LookupError(f"底图没有 {code} 这个地点，可使用已收录的地点名或编号。")
            self.pid = self.ids[code]
            return q.replace(numeric[0], "")
        aliases = defaultdict(list)
        for pid, place in self.places.items():
            for name in dict.fromkeys([place["name"], *place.get("aliases", [])]):
                tag = _compact(name)
                # Short object words in place aliases, e.g. 长椅, should not
                # automatically become regions in an object-to-event query.
                if tag in OBJECT_WORDS and not re.search(re.escape(tag) + "(?:区|路段|一带)", q):
                    continue
                if len(tag) >= 2:
                    aliases[tag].append(pid)
        name = _match(aliases, q)
        if name:
            candidates = [
                pid
                for pid, place in self.places.items()
                if any(name in _compact(a) for a in [place["name"], *place.get("aliases", [])])
            ]
            if len(candidates) > 1:
                return self.clarify(
                    "地点",
                    [
                        (self.codes[p], self.place(p), self.original.replace(name, self.codes[p]))
                        for p in candidates
                    ],
                )
            self.pid = candidates[0]
            return q.replace(name, "")
        if self.prev.get("selected"):
            self.pid = self.prev.get("place_id")
        elif HERE.search(q) and not re.search(r"E\d|O\d|这件事|该事件|这条事件", q):
            self.pid = self.prev.get("place_id")
            if self.pid not in self.places:
                return self.clarify(
                    "地点", [(self.codes[p], self.place(p), self.codes[p] + q) for p in self.places]
                )
        return q

    def scope(self, collection, rows=None):
        if self.pid:
            rows = self.field(collection, "place_id", self.pid, f"限定在{self.place(self.pid)}", rows)
        if self.sid:
            rows = self.field(collection, "session_id", self.sid, f"限定为 {self.day(self.sid)} 的录制", rows)
        if rows is None:
            rows = self.search(collection, "P01", {}, "读取历史记录")
        return rows

    def route_answer(self):
        if EXPLORATION.search(self.original):
            self.intent = "new_area"
            rows = self.field("episodes", "class_name", "new_area", "检索扩图事件和复访")
            rows = self.scope("episodes", rows)
            rows.sort(key=lambda r: (self.seq[r["session_id"]], r["start_s"], r["id"]))
            if not rows:
                return self.result("当前检索范围没有已入账的新区域探索或复访记录。", "empty")
            areas = {r["attributes"]["area_id"] for r in rows}
            discoveries = sum(r["attributes"]["area_status"] == "confirmed" for r in rows)
            lines = [f"共涉及 {len(areas)} 个区域，首次扩图 {discoveries} 次，复访 {len(rows)-discoveries} 次。"]
            for row in rows:
                meta = row["attributes"]
                code = self.cite(row, _title(row))
                nearest = meta.get("nearest_reference_place_id")
                nearby = f"最近的底图关键帧位于 {self.codes[nearest]} {self.place(nearest)}。" if nearest else ""
                lines.append(
                    f"第 {self.seq[row['session_id']]} 期 {code} · {_title(row)}，"
                    f"第 {meta['frame_start']} 至 {meta['frame_end']} 帧。{nearby}"
                    f"证据帧 {meta['frame_idx']}，地图坐标 ({row['x']:.1f}, {row['y']:.1f}) 米。"
                )
            self.context["event_codes"] = [self.codes[r["id"]] for r in rows]
            return self.result("\n".join(lines))
        self.intent = "route_coverage"
        rows = self.mem.db.execute(
            """SELECT c.*,r.seq_no FROM coverage c JOIN recordings r USING(session_id)
               WHERE (? IS NULL OR c.session_id=?) AND (? IS NULL OR c.place_id=?)
               ORDER BY r.seq_no,c.place_id""", (self.sid, self.sid, self.pid, self.pid),
        ).fetchall()
        self.actions.append({"tool": "coverage", "detail": "按定位点统计各底图分区的到访帧数", "count": len(rows)})
        if not rows:
            return self.result("这一范围缺少可用的轨迹统计。", "empty")
        lines = ["按已定位轨迹统计，首期使用底图关键帧。没有定位点的区域无法据此确认是否到访。"]
        if not self.sid and not self.pid:
            by_seq = defaultdict(list)
            for row in rows:
                by_seq[row["seq_no"]].append(row)
            for seq, records in by_seq.items():
                missing = [self.codes[r["place_id"]] for r in records if not r["frames"]]
                line = f"第 {seq} 期有定位点的分区为 {len(records)-len(missing)}/{len(records)}"
                lines.append(line + ("，未记录到访 " + "、".join(missing) if missing else "") + "。")
            return self.result("\n".join(lines))
        for row in rows:
            pid = row["place_id"]
            line = f"第 {row['seq_no']} 期 {self.codes[pid]} {self.place(pid)}"
            if row["frames"]:
                line += f" · {row['frames']} 帧，首末帧 {row['first_frame']} 和 {row['last_frame']}。"
            else:
                line += " · 未记录到访。"
            lines.append(line)
        return self.result("\n".join(lines))

    def observations(self, eid=None, for_events=False):
        if eid:
            rows = self.field("observations", "entity_id", eid, "查找该实体历次观测")
            # A replaced vehicle may have only an earlier observation, but
            # the newer session contains the replacement episode itself.
            if for_events and self.sid:
                valid = [r for r in rows if self.recordings[r["session_id"]] <= self.recordings[self.sid]]
                if self.pid:
                    valid = [r for r in valid if r["place_id"] == self.pid]
                current = [r for r in valid if r["session_id"] == self.sid]
                return sorted(current or valid, key=lambda r: (self.recordings[r["session_id"]], r["start_s"] or 0))
        else:
            rows = None
            if self.obj_word:
                kind = OBJECT_WORDS[self.obj_word]
                rows = self.field("observations", "class_name", kind, f"筛选{LABEL[kind]}观测")
                if self.obj_word in FURNITURE_TYPES:
                    typed = self.field(
                        "observations", "instance_type", FURNITURE_TYPES[self.obj_word], f"核对{self.obj_word}的实例复核",
                        rows,
                    )
                    ids = sorted({r["entity_id"] for r in typed})
                    if ids:
                        rows = self.field("observations", "entity_id", ids, "查找复核家具的历次观测", rows)
                    else:
                        name = {"chair": "办公椅", "table": "折叠桌"}[FURNITURE_TYPES[self.obj_word]]
                        rows = self.search("observations", "P07", {"text": name}, f"核对观测中的{name}描述", rows)
                elif self.obj_word == "反光立柱":
                    # The ledger calls the linked object a temporary sign. Its
                    # more specific description lives in the reviewed episode.
                    episodes = self.search("episodes", "P07", {"text": self.obj_word}, "核对反光立柱的事件原文")
                    ids = [e["entity_id"] for e in episodes if e["entity_id"]]
                    rows = self.field("observations", "entity_id", ids, "仅保留事件明确关联的实体", rows)
            if self.obj_word and self.obj_word not in ("公交车", "大巴", "巴士"):
                color = re.search(r"(红色|蓝色|黑色|白色|银色|绿色|黄色)", self.q)
                if color:
                    rows = self.search("observations", "P07", {"text": color[1]}, "核对观测中的颜色描述", rows)
        return sorted(self.scope("observations", rows), key=lambda x: (x["session_id"], x["start_s"] or 0))

    def events(self):
        rows = None
        if self.change:
            value = self.change if self.change != "any" else list(CHANGE)
            rows = self.field("episodes", "change_type", value, "筛选跨期变化事件")
        if self.keyword:
            word = self.keyword
            rows = self.search("episodes", "P07", {"text": word}, f"检索事件原文中的“{word}”", rows)
        elif self.activity:
            word = self.activity
            by_tag = self.field("episodes", "activity_tag", word, f"匹配活动标签“{word}”", rows)
            rows = by_tag or self.search("episodes", "P07", {"text": word}, f"核对事件描述“{word}”", rows)
        elif self.obj_word and not (self.change == "replaced" and self.obj_word in ("汽车", "轿车")):
            word = {"公交车": "大巴", "巴士": "大巴", "客车": "大巴"}.get(self.obj_word, self.obj_word)
            rows = self.search("episodes", "P07", {"text": word}, f"查找提及“{word}”的事件", rows)
        if "待核" in self.q:
            rows = self.field("episodes", "status", "pending", "只看待核事件", rows)
        elif re.search("已复核|已确认|已核实", self.q):
            rows = self.field(
                "episodes", "status", ["evidence_rechecked", "prior_human_correction"], "只看复核或更正事件", rows
            )
        return sorted(self.scope("episodes", rows), key=lambda x: (x["session_id"], x["start_s"] or 0, x["id"]))

    def graph(self, ref, direction):
        links = {}
        for rel, label in RELATIONS.items():
            if self.direct and rel == "NEAR":
                continue
            rows = self.search(
                "relations",
                "P11",
                {"start_refs": [ref], "direction": direction, "relation": rel},
                f"沿 {rel} 查{label}记录",
            )
            for r in rows:
                key = r["dst" if direction == "out" else "src"]
                links.setdefault(key, rel)
        return links

    def nearby(self, center, collection):
        rows = self.field(collection, "session_id", center["session_id"], "核对相同录制期")
        return self.search(
            collection,
            "P03",
            {"center": center["position_m"][:2], "radius_m": self.radius},
            f"在水平距离 {self.radius:g} 米内找候选",
            rows,
        )

    def focus(self, e):
        self.context.update(event_id=e["id"], session_id=e["session_id"], place_id=e["place_id"])
        code = self.codes[e["id"]]
        self.followups = [f"{code} 前后发生了什么？", f"{code} 关联了哪些物体？", f"{code} 附近5米内有哪些物体？"]

    def event_context(self, e):
        self.focus(e)
        head = self.event_line(e, "中心事件")
        start, end = e["start_s"], e["end_s"]
        if start is None or end is None:
            return self.result(head + "\n事件缺少时间范围，无法确定先后。", "empty")
        lo, hi = self.mem.db.execute(
            "SELECT min(start_s),max(end_s) FROM nodes WHERE kind='Episode' AND session_id=?", (e["session_id"],)
        ).fetchone()
        window = re.search(r"([\d一二两三四五六七八九十]{1,5})(秒|分钟)", self.q)
        if window:
            delta = _number(window[1]) * (60 if window[2] == "分钟" else 1)
            lo, hi = start - delta, end + delta
        rows = self.search("episodes", "P06", {"start_s": lo, "end_s": hi}, "按事件时间区间查找前后记录")
        rows = self.field("episodes", "session_id", e["session_id"], "只比较同一次录制", rows)
        local = bool(re.search(r"同一?(?:个)?(?:地点|区域|地区)|原地|当地|这里", self.q))
        if local:
            rows = self.field("episodes", "place_id", e["place_id"], "只比较同一地点", rows)
        rows = [r for r in rows if r["id"] != e["id"]]
        # End/start are closed intervals. Overlaps are not predecessors.
        before = sorted((r for r in rows if r["end_s"] < start), key=lambda r: -r["end_s"])
        after = sorted((r for r in rows if r["start_s"] > end), key=lambda r: r["start_s"])
        overlap = [r for r in rows if r["end_s"] >= start and r["start_s"] <= end]
        both = bool(re.search(r"前后|前.*后", self.q))
        prev = bool(BEFORE.search(self.q))
        nxt = bool(AFTER.search(self.q))
        groups = []
        if both or prev:
            groups.append(("之前", before))
        if both or not (prev or nxt):
            groups.append(("时间重叠", overlap))
        if both or nxt:
            groups.append(("之后", after))
        scope = "同次录制" + ("、同一地点" if local else "") + ("，限" + window[0] + "内" if window else "")
        lines = [head, f"按{scope}的记录时间比较。"]
        for label, matches in groups:
            cap = 6 if window or label == "时间重叠" else 1
            if not matches:
                lines.append(label + "没有检索到其他事件。")
            for r in matches[:cap]:
                lines.append(label + " · " + self.event_line(r, label))
            if len(matches) > cap > 1:
                lines.append(f"还有 {len(matches) - cap} 条，建议缩短时间范围。")
        if e["attributes"].get("change_type"):
            lines.append("变化按本次被记录的时间排序，实际变化可能早于录制。")
        return self.result("\n".join(lines))

    def neighboring_events(self, e):
        self.focus(e)
        lines = [self.event_line(e, "中心事件")]
        nearby = [r for r in self.nearby(e, "episodes") if r["id"] != e["id"]]
        if not nearby:
            return self.result(lines[0] + f"\n同次录制的 {self.radius:g} 米内没有检索到其他事件。", "empty")
        lines.append("按同次录制的水平距离由近到远排列。空间邻近不能证明两件事之间有因果关系。")
        for r in nearby[:8]:
            label = f"相距 {r['distance_m']:.1f} 米"
            lines.append(label + " · " + self.event_line(r, label))
        if len(nearby) > 8:
            lines.append(f"还有 {len(nearby) - 8} 条记录未展开，可缩小半径。")
        return self.result("\n".join(lines))

    def event_objects(self, e):
        self.focus(e)
        lines = [self.event_line(e, "中心事件")]
        links = {} if self.near else self.graph(e["id"], "out")
        objects = {}
        if links:
            rows = self.field("observations", "entity_id", list(links), "取关联物体的有效观测和原图")
            for row in sorted(rows, key=lambda r: r["session_id"], reverse=True):
                if self.recordings[row["session_id"]] <= self.recordings[e["session_id"]]:
                    objects.setdefault(row["entity_id"], row)
        if not self.direct and (self.near or not objects):
            for r in self.nearby(e, "observations"):
                objects.setdefault(r["entity_id"], r)
        direct = []
        adjacent = []

        def rank(item):
            rel = links.get(item[0])
            return (rel in ("NEAR", None), rel == "RESULTS_IN")

        for eid, r in sorted(objects.items(), key=rank):
            rel = links.get(eid)
            if not rel and len(adjacent) >= 8:
                break
            label = RELATIONS[rel] if rel else f"同一期相距 {r['distance_m']:.1f} 米"
            if rel == "INVOLVES" and e["attributes"].get("change_type") == "replaced":
                label = "替换前物体"
            code = self.cite(r, label)
            line = f"{code} {_name(r)}（{label}，{self.day(r['session_id'])} 观测）"
            if rel and rel != "NEAR":
                direct.append(line)
            else:
                adjacent.append(line)
        if direct:
            lines.append("有直接关联的物体为 " + "、".join(direct) + "。")
        elif not self.near:
            lines.append("图中未记录与具体物体的直接关联。")
        if adjacent:
            lines.append("空间邻近的候选有 " + "、".join(adjacent[:8]) + "。邻近不能证明当时同框或发生交互。")
            if len(objects) > len(direct) + 8:
                lines.append(f"还有 {len(objects) - len(direct) - 8} 个候选未展开，可缩小半径。")
        if not objects:
            if self.near:
                lines.append(f"同次录制的 {self.radius:g} 米内没有检索到物体观测。")
            return self.result("\n".join(lines), "empty")
        first = next(iter(objects))
        if len(objects) == 1:
            self.context["object_id"] = first
        self.followups = [f"{self.codes[k]} 关联过哪些事件？" for k in list(objects)[:3]]
        return self.result("\n".join(lines))

    def neighboring_objects(self, oid):
        anchors = self.observations(oid)
        if not anchors:
            return self.result("在所选范围内未查到该物体的观测。", "empty")
        self.context.update(object_id=oid, place_id=anchors[-1]["place_id"])
        lines = []
        found = False
        for anchor in anchors:
            code = self.cite(anchor, "所查物体")
            rows = [r for r in self.nearby(anchor, "observations") if r["entity_id"] != oid]
            found = found or bool(rows)
            lines.append(
                f"{self.time(anchor)}，{code} {_name(anchor)} 周围 {self.radius:g} 米内有 {len(rows)} 条同期观测。"
            )
            for row in rows[:8]:
                label = f"相距 {row['distance_m']:.1f} 米"
                lines.append(f"{self.cite(row, label)} {_name(row)} · {label}")
            if len(rows) > 8:
                lines.append("仅列出最近的 8 条观测，可缩小半径继续查。")
        if found:
            lines.append("空间邻近不能证明同框或交互。")
        return self.result("\n".join(lines), "ok" if found else "empty")

    def object_events(self, oid):
        groups = defaultdict(list)
        for obj in self.observations(oid, for_events=True):
            groups[obj["entity_id"]].append(obj)
        if len(groups) != 1:
            opts = []
            for key, records in groups.items():
                row = records[0]
                code = self.codes[key]
                label = f"{code} {_name(row)} · {self.place(row['place_id'])} · {self.time(row)}"
                suffix = (
                    f"附近{self.radius:g}米内发生过什么？"
                    if self.near
                    else ("有哪些直接关联的事件？" if self.direct else "关联过哪些事件？")
                )
                opts.append((code, label, (self.day(self.sid) if self.sid else "") + code + suffix))
            return self.clarify("物体", opts)
        oid, observations = next(iter(groups.items()))
        obj = observations[-1]
        code = self.cite(obj, "所查物体")
        self.context.update(object_id=oid, place_id=obj["place_id"])
        self.followups = [f"{code} 在哪些地点出现过？", f"{code} 附近 5 米内发生过什么？"]
        lines = [
            f"{code} {_name(obj)}，可查到 "
            + "、".join(
                dict.fromkeys(self.time(o) + " " + self.place(o["place_id"]) for o in observations)
            )
            + "的观测。"
        ]
        for o in observations[:-1]:
            self.cite(o, "历史观测")
        links = {} if self.near else self.graph(oid, "in")
        events = {}
        if links:
            rows = self.search("episodes", "P01", {"ids": list(links)}, "核对关联事件原文")
            for row in self.scope("episodes", rows):
                events[row["id"]] = row
        if not self.direct and (self.near or not events):
            for o in observations:
                if self.sid and self.sid != o["session_id"]:
                    continue
                for e in self.nearby(o, "episodes"):
                    events.setdefault(e["id"], e)
        if not self.near and not any(links.get(i) not in (None, "NEAR") for i in events):
            lines.append("没有检索到直接关联该物体的事件。")
        if not events:
            if self.near:
                lines.append(f"同次录制的 {self.radius:g} 米内没有检索到事件。")
            return self.result("\n".join(lines), "empty")
        for e in sorted(events.values(), key=lambda x: (links.get(x["id"]) in ("NEAR", None), x["start_s"] or 0))[
            :12
        ]:
            rel = links.get(e["id"])
            label = RELATIONS[rel] if rel else f"同一期相距 {e['distance_m']:.1f} 米"
            if rel == "INVOLVES" and e["attributes"].get("change_type") == "replaced":
                label = "替换前物体"
            lines.append(label + " · " + self.event_line(e, label))
        if any(links.get(i) in (None, "NEAR") for i in events):
            lines.append("空间邻近只说明位置接近，不能推断同框或发生了交互。")
        if len(events) == 1:
            self.context["event_id"] = next(iter(events))
        self.followups = [f"{self.codes[k]} 前后发生了什么？" for k in list(events)[:3]]
        return self.result("\n".join(lines))

    def list_events(self, events):
        if not events:
            return self.result("在所选范围内没有检索到符合条件的事件。没有记录并不能排除实际发生过。", "empty")
        lines = [f"{self.place(self.pid)}共找到 {len(events)} 条{'跨期变化' if self.change else '事件'}记录。"]
        if len(events) == 1:
            self.focus(events[0])
        else:
            self.followups = [f"{self.codes[e['id']]} 前后发生了什么？" for e in events[:3]]
        self.context["event_codes"] = [self.codes[e["id"]] for e in events[:12]]
        for e in events[:12]:
            lines.append(self.event_line(e))
        if len(events) > 12:
            lines.append("先展示时间最早的 12 条。可指定日期、地点或关键词缩小范围。")
        return self.result("\n".join(lines))

    def list_objects(self, oid):
        rows = self.observations(oid)
        if not rows:
            return self.result("在所选范围内没有检索到匹配的物体观测。未观测到不能证明已经离开。", "empty")
        if len({r["entity_id"] for r in rows}) == 1:
            self.context["object_id"] = rows[0]["entity_id"]
            if rows[-1]["place_id"]:
                self.context["place_id"] = rows[-1]["place_id"]
            if oid or (self.obj_word and re.search("观测|几次|多少次", self.q)):
                # A single entity can have several independent observations
                # within the same patrol. Only inventories deduplicate by ID.
                sessions = len({row["session_id"] for row in rows})
                lines = [f"{_name(rows[-1])}在 {sessions} 次巡逻中累计观测 {len(rows)} 次。"]
                for row in rows:
                    code = self.cite(row, "物体观测")
                    cite = self.citations[row["id"]]
                    lines.append(f"{code} · {cite['time_label']} · {cite['place_name']}（{cite['status_label']}）")
                if not re.search("几次|多少次|几条|多少条|次数", self.q):
                    lines.append(_short(rows[-1]["text"]) + "。")
                self.followups = [f"{code} 关联过哪些事件？", f"{code} 附近 5 米内有哪些物体？"]
                return self.result("\n".join(lines))
        lines = []
        by_session = defaultdict(dict)
        for r in rows:
            by_session[r["session_id"]].setdefault(r["entity_id"], r)
        for sid, by_id in by_session.items():
            items = list(by_id.values())
            groups = sum(o["attributes"].get("entity_kind") == "group" for o in items)
            if self.obj_word and len(items) <= 6 and not re.search("多少|几个|几辆", self.q):
                for o in items:
                    code = self.cite(o, "物体观测")
                    lines.append(
                        f"{self.time(o)} {self.place(o['place_id'])}有 {code}（{self.citations[o['id']]['status_label']}），{_short(o['text'])}。"
                    )
            else:
                classes = Counter(_name(o) for o in items)
                labels = "、".join(f"{name} × {n}" for name, n in classes.most_common())
                lines.append(
                    f"{self.day(sid)} {self.place(self.pid)}记录了 {len(items) - groups} 个单体和 {groups} 个组，包括{labels}。"
                )
                for o in items[:24]:
                    self.cite(o, "物体观测")
                if len(items) > 24:
                    lines.append("只列前 24 个引用，可按类别继续查。")
            if any(o["status"] == "pending" for o in items):
                lines.append("本期包含身份待核的观测。")
        self.followups = [f"{self.codes[o['entity_id']]} 关联过哪些事件？" for o in rows[:3]]
        return self.result("\n".join(lines))

    def place_summary(self):
        # Both lookups share the same place, recording and evidence collection.
        events = self.list_events(self.events())
        event_links = self.followups
        objects = self.list_objects(None)
        self.followups = list(dict.fromkeys(event_links + self.followups))
        status = "empty" if not self.citations else "ok"
        return self.result(objects["answer"] + "\n\n" + events["answer"], status)

    def photo_anchor(self):
        """Treat a close visual hit as a clue, never as a verified identity."""
        photo = self.prev["image_match"]
        self.intent = "image"
        self.actions.append(
            {"tool": "CLIP", "detail": f"{photo['model']} 比对物体和事件证据图", "count": photo["count"]}
        )
        hits = [hit for hit in photo["matches"] if hit["similarity"] >= 0.55]
        if not hits:
            return self.result("当前范围没有足够相似的证据图。请换一张局部清晰的图片，或直接选择地图目标。", "empty")
        # Scores are cosine similarities, not calibrated probabilities. Require
        # both a high score and separation before using a candidate directly.
        top = hits[0]["similarity"]
        distinct = len(hits) == 1 or round(top - hits[1]["similarity"], 4) >= 0.025
        use_top = top >= 0.88 and distinct
        for hit in hits:
            collection = "episodes" if hit["kind"] == "Episode" else "observations"
            rows = self.search(collection, "P01", {"ids": [hit["id"]]}, "核对相似图片的原记录")
            if not rows:
                raise ValueError("图片对应的记忆已更新，请重新上传")
            row = rows[0]
            code = self.cite(row, "图片相似候选")
            citation = self.citations[row["id"]]
            if use_top:
                self.photo_note = f"图片与 {code} 的证据图相似（余弦相似度 {top:.3f}），仅作检索线索。"
                if self.prev.get("entity_id"):
                    return None
                if row["kind"] == "Episode":
                    self.prev = dict(self.prev, event_id=row["id"])
                else:
                    self.prev = dict(self.prev, entity_id=row["entity_id"])
                return None
            self.choices.append(
                {
                    "code": code,
                    "label": f"{citation['title']} · {citation['place_name']} · 相似度 {hit['similarity']:.3f}",
                    "question": (code + " " + self.original)[:512],
                }
            )
        scope = {key: self.prev[key] for key in ("place_id", "session_id") if key in self.prev}
        if scope:
            self.context["choice_scope"] = scope
        return self.result("无法只凭这张图确认目标。请选择相似的候选记录，再继续检索。", "ambiguous")

    def run(self, question):
        self.original = self.select(question)
        if self.prev.get("selected"):
            for key, allowed in (("place_id", self.places), ("session_id", self.recordings)):
                if key in self.prev and self.prev[key] not in allowed:
                    raise ValueError("所选地点或巡逻期次不在当前索引中，请刷新地图")
            if "entity_id" in self.prev and not self.codes.get(self.prev["entity_id"], "").startswith("O"):
                raise ValueError("所选物体不在当前索引中，请刷新地图")
            if self.prev.get("image_match"):
                result = self.photo_anchor()
                if result is not None:
                    return result
        if len(set(re.findall(r"[EO]\d+", self.original))) > 1:
            return self.result("一次只能围绕一条事件或一个物体查找，请选一个短号。", "unsupported")
        q = self.resolve_date(self.original)
        q = self.resolve_place(q)
        if isinstance(q, dict):
            return q
        # A bare question from the map can inherit its selected scope. An
        # explicit place, record, keyword or park-wide question takes priority.
        if (
            not self.pid
            and self.prev.get("place_id") in self.places
            and re.fullmatch(
                r"(?:请问|那)?(?:发生过?|发生了?|有|看到了?|记录了?)(?:什么|啥|哪些|多少)(?:物体|事件|事|事情|东西|活动|变化|设施)?(?:吗|呢)?",
                q,
            )
        ):
            self.pid = self.prev["place_id"]
            if not self.sid and self.prev.get("session_id") in self.recordings:
                self.sid = self.prev["session_id"]
        self.q = q
        if self.pid:
            self.context["place_id"] = self.pid
        if self.sid:
            self.context["session_id"] = self.sid
        if route_question(self.original) and not (self.prev.get("entity_id") or self.prev.get("image_match")):
            return self.route_answer()
        event_code = re.search(r"(?:E|事件(?:编号|号)?[＃#]?)(\d{1,5})", q)
        object_code = re.search(r"(?:O|物体(?:编号|号)?[＃#]?)(\d{1,5})", q)
        eid = oid = None
        for match, prefix in ((event_code, "E"), (object_code, "O")):
            if match:
                code = f"{prefix}{int(match[1]):0{3 if prefix == 'O' else 2}d}"
                if code not in self.ids:
                    raise LookupError(f"本次索引中没有 {code}，请核对短号。")
                if prefix == "E":
                    eid = self.ids[code]
                else:
                    oid = self.ids[code]

        if not eid and not oid and self.prev.get("selected"):
            oid = self.prev.get("entity_id")
            eid = self.prev.get("event_id")
        self.obj_word = _match(OBJECT_WORDS, q)
        if not self.obj_word and re.search("几辆车|多少辆车", q):
            self.obj_word = "汽车"
        if self.obj_word == "门" and re.search("东门|西门|北门|南门|大门|正门", q):
            raise LookupError("底图还没有这个门的名称。可以用“玻璃门入口”或已知的区域编号查询。")
        self.activity = ACTIVITY.get(_match(ACTIVITY, q))
        # Exact activity tags are useful for resolving a natural event anchor.
        tags = [
            r[0]
            for r in self.mem.db.execute(
                "SELECT DISTINCT json_extract(attributes,'$.activity_tag') FROM nodes WHERE kind='Episode'"
            )
            if r[0]
        ]
        self.activity = _match(tags, q) or self.activity
        self.change = (
            "replaced"
            if re.search(r"换车|更换|换了|替换", q)
            else "appeared"
            if re.search(r"新增|新出现|新来|大巴出现(?:前|后|之)|发现大巴", q)
            else "departed"
            if re.search(r"消失|离开了", q)
            else "occluded"
            if re.search(r"遮挡|挡住", q)
            else "any"
            if re.search(r"变化|变动|改变|跨期|变更", q)
            else None
        )
        phrase = re.search(r'[「“"《]([^」”"》]+)[」”"》]', q)
        self.keyword = phrase[1] if phrase else ""
        when = BEFORE.search(q) or AFTER.search(q) or "同时" in q
        self.direct = "直接" in q
        self.near = bool(NEAR.search(q) and not self.direct and not LINK.search(q))
        radius = re.search(r"(\d{1,4}(?:\.\d+)?)米", q)
        self.radius = float(radius[1]) if radius else 5
        if not 0 < self.radius <= 100:
            raise LookupError("请使用 0 到 100 米以内的正数半径。")

        if not eid and not oid:
            if not (self.change or self.activity or self.obj_word or self.keyword) and (
                re.search(r"这件事|这(?:个|条|起)事件|该事件|那件事", q)
                or when
                or (LINK.search(q) and THING.search(q) and not re.search("这个物体|该物体", q))
            ):
                eid = self.prev.get("event_id")
                if not eid and self.prev.get("event_codes"):
                    return self.clarify("事件", [(code, code, code + " " + q) for code in self.prev["event_codes"]])
                if not eid:
                    return self.result("还不能确定是哪条事件。请发事件短号或描述这件事。", "unsupported")
            if not eid and not self.obj_word and re.search(r"它|这个物体|该物体|这辆车|这一个", q):
                oid = self.prev.get("object_id")
                if not oid:
                    return self.result("请在地图上选取物体，或给出物体名称或短号。", "unsupported")

        mentions_event = bool(EVENT.search(q))
        asks_objects = bool(THING.search(q))
        event_objects = asks_objects and (eid or self.change or self.activity or LINK.search(q) or self.keyword)
        if eid and (self.near or LINK.search(q)):
            event_objects = True
        if oid and self.near and asks_objects and not mentions_event:
            self.intent = "nearby_objects"
            return self.neighboring_objects(oid)
        if (
            (oid or self.obj_word) and re.search("观测|几次|多少次|几条记录|多少条记录", q)
            and not (eid or self.near or LINK.search(q) or re.search("事件|变化|发生", q))
        ):
            self.intent = "objects"
        elif oid:
            self.intent = "object_events" if mentions_event or LINK.search(q) or self.near else "objects"
        elif when:
            self.intent = "event_context"
        elif eid and self.near and mentions_event and not asks_objects:
            self.intent = "nearby_events"
        elif self.change and not eid and re.search("哪些地点|哪些区域|哪里|哪个区域|哪些地区", q):
            self.intent = "events"
        elif event_objects:
            self.intent = "event_objects"
        elif eid:
            self.intent = "events"
        elif (
            self.obj_word
            and not (self.change or self.keyword)
            and (LINK.search(q) or self.near or re.search(r"发生过|发生了|什么事件|哪些事件", q))
            and not re.search(r"人|清扫|扶门|坐在|提着|骑着", q)
        ):
            self.intent = "object_events"
        elif (
            self.obj_word
            and not (mentions_event or self.change or self.keyword or re.search("有人|坐过|坐在|坐长椅|扶门", q))
            and re.search("在哪|哪里|哪儿|什么地方|哪个地方|有|多少|几个|几辆|看到|出现", q)
        ):
            self.intent = "objects"
        elif mentions_event or self.change or self.activity or self.keyword:
            self.intent = "events"
        elif asks_objects or (self.pid and re.search("有什么|有啥", q)):
            self.intent = "objects"
        elif self.pid and re.search("介绍|概览|概况|摘要|概括|说说|在哪|哪里|什么地方", q):
            self.intent = "place_summary"
            return self.place_summary()
        elif self.pid and not q:
            self.intent = "events"
        else:
            return self.result(
                "我可以查地点记录、事件前后和物体关联。请给出地点、事件短号或物体名。", "unsupported"
            )

        if (
            self.intent == "events"
            and self.pid and not (eid or self.obj_word or self.activity or self.keyword or self.change)
            and asks_objects and re.search("事件|活动|事情|发生", q)
        ):
            self.intent = "place_summary"
            return self.place_summary()
        if self.intent == "objects":
            return self.list_objects(oid)
        if self.intent == "object_events":
            return self.object_events(oid)
        if eid:
            events = self.scope("episodes", self.search("episodes", "P01", {"ids": [eid]}, "核对所选事件"))
        elif not (
            self.pid
            or self.sid
            or self.obj_word
            or self.change
            or self.activity
            or self.keyword
            or re.search(r"全部|所有|园区|巡检期间|待核|已确认|已复核|已核实", q)
        ):
            return self.result(
                "还不能确定要查的地点或事件。请先选取地图目标，或输入地点名称和事件短号。", "unsupported"
            )
        else:
            events = self.events()
        if self.intent == "events":
            return self.list_events(events)
        if len(events) != 1:
            opts = []
            for e in events:
                code = self.codes[e["id"]]
                label = f"{code} {self.time(e)} · {self.place(e['place_id'])} · {_short(e['text'], 28)}"
                opts.append((code, label, code + " " + self.original))
            return self.clarify("事件", opts)
        if self.intent == "event_context":
            return self.event_context(events[0])
        if self.intent == "nearby_events":
            return self.neighboring_events(events[0])
        return self.event_objects(events[0])


def ask(question, context=None, db_path=DEFAULT_DB):
    if not isinstance(question, str) or not question.strip() or len(question) > 512:
        raise ValueError("请输入 1 到 512 个字符的问题")
    if context is not None and not isinstance(context, dict):
        raise ValueError("context 必须为字典")
    with Memory(db_path) as mem:
        turn = _Question(mem, context or {})
        try:
            result = turn.run(question)
        except LookupError as exc:
            if type(exc) is not LookupError:
                raise
            result = turn.result(str(exc), "empty")
        if turn.photo_note:
            result["answer"] = turn.photo_note + "\n" + result["answer"]
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--db", default=DEFAULT_DB)
    args = parser.parse_args()
    print(
        json.dumps(
            ask(args.question, db_path=args.db) if args.question else examples(args.db), ensure_ascii=False, indent=2
        )
    )
