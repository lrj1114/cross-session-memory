"""Four evidence-grounded retrieval skills and Chinese/English question routing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sqlite3

from retrieval import Retrieval


SKILLS = (
    "retrieve-place-history", "retrieve-object-evolution", "retrieve-person-trace", "retrieve-session-diff",
)
CHANGE_TYPES = ("appeared", "replaced", "departed", "group_modified")
CHANGE_ZH = {"appeared": "新增", "replaced": "换新", "departed": "离开", "group_modified": "组内变化"}
CLASSES = {
    "bus": ("大巴", "公交车", "巴士", "客车", "bus"),
    "car": ("轿车", "汽车", "换车", "车辆", "car"),
    "traffic_cone": ("路锥", "锥桶", "交通锥", "cone"),
    "barrier": ("围挡", "护栏", "barrier"),
    "sign": ("标牌", "指示牌", "sign"),
    "temporary_sign": ("临时标牌",),
    "drain_grate": ("井盖", "排水格栅", "格栅", "grate"),
    "fire_cabinet": ("消防柜",),
    "electrical_box": ("电箱",),
    "bench": ("长椅", "bench"),
    "furniture": ("座椅",),
    "pillar": ("立柱", "柱子"),
    "building": ("建筑", "楼"),
    "tree": ("树木", "tree"),
    "door": ("玻璃门", "大门", "门口", "door"),
    "cart": ("手推车", "推车", "cart"),
    "motorcycle": ("摩托", "电动车"),
    "bicycle": ("自行车",),
}
CLASS_ZH = {key: aliases[0] for key, aliases in CLASSES.items()}


def item_refs(result):
    return result.get("evidence_refs", [])


def record_text(row):
    return row.get("summary_zh") or row.get("desc_zh") or CLASS_ZH.get(row.get("class_name"), row.get("class_name", ""))


def evidence_response(skill, answer, items=(), refs=(), matched_count=None, status="ok", **fields):
    unique_refs = {}
    for ref in refs:
        key = (ref.get("event_id"), ref.get("index"), ref.get("obs_id"), ref.get("session_id"), ref.get("frame"))
        unique_refs.setdefault(key, ref)
    unique_points = {}
    for row in items:
        position = row.get("position_m")
        if position is None:
            continue
        point = {key: row[key] for key in ("entity_id", "event_id", "obs_id", "session_id", "frame") if row.get(key) is not None}
        point.update(position_m=position, label=record_text(row))
        point_key = (point.get("entity_id"), point.get("event_id"), point.get("obs_id"), tuple(position))
        unique_points.setdefault(point_key, point)
    return {"skill": skill, "status": status, "answer": answer, "items": list(items),
            "evidence_refs": list(unique_refs.values())[:12], "map_points": list(unique_points.values())[:40],
            "matched_count": len(items) if matched_count is None else matched_count, **fields}


class MemorySkills:
    def __init__(self, retrieval):
        self.retrieval = retrieval

    def run(self, name, query):
        handlers = dict(zip(SKILLS, (self.place_history, self.object_evolution, self.person_trace, self.session_diff)))
        if name not in handlers:
            raise ValueError(f"未知 Skill {name}")
        result = handlers[name](query)
        question = query.get("evidence_question")
        if question and result["evidence_refs"]:
            inspection = self.retrieval.call("P13", {"question": question, "evidence_refs": result["evidence_refs"][:4]})
            result["evidence_inspection"] = {field: inspection[field] for field in ("status", "answer", "message")
                                             if field in inspection}
        return result

    def place_history(self, query):
        center = query.get("center_m")
        if center is None and query.get("entity_id"):
            target = self.retrieval.call("P01", {"ids": [query["entity_id"]]})
            if target["items"]:
                center = target["items"][0]["position_m"][:2]
        if center is None:
            return evidence_response(SKILLS[0], "请在地图上选一个有位置的物体，或在问题中提供 map_v1 坐标。", status="needs_context")
        radius = query.get("radius_m", 10)
        spatial = {"center_m": center, "radius_m": radius}
        scope = {}
        if "session_ids" in query:
            scope["session_ids"] = query["session_ids"]
        event_scope = {**scope, "record_type": "events"}
        if query.get("change_subtype"):
            events = self.retrieval.call(
                "P02", {"record_type": "events", "fields": {"change_subtype": query["change_subtype"]}},
                event_scope, "collection",
            )
            event_scope["result_set_id"] = events["result_set_id"]
        event_hits = self.retrieval.call("P03", {**spatial, "top_k": 30}, event_scope)
        obs_hits = self.retrieval.call("P03", {**spatial, "top_k": 30}, {**scope, "record_type": "entity_observations"})
        selected = sorted(event_hits["items"], key=lambda row: (row["session_id"], row.get("event_time_s") or 0))
        names = [f"{row['session_id']} {record_text(row)}" for row in selected[:5]]
        answer = f"距该位置 {radius:g} 米内共有 {event_hits['matched_count']} 条事件和 {obs_hits['matched_count']} 条物体观测。"
        if names:
            answer += "\n" + "\n".join(names)
        return evidence_response(SKILLS[0], answer, [*selected, *obs_hits["items"][:10]],
                                 [*item_refs(event_hits), *item_refs(obs_hits)], event_hits["matched_count"])

    def object_evolution(self, query):
        start = query.get("entity_id")
        if not start:
            return evidence_response(SKILLS[1], "请在地图上选定一个物体，或提供物体实体编号。", status="needs_context")
        first = self.retrieval.call("P01", {"ids": [start]})
        if not first["items"]:
            return evidence_response(SKILLS[1], "账本中没有这个物体。")
        current = [start]
        visited = {start}
        while current and len(visited) < 200:
            hit = self.retrieval.call("P11", {"ids": current, "edge_type": "REPLACED_BY"}, output_format="collection")
            edges = self.retrieval.result_sets.get(hit["result_set_id"]).rows
            current = sorted({edge[key] for edge in edges for key in ("src_id", "dst_id")} - visited)
            visited.update(current[:200 - len(visited)])
        entities = self.retrieval.call("P01", {"ids": sorted(visited), "top_k": 100})
        observations = self.retrieval.call("P02", {
            "record_type": "entity_observations", "fields": {"entity_id": sorted(visited)}, "top_k": 80,
        })
        events = {}
        for field in ("entity_id", "related_entity_id"):
            hits = self.retrieval.call("P02", {
                "record_type": "events", "fields": {field: sorted(visited), "event_type": "object_change"}, "top_k": 80,
            })
            events.update({row["event_id"]: row for row in hits["items"]})
        ordered = sorted(events.values(), key=lambda row: (
            row["session_id"], row["event_time_s"] or 0, row["event_id"],
        ))
        event_result = self.retrieval.call("P01", {"record_type": "events", "ids": [row["event_id"] for row in ordered], "top_k": 160})
        entities_sorted = sorted(entities["items"], key=lambda row: (row["first_seen_seq"], row["entity_id"]))
        answer = f"沿换新关系查到 {len(visited)} 个实体，关联 {len(ordered)} 条变化和 {observations['matched_count']} 条观测。"
        if ordered:
            answer += "\n" + "\n".join(f"{row['session_id']} {record_text(row)}" for row in ordered[:5])
        return evidence_response(SKILLS[1], answer, [*ordered, *entities_sorted, *observations["items"][:12]],
                                 [*item_refs(event_result), *item_refs(observations)], len(ordered))

    def person_trace(self, query):
        if not self.retrieval.allow_person_search:
            return evidence_response(SKILLS[2], "当前未启用人物实体查询。", status="unavailable")
        if query.get("image") is not None or query.get("vector") is not None:
            candidate_query = {key: query[key] for key in ("image", "vector", "model_id") if key in query}
            ranked = self.retrieval.call("P09", {**candidate_query, "image_kind": "face", "top_k": 2})
            if ranked["status"] != "ok":
                return evidence_response(SKILLS[2], ranked["message"], status="unavailable")
            if len(ranked["items"]) > 1 and ranked["items"][0]["score"] - ranked["items"][1]["score"] < 0.05:
                return evidence_response(SKILLS[2], "有多个相似人物候选，需核对匿名人物编号。", status="needs_context")
            person = ranked["items"][0]["entity_id"] if ranked["items"] else None
            if person is None:
                return evidence_response(SKILLS[2], "没有达到人物匹配门槛的历史实体。")
        else:
            person = query.get("entity_id")
        if not person:
            return evidence_response(SKILLS[2], "请提供匿名人物编号。", status="needs_context")
        found = self.retrieval.call("P02", {"fields": {"entity_id": person, "entity_type": "person"}})
        if not found["items"]:
            return evidence_response(SKILLS[2], "账本中没有该匿名人物实体。")
        scope = {"session_ids": query["session_ids"]} if "session_ids" in query else {}
        relations = self.retrieval.call("P11", {
            "ids": [person], "direction": "out", "edge_type": ["PARTICIPATED_IN", "INTERACTED_WITH"], "top_k": 200,
        }, scope)
        observed = self.retrieval.call("P02", {
            "record_type": "entity_observations", "fields": {"entity_id": person, "observation_kind": "seen"}, "top_k": 200,
        }, scope)
        event_ids = sorted({row["dst_id"] for row in relations["items"] if row["edge_type"] == "PARTICIPATED_IN"})
        object_ids = sorted({row["dst_id"] for row in relations["items"] if row["edge_type"] == "INTERACTED_WITH"})
        events = self.retrieval.call("P01", {"record_type": "events", "ids": event_ids, "top_k": 200}, scope)
        objects = self.retrieval.call("P01", {"ids": object_ids, "top_k": 200})
        times = sorted({row["session_id"] for row in observed["items"]})
        answer = f"{person} 有 {observed['matched_count']} 条观测、{events['matched_count']} 条活动事件和 {objects['matched_count']} 个交互物体。"
        if times:
            answer += "观测期次为 " + "、".join(times) + "。"
        return evidence_response(SKILLS[2], answer, [*events["items"], *observed["items"][:20], *objects["items"]],
                                 item_refs(events), observed["matched_count"])

    def session_diff(self, query):
        sessions = self.retrieval.call("P12", {
            "record_type": "sessions", "order_by": "seq_no", "descending": False, "top_k": 200,
        })["items"]
        by_id = {row["session_id"]: row["seq_no"] for row in sessions}
        latest = sessions[-1]["session_id"] if sessions else None
        end = query.get("to_session_id") or latest
        before_end = [row["session_id"] for row in sessions if end in by_id and row["seq_no"] < by_id[end]]
        start = None if query.get("single_session") else (query.get("from_session_id") or (before_end[-1] if before_end else None))
        if end not in by_id or (start is not None and start not in by_id):
            return evidence_response(SKILLS[3], "账本中没有指定期次。", status="needs_context")
        if start and by_id[start] >= by_id[end]:
            return evidence_response(SKILLS[3], f"请按先后顺序选择两期。{start} 与 {end} 的顺序不成立。", status="needs_context")
        since = by_id[start] + 1 if start else by_id[end]
        p06 = self.retrieval.call("P06", {
            "record_type": "events", "seq_no": [since, by_id[end]],
        }, output_format="collection")
        scope = {"result_set_id": p06["result_set_id"]}
        event_types = query.get("change_subtype", list(CHANGE_TYPES))
        changes = self.retrieval.call("P02", {
            "fields": {"event_type": "object_change", "change_subtype": event_types},
        }, scope, "collection")
        scope = {"result_set_id": changes["result_set_id"]}
        if query.get("class_name"):
            entities = self.retrieval.call("P02", {"fields": {"class_name": query["class_name"]}}, output_format="collection")
            ids = [row["entity_id"] for row in self.retrieval.result_sets.get(entities["result_set_id"]).rows]
            selected = {}
            for key in ("entity_id", "related_entity_id"):
                matches = self.retrieval.call("P02", {"fields": {key: ids}}, scope, "collection")
                for row in self.retrieval.result_sets.get(matches["result_set_id"]).rows:
                    selected[row["event_id"]] = row
            scope = {"ids": sorted(selected), "record_type": "events"}
        totals = self.retrieval.call("P12", {
            "record_type": "events", "group_by": "change_subtype", "order_by": "event_time_s", "descending": False, "top_k": 100,
        }, scope)
        counts = {group["value"]: group["count"] for group in totals["aggregation"].get("groups", [])}
        heading = f"{start} 至 {end}" if start else end
        category = CLASS_ZH.get(query.get("class_name"), query.get("class_name", ""))
        breakdown = "、".join(f"{CHANGE_ZH[k]} {counts.get(k, 0)} 条" for k in CHANGE_TYPES)
        answer = f"{heading} 的{category}账本变化共 {totals['matched_count']} 条，{breakdown}。"
        if totals["items"]:
            answer += "\n" + "\n".join(record_text(row) for row in totals["items"][:6])
        return evidence_response(SKILLS[3], answer, totals["items"], item_refs(totals), totals["matched_count"],
                                 change_counts=counts, from_session_id=start, to_session_id=end)

    def answer(self, question, context=None):
        if not isinstance(question, str) or not question.strip() or len(question) > 1000:
            raise ValueError("问题须为 1 至 1000 个字符")
        context = context or {}
        query = {}
        text = question.strip().lower()
        session_ids = extract_sessions(text, self.retrieval)
        if any(not sid for sid in session_ids):
            return evidence_response(SKILLS[3], "账本中没有问题指定的期次。", status="needs_context")
        current = context.get("session_id")
        entity = re.search(r"(?:entity|group|person):[a-z0-9_:-]+", text)
        entity_id = entity.group(0) if entity else context.get("entity_id")
        class_matches = [(len(label), key) for key, labels in CLASSES.items() for label in labels
                         if (re.search(rf"(?<![a-z]){re.escape(label)}(?![a-z])", text) if label.isascii() else label in text)]
        class_name = max(class_matches)[1] if class_matches else None
        change_subtype = next((kind for kind, word in CHANGE_ZH.items() if word in text), None)
        person_request = bool(re.search(r"人物轨迹|人物追踪|同一位|同一个人|人脸|person trace|person:", text))
        relative = bool(re.search(r"本期|这期|当前|this session", text))
        inspect = bool(re.search(r"看原图|原图里|照片里|证据图中|inspect (?:evidence|image)", text))
        if inspect:
            query["evidence_question"] = question
        if person_request:
            if not context.get("allow_person_search", self.retrieval.allow_person_search):
                return evidence_response(SKILLS[2], "当前未启用人物实体查询。", status="unavailable")
            if session_ids:
                query["session_ids"] = session_ids
            return self.run(SKILLS[2], {**query, "entity_id": entity_id})
        coord = re.search(r"[\[(（]\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)(?:\s*[,，]\s*(-?\d+(?:\.\d+)?))?\s*[\])）]", text)
        is_place = bool(coord or re.search(r"附近|这里|这个地点|此处|place history|near", text))
        if is_place:
            if coord:
                query["center_m"] = [float(value) for value in coord.groups() if value is not None]
            radius = re.search(r"([\d.]+)\s*(?:米|m\b)", text)
            if radius:
                query["radius_m"] = float(radius.group(1))
            if session_ids or (relative and current):
                query["session_ids"] = session_ids or [current]
            if change_subtype:
                query["change_subtype"] = change_subtype
            return self.run(SKILLS[0], {**query, "entity_id": entity_id})
        if (entity_id and re.search(r"演变|换新|换过|历史|轨迹|evolut|replac", text)
                and len(session_ids) < 2 and not re.search(r"两期|各期|全园区|比较|差异", text)):
            return self.run(SKILLS[1], {**query, "entity_id": entity_id})
        if len(session_ids) >= 2 or re.search(r"变化|差异|比较|新增|换新|离开|group_modified|diff|change", text):
            if len(session_ids) >= 2:
                query["from_session_id"], query["to_session_id"] = session_ids[:2]
            elif session_ids or (relative and current):
                query["to_session_id"] = (session_ids or [current])[0]
                query["single_session"] = True
            if class_name:
                query["class_name"] = class_name
            if change_subtype:
                query["change_subtype"] = change_subtype
            return self.run(SKILLS[3], query)
        scope = {"session_ids": session_ids or [current]} if session_ids or (relative and current) else {}
        if class_name:
            return self._class_answer(class_name, scope, question if inspect else None)
        if entity_id:
            return self.run(SKILLS[1], {**query, "entity_id": entity_id})
        phrase = re.sub(r"^(园区里|园区|请问|查找|查一下|搜索|有没有|是否有)+|[？?。！!]+$", "", text).strip()
        if not phrase:
            return evidence_response("search_text", "请提供要查的物体、事件、期次或地点。", status="needs_context")
        result = self.retrieval.call("P07", {"record_type": "events", "text": phrase, "top_k": 12}, scope)
        if not result["matched_count"]:
            planned = self._model_answer(question, context, entity_id)
            if planned is not None:
                return planned
            return evidence_response("search_text", "账本中没有匹配的事件。可以试试物体类别、两期差异或地图附近的变化。")
        lines = "\n".join(f"{item['session_id']} {record_text(item)}" for item in result["items"][:6])
        return evidence_response("search_text", f"找到 {result['matched_count']} 条相关事件。\n{lines}",
                                 result["items"], item_refs(result), result["matched_count"])

    def _model_answer(self, question, context, entity_id):
        plan = getattr(self.retrieval.providers, "plan", None)
        if plan is None:
            return None
        sessions = self.retrieval.call(
            "P12", {"record_type": "sessions", "order_by": "seq_no", "descending": False, "top_k": 200},
        )["items"]
        known = [session["session_id"] for session in sessions]
        permission = context.get("allow_person_search", self.retrieval.allow_person_search)
        safe_context = {"session_id": context.get("session_id"), "entity_id": entity_id,
                        "allow_person_search": bool(permission and self.retrieval.allow_person_search)}
        decision = plan(question, safe_context, known)
        if not decision or decision.get("skill") not in SKILLS:
            return None
        skill = decision["skill"]
        query = {}
        mentioned = extract_sessions(question, self.retrieval)
        if skill == SKILLS[3]:
            if len(mentioned) >= 2:
                query["from_session_id"], query["to_session_id"] = mentioned[:2]
            elif mentioned:
                query.update(to_session_id=mentioned[0], single_session=True)
        if skill in {SKILLS[0], SKILLS[2]} and mentioned:
            query["session_ids"] = mentioned
        if skill in {SKILLS[0], SKILLS[1], SKILLS[2]}:
            query["entity_id"] = entity_id
        if skill == SKILLS[2] and not safe_context["allow_person_search"]:
            return None
        try:
            return self.run(skill, query)
        except (ValueError, TypeError, KeyError):
            return None

    def _class_answer(self, class_name, scope, evidence_question):
        matched = self.retrieval.call("P02", {
            "fields": {"class_name": class_name, "entity_type": "object"}, "top_k": 40,
        }, scope)
        label = CLASS_ZH.get(class_name, class_name)
        live = sum(row["status"] == "live" for row in matched["items"])
        answer = f"找到 {matched['matched_count']} 个{label}实体。"
        if matched["matched_count"] == len(matched["items"]) and matched["matched_count"]:
            answer += f"其中 {live} 个当前在库。"
        result = evidence_response("search_field", answer, matched["items"], item_refs(matched), matched["matched_count"])
        if evidence_question and result["evidence_refs"]:
            inspection = self.retrieval.call(
                "P13", {"question": evidence_question, "evidence_refs": result["evidence_refs"][:4]}, scope,
            )
            result["evidence_inspection"] = {field: inspection[field] for field in ("status", "answer", "message")
                                             if field in inspection}
        return result


def extract_sessions(question, retrieval):
    sessions = retrieval.call("P12", {"record_type": "sessions", "order_by": "seq_no", "descending": False, "top_k": 200})["items"]
    by_id = {row["session_id"]: row for row in sessions}
    by_seq = {row["seq_no"]: row["session_id"] for row in sessions}
    hits = []
    for match in re.finditer(r"(?<![a-z0-9_])(\d{8}_\d{6})(?![a-z0-9_])|第\s*([一二三四五六七八九十两\d]+)\s*期|(?<!\d)(\d{1,2})[-月/](\d{1,2})(?:日|号)?",
                             question):
        if match[1]:
            sid = match[1]
        elif match[2]:
            number = chinese_number(match[2])
            sid = by_seq.get(number)
        else:
            prefix = f"{int(match[3]):02d}{int(match[4]):02d}"
            matching = [key for key in by_id if key[4:8] == prefix]
            sid = matching[0] if len(matching) == 1 else None
        if sid not in hits:
            hits.append(sid)
    return hits


def chinese_number(value):
    if value.isdecimal():
        return int(value)
    digits = dict(zip("一二三四五六七八九", range(1, 10)))
    digits["两"] = 2
    if "十" in value:
        before, after = value.split("十", 1)
        return digits.get(before, 1) * 10 + digits.get(after, 0)
    return digits.get(value)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--skill", choices=SKILLS)
    parser.add_argument("--query", default="{}")
    parser.add_argument("--context", default="{}")
    parser.add_argument("--db", type=Path, default=here / "master_memory.sqlite3")
    parser.add_argument("--cold-root", type=Path, default=here / "sessions")
    parser.add_argument("--project-root", type=Path, default=here.parents[2])
    parser.add_argument("--allow-person-search", action="store_true")
    args = parser.parse_args()
    try:
        retrieval = Retrieval(args.db, args.cold_root, args.project_root, allow_person_search=args.allow_person_search)
        service = MemorySkills(retrieval)
        result = service.run(args.skill, json.loads(args.query)) if args.skill else service.answer(
            args.question, json.loads(args.context),
        )
    except (ValueError, KeyError, TypeError, sqlite3.Error, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 3 if result["status"] == "unavailable" else 0


if __name__ == "__main__":
    raise SystemExit(main())
