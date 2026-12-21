#!/usr/bin/env python3
"""Multimodal VLM + Tool-Calling QA engine over the multi-session park memory index.

Uses grammar-constrained JSON output (`response_format: json_object`) on a local
OpenAI-compatible VLM server (default: Qwen2.5-VL-7B-Instruct on http://127.0.0.1:8795)
to orchestrate deterministic multi-step retrieval, aggregation, and image-intent routing
over retrieval_v2.MemoryV2.
"""

from __future__ import annotations

import argparse
import base64
import inspect
import io
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from qa_evidence import answer_evidence, correct_slots
from retrieval_v2 import DEFAULT_MULTI_DB, MemoryV2

DEFAULT_VLM_URL = os.environ.get("PARK_VLM_URL", "http://127.0.0.1:8799/v1/chat/completions")
DEFAULT_VLM_MODEL = os.environ.get("PARK_VLM_MODEL", "Qwen2.5-VL-7B-Instruct-Q4_K_M")

SYSTEM_PROMPT = """你是园区4D跨期记忆巡检机器人的多模态问答助手。你必须严格通过 JSON 输出，调用工具获取真实数据库证据后再作答，严禁编造任何数据。

每次回复必须是严格合法的 JSON 对象，二选一：
1) 调用工具：
{"action": "call_tool", "tool": "工具名", "arguments": {参数对象}}
2) 给出最终回答（仅在已拿到足够工具结果后使用）：
{"action": "final_answer", "answer": "清晰简洁的中文回答"}

可用工具（共 7 个）：
- list_sessions: {} -> 列出全部巡逻期次与时间。
- resolve_place: {"query": "地名或别名"} -> 解析园区地名（升旗广场、雕塑、草地岔路、小卖部、停车场、玻璃门入口等）。
- search_time_window: {"collection": "episodes"|"observations", "date_start": "YYYY-MM-DD", "date_end": "YYYY-MM-DD", "relative_time": "今天上午/昨天下午/半小时前/过去三天/本周一到周五/这个月/最近一次", "time_of_day_start": "HH:MM", "time_of_day_end": "HH:MM", "place_query": "地名", "place_ids": [...], "class_name": "类别", "keyword": "关键词", "change_type": "appeared|replaced|departed|occluded", "limit": 20}
- aggregate_memory: {"mode": "lifecycle"|"count"|"frequency"|"pattern", "collection": "episodes"|"observations", "class_name": "类别", "keyword": "关键词", "place_query": "地名", "place_ids": [...], "date_start": "...", "date_end": "...", "relative_time": "...", "time_of_day_start": "...", "time_of_day_end": "..."}
  * lifecycle: 查何时出现/消失、持续天数（Q1/Q4/Q21/Q22）
  * count: 物理实体去重计数（Q12/Q13/Q14/Q15/Q16，用 collection="observations"）
  * frequency: 跨期事件频次统计（Q17/Q18/Q19/Q20，用 collection="episodes"）
  * pattern: 时间/小时/地点/路线规律统计（Q5/Q23/Q24/Q25/Q26，用 collection="episodes"）
- get_entity_history: {"entity_id": "..."} -> 查单个实体历次观测与位置变化。
- search_nearby: {"center_xy": [x, y], "radius_m": 8, "collection": "episodes"|"observations", "session_id": "..."} -> 空间半径检索。
- search_by_image: {"intent": "map_region"|"scene_to_place"|"object_to_class", "image_path": "...", "polygon_xy": [...], "place_query": "...", "class_name": "...", "keyword": "...", "collection": "episodes"|"observations"}
  * 用户给了地图框选 polygon_xy -> intent="map_region"
  * 用户给了空路/场景照片问“在这条路上/这个地方看到多少XX” -> 必须先调 intent="scene_to_place" 定位 place_id，拿到 place_id 后再调 aggregate_memory(mode="count", place_ids=[...], class_name="...")
  * 用户给了物体特写照片问“园区有多少个这样的XX” -> 调 intent="object_to_class"

选工具示例：
- “大巴车的时间/路线规律？” -> {"action":"call_tool","tool":"aggregate_memory","arguments":{"mode":"pattern","collection":"episodes","keyword":"大巴"}}
- “哪一期探索了新区域？” -> {"action":"call_tool","tool":"search_time_window","arguments":{"collection":"episodes","event_type":"new_area"}}
- “所有巡逻碰到多少次推垃圾车？” -> {"action":"call_tool","tool":"aggregate_memory","arguments":{"mode":"frequency","collection":"episodes","keyword":"垃圾车"}}
- “草地岔路口有多少个交通锥？” -> {"action":"call_tool","tool":"aggregate_memory","arguments":{"mode":"count","collection":"observations","class_name":"交通锥","place_query":"草地岔路"}}
- “8月14日上午升旗广场是否有人群聚集？” -> {"action":"call_tool","tool":"search_time_window","arguments":{"collection":"episodes","date_start":"2026-08-14","date_end":"2026-08-14","time_of_day_start":"06:00","time_of_day_end":"12:00","place_query":"升旗广场","keyword":"聚集"}}

作答原则：
1. 必须传入准确的 keyword、class_name 或 event_type，不要无过滤拉取全库。用户原问题未提“今天/昨天/最近/半小时/过去/本周/这个月”时，严禁传 relative_time！查全园规律、全期统计或施工持续时长时不要传 relative_time，也不要把“园区”传进 place_query。
2. 若查到 0 条记录或无证据，严禁凭区域名称自行猜测答案，必须如实说明当前检索范围内未找到对应记录。
3. 巡逻为离散采样，总结规律时结合 patrol_baseline_by_hour 说明巡逻采样基线。
4. 新区域按 area_id 去重。area_status 为 confirmed 代表首次扩图，revisit 代表复访。position_source 为 historical_ledger 表示历史坐标，未经本次轨迹修正重算。
5. 图文计数（object_to_class）时，必须直接以工具返回的 unique_entity_count / park_wide_count.unique_entity_count 为准，不要自己数 top_visual_matches 的条数！
6. 场景定位计数（scene_to_place）时，只取 Top-1 最匹配区域（place_ids=[top1_place_id]）再调 aggregate_memory(mode="count")，且保留原问题的时间条件（如“今天”）。"""

VALID_TOOLS = {
    "list_sessions",
    "resolve_place",
    "search_time_window",
    "aggregate_memory",
    "get_entity_history",
    "search_nearby",
    "search_by_image",
}


def _encode_image_data_url(image_path: str | Path, max_side: int = 768) -> str:
    img = Image.open(image_path).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _compact_tool_output(data: Any, max_chars: int = 2400) -> str:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "...(truncated)"


class VLMQAAgent:
    def __init__(
        self,
        db_path: Path | str = DEFAULT_MULTI_DB,
        vlm_url: str = DEFAULT_VLM_URL,
        model: str = DEFAULT_VLM_MODEL,
        clip_device: str = "cpu",
        max_steps: int = 5,
    ):
        self.db_path = Path(db_path).resolve()
        self.vlm_url = vlm_url
        self.model = model
        self.clip_device = clip_device
        self.max_steps = max_steps
        self._lock = threading.Lock()
        self._mem = MemoryV2(self.db_path, device=self.clip_device)

    def close(self):
        self._mem.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _call_vlm(self, messages: list[dict[str, Any]], json_mode: bool = True) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 1024,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        resp = requests.post(self.vlm_url, json=payload, timeout=120)
        resp.raise_for_status()
        return (resp.json()["choices"][0]["message"].get("content") or "").strip()

    def _dispatch_tool(
        self,
        name: str,
        args: dict[str, Any],
        user_image_path: str | None,
        user_polygon: list[list[float]] | None,
        question: str = "",
    ) -> Any:
        import re

        if name == "patrol_patterns" and not question:
            from patrol_patterns import query_patterns
            return query_patterns(self._mem, **args)
        fn_map = {
            "list_sessions": self._mem.list_sessions,
            "resolve_place": self._mem.resolve_place,
            "search_time_window": self._mem.search_time_window,
            "aggregate_memory": self._mem.aggregate_memory,
            "get_entity_history": self._mem.get_entity_history,
            "search_nearby": self._mem.search_nearby,
            "search_by_image": self._mem.search_by_image,
        }
        if name not in fn_map:
            raise ValueError(f"Unknown tool: {name}")
        fn = fn_map[name]
        allowed = set(inspect.signature(fn).parameters)
        clean_args = {k: v for k, v in (args or {}).items() if k in allowed and v is not None}

        if not question and name == "search_time_window" and "limit" in args:
            clean_args["limit"] = args["limit"]
        if question and name in {"search_time_window", "aggregate_memory"}:
            correct_slots(self._mem, question, clean_args)
            if name == "search_time_window":
                clean_args["limit"] = max(1, min(int(clean_args.get("limit", 30)), 100))
            if "subject" in clean_args:
                clean_args.pop("subject")  # typed filters are assigned by the evidence planner

        # Guardrail 2: reject non-ID Chinese text passed to get_entity_history
        if name == "get_entity_history":
            eid = str(clean_args.get("entity_id") or "")
            if not eid.startswith(("entity:", "instance:", "group:", "zone:two_wheelers:")):
                return {
                    "error": f"entity_id 必须是真实实体编号（如 entity:...），不能直接传中文名“{eid}”。请先调用 search_time_window 查出真实 entity_id。"
                }

        if name == "search_by_image":
            if question:
                clean_args.pop("subject",None)
                if user_polygon and self._mem.recordings:
                    from qa_evidence import time_slots
                    clean_args.update(time_slots(question,self._mem.recordings[-1]["date"]))
            clean_args.pop("image_path", None)
            if user_image_path:
                clean_args["image_path"] = user_image_path
            # Guardrail 3: always prefer caller-supplied polygon_xy over VLM-reconstructed polygon
            if user_polygon:
                clean_args["intent"] = "map_region"
                clean_args["polygon_xy"] = user_polygon
            # Guardrail 4: enforce scene_to_place when user asks "这条路/这个地方/这里" with a photo
            elif user_image_path and question and re.search(r"这条路|这个地方|这里|该路段", question):
                clean_args["intent"] = "scene_to_place"
        if question:
            args.clear()
            args.update(clean_args)
        return fn(**clean_args)

    def ask(
        self,
        question: str,
        image_path: str | None = None,
        polygon_xy: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        tool_trace: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []

        def record(tool_name, fn_args, out):
            tool_trace.append(
                {
                    "step": len(tool_trace) + 1,
                    "tool": tool_name,
                    "args": {k:v for k,v in fn_args.items() if k != "image_path"},
                    "summary": _summarize_out(out),
                    "filter": out.get("filter") if isinstance(out, dict) else None,
                    "highlights": _extract_highlights(out),
                }
            )
            records = _extract_records(out)
            keep = 15 if (fn_args.get("subject") == "waste_cart" or fn_args.get("dates")) else 6
            if (out.get("filter") or {}).get("current_state"):
                keep = 32  # one recent proof per physical identity for small inventories
            if fn_args.get("subject") and len(records) > keep:
                if fn_args["subject"] == "construction":
                    direct = [r for r in records if r.get("action_kind") == "construction"]
                    records = direct[-1:] + records[-5:]
                elif fn_args["subject"] != "waste_cart":
                    records = records[:3] + records[-3:]
            for rec in records[:keep]:
                if rec.get("id") and all(c["id"] != rec["id"] for c in citations):
                    citations.append(
                        {
                            "id": rec["id"],
                            "relation": ("卸货线索（未确认）" if fn_args.get("subject") in {"unloading_check", "van_check"}
                                         else "货物转移" if rec.get("transfer_confirmed") else "检索证据"),
                            "session_id": rec.get("session_id"),
                            "start_time": rec.get("start_time"),
                            "place_name": rec.get("place_name"),
                            "text": (rec.get("text") or "")[:80],
                            "evidence_refs": rec.get("evidence_refs", [])[:1],
                        }
                    )

        def call(name, **args):
            # Planner slots are derived from the user and validated tool outputs.
            # Do not re-apply the primary window to a labelled follow-up lookup.
            with self._lock:
                out = self._dispatch_tool(name, args, image_path, polygon_xy)
            record(name, args, out)
            return out

        def result(answer, engine):
            return {
                "status": "ok" if answer else "empty", "question": question, "answer": answer,
                "tool_calls": tool_trace, "citations": citations[:32 if any((t.get("filter") or {}).get("current_state") for t in tool_trace) else 15], "model": engine,
                "db_path": str(self.db_path), "elapsed_s": round(time.monotonic() - t0, 2),
            }

        meta = self._mem.list_sessions()
        latest = meta["latest_session"]
        if not latest:
            return result("记忆库中尚无巡逻记录。", "evidence")
        grounded = answer_evidence(self._mem, question, image_path, polygon_xy, call)
        if grounded is not None:
            return result(grounded, "evidence")
        context_note = (
            f"【记忆库概况】共 {meta['total_sessions']} 次巡逻，"
            f"日期范围 {meta['date_range'][0]} 至 {meta['date_range'][1]}，"
            f"最新一次巡逻为第 {latest['seq_no']} 期（{latest['captured_at']}，{latest['weekday']}）。"
        )
        user_text = f"{context_note}\n用户问题：{question}"
        if image_path:
            user_text += f"\n（用户附带了一张图片，路径为 `{image_path}`，请先看图判断意图再调用 search_by_image）"
        if polygon_xy:
            user_text += f"\n（用户在地图上框选了多边形区域 polygon_xy={json.dumps(polygon_xy)}，请调用 search_by_image(intent='map_region')）"

        if image_path and Path(image_path).is_file():
            user_content: Any = [
                {"type": "image_url", "image_url": {"url": _encode_image_data_url(image_path)}},
                {"type": "text", "text": user_text},
            ]
        else:
            user_content = user_text

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        final_answer = ""
        for step in range(self.max_steps):
            raw_text = self._call_vlm(messages, json_mode=True)
            try:
                obj = json.loads(raw_text)
            except json.JSONDecodeError:
                import re

                m = re.search(r'"answer"\s*:\s*"(.*)', raw_text, re.DOTALL)
                if m:
                    final_answer = m.group(1).rstrip(' \n\r\t"}').replace('\\n', '\n').replace('\\"', '"')
                else:
                    final_answer = raw_text
                break

            if not isinstance(obj, dict):
                continue
            action = obj.get("action")
            tool_name = obj.get("tool") or obj.get("name")
            if action == "final_answer" or (not tool_name and obj.get("answer")):
                if not any(t["tool"] not in {"resolve_place", "list_sessions"} and not t["summary"].get("error")
                           for t in tool_trace) and not (tool_trace and "巡逻" in question and "期次" in question):
                    messages.append({"role": "assistant", "content": raw_text})
                    messages.append(
                        {
                            "role": "user",
                            "content": '仅有地名或期次不足以回答。请调用 search_time_window 或 aggregate_memory 查找对应事件或物体观测。',
                        }
                    )
                    continue
                final_answer = str(obj.get("answer") or raw_text).strip()
                break

            if tool_name not in VALID_TOOLS:
                messages.append({"role": "assistant", "content": raw_text})
                messages.append(
                    {
                        "role": "user",
                        "content": f'工具 "{tool_name}" 不存在。请从 {sorted(VALID_TOOLS)} 中选择，或返回 {{"action":"final_answer","answer":"..."}}。',
                    }
                )
                continue

            fn_args = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else {}
            try:
                with self._lock:
                    out = self._dispatch_tool(tool_name, fn_args, image_path, polygon_xy, question=question)
            except Exception as exc:
                out = {"error": str(exc)}

            # Strip base64 image from earlier user message after step 0 to save context tokens in multi-step calls
            if step == 0 and isinstance(messages[1].get("content"), list):
                messages[1] = {"role": "user", "content": user_text}

            record(tool_name, fn_args, out)
            messages.append({"role": "assistant", "content": raw_text})
            next_hint = (
                '请基于以上真实结果，如需进一步查询请继续返回 {"action":"call_tool",...}，否则返回 {"action":"final_answer","answer":"..."}。'
                if step < self.max_steps - 2
                else '已到最后一步，请立即返回 {"action":"final_answer","answer":"..."} 总结上述真实结果。'
            )
            messages.append({"role": "user", "content": f"工具 {tool_name} 返回结果：\n{_compact_tool_output(out)}\n{next_hint}"})

        if not citations and not any(t["tool"] == "list_sessions" and "期次" in question for t in tool_trace):
            final_answer = "当前检索范围内没有可核实的事件或物体证据，无法判断。"
        elif not final_answer:
            final_answer = "已检索到相关片段，现有证据不足以确定答案。"
        return result(final_answer, self.model)


def _summarize_out(out: Any) -> dict[str, Any]:
    if not isinstance(out, dict):
        return {"type": type(out).__name__}
    summary = {}
    for k in (
        "error",
        "total_sessions",
        "matched_count",
        "unique_entity_count",
        "including_group_neighbors",
        "total_occurrences",
        "total_records",
        "record_count",
        "peak_visible",
        "distinct_sessions",
        "distinct_days",
        "span_days_inclusive",
        "found",
        "inferred_class",
    ):
        if k in out:
            summary[k] = out[k]
    if "matched" in out and isinstance(out["matched"], list):
        summary["matched_places"] = [p.get("name") for p in out["matched"]]
    if "matched_places" in out and isinstance(out["matched_places"], list):
        summary["matched_places"] = [p.get("place_name") for p in out["matched_places"]]
    return summary


def _extract_highlights(out: Any) -> dict[str, Any]:
    if not isinstance(out, dict):
        return {}
    hl: dict[str, Any] = {}
    for k in ("by_hour", "by_place", "by_date", "by_time_bucket", "observed_dates", "inferred_class_zh", "note", "error"):
        v = out.get(k)
        if v:
            if isinstance(v, dict):
                hl[k] = dict(list(v.items())[:6])
            elif isinstance(v, list):
                hl[k] = v[:8]
            else:
                hl[k] = v
    if isinstance(out.get("first_seen"), dict):
        hl["first_seen"] = f"{out['first_seen'].get('start_time') or out['first_seen'].get('date')} · {out['first_seen'].get('place_name')}"
    if isinstance(out.get("last_seen"), dict):
        hl["last_seen"] = f"{out['last_seen'].get('start_time') or out['last_seen'].get('date')} · {out['last_seen'].get('place_name')}"
    if isinstance(out.get("matched"), list) and out["matched"]:
        hl["matched_places"] = [p.get("name") for p in out["matched"][:6]]
    if isinstance(out.get("matched_places"), list) and out["matched_places"]:
        hl["matched_places"] = [f"{p.get('place_name')}({p.get('similarity')})" for p in out["matched_places"][:4]]
    return hl


def _extract_records(out: Any) -> list[dict[str, Any]]:
    if not isinstance(out, dict):
        return []
    recs = []
    if isinstance(out.get("result"), dict):
        recs.extend(_extract_records(out["result"]))
    for key in ("records", "sample_entities", "outside_members", "observations", "linked_episodes"):

        if isinstance(out.get(key), list):
            recs.extend(out[key])
    for key in ("first_seen", "last_seen", "first_finished", "first_present", "first_occurrence", "last_occurrence"):
        if isinstance(out.get(key), dict):
            recs.append(out[key])
    if not recs and isinstance(out.get("top_visual_matches"), list):
        recs.extend(out["top_visual_matches"])
    samples = out.get("samples", [])
    if samples:
        recs.extend(samples)
    return list({rec.get("id"): rec for rec in recs}.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Chinese question to ask")
    parser.add_argument("--db", type=Path, default=DEFAULT_MULTI_DB)
    parser.add_argument("--image", help="Optional path to uploaded image")
    parser.add_argument("--vlm-url", default=DEFAULT_VLM_URL)
    parser.add_argument("--model", default=DEFAULT_VLM_MODEL)
    parser.add_argument("--clip-device", default="cpu")
    args = parser.parse_args()
    with VLMQAAgent(db_path=args.db, vlm_url=args.vlm_url, model=args.model, clip_device=args.clip_device) as agent:
        res = agent.ask(args.question, image_path=args.image)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
