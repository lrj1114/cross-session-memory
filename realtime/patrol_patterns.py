"""Derived patrol summaries. Keep verified actions separate from contextual observations."""

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

PARK_TZ = timezone(timedelta(hours=8))
TOPICS = {
    "shuttle_departure": "班车出发",
    "shuttle_arrival": "班车到达",
    "waste_collection": "清运垃圾",
    "cart_delivery": "小推车送货",
}
SHUTTLE = ("shuttle_departure", "shuttle_arrival")
VERIFIED = {"verified", "confirmed", "accepted"}


def topics_for(q):
    """Keep generic bus counts, unloading and tracking questions on their own routes."""
    found = []
    if re.search("班车|通勤车|接驳车", q):
        if re.search("出发|发车|开出|驶离|离站|开走|几点走|出站", q):
            found.append("shuttle_departure")
        if re.search("到达|抵达|到站|进站|驶入|到场|几点到|什么时候到", q):
            found.append("shuttle_arrival")
        if not found and re.search("到发|发到|规律|时刻|时间|班次|几点|早晚|什么时候", q):
            found.extend(SHUTTLE)
    if re.search(
        "清运.{0,3}垃圾|垃圾.{0,3}清运|垃圾车.{0,8}(?:规律|通常|一般|几点)|(?:通常|一般).{0,8}垃圾车", q
    ):
        found.append("waste_collection")
    if re.search("推车|手拉车|平板车", q) and (
        re.search("送货|配送|送达|交付|送了?几次货|送了?多少次货", q)
        or re.search("运货|运送物资|载货", q)
        and re.search("几次|多少次|规律|时段|通常|一般", q)
    ):
        found.append("cart_delivery")
    return found


def refine_scope(q, slots, region):
    """Do not silently broaden an unrecognised place or date to a park-wide habit."""
    if not region and re.search(
        r"(?:在|从|到|于).{1,12}(?:门前|门旁|附近|食堂|楼下|路口|门外|车站|园外|路边|楼前)|"
        r"(?:食堂|餐厅|校门|大门|仓库|办公楼|宿舍|车站|厂房|东门|西门|南门|北门|园外)",
        q,
    ):
        return "无法确定这个地点对应的分区，请选择地图区域后再查。"
    if not slots and re.search(
        r"上周|上月|前一(?:期|次)|最近|上次|上期|本期|这期|周[一二三四五六日天]|\d+月|第.{1,4}期", q
    ):
        return "请指定巡逻期号或具体日期，以便核对该时段。"
    if not slots.get("time_of_day_start"):
        periods = {
            "上午": ("06:00", "12:00"),
            "早上": ("06:00", "12:00"),
            "下午": ("12:00", "18:00"),
            "中午": ("11:00", "14:00"),
            "晚上": ("18:00", "23:59"),
            "傍晚": ("18:00", "23:59"),
        }
        if re.search(r"[一二三四五六七八九十两\d]点", q):
            return "请用小时和分钟指定时间范围，例如 09:00 至 10:00。"
        for term, (start, end) in periods.items():
            if term in q:
                slots.update(time_of_day_start=start, time_of_day_end=end)
                break


def evidence_role(attrs, cls, status):
    """Only a reviewed, typed action can directly support a named event."""
    if attrs.get("superseded_by") or status in {"invalid", "rejected", "deleted"}:
        return None
    action = attrs.get("action_kind")
    if status in VERIFIED:
        if action in TOPICS or action in {"waste_cart", "cargo_cart"}:
            return action
        if cls == "scene_review" and attrs.get("review_subject") in {"bus_turn", "parked_buses"}:
            return attrs["review_subject"]
        if (
            action == "cargo_transfer"
            and attrs.get("transfer_confirmed") is True
            and attrs.get("transfer_from") == "handcart"
            and attrs.get("transfer_to") == "bus"
        ):
            return "cart_to_bus"
    if (
        cls in {"vehicle_sighting", "dynamic_object_motion"}
        and not attrs.get("exclude_from_bus")
        and (attrs.get("vehicle_type") == "bus" or str(attrs.get("activity_tag") or "").startswith("大巴"))
    ):
        return cls
    return None


def _evidence(db):
    for uid, sid, ts, attrs, cls, status in db.execute(
        """SELECT id,session_id,start_s,attributes,class_name,status FROM nodes
           WHERE kind='Episode' AND start_s IS NOT NULL ORDER BY start_s,id"""
    ):
        attrs = json.loads(attrs)
        role = evidence_role(attrs, cls, status)
        if role:
            yield (
                role,
                uid,
                sid,
                datetime.fromtimestamp(ts, PARK_TZ).strftime("%Y-%m-%d %H:%M:%S"),
                attrs.get("encounter_id"),
            )


def _aggregate(rows):
    groups = defaultdict(dict)
    for role, uid, sid, stamp, encounter in rows:
        if role and stamp:
            groups[role].setdefault((sid, encounter or uid), (uid, stamp))
    summaries = {}
    for role, group in groups.items():
        stamps = [stamp for _, stamp in group.values()]
        hours = Counter(s[11:13] for s in stamps)
        peak = hours.most_common(1)[0][0]
        times = [s[11:19] for s in stamps if s[11:13] == peak]
        summaries[role] = {
            "ids": [uid for uid, _ in group.values()],
            "sessions": sorted({sid for sid, _ in group}),
            "days": sorted({s[:10] for s in stamps}),
            "by_hour": dict(hours),
            "peak_count": len(times),
            "peak_start": min(times),
            "peak_end": max(times),
            "latest": max(stamps),
        }
    result = {}
    for topic in TOPICS:
        related = {
            "waste_collection": ("waste_cart",),
            "cart_delivery": ("cargo_cart", "cart_to_bus"),
        }.get(topic, ("vehicle_sighting", "dynamic_object_motion", "bus_turn", "parked_buses"))
        result[topic] = {key: summaries[key] for key in (topic, *related) if key in summaries}
    return result


def build_patterns(db):
    """Refresh within the index builder transaction. Source episodes remain untouched."""
    db.execute("""CREATE TABLE IF NOT EXISTS patrol_patterns(
        topic TEXT PRIMARY KEY, summary TEXT NOT NULL CHECK(json_valid(summary)))""")
    rows = _aggregate(_evidence(db))
    db.execute("DELETE FROM patrol_patterns")
    db.executemany(
        "INSERT INTO patrol_patterns VALUES(?,?)",
        [(key, json.dumps(value, ensure_ascii=False)) for key, value in rows.items()],
    )
    return len(rows)


def _timing(info):
    count = info["peak_count"]
    if count <= 1:
        return f"最近一次在 {info['latest']}"
    qualifier = "都" if count == len(info["ids"]) else f"其中 {count} 条"
    start, end = info["peak_start"], info["peak_end"]
    when = start if start == end else f"{start} 至 {end} 之间"
    return f"{qualifier}出现在 {when}"


def _describe(topics, summaries):
    parts, citations = [], []
    buses = []
    for topic in topics:
        group = summaries[topic]
        label = TOPICS[topic]
        if topic in group:
            direct = group[topic]
            parts.append(
                f"{label}已确认 {len(direct['ids'])} 条，涉及 {len(direct['days'])} 天，{_timing(direct)}。"
            )
            citations.append(direct["ids"][-1])
        elif topic in SHUTTLE:
            buses.append(label)
        elif topic == "waste_collection":
            if info := group.get("waste_cart"):
                parts.append(
                    f"{len(info['sessions'])} 期共 {len(info['ids'])} 次观察到推拉垃圾车，"
                    f"{_timing(info)}。无法据此确定完成了几趟清运。"
                )
                citations.extend([info["ids"][0], info["ids"][-1]])
            else:
                parts.append("未找到已核实的清运垃圾或推拉垃圾车记录。")
        elif topic == "cart_delivery":
            if info := group.get("cargo_cart"):
                parts.append(
                    f"{len(info['sessions'])} 期有 {len(info['ids'])} 条小推车运货记录，{_timing(info)}。"
                )
                citations.append(info["ids"][0])
            if transfer := group.get("cart_to_bus"):
                parts.append(f"{transfer['latest']} 拍到从推车把货物放进大巴。")
                citations.append(transfer["ids"][-1])
            parts.append("尚不能确认小推车送货已完成交付。")
    if buses:
        group = summaries[next(t for t in topics if t in SHUTTLE)]
        detail = []
        for role, label in (("vehicle_sighting", "大巴可见"), ("dynamic_object_motion", "大巴行驶")):
            if info := group.get(role):
                detail.append(f"{len(info['ids'])} 条{label}记录")
        reviewed = []
        for role, label in (("bus_turn", "转弯"), ("parked_buses", "停放")):
            if info := group.get(role):
                reviewed.append(label)
                citations.append(info["ids"][-1])
        if detail and not reviewed:
            info = group.get("dynamic_object_motion") or group["vehicle_sighting"]
            citations.append(info["ids"][-1])
        parts.insert(0, "、".join(buses) + "均未确认。" if len(buses) > 1 else buses[0] + "未确认。")
        if detail or reviewed:
            evidence = []
            if detail:
                evidence.append("有 " + "、".join(detail))
            if reviewed:
                evidence.append("已复核大巴" + "和".join(reviewed) + "画面")
            parts.insert(1, "，".join(evidence) + "，不足以认定班车身份和班次。")
    return "".join(parts) + "巡逻是间歇采样，不能据此确定固定日程。", list(dict.fromkeys(citations))


def query_patterns(mem, topics, **scope):
    """Use a snapshot for the full park, recompute from matching evidence for narrower scopes."""
    subject = "、".join(TOPICS[topic] for topic in topics)
    if scope:
        result = mem.search_time_window(subject="patrol_patterns", limit=None, **scope)
        filt = result["filter"]
        if missing := filt.get("missing_calendar_day"):
            return {
                "answer": f"昨天（{missing}）没有巡逻录像，无法确认这些活动。",
                "filter": dict(
                    filt,
                    date_start=missing,
                    date_end=missing,
                    note="",
                    subject=subject,
                    session_ids=[],
                    matched_sessions_count=0,
                ),
                "records": [],
                "matched_count": 0,
            }
        rows = result["records"]
        summaries = _aggregate(
            (
                evidence_role(r, r["class_name"], r["status"]),
                r["id"],
                r["session_id"],
                r["start_time"],
                r.get("encounter_id"),
            )
            for r in rows
        )
    else:
        filt = {"matched_sessions_count": len(mem.recordings), "collection": "episodes"}
        if mem.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='patrol_patterns'"
        ).fetchone():
            summaries = {
                k: json.loads(v) for k, v in mem.db.execute("SELECT topic,summary FROM patrol_patterns")
            }
        else:
            summaries = _aggregate(_evidence(mem.db))
    filt["subject"] = subject
    answer, ids = _describe(topics, summaries)
    if not filt["matched_sessions_count"]:
        answer = "该时段没有巡逻录像，无法确认。"
    if scope.get("time_of_day_start") and scope["time_of_day_start"] == scope.get("time_of_day_end"):
        answer = f"按 {scope['time_of_day_start']} 前后 60 分钟的巡逻样本查询，不能确定整点状态。" + answer
    records = [
        mem._format_node(dict(mem.db.execute("SELECT * FROM nodes WHERE id=?", (uid,)).fetchone()))
        for uid in ids
    ]
    matched = {uid for topic in topics for group in summaries[topic].values() for uid in group["ids"]}
    return {"answer": answer, "filter": filt, "records": records, "matched_count": len(matched)}
