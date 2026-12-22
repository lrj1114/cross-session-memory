"""Evidence constraints for repeated patrols. No benchmark IDs, dates or counts in the planner."""

from __future__ import annotations

import json
import re
from datetime import datetime

from patrol_patterns import evidence_role, refine_scope, topics_for
from retrieval_v2 import CLASS_SYNONYMS

RELATIVE = re.compile(
    r"(?:今天|今日|昨天|昨日|前天)(?:上午|下午|中午|晚上|傍晚)?|半小时前|\d+分钟前|"
    r"(?:过去|最近)[一二两三四五六七八九十\d]+天|(?:本周|这周)(?:一到周五)?|这个月|本月|"
    r"最新一期|(?:最近一次|最新一次)(?=巡逻|巡检|采集|录像)"
)
CLOCK = re.compile(r"(?<!\d)([01]?\d|2[0-3])[:：]([0-5]\d)")
YMD = re.compile(r"(?:(\d{4})[年/-])?(\d{1,2})[月/-](\d{1,2})(?:日|号)?")
QUANTITY = re.compile(r"多少|几[个辆台把张座条块盏棵栋根]|数量|总数")
OBJECT_UNITS = {
    "长椅": "张",
    "交通锥": "个",
    "消防柜": "个",
    "垃圾桶": "个",
    "配电箱": "个",
    "标牌": "块",
    "警示牌": "块",
    "路灯": "盏",
    "立柱": "根",
    "物体": "个",
}
UNLOAD = re.compile(
    r"卸(?:了|过)?(?:几次|多少次|下|载)?货|装卸|卸车|卸下.{0,5}(?:袋|箱|物资)|"
    r"从.{0,8}(?:车|大巴|厢|舱).{0,6}(?:卸|搬出|搬下|取出|往外搬).{0,5}(?:货|物资|箱|袋)"
)
TRANSFER = re.compile(
    r"货物转移|转运货物|装货|往.{0,6}车.{0,4}装|装进.{0,6}(?:车|大巴)|搬上.{0,4}(?:车|大巴)"
)
CART = re.compile(r"推车|平板车|手拉车")
PLACE_WORDS = (
    "玻璃门",
    "停车场",
    "小卖部",
    "升旗广场",
    "草地",
    "车位",
    "雕塑对面停车位",
    "草地岔路",
)
TIME_KEYS = {
    "date_start",
    "date_end",
    "dates",
    "relative_time",
    "session_ids",
    "reference_time",
}


def time_slots(question, latest):
    """Keep a list of dates disjoint. 'Last occurrence' sorts hits, not sessions."""
    compact = re.sub(r"\s+", "", question)
    slots = {}
    relative = RELATIVE.search(compact)
    if relative:
        slots["relative_time"] = relative[0]
    else:
        dates = []
        for year, month, day in YMD.findall(compact):
            dates.append(
                datetime(int(year or latest[:4]), int(month), int(day))
                .date()
                .isoformat()
            )
        if dates:
            if len(dates) == 2 and re.search(r"至|到|~|～", compact):
                slots.update(date_start=dates[0], date_end=dates[-1])
            else:
                slots["dates"] = list(dict.fromkeys(dates))
    clocks = [f"{int(h):02}:{m}" for h, m in CLOCK.findall(compact)]
    if clocks:
        slots.update(time_of_day_start=clocks[0], time_of_day_end=clocks[-1])
    return slots


def correct_slots(mem, question, args):
    """Correct model-filled slots while retaining real aliases and caller-selected regions."""
    slots = time_slots(question, mem.recordings[-1]["date"])
    if slots.keys() & TIME_KEYS:
        for key in TIME_KEYS:
            args.pop(key, None)
        if "relative_time" in slots:
            for key in ("time_of_day_start", "time_of_day_end"):
                args.pop(key, None)
    elif not RELATIVE.search(question):
        args.pop("relative_time", None)
    args.update(slots)
    place = str(args.get("place_query") or "").strip()
    if (
        place in CLASS_SYNONYMS
        and place not in PLACE_WORDS
        and not any(place in [p["name"], *p["aliases"]] for p in mem.places.values())
    ):
        args.pop("place_query")
        if (
            args.get("collection") == "observations"
            and not args.get("change_type")
            and not re.search("遮挡|围堵|堵塞", question)
        ):
            args["class_name"] = place
        else:
            args.update(collection="episodes", keyword=place)
            args.pop("class_name", None)
    if (
        "灭火器" in question
        and "灭火器箱" not in question
        and re.search("清理|出现|移走|消失", question)
    ):
        args.update(collection="episodes", keyword="灭火器")
        args.pop("class_name", None)
        if "出现" in question and re.search("清理|移走|消失", question):
            args.pop("change_type", None)
            if "mode" in args:
                args["mode"] = "lifecycle"
    return args


def matches_subject(subject, text, attrs, cls, status=None):
    """Separate direct evidence from object mentions, proximity and negative reviews."""
    kind = attrs.get("action_kind")
    if attrs.get("superseded_by"):
        return False
    if subject == "patrol_patterns":
        return bool(evidence_role(attrs, cls, status))
    if subject in TRANSFER_LABELS or subject in {"unloading_check", "van_check"}:
        if status in {"rejected", "invalid", "deleted"}:
            return False
        if subject in {"unloading_check", "van_check"}:
            return (
                attrs.get("review_subject") == "unloading_check"
                and (subject != "van_check" or "面包车" in text)
                and attrs.get("transfer_confirmed") is not True
            )
        if cls == "scene_review" or (
            status and status not in {"verified", "confirmed", "accepted"}
        ):
            return False
        src, dst = attrs.get("transfer_from"), attrs.get("transfer_to")
        if (
            attrs.get("transfer_confirmed") is not True
            or kind not in {"cargo_transfer", "unloading", "unloading_blockage"}
            or not src
            or not dst
            or src == dst
        ):
            return False
        if subject == "cart_transfer":
            return kind == "cargo_transfer" and src == "handcart"
        if subject == "bus_loading":
            return dst == "bus"
        if subject == "loading":
            return dst in {"bus", "van", "truck", "car", "vehicle"}
        if subject == "cargo_transfer":
            return True
        if subject == "unloading_blockage":
            return kind == "unloading_blockage" and src in {
                "truck",
                "van",
                "car",
                "bus",
                "vehicle",
            }
        if subject == "bus_unloading":
            return src == "bus" and dst != "bus"
        if subject == "van_unloading":
            return src == "van"
        if subject == "truck_unloading":
            return src == "truck"
        return src in {"truck", "van", "bus", "car", "vehicle"}
    if cls == "scene_review":
        return subject == attrs.get("review_subject")
    if subject == "bus":
        return (
            not attrs.get("exclude_from_bus")
            and cls in {"vehicle_sighting", "dynamic_object_motion"}
            and (
                attrs.get("vehicle_type") == "bus"
                or str(attrs.get("activity_tag") or "").startswith("大巴")
            )
        )
    if subject == "walking":
        return cls in {"human_activity", "human_object_interaction"} and bool(
            re.search("行人|步行|行走|路人", text)
        )
    if subject == "sculpture_site":
        return kind == "construction" and "雕塑" in text
    if subject == "sculpture":
        return bool(attrs.get("sculpture_state")) or (
            "雕塑" in text and bool(re.search("完工|覆膜|拆膜", text))
        )
    if subject == "construction":
        return (
            kind in {"construction", "barrier", "equipment", "excavator"}
            or attrs.get("sculpture_state") == "under_construction_wrapped"
            or (
                (
                    cls == "construction_zone"
                    or attrs.get("sub_event_type") == "construction_zone"
                )
                and not re.search("疑似|完工|未见", text)
            )
        )
    if subject == "extinguisher":
        return attrs.get("anomaly_category") == "fire_extinguisher_pile" or (
            "灭火器" in text
            and "灭火器箱" not in text
            and (
                attrs.get("landmark") == "glass_door"
                or bool(re.search("堆放|成排|摆放|清理走", text))
            )
        )
    if subject == "hydrant_pile":
        return "消防栓" in text and bool(re.search("成排|堆积|堆放", text))
    if subject == "obstruction":
        return bool(re.search("消防柜|消防栓|消火栓", text)) and (
            attrs.get("change_type") == "occluded"
            or bool(re.search("被.+遮挡|围堵", text))
        )
    if subject == "gathering":
        return attrs.get("activity_tag") == "多人聚集" or (
            cls == "human_activity" and "聚集" in text
        )
    if subject == "white_departure":
        return bool(re.search("白色.{0,5}(轿车|汽车|小车|车辆)", text)) and (
            kind == "drive_away" or bool(re.search("驶离|开走|驶出车位", text))
        )
    if subject == "watering":
        if kind:
            return kind == "watering"
        return bool(re.search("浇花|浇水|浇灌|灌溉", text)) and not re.search(
            "疑似|无法|未见|不能|不确定|未确认|没有|降尘", text
        )
    if subject == "blue_cart":
        return bool(re.search("蓝色的?(?:小|平板|垃圾)?(?:手)?推车|蓝色平板车", text))
    if subject == "cargo_cart":
        return kind == subject or (
            CART.search(text)
            and re.search("运送|搬运|载着|装有", text)
            and not re.search("垃圾|空车|无法|未见", text)
        )
    if subject == "waste_cart":
        return kind == subject or (
            bool(re.search("推|拉", text))
            and bool(re.search("垃圾车|垃圾推车|装有垃圾|黑色垃圾袋", text))
            and "车" in text
            and "垃圾桶位置" not in text
        )
    return False


def _place(mem, q):
    # Prefer the most specific *literal* alias over fuzzy fragments like 路锥.
    options = {
        s
        for p in mem.places.values()
        for s in [p["name"], *p["aliases"], *PLACE_WORDS]
        if s and s in q and (s in PLACE_WORDS or s not in CLASS_SYNONYMS)
    }
    m = re.search(r"(?:P|区域)0*\d{1,2}", q, re.IGNORECASE)
    if m:
        return m[0]
    return max(options, key=lambda s: (len(s), -q.index(s)), default=None)


def _intent(q):
    if UNLOAD.search(q):
        mode = "pattern" if re.search("通常|一般|规律|时段", q) else "frequency"
        if re.search("堵|挡住|阻塞|阻碍", q):
            return "unloading_blockage", mode
        if re.search("手推车|平板车|手拉车", q):
            return "cart_transfer", mode
        if re.search("大巴(?!停放区|停车场)|客车", q):
            return "bus_unloading", mode
        if "面包车" in q:
            return "van_unloading", mode
        if "货车" in q:
            return "truck_unloading", mode
        if "装卸" in q:
            return "cargo_transfer", mode
        return "unloading", mode
    if TRANSFER.search(q):
        if re.search("货物转移|转运货物", q):
            return "cargo_transfer", "frequency"
        return ("bus_loading" if re.search("大巴|客车", q) else "loading"), "frequency"
    if "雕塑" in q and re.search("建完|完工|建成|拆膜|工期", q):
        return "sculpture", "lifecycle"
    if "施工" in q and re.search("最近|何时|时间|在哪里|在哪|地点", q):
        return "construction", "latest"
    if (
        "灭火器" in q
        and "灭火器箱" not in q
        and re.search("出现|清理|摆放|放了|移走|堆|消失", q)
    ):
        return "extinguisher", "lifecycle"
    if re.search("消防栓|消火栓|消防柜", q):
        if re.search("遮挡|堵|围住", q):
            return "obstruction", "latest"
        if re.search("堆积|堆放", q):
            return "hydrant_pile", "lifecycle"
        if "消防柜" in q and QUANTITY.search(q):
            return "消防柜", "count"
    if QUANTITY.search(q) and not re.search(
        "几次|多少次|多少天|几期|多少期|几个人|多少人", q
    ):
        # A landmark can itself contain an object name. Prefer the noun next to the quantifier.
        hits = [
            (m.start(), name)
            for name in OBJECT_UNITS
            for m in re.finditer(
                {"交通锥": "路锥|交通锥|锥桶", "长椅": "长椅|长凳|座椅|休息椅"}.get(
                    name, name
                ),
                q,
            )
        ]
        if hits:
            at = QUANTITY.search(q).start()
            return min(hits, key=lambda hit: (abs(at - hit[0]), -hit[0]))[1], "count"
    if re.search("白色.{0,4}车", q) and re.search("开走|驶离|离开", q):
        return "white_departure", "latest"
    if re.search("浇花|浇水|浇灌", q):
        return "watering", "latest"
    if "垃圾车" in q and re.search("次|频率", q):
        return "waste_cart", "frequency"
    if "人群聚集" in q or "多人聚集" in q:
        return "gathering", "frequency"
    if CART.search(q) and ("蓝色" in q or "物资" in q):
        return ("cargo_cart" if "物资" in q else "blue_cart"), (
            "count" if QUANTITY.search(q) else "latest"
        )
    if re.search("大巴|巴士|公交车", q):
        if re.search("规律|高峰|哪个时段", q):
            return "bus", "pattern"
        if QUANTITY.search(q):
            return "bus", "count"
    if "行人" in q and re.search("时段|高峰|规律", q):
        return "walking", "pattern"
    return None


def _red_box(path, places):
    """Register an axis-aligned overview only if its blue boundary network fits the park."""
    import cv2
    import numpy as np

    image = cv2.imread(str(path))
    if image is None:
        return None
    b, g, r = cv2.split(image.astype(np.int16))
    red = ((r > 135) & (r - b > 75) & (r - g > 75)).astype("uint8")
    contours = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if (
        min(w, h) < 24
        or min(
            red[y : y + 5, x : x + w].mean(),
            red[y + h - 5 : y + h, x : x + w].mean(),
            red[y : y + h, x : x + 5].mean(),
            red[y : y + h, x + w - 5 : x + w].mean(),
        )
        < 0.35
    ):
        return None
    polys = [
        np.asarray(p.get("polygon_xy")) for p in places.values() if p.get("polygon_xy")
    ]
    if not polys:
        return None
    pts = np.vstack(polys)
    blue = (b - r > 22) & (b > g)
    yy, xx = np.where(blue)
    if len(xx) < 100:
        return None
    lo, hi = pts.min(0), pts.max(0)
    origin = np.array([xx.min(), yy.max()])
    scale = np.array([xx.max() - xx.min(), yy.min() - yy.max()]) / (hi - lo)
    if not np.all(np.isfinite(scale)) or np.any(scale == 0):
        return None
    # Reject unrelated maps or perspective screenshots even if they contain a red rectangle.
    lines = np.zeros_like(red)
    for poly in polys:
        cv2.polylines(
            lines, [np.rint((poly - lo) * scale + origin).astype("int32")], True, 1
        )
    boundary = ((blue & (r < 182)) | (red > 0)).astype("uint8")
    if cv2.dilate(boundary, np.ones((9, 9), np.uint8))[lines > 0].mean() < 0.72:
        return None
    return (
        (np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]) - origin) / scale
        + lo
    ).tolist()


def _stamp(r):
    return f"{r['start_time']} · {r.get('place_name') or '未定位到固定分区'}"


def _scope(result):
    f = result.get("filter", {})
    if missing := f.get("missing_calendar_day"):
        return (
            f"昨天（{missing}）没有巡逻录像，无法判断当天情况。"
            f"以下仅供参考，来自上一巡逻日（{f['date_start']}）。"
        )
    return ""


def _review_warning(mem, out, categories):
    filters = out.get("filter") or {}
    sessions = filters.get("session_ids", mem.rec_by_sid)
    relevant = {
        "vlm_disabled",
        "scene_frames",
        "scene_inference",
        "scene_persistence",
        "keyframe",
    } | categories
    affected = []
    for recording in mem.recordings:
        if recording["session_id"] not in sessions or not recording.get(
            "scene_review_incomplete"
        ):
            continue
        issues = recording.get("scene_review_issues")
        if not isinstance(issues, list) or not issues or relevant.intersection(issues):
            affected.append(str(recording["seq_no"]))
    return (
        "第 " + "、".join(affected) + " 期场景识别不完整，可能漏记。"
        if affected
        else ""
    )


def _pattern(subject, q, out):
    total = out["total_records"]
    if subject == "bus" and re.search("线路|路线|路段", q):
        places = out["by_place"]
        motion = out["motion_by_place"]
        fmt = lambda hist: "、".join(
            f"{name}（{n}条）" for name, n in list(hist.items())[:3]
        )
        return (
            f"共 {total} 条大巴观测，覆盖 {len(places)} 个区域，主要在{fmt(places)}。"
            + (
                f"其中 {sum(motion.values())} 条标记为行驶，主要见于{fmt(motion)}。"
                if motion
                else ""
            )
            + "这些位置是巡逻观测点，无法由经过顺序还原同一辆车的完整路线。"
        )
    hours = sorted(out["by_hour"].items(), key=lambda item: -item[1])
    minutes = out["minutes_by_hour"]

    def rate(h, n):
        t = minutes.get(h)
        return (
            f"{h}（{n} 条，录像 {t:.1f} 分钟，平均每 10 分钟 {10 * n / t:.1f} 条）"
            if t
            else f"{h}（{n} 条）"
        )

    top = "、".join(rate(h, n) for h, n in hours[:3])
    noun = {"walking": "行人活动", "bus": "大巴"}[subject]
    return (
        f"{out['filter']['matched_sessions_count']} 期中检索到 {total} 条{noun}记录，按记录总数排序为{top}。"
        "各时段巡逻次数不同，记录数不能直接换算为实际流量。"
    )


def _lifecycle(subject, q, out):
    first, last = out["first_seen"], out["last_seen"]
    if subject == "sculpture":
        finish = out["first_finished"]
        if not finish:
            return f"{_stamp(last)} 有施工记录，尚无拆膜完工证据。"
        days = (
            datetime.fromisoformat(finish["date"])
            - datetime.fromisoformat(first["date"])
        ).days
        duration = (
            f"从 {first['date']} 首次记录覆膜至拆膜相隔 {days} 天（含首尾 {days + 1} 个日历日）。"
            if first["date"] < finish["date"]
            else ""
        )
        return (
            f"{finish['start_time']} 首次确认雕塑已拆膜，按外观判为完工。{duration}"
            "无法确定实际开工和竣工时刻。"
        )
    noun = "消防栓" if subject == "hydrant_pile" else "灭火器"
    present = out["first_present"]
    if not present:
        return f"{last['start_time']} 仅有移走记录，未确定首次出现时间。"
    msg = f"{present['start_time']} 首次拍到成排{noun}。"
    if re.search("多少天|几天|多久", q):
        days = len(out["present_dates"])
        msg += f"在 {days} 个巡逻日可见，巡逻间隙的连续堆放天数不明。"
    if last.get("change_type") == "departed":
        return msg + f"{last['start_time']} 复查时已移走，实际移走时刻不明。"
    msg += f"{last['end_time']} 仍有记录。{last['text']}"
    return msg if "未拍到全部清走" in msg else msg + " 无法确认全部清走的时间。"


def _inventory_answer(out, subject, place):
    f = out.get("filter") or {}
    count = out["unique_entity_count"]
    if not count:
        return f"{place or '园区'}当前地图中没有可确认的{subject}记录，无法据此认定现场没有。"
    text = f"截至第 {f['seq_no']} 期，{place or '园区'}当前地图按实物去重，共有 {count} {OBJECT_UNITS[subject]}{subject}。"
    direct = f["observed_this_visit"]
    if count > direct:
        text += f"本期看到 {direct} {OBJECT_UNITS[subject]}，其余 {count - direct} {OBJECT_UNITS[subject]}沿用此前确认的固定设施记录。"
    elif subject == "交通锥":
        text += "只计本期可确认的单个交通锥。"
    if f.get("adjacent_count"):
        text += f"其中 {f['adjacent_count']} {OBJECT_UNITS[subject]}位于分区边界旁。"
    if count > len(out["sample_entities"]):
        text += f"下方展示其中 {len(out['sample_entities'])} 件的照片。"
    return text


def _physical_history(mem, q, call):
    """Do not confuse an in-video track number with a cross-session object code."""
    if not re.search(
        "几期|多少期|哪几期|同一|同一个|同一张|合并|历史|首期|首次|最早|哪期|跨期", q
    ):
        return None
    selected = re.search(r"entity_id=([\w:-]+)", q)
    code = re.search(r"(?<![A-Za-z0-9])O(\d{1,5})(?!\d)", q, re.IGNORECASE)
    track = re.search(
        r"(?:#|节点\s*|轨迹\s*)(\d+)|(\d+)\s*号?(?:长椅|座椅|长凳|路锥|交通锥)", q
    )
    if not (track or selected or code):
        return None
    if selected:
        eid = selected[1]
    elif code:
        from park_qa import _Question

        eid = _Question(mem.mem, {}).ids.get(f"O{int(code[1]):03d}")
        if not eid:
            return "当前索引找不到这个物体编号，请核对地图上的 O 编号。"
    else:
        n = int(track[1] or track[2])
        sessions = {r["session_id"] for r in mem.recordings}
        number = re.search(r"第\s*(\d+)\s*期", q)
        active = re.search(r"session_id=([\w-]+)", q)
        if active:
            sessions = {active[1]}
        elif number:
            sessions = {
                r["session_id"] for r in mem.recordings if r["seq_no"] == int(number[1])
            }
        elif match := YMD.search(q):
            year, month, day = match.groups()
            stamp = f"{year or mem.recordings[-1]['date'][:4]}-{int(month):02}-{int(day):02}"
            sessions = {r["session_id"] for r in mem.recordings if r["date"] == stamp}
        rows = [
            (sid, entity)
            for sid, entity in mem.db.execute(
                """SELECT session_id,entity_id FROM nodes WHERE kind='Observation' AND status='observed'
               AND json_extract(attributes,'$.track_id')=?""",
                (n,),
            )
            if sid in sessions
        ]
        if len({entity for _, entity in rows}) != 1:
            return f"无法唯一定位轨迹 #{n}，请核对期次和轨迹号。"
        eid = rows[0][1]
    result = call(
        "aggregate_memory", mode="lifecycle", collection="observations", entity_id=eid
    )
    if not result.get("found"):
        return "没有找到这个物体的观测记录。"
    first, last = result["first_seen"], result["last_seen"]
    label = first["class_zh"]
    if track and not selected and not code:
        label = f"轨迹 #{n} 对应的{label}"
    periods = ""
    if re.search(r"哪几期|哪些期|分别是", q):
        by_id = result["per_session_counts"]
        nums = [str(r["seq_no"]) for r in mem.recordings if r["session_id"] in by_id]
        periods = f"有记录的是第 {'、'.join(nums)} 期。"
    if first["class_name"] == "two_wheeler_parking":
        return (
            f"该停车区首次记录于第 {first['seq_no']} 期，最近见于第 {last['seq_no']} 期，"
            f"累计 {result['observed_sessions_count']} 期。{periods}关联的是位置，无法确认各期车辆身份。"
        )
    return (
        f"{label}按同一实物记录，首次见于第 {first['seq_no']} 期（{first['date']}），"
        f"最近见于第 {last['seq_no']} 期（{last['date']}）。"
        f"共有 {result['observed_sessions_count']} 期、{result['record_count']} 条观测。{periods}"
    )


def _parking_query(q):
    if re.search(r"遮挡|消防设施|堵塞|骑行|经过|驶离|开走|电车站", q):
        return False
    bikes = re.search("两轮车|电动车|电瓶车|摩托车|非机动车|电摩|电车", q)
    return bool(
        bikes and re.search(r"停|车棚|几辆|多少辆|几组|多少组|聚集|成排|同一|#\d+", q)
    )


def _parking_answer(mem, q, call, slots, region):
    from two_wheeler_parking import CLASS

    history = re.search(
        "所有|历次|全期|历史|跨期|哪些期|几期|多期|曾经|共出现|累计|哪期", q
    )
    if not history and not slots:
        slots["session_ids"] = [mem.recordings[-1]["session_id"]]
    numbers = [int(n) for n in re.findall(r"(?:#|节点\s*|轨迹\s*)(\d+)", q)]
    if numbers:
        matches = []
        for sid, eid, attrs in mem.db.execute(
            """SELECT session_id,entity_id,attributes FROM nodes
               WHERE kind='Observation' AND class_name=?""",
            (CLASS,),
        ):
            if sid not in slots.get("session_ids", mem.rec_by_sid):
                continue
            info = json.loads(attrs)
            if set(numbers).issubset(info["track_ids"]):
                matches.append((sid, eid, info))
        if len(matches) != 1:
            return "无法把这些轨迹号唯一对应到同一期的两轮车停车区。"
        sid, entity_id, info = matches[0]
        slots["session_ids"] = [sid]
        region = dict(region, entity_id=entity_id)
    out = call(
        "search_time_window",
        collection="observations",
        class_name=CLASS,
        limit=None,
        **slots,
        **region,
    )
    rows = out["records"]
    if not rows:
        return (
            _scope(out) + "所查范围内没有可靠的两轮车停车区记录，无法确定实际停放数量。"
        )
    zones = {}
    for r in rows:
        zones.setdefault(r["entity_id"], []).append(r)
    names = []
    for visits in zones.values():
        last = visits[-1]
        name = last["place_name"] or "分区外"
        if last["place_id"]:
            name = "P" + last["place_id"].split(":")[-1][-2:] + " " + name
        if history:
            if re.search(r"哪几期|哪些期|分别是|哪期", q):
                name += "（第 " + "、".join(str(v["seq_no"]) for v in visits) + " 期）"
            else:
                name += f"（{len(visits)} 期）"
        elif len(visits) == 1:
            name += f"（第 {last['frame']} 帧）"
        names.append(name)
    scope = (
        f"第 {rows[0]['seq_no']} 期"
        if len({r["session_id"] for r in rows}) == 1
        else "所查期次"
    )
    text = f"{scope}记录到 {len(zones)} 处两轮车停车区，位于{'、'.join(names)}。"
    if numbers:
        for alias, target in info["aliases"].items():
            if int(alias) in numbers or target in numbers:
                text += f"#{target} 和 #{alias} 的代表图拍到同一辆车，轨迹有漂移，只合并代表图的展示。"
        for n in info["mixed_ids"]:
            if n in numbers:
                text += f"#{n} 的原框包含多辆车，已归到停车区。"
    if history:
        text += "同一地点跨期只计一处。"
    return _scope(out) + text + "无法按轨迹条数确定实际车辆总数。"


def answer_evidence(mem, q, image, polygon, call):
    """Plan unambiguous analytical requests. Use the open-ended agent for other intents."""
    parking = not image and not polygon and _parking_query(q)
    if (
        mem.recordings
        and not image
        and not polygon
        and (not parking or "entity_id=" in q or re.search(r"O\d+", q))
    ):
        history = _physical_history(mem, q, call)
        if history:
            return history
    topics = topics_for(q) if not image and not polygon else []
    intent = (
        ("parking", "group")
        if parking
        else ("patrol_patterns", "pattern")
        if topics
        else _intent(q)
    )
    if (
        not intent
        or not mem.recordings
        or "entity_id=" in q
        or "附近" in q
        and re.search(r"\d+米", q)
    ):
        return None
    subject, mode = intent
    place = _place(mem, q.replace("停车区", "") if parking else q)
    try:
        slots = time_slots(q, mem.recordings[-1]["date"])
    except ValueError:
        return "日期无效，请核对查询的年月日。"
    selected = re.search(r"session_id=([\w-]+)", q)
    if selected:
        slots["session_ids"] = [selected[1]]
    else:
        numbers = {int(n) for n in re.findall(r"第\s*(\d+)\s*(?:期|次巡逻)", q)}
        if numbers:
            sessions = {r["seq_no"]: r["session_id"] for r in mem.recordings}
            if absent := numbers.difference(sessions):
                return f"没有第 {min(absent)} 期巡逻录像，无法确认。"
            slots["session_ids"] = [sessions[n] for n in sorted(numbers)]
    region = {"place_query": place} if place else {}
    selected = re.search(r"place_id=(place:[\w:]+)", q)
    if selected:
        region = {"place_ids": [selected[1]]}
    if re.search("这条路|这段路|该路段|这里|这个区域", q) and not (
        region or image or polygon
    ):
        return "请提供道路照片、地图框选或路段名，才能限定查询位置。"
    if parking:
        if not slots and re.search("本期|这期", q):
            slots["session_ids"] = [mem.recordings[-1]["session_id"]]
        return _parking_answer(mem, q, call, slots, region)
    if topics:
        if hint := refine_scope(q, slots, region):
            return hint
        return call("patrol_patterns", topics=topics, **slots, **region)["answer"]
    if subject in TRANSFER_LABELS:
        if image and not polygon and not region:
            matches = call(
                "search_by_image", intent="scene_to_place", image_path=image
            )["matched_places"]
            if not matches or matches[0]["similarity"] < 0.60:
                return "未能可靠定位照片中的位置，请提供地图框选或地名。"
            place = matches[0]["place_name"]
            region = {"place_ids": [matches[0]["place_id"]]}
        return _answer_transfer(
            mem, call, subject, mode, slots, region, place, polygon, q
        )
    if image and not polygon and subject in {"construction", "blue_cart", "cargo_cart"}:
        polygon = _red_box(image, mem.places)
    if (
        subject in OBJECT_UNITS
        and not slots
        and re.search(r"历次|历期|历史上|曾经|所有期|各期|累计", q)
    ):
        slots["session_ids"] = [r["session_id"] for r in mem.recordings]
    if polygon and subject in OBJECT_UNITS and not slots:
        from current_state import has_state

        if has_state(mem.db):
            out = call(
                "aggregate_memory",
                mode="count",
                collection="observations",
                polygon_xy=polygon,
                class_name=subject if subject != "物体" else None,
                **region,
            )
            return _inventory_answer(out, subject, "所选区域")
    if polygon:
        if subject in {"blue_cart", "cargo_cart"} and mode == "count":
            scoped = call(
                "search_by_image",
                intent="map_region",
                polygon_xy=polygon,
                collection="episodes",
                subject=subject,
                **slots,
            )
            return _cart_count(subject, "框选区域", scoped["records"])
        if subject != "construction" or slots:
            return None
        out = call(
            "search_by_image",
            intent="map_region",
            polygon_xy=polygon,
            collection="episodes",
            subject=subject,
            keyword="施工",
        )
        if out["records"]:
            return _construction(out["records"])
        checks = call(
            "search_by_image",
            intent="map_region",
            polygon_xy=polygon,
            collection="episodes",
            subject="construction_check",
        )
        return _construction([], checks["records"])
    if image and subject in {"construction", "blue_cart", "cargo_cart"}:
        matches = call("search_by_image", intent="scene_to_place", image_path=image)[
            "matched_places"
        ]
        if not matches or matches[0]["similarity"] < 0.60:
            return "未能可靠定位照片中的路段，请提供地图框选或地名。"
        region = {"place_ids": [matches[0]["place_id"]]}
        place = matches[0]["place_name"]
    elif (
        image
        and subject in OBJECT_UNITS
        and subject != "物体"
        and not slots
        and not region
    ):
        out = call(
            "search_by_image",
            intent="object_to_class",
            image_path=image,
            class_name=subject,
        )
        if (out.get("filter") or {}).get("current_state"):
            return _inventory_answer(out, subject, None)
        count = out["unique_entity_count"]
        return (
            f"园区内共记录 {count} {OBJECT_UNITS[subject]}{subject}，已按实体去重。"
            if count
            else f"未找到{subject}的实体记录。"
        )
    elif image:
        return None
    args = {**slots, **region}
    if subject in OBJECT_UNITS:
        out = call(
            "aggregate_memory",
            mode="count",
            collection="observations",
            class_name=subject if subject != "物体" else None,
            **args,
        )
        if (out.get("filter") or {}).get("current_state"):
            return _inventory_answer(
                out, subject, place or ("所选区域" if region else "园区")
            )
        if not out["sample_entities"]:
            return _scope(out) + "指定范围内没有可供计数的物体观测。"
        first = out["sample_entities"][0]["start_time"]
        point = slots.get("time_of_day_start")
        caveat = ""
        if point and point == slots.get("time_of_day_end"):
            caveat = f"取 {point} 前后 60 分钟的巡逻样本，首条观测为 {first}，无法确认整点状态。"
        count = out["unique_entity_count"]
        whole = out["including_group_neighbors"]
        msg = f"{place or '园区'}按实体去重共记录 {count} {OBJECT_UNITS[subject]}{subject}。"
        if whole > count:
            msg = f"选定区域内有 {count} 个{subject}，加上同组落在相邻分区的 {whole - count} 个，整组共 {whole} 个{subject}。"
        return _scope(out) + msg + caveat

    if (
        subject == "extinguisher"
        and QUANTITY.search(q)
        and not re.search("多少天|几天|多久", q)
    ):
        return _count_extinguishers(call, args)

    if mode == "latest":
        out = call(
            "search_time_window",
            collection="episodes",
            subject=subject,
            limit=None,
            **args,
        )
        rows = out["records"]
        if subject == "construction":
            if rows:
                return _construction(rows)
            check = call("search_time_window", subject="construction_check", **args)
            return _construction([], check["records"])
        if subject == "watering":
            warning = _review_warning(mem, out, {"gardening_maintenance"})
            if rows:
                return (
                    warning
                    + "拍到浇水的时段为"
                    + "、".join(_stamp(r) for r in rows)
                    + "。"
                )
            related = call("search_time_window", subject="garden_check", **args)[
                "records"
            ]
            relevant = [r for r in related if re.search("水带|软管|水管", r["text"])]
            return (
                warning
                + "未能确认园丁浇花的具体时段。"
                + "".join(
                    f"{r['start_time']} {r['text']}" for r in (relevant or related)[:2]
                )
                + ("未看清水流浇向花木。" if related else "")
            )
        if subject == "white_departure":
            if rows:
                return (
                    "观察到白车驶离的时间和位置为"
                    + "、".join(_stamp(r) for r in rows)
                    + "。"
                )
            checks = call("search_time_window", subject="parking_check", **args)[
                "records"
            ]
            return "未拍到指定车位白车驶离的过程，无法确定开走时间。" + (
                f"{_stamp(checks[-1])}，{checks[-1]['text']}" if checks else ""
            )
        if subject in {"blue_cart", "cargo_cart"}:
            prefix = ""
            if not rows and "前" in slots.get("relative_time", ""):
                prefix = f"{out['filter']['note']}。该时段" + (
                    "未检索到匹配车辆。"
                    if out["filter"]["matched_sessions_count"]
                    else "没有巡逻录像。"
                )
                rows = call(
                    "search_time_window",
                    subject=subject,
                    relative_time="今天",
                    **region,
                )["records"]
                if rows:
                    prefix += "仅作当日线索，不能确定是同一辆车。"
            if not rows:
                return prefix + "没有足够证据判断车辆停在哪里。"
            r = rows[-1]
            return (
                prefix
                + f"最后可见于 {r['end_time']}，{r.get('place_name') or '未定位到固定分区'}。{r['text'].rstrip('。')}。"
                + (
                    "未拍到停下的过程，无法确认停放点。"
                    if r.get("state") != "parked"
                    else ""
                )
            )
        if subject == "obstruction":
            if not rows:
                return _scope(out) + "检索范围内未确认消防设施被遮挡。"
            r = rows[-1]
            return (
                _scope(out)
                + f"{_stamp(r)}，观测点地图坐标约 {r['position_m'][:2]} 米。{r['text']}。"
                + (
                    "画面可确认的是消防柜，无法单独确认消防栓。"
                    if "消防柜" in r["text"] and "消防栓" in q
                    else ""
                )
            )
    out = call(
        "aggregate_memory", mode=mode, collection="episodes", subject=subject, **args
    )
    if mode == "lifecycle":
        if out["found"]:
            answer = _lifecycle(subject, q, out)
            if (
                subject == "sculpture"
                and re.search("多久|多长|工期|几天", q)
                and not selected
            ):
                sites = call("search_time_window", subject="sculpture_site", **slots)[
                    "records"
                ]
                if sites and sites[0]["date"] < out["first_seen"]["date"]:
                    answer += f"另有更早的同址线索。{sites[0]['start_time']}，{sites[0]['text']}"
            return answer
        if subject == "hydrant_pile":
            ext = call(
                "aggregate_memory", mode="lifecycle", subject="extinguisher", **args
            )
            if ext["found"]:
                return "未确认消防栓堆积。若指画面中的灭火器，" + _lifecycle(
                    "extinguisher", q, ext
                )
        return "所查范围没有对应的状态变化证据。"
    if mode == "count":
        peak = out["peak_visible"]
        if subject == "bus":
            msg = (
                f"{place or '园区'}关联路段同框最多可见 {peak} 辆大巴。"
                if peak
                else "未检索到该范围的大巴可见数量。"
            )
            if place and "停车场" in place:
                lot = call(
                    "search_time_window",
                    subject="parked_buses",
                    place_query="大巴停放区",
                    **slots,
                )
                if lot["records"]:
                    r = max(lot["records"], key=lambda r: r.get("visible_bus_count", 0))
                    msg = f"{r['start_time']} {r['text']}"
                turns = call(
                    "search_time_window",
                    subject="bus_turn",
                    place_query="大巴停放区",
                    **slots,
                )
                if turns["records"]:
                    msg += turns["records"][-1]["text"]
            return msg + "仅有巡逻片段，无法确定整个时段累计驶入的去重车辆数。"
        return _cart_count(subject, place, out["sample_entities"], out["peak_visible"])
    if mode == "pattern":
        if not out["total_records"]:
            return "没有足够的匹配记录来总结规律。"
        answer = _pattern(subject, q, out)
        if subject == "bus" and re.search("线路|路线|路段", q):
            turns = call("search_time_window", subject="bus_turn", **args)["records"]
            if turns:
                answer += (
                    f"可复查 {turns[-1]['date']} 的一段行驶画面。{turns[-1]['text']}"
                )
        return answer
    if mode == "frequency":
        if not out["filter"].get("matched_sessions_count"):
            return _scope(out) + "指定时段没有巡逻录像，无法判断是否发生。"
        label = {
            "gathering": "人群聚集",
            "waste_cart": "推垃圾车的保洁活动",
        }[subject]
        total = out["total_occurrences"]
        if (
            subject == "gathering"
            and total
            and out["first_occurrence"].get("status") == "pending"
        ):
            return (
                _scope(out)
                + f"检索到 {total} 次疑似人群聚集，首条在 {_stamp(out['first_occurrence'])}。多人短暂停留的记录仍待确认。"
            )
        if subject == "waste_cart" and total:
            return (
                f"在 {out['distinct_sessions']} 期巡逻中至少碰到 {total} 次保洁员推拉垃圾车。"
                "按连续相遇计数，同行多人多车合计一次。"
            )
        if not total:
            return _scope(out) + f"在已录制的片段中未确认{label}。"
        return (
            _scope(out)
            + f"共记录 {total} 次{label}，涉及 {out['distinct_sessions']} 期巡逻。"
            + (f"首条记录在 {_stamp(out['first_occurrence'])}。" if total == 1 else "")
        )
    return None


def _cart_count(subject, place, rows, peak=None):
    noun = "载货手推车" if subject == "cargo_cart" else "蓝色小推车"
    place = place or "指定路段"
    if not rows:
        return f"{place}在查询时段内未检索到{noun}记录，无法断言全时段为零。"
    count = peak or max((r.get("cart_count") or 1 for r in rows), default=1)
    return f"{place}在查询时段内至少看到 {count} 辆{noun}，按同一画面可确认的数量统计。"


def _count_extinguishers(call, args):
    rows = call("search_time_window", subject="extinguisher", limit=None, **args)[
        "records"
    ]
    checks = call("search_time_window", subject="entrance_check", limit=None, **args)[
        "records"
    ]
    dates = args.get("dates") or sorted({r["date"] for r in rows + checks})
    parts = []
    for day in dates:
        positive = [
            r for r in rows if r["date"] == day and r["change_type"] != "departed"
        ]
        lower = max((r.get("lower_bound_count", 0) for r in positive), default=0)
        if positive:
            detail = f"至少 {lower} 具" if lower else "可见，数量不明"
        elif any(r["date"] == day and r.get("visible_count") == 0 for r in checks):
            detail = "抽查画面可见 0 具"
        else:
            detail = "无可核对数量的画面"
        parts.append(day + " " + detail)
    return (
        "，".join(parts) + "。巡逻画面只反映拍摄时的状态。"
        if parts
        else "缺少可供计数的画面。"
    )


def _construction(rows, checks=()):
    rows = sorted(rows, key=lambda r: r["start_time"])
    checks = sorted(checks, key=lambda r: r["start_time"])
    if not rows:
        return "所选区域没有可确认的施工时段。" + (
            f"相关画面为 {_stamp(checks[-1])}，{checks[-1]['text']}" if checks else ""
        )
    latest = max(r["date"] for r in rows)
    scenes = sorted(
        (r for r in rows if r["date"] == latest), key=lambda r: r["start_time"]
    )
    msg = (
        "最近的施工相关画面为"
        + "。".join(
            f"{_stamp(r)}（至 {r['end_time'][-8:]}），{r['text'].rstrip('。')}"
            for r in scenes[-3:]
        )
        + "。"
    )
    direct = [r for r in rows if r.get("action_kind") == "construction"]
    if direct and direct[-1]["date"] < latest:
        msg += (
            f"较早的现场作业画面拍于 {direct[-1]['start_time']}。{direct[-1]['text']}"
        )
    return msg


TRANSFER_LABELS = {
    "unloading": "从机动车卸货",
    "unloading_blockage": "因卸货导致的临时通道堵塞",
    "cart_transfer": "从手推车卸货",
    "cargo_transfer": "货物转移",
    "bus_loading": "向大巴装货",
    "bus_unloading": "从大巴卸货",
    "truck_unloading": "从货车卸货",
    "van_unloading": "从面包车卸货",
    "loading": "向机动车装货",
}


def _answer_transfer(mem, call, subject, mode, slots, region, place, polygon, q):
    """Keep vehicle unloading distinct from loading it, cart movements and open doors."""

    def lookup(topic):
        if polygon:
            return call(
                "search_by_image",
                intent="map_region",
                polygon_xy=polygon,
                subject=topic,
                **slots,
            )
        return call("search_time_window", subject=topic, limit=None, **slots, **region)

    def encounters(out):
        seen = {}
        for row in sorted(out["records"], key=lambda r: r["start_time"] or ""):
            key = (row["session_id"], row.get("encounter_id") or row["id"])
            seen.setdefault(key, row)
        return list(seen.values())

    def describe(rows):
        return (
            "。".join(
                f"第 {r['seq_no']} 期 {r['start_time']}，{r['text'].rstrip('。')}"
                for r in rows[:3]
            )
            + "。"
        )

    out = lookup(subject)
    filt = out.get("filter") or {}
    n = filt.get("matched_sessions_count", len(mem.recordings))
    if not n:
        return _scope(out) + "指定时段没有巡逻录像，无法确认。"
    if "未匹配到" in filt.get("note", ""):
        return filt["note"] + "。"
    area = "地图框选范围" if polygon else place or ("所选区域" if region else "全园")
    dates = filt.get("dates") or [filt.get("date_start"), filt.get("date_end")]
    window = (
        " 至 ".join(dict.fromkeys(filter(None, dates)))
        if not filt.get("dates")
        else "、".join(dates)
    )
    scope = f"{area} {window} " if window else area
    prefix = _scope(out) + f"已检索{scope}的 {n} 期巡逻记录。"
    incomplete = _review_warning(
        mem,
        out,
        {"unloading_or_cargo", "cart_tracks", "online_activity", "online_vehicles"},
    )
    prefix += incomplete
    rows = encounters(out)
    label = TRANSFER_LABELS[subject]
    # A cart being emptied into a vehicle is evidence of a transfer, but
    # cannot count as goods moving OUT of that vehicle.
    broad = subject == "unloading" and not re.search(
        "机动车|面包车|车厢|车内|汽车|车辆|车上|厢货", q
    )
    carts = encounters(lookup("cart_transfer")) if broad else []
    if rows:
        msg = f"确认{label} {len(rows)} 次。" + describe(rows)
    elif subject == "unloading" and not carts:
        msg = (
            "未确认卸货。"
            if mode == "pattern" or incomplete
            else "已录片段中确认卸货 0 次。"
        )
    else:
        msg = f"未确认{label}。"
    if carts:
        msg = f"有 {len(carts)} 次从手推车卸货。" + describe(carts) + msg
    if mode == "pattern":
        if len({r["date"] for r in rows}) < 2:
            msg += "没有足够的跨日记录，无法确定常见卸货时段。"
        else:
            from collections import Counter

            hours = Counter(r["start_time"][11:13] for r in rows)
            msg += (
                "按巡逻画面统计，"
                + "、".join(
                    f"{h} 点时段 {count} 次" for h, count in hours.most_common(3)
                )
                + "。"
            )
    if not rows and subject in {"unloading", "van_unloading"}:
        checks = encounters(
            lookup("van_check" if subject == "van_unloading" else "unloading_check")
        )
        if checks:
            msg += "以下线索未计入卸货次数。" + describe(checks)
    if not rows and not carts and mode != "pattern":
        msg += "巡逻未覆盖的时段无法判断。"
    return prefix + msg
