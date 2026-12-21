"""Recover moving handcarts missed by person crops. A color track is only a proposal."""

import re
from pathlib import Path

from landmark_diff import _insert_event, _vlm_dual_json
from PIL import Image

_PROMPT = (
    "连续两帧，仔细检查行人手边和脚边。只在能看到人用手拉或推、带轮底板和车把的手推车时确认。"
    "排除大巴、机动车、三轮车、衣服、反光和路边设施。蓝色物品不等于蓝车。"
    "仅按看清的车身和载物选择 JSON 字段，不猜去向或停车："
    '{"handcart":true或false,"body_color":"blue"或"other"或null,'
    '"load":"extinguishers"或"packages"或"garbage"或"empty"或null}'
)
_LOAD = {"extinguishers": "灭火器", "packages": "货物", "garbage": "垃圾袋"}


def _check_load(images, review):
    # Ask without a list of suggested cargo, to avoid priming the model.
    return review(
        images,
        '观察两帧靠近行人脚边的物体。若能看清人正在推拉带轮手推车，请用简短中文填颜色和车上实际可见物品，不确定填空。排除机动车、三轮车和衣服。输出JSON {"handcart":true或false,"color":"车底板的颜色","load":"能看清的具体实物名称"}。',
    )


def review_cart_tracks(session_id, dataset, tracks, *, review=None, failures=None):
    """Yield one observation per confirmed track. Inspect both full person and ground plane."""
    review = review or _vlm_dual_json
    accepted = []
    for tr in sorted(tracks, key=lambda tr: -tr.get("num_obs", 0)):
        if (
            tr.get("class_name") != "cart"
            or tr.get("session_id") != session_id
            or tr.get("num_obs", 0) < 3
            or tr.get("displacement_m", 0) < 0.8
        ):
            continue
        first, last = tr["frame_start"], tr["frame_end"]
        if first >= last:
            continue
        refs = [Path(dataset) / "rgb" / f"{f:06d}.png" for f in (first, last)]
        if any(
            start <= last
            and first <= end
            and sum((x - y) ** 2 for x, y in zip(tr["position_end"][:2], pos[:2])) < 9
            for start, end, pos in accepted
        ):
            continue
        try:
            with Image.open(refs[0]) as a, Image.open(refs[1]) as b:
                verdict = review([a, b], _PROMPT)
                if type(verdict.get("handcart")) is not bool:
                    raise ValueError("Missing handcart verdict")
                if not verdict["handcart"]:
                    continue
                check = _check_load([a, b], review)
                if type(check.get("handcart")) is not bool:
                    raise ValueError("Missing independent cart confirmation")
        except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
            if failures is not None:
                failures.append({"track_id": tr["track_id"], "frames": [first, last], "error": str(exc)[:200]})
            continue
        if check.get("handcart") is not True:
            continue
        label = verdict.get("load")
        cargo = str(check.get("load") or "")
        load = _LOAD.get(label)
        if load and not re.search(
            {
                "extinguishers": "灭火器",
                "garbage": "垃圾",
                "packages": "纸箱|包裹|货物|物资",
            }[label],
            cargo,
        ):
            load = None
        color = (
            "蓝色"
            if verdict.get("body_color") == "blue" and "蓝" in str(check.get("color"))
            else ""
        )
        accepted.append((first, last, tr["position_end"]))
        kind = (
            "waste_cart" if load == "垃圾袋" else ("cargo_cart" if load else "handcart")
        )
        text = f"行人推拉{color}手推车" + (f"运送{load}" if load else "")
        yield {
            "event_id": f"event:cart_review:{session_id}:{tr['track_id']}",
            "session_id": session_id,
            "event_type": "human_object_interaction",
            "position_m": tr["position_end"],
            "summary_zh": text,
            "frame_start": first,
            "frame_end": last,
            "start_s": tr["start_s"],
            "end_s": tr["end_s"],
            "evidence_paths": [str(p.resolve()) for p in refs],
            "attributes": {
                "source": "cart_review",
                "action_kind": kind,
                "cart_count": 1,
                "activity_tag": "推拉手推车",
                "frame": last,
                "frame_start": first,
                "frame_end": last,
                "timestamp_end": tr["end_s"],
                "track_id": tr["track_id"],
                "position_end": tr["position_end"],
            },
        }


def save_cart_tracks(con, session_id, dataset, tracks, *, failures=None):
    inserted = 0
    for ev in review_cart_tracks(session_id, dataset, tracks, failures=failures):
        # A human-interaction window may already have captured this cart.
        duplicate = con.execute(
            """SELECT 1 FROM events WHERE session_id=? AND event_type='human_object_interaction'
               AND (summary_zh LIKE '%推车%' OR summary_zh LIKE '%垃圾车%')
               AND event_time_s<=? AND COALESCE(json_extract(details_json,'$.timestamp_end'),event_time_s)>=?
               AND abs(json_extract(position_m,'$[0]')-?)<4 AND abs(json_extract(position_m,'$[1]')-?)<4""",
            (session_id, ev["end_s"], ev["start_s"], *ev["position_m"][:2]),
        ).fetchone()
        if not duplicate:
            inserted += _insert_event(
                con,
                event_id=ev["event_id"],
                session_id=session_id,
                event_type=ev["event_type"],
                change_type=None,
                position_m=ev["position_m"],
                summary_zh=ev["summary_zh"],
                evidence_paths=ev["evidence_paths"],
                event_time_s=ev["start_s"],
                details=ev["attributes"],
            )
    return inserted
