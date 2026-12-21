"""Project model predictions onto the map without importing review labels."""

import math

_STAGES = {"live": ("L", "流式"), "replay": ("R", "期末重放")}
_CHANGES = {"appeared": "新增", "replaced": "更换", "departed": "离开",
            "occluded": "被遮挡", "moved": "移动"}


def map_change_events(changes, session_id, stage="live"):
    """Return confirmed, located changes from one inference stage."""
    prefix, stage_label = _STAGES[stage]
    events = []
    for row in changes:
        if row.get("stage") != stage or row.get("machine_status") != "confirmed":
            continue
        pos = row.get("position_m")
        if (not isinstance(pos, (list, tuple)) or len(pos) not in (2, 3)
                or not all(type(v) in (int, float) and math.isfinite(v) for v in pos)):
            continue

        kind = row["change_type"]
        # Older streams only sent empty-slot probes for review at the end.
        local = stage == "live" and row.get("review_stage") == "local"
        phase = "期末" if stage == "live" and kind == "departed" and not local else stage_label
        name = row.get("class_label") or row["class_name"]
        change = name + _CHANGES.get(kind, kind)
        verdict = row.get("verdict") or {}
        detail = verdict.get("summary_zh") or verdict.get("desc_zh") or change
        frame = row.get("detected_frame")
        comparison = row.get("comparison") or ""
        original = (row.get("current_frame") or {}).get("url") or ""
        views = []
        if comparison:
            views.append({"image": comparison, "caption": f"{phase}模型使用的历史与本期对比图"})
        if original:
            caption = ("本期空位证据" if kind == "departed" else "本期触发原图") + (
                f"（第 {frame} 帧）" if frame is not None else "")
            views.append({"image": original, "caption": caption})

        events.append({
            "id": row["id"], "index": f"{prefix}{row['seq']}", "session_id": session_id,
            "is_v4_event": True, "is_model_change": True, "event_type": "object_state_change",
            "source": "v4", "status": "vlm_confirmed", "change_type": kind,
            **({"review_stage": "local"} if local else {}),
            "label": f"{phase}模型判断 · {change} · 待人工核实",
            "summary_zh": f"{phase}模型判断，待人工核实。{detail}",
            "nearby_summary": change,
            "position": list(pos) if len(pos) == 3 else [*pos, 0],
            "frame": frame, "frame_start": None, "frame_end": frame,
            "crop": comparison, "full_thumb": original, "evidence_views": views,
        })
    return events
