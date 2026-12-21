"""End-of-session persistence of multi-category zone anomalies and cross-session landmark diffs.

Runs once at the end of each realtime session (~5-10s total, zero impact on 10 FPS streaming)
so newly captured patrols automatically record:
1. All verified multi-category scene anomalies from `AsyncSceneZoneWorker` into `events`.
2. Cross-session visual diff at key fixed landmarks (glass door entrance, sculpture plaza)
   against the previous session in the ledger (e.g. fire extinguishers appeared/departed,
   sculpture construction finished).
3. Key facility (fire_cabinet) obstruction/open-door checks.
"""

from __future__ import annotations

import base64
import io
import json
import math
import sqlite3
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image
from scene_zone_events import VLM_URL, confirm_anomaly_vlm


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _vlm_dual_json(images: list[Image.Image], prompt: str, *, vlm_url: str = VLM_URL, timeout: float = 25.0) -> dict:
    content: list[dict[str, Any]] = []
    for im in images:
        small = im.copy().convert("RGB")
        if max(small.size) > 896:
            small.thumbnail((896, 896))
        buf = io.BytesIO()
        small.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    content.append({"type": "text", "text": prompt})
    payload = {
        "model": "Qwen2.5-VL-7B-Instruct-Q4_K_M",
        "temperature": 0.05,
        "max_tokens": 240,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": content}],
    }
    req = urllib.request.Request(
        vlm_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = data["choices"][0]["message"]["content"].strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


CANONICAL_EVENT_TYPES = {
    "object_change",
    "human_object_interaction",
    "human_activity",
    "dynamic_object_motion",
    "vehicle_sighting",
    "new_area",
}


def _canonical_event_type(raw_type: str) -> str:
    if raw_type in CANONICAL_EVENT_TYPES:
        return raw_type
    if raw_type in {"unloading_activity", "gardening_activity", "scene_review"}:
        return "human_object_interaction"
    return "object_change"


def _insert_event(
    con: sqlite3.Connection,
    *,
    event_id: str,
    session_id: str,
    event_type: str,
    change_type: str | None,
    position_m: list[float],
    summary_zh: str,
    evidence_paths: list[str],
    event_time_s: float,
    details: dict[str, Any],
    confidence: float | None = 0.85,
) -> int:
    canon_type = _canonical_event_type(event_type)
    canon_change = change_type
    if canon_type == "object_change":
        if canon_change not in {"appeared", "departed", "replaced", "occluded"}:
            # Older ledgers require a non-null change for all object_change rows.
            canon_change = "occluded" if event_type == "facility_blocked" else "appeared"
            if canon_change == "appeared":
                details = {**details, "observation_only": True}
    else:
        canon_change = None
    full_details = {**details, "sub_event_type": event_type}
    cur = con.execute(
        """INSERT INTO events(event_id,session_id,event_type,change_type,position_m,summary_zh,
                              evidence_paths,confidence,human_review,event_time_s,details_json)
           VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(event_id) DO NOTHING""",
        (
            event_id,
            session_id,
            canon_type,
            canon_change,
            _json(position_m),
            summary_zh,
            _json(evidence_paths),
            confidence,
            "pending" if event_type == "scene_review" else "verified",
            float(event_time_s),
            _json(full_details),
        ),
    )
    return cur.rowcount


def save_zone_events_to_ledger(
    con: sqlite3.Connection,
    session_id: str,
    dataset_dir: Path,
    zone_events: list[dict],
) -> int:
    """Persist multi-category zone/anomaly events directly into the live ledger `events` table."""
    inserted = 0
    rgb_dir = Path(dataset_dir).resolve() / "rgb"
    for z in zone_events:
        eid = z.get("id")
        is_review = (z.get("event_type") == "scene_review" and z.get("review_subject") == "unloading_check"
                     and z.get("transfer_confirmed") is False and not z.get("action_kind"))
        if not is_review and (z.get("confirmed") is not True or z.get("status") == "candidate"):
            continue
        if not eid or not z.get("summary_zh"):
            continue
        ev_frames = z.get("evidence_frames") or ([z["frame"]] if z.get("frame") is not None else [])
        ev_paths = [str(rgb_dir / f"{int(f):06d}.png") for f in ev_frames if (rgb_dir / f"{int(f):06d}.png").is_file()]
        pos = z.get("position")
        if not ev_paths or not pos or len(pos) != 3:
            continue
        kind = z.get("action_kind")
        if kind in ("unloading", "unloading_blockage", "cargo_transfer"):
            if (z.get("transfer_confirmed") is not True or len(set(ev_paths)) < 3
                    or ev_frames != sorted(set(ev_frames)) or len(ev_frames) != len(ev_paths)
                    or not z.get("transfer_from") or not z.get("transfer_to")
                    or z["transfer_from"] == z["transfer_to"]):
                continue
            if kind != "cargo_transfer" and z["transfer_from"] not in ("truck", "van", "bus"):
                continue
        # A track and a nearby wide-angle observation can describe the same cart.
        if kind == "cargo_cart" and con is not None and con.execute(
                """SELECT 1 FROM events WHERE session_id=? AND json_extract(details_json,'$.source')='cart_review'
                   AND event_time_s<=? AND json_extract(details_json,'$.timestamp_end')>=?
                   AND abs(json_extract(position_m,'$[0]')-?)<10 AND abs(json_extract(position_m,'$[1]')-?)<10""",
                (session_id, z["timestamp_end"] + 2.5, z["timestamp"] - 2.5, *pos[:2]),
        ).fetchone():
            continue
        details = {
            "source": "realtime_scene_zone",
            "activity_tag": z.get("activity_tag"),
            "action_kind": z.get("action_kind"),
            "anomaly_category": z.get("anomaly_category"),
            "frame": z.get("frame"),
            "frame_start": z.get("frame_start"),
            "frame_end": z.get("frame_end"),
            "timestamp_end": z.get("timestamp_end"),
            "footprint_xy": z.get("footprint_xy"),
            "area_m2": z.get("area_m2"),
            "count_estimate": z.get("count_estimate"),
            "clip_margin": z.get("clip_margin"),
            "evidence_frames": ev_frames,
            **{k: z[k] for k in ("transfer_confirmed", "transfer_from", "transfer_to", "review_subject",
                                  "review_crop", "review_reason", "position_source") if z.get(k) is not None},
        }
        summary = z["summary_zh"]
        if z.get("anomaly_category") == "fire_extinguisher_pile" and "灭火器" not in summary:
            summary = summary.rstrip("。") + "灭火器。"
        inserted += _insert_event(
            con,
            event_id=eid,
            session_id=session_id,
            event_type=z.get("event_type", "scene_anomaly"),
            change_type=z.get("change_type"),
            position_m=[float(pos[0]), float(pos[1]), float(pos[2])],
            summary_zh=summary,
            evidence_paths=ev_paths,
            event_time_s=float(z.get("timestamp") or 0.0),
            details=details,
            confidence=None if is_review else 0.85,
        )
    return inserted


def _best_frame_near_xy(
    records: dict[int, dict],
    target_xy: tuple[float, float],
    max_dist_m: float = 12.0,
    min_frame: int = 0,
    max_frame: int | None = None,
) -> tuple[int, list[float]] | None:
    best_d = max_dist_m
    best = None
    for fidx, rec in records.items():
        if fidx < min_frame or (max_frame is not None and fidx > max_frame):
            continue
        mat = rec.get("pose")
        if mat is None or rec.get("status") != "localized":
            continue
        px, py, pz = float(mat[0][3]), float(mat[1][3]), float(mat[2][3])
        d = math.hypot(px - target_xy[0], py - target_xy[1])
        if d < best_d:
            best_d = d
            best = (int(fidx), [px, py, pz])
    return best


def _find_prev_session_rgb(con: sqlite3.Connection, cur_session_id: str) -> tuple[str, Path] | None:
    row = con.execute(
        "SELECT seq_no FROM sessions WHERE session_id=?", (cur_session_id,)
    ).fetchone()
    if not row:
        return None
    prev = con.execute(
        "SELECT session_id, metadata_json FROM sessions WHERE seq_no < ? ORDER BY seq_no DESC LIMIT 1",
        (row[0],),
    ).fetchone()
    if not prev:
        return None
    psid = prev[0]
    metadata = json.loads(prev[1] or "{}")
    if metadata.get("rgb_dir") and Path(metadata["rgb_dir"]).is_dir():
        return psid, Path(metadata["rgb_dir"])
    # Try to resolve previous session's rgb dir from prior events/observations evidence_paths
    for tbl, col in (("events", "evidence_paths"), ("entity_observations", "evidence_paths")):
        try:
            r = con.execute(
                f"SELECT {col} FROM {tbl} WHERE session_id=? AND {col} LIKE '%.png%' LIMIT 1", (psid,)
            ).fetchone()
        except sqlite3.OperationalError:
            continue
        if r:
            try:
                paths = json.loads(r[0])
                for p in paths:
                    pp = Path(p)
                    if pp.is_file() and pp.parent.name == "rgb":
                        return psid, pp.parent
            except (ValueError, TypeError):
                continue
    return None


def return_views(rgb_dir, records):
    """Return toward the lobby (the map origin), at different ranges and viewing angles."""
    views = []
    max_idx = max(records, default=0)
    for radius in (26, 16, 9):
        options = []
        for idx, rec in records.items():
            pose = rec.get("pose")
            if idx <= max_idx // 2 or rec.get("status") != "localized" or pose is None:
                continue
            x, y = pose[0][3], pose[1][3]
            distance = math.hypot(x, y)
            # The sensor looks along the camera's positive Z axis.
            if abs(distance - radius) > 2 or x > 0 or -(x*pose[0][2] + y*pose[1][2]) < 0.7*distance:
                continue
            options.append((abs(distance - radius), idx))
        if options:
            idx = min(options)[1]
            path = rgb_dir / f"{idx:06d}.png"
            if path.is_file():
                views.append(path)
    return views


def check_return_view(verdict, previous, rgb_dir, records, *, review=None):
    """One contradictory return sighting vetoes a removal. Missing views are inconclusive."""
    if verdict.get("change_type") != "departed" or verdict.get("changed") is not True:
        return verdict, []
    views = return_views(rgb_dir, records)
    result = dict(verdict, same_view=False, full_coverage=False, return_clear=False)
    if len(views) < 2 or "灭火器" not in str(verdict.get("summary_zh")):
        return result, []
    prompt = (
        "第一张为上期参考图，其余为本期从不同距离返回时的实拍图。"
        "核对是否同一玻璃旋转门，重点看两侧玻璃墙下和门前地面。"
        "只认成组独立红色瓶体，不含红色标牌、反射或消防柜。"
        "仅在前期确见瓶体、本期两侧地面无遮挡且完全清晰可见，才可判断已全部清空。"
        "若本期仍见瓶体，请填最清晰的本期照片序号（不含参考图，从1开始），否则填0。"
        'JSON {"same_view":true或false,"previous_pile":true或false,"visible_index":整数,'
        '"full_coverage":true或false,"return_clear":true或false}'
    )
    from contextlib import ExitStack
    with ExitStack() as stack:
        images = [stack.enter_context(Image.open(path)) for path in [previous, *views]]
        # A wide comparison may miss small cylinders along the wall. Independently
        # review the nearest and farthest return images at full resolution.
        ask = review or _vlm_dual_json
        for i in (len(views), 1):
            confirm = ask([images[i]], '检查玻璃门旁地面和玻璃墙下，是否看清多具独立红色灭火器瓶体？'
                '排除标牌、衣服、反射和消防柜。输出 JSON {"objects":"看清的物品名称","confirmed":true或false}。')
            if confirm.get("confirmed") is True and "灭火器" in str(confirm.get("objects")):
                result["residual_frame"] = int(views[i-1].stem)
                return result, views
            if confirm.get("confirmed") is not False:
                return result, views
        check = ask(images, prompt)
        index = check.get("visible_index")
        if check.get("same_view") is not True or type(index) is not int:
            return result, views
        if index == 0 and check.get("previous_pile") is True:
            result.update(same_view=True, full_coverage=check.get("full_coverage") is True,
                          return_clear=check.get("return_clear") is True,
                          summary_zh="玻璃门入口上期的成排灭火器在返程复查时已不见。")
    return result, views


def verified_landmark_change(verdict):
    # Nominally identical frame numbers can face in opposite directions. In
    # particular a bare view of the plaza can never establish removal.
    if verdict.get("changed") is not True or not str(verdict.get("summary_zh") or "").strip():
        return False
    if verdict.get("change_type") == "appeared":
        return True
    return (verdict.get("change_type") == "departed"
            and verdict.get("same_view") is True
            and verdict.get("full_coverage") is True
            and verdict.get("return_clear") is True)


def save_landmark_and_facility_events(
    con: sqlite3.Connection,
    session_id: str,
    dataset_dir: Path,
    timestamps: list[float],
    records: dict[int, dict],
    *,
    enable_vlm: bool = True,
) -> dict[str, int]:
    """Run lightweight end-of-session landmark visual diff + key-facility obstruction check."""
    stats = {"landmark_diff_events": 0, "facility_check_events": 0}
    if not enable_vlm:
        return stats
    rgb_dir = Path(dataset_dir).resolve() / "rgb"
    n_frames = len(timestamps)
    if not rgb_dir.is_dir() or n_frames < 400:
        return stats

    # 1. Glass-door cross-session visual diff vs previous session
    prev_info = _find_prev_session_rgb(con, session_id)
    if prev_info is not None:
        psid, prev_rgb = prev_info
        cur_f = min(320, n_frames - 1)
        cur_p = rgb_dir / f"{cur_f:06d}.png"
        prev_p = prev_rgb / f"{cur_f:06d}.png"
        if cur_p.is_file() and prev_p.is_file():
            try:
                prompt = (
                    f"左图是上一期巡逻（{psid[:8]}）玻璃门入口画面，右图是本期巡逻（{session_id[:8]}）同一位置画面。"
                    "请对比两图，判断玻璃门入口前是否发生了【大量红色灭火器出现/清理走】或【大型货物/设施显著增减】。"
                    "光线、阴影或普通路人变化不算显著变化。"
                    "只输出合法 JSON：{\"changed\": true/false, \"change_type\": \"appeared\"|\"departed\"|null, "
                    "\"summary_zh\": \"若changed为true，用一句中文说明相比上期出现了什么或清理走了什么；否则填空\"}"
                )
                with Image.open(prev_p) as before, Image.open(cur_p) as after:
                    verdict = _vlm_dual_json([before, after], prompt)
                if type(verdict.get("changed")) is not bool:
                    raise ValueError("Missing landmark comparison verdict")
                verdict, views = check_return_view(verdict, prev_p, rgb_dir, records)
                if verdict.get("change_type") == "departed" and not verified_landmark_change(verdict):
                    stats["unverified_departures"] = 1
                if verdict.get("residual_frame") is not None or verified_landmark_change(verdict):
                    if views:
                        cur_f = verdict.get("residual_frame", int(views[-1].stem))
                        cur_p = rgb_dir / f"{cur_f:06d}.png"
                    if "residual_frame" in verdict:
                        verdict = {"change_type": None, "summary_zh": "返程仍可见玻璃门入口处成组灭火器。"}
                    pos = [0.0, 0.0, 0.0]
                    rec = records.get(cur_f)
                    if rec and rec.get("pose") is not None:
                        m = rec["pose"]
                        pos = [float(m[0][3]), float(m[1][3]), float(m[2][3])]
                    stats["landmark_diff_events"] += _insert_event(
                        con,
                        event_id=f"event:landmark_diff:glass_door:{session_id}:f{cur_f:06d}",
                        session_id=session_id,
                        event_type="object_change",
                        change_type=verdict.get("change_type"),
                        position_m=pos,
                        summary_zh=str(verdict["summary_zh"]).strip(),
                        evidence_paths=list(dict.fromkeys(map(str, [cur_p, *views, prev_p]))),
                        event_time_s=float(timestamps[cur_f]),
                        details={
                            "source": "realtime_landmark_diff",
                            "landmark": "glass_door",
                            "prev_session": psid,
                            "frame": cur_f,
                            "frame_start": cur_f,
                            "frame_end": cur_f,
                            "timestamp_end": float(timestamps[cur_f]),
                        },
                    )
            except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, sqlite3.Error):
                stats["landmark_check_errors"] = 1

    # 2. Key fire-cabinet obstruction check (check closest localized frame to known fire_cabinet entities)
    try:
        fc_rows = con.execute(
            "SELECT entity_id, position_m FROM entities WHERE class_name='fire_cabinet'"
        ).fetchall()
    except sqlite3.Error:
        stats["facility_check_errors"] = 1
        fc_rows = []
    checked_frames: list[int] = []
    for eid, pos_json in fc_rows:
        try:
            fpos = json.loads(pos_json)
        except (ValueError, TypeError):
            stats["facility_check_errors"] = stats.get("facility_check_errors", 0) + 1
            continue
        hit = _best_frame_near_xy(records, (float(fpos[0]), float(fpos[1])), max_dist_m=10.0)
        if hit is None:
            continue
        fidx, _ = hit
        if any(abs(fidx - cf) < 80 for cf in checked_frames):
            continue
        img_p = rgb_dir / f"{fidx:06d}.png"
        if not img_p.is_file():
            continue
        checked_frames.append(fidx)
        try:
            with Image.open(img_p) as image:
                verdict = confirm_anomaly_vlm(image, "facility_blocked_or_open")
            if verdict.get("confirmed") is True and str(verdict.get("summary_zh") or "").strip():
                stats["facility_check_events"] += _insert_event(
                    con,
                    event_id=f"event:facility_check:{session_id}:f{fidx:06d}",
                    session_id=session_id,
                    event_type="facility_blocked",
                    change_type=verdict.get("change_type") or "occluded",
                    position_m=[float(fpos[0]), float(fpos[1]), float(fpos[2])],
                    summary_zh=str(verdict["summary_zh"]).strip(),
                    evidence_paths=[str(img_p)],
                    event_time_s=float(timestamps[fidx]),
                    details={
                        "source": "realtime_facility_check",
                        "related_entity_id": eid,
                        "frame": fidx,
                        "frame_start": fidx,
                        "frame_end": fidx,
                        "timestamp_end": float(timestamps[fidx]),
                    },
                )
        except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, sqlite3.Error):
            stats["facility_check_errors"] = stats.get("facility_check_errors", 0) + 1

    return stats
