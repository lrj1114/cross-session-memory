#!/usr/bin/env python3
"""Translate the 0813 → 0827 evidence inspection into explicit, replayable decisions."""
import json
import re

from memory_inputs import HERE, project_path, path_ref, read_json
from reconcile_session import write_json

P1, P2 = "20260813_152548", "20260827_151638"
RUN = HERE / "comparison"
PROJ = "new-system/261202-gaijin/verification"
CONFIG = read_json(HERE / "session_inputs.json")
ROOT = {s["session_id"]: s["dataset_path"] for s in CONFIG["sessions"]}


def ident(session, native):
    return f"entity:{session}:dsg:{native}"


def view(session, frame, box=None, anchor=None):
    return {"session_id": session, "frame": frame, "path": f"{ROOT[session]}/rgb/{frame:06d}.png",
            "box": box, "anchor_uv": anchor}


def source(name):
    return path_ref(RUN / name)


def model(name):
    result = read_json(RUN / name)
    answer = result["response"]["choices"][0]["message"]["content"]
    match = re.search(r"\{.*\}", answer, re.S)
    if not match:
        raise ValueError(f"No model JSON in {name}")
    return json.loads(match[0])


def evidence_view(e):
    return view(P1 if e["period"] == 1 else P2, e["frame"], e["bbox_2d"])


def generate():
    red = f"entity:{P2}:recovered:car-002945"
    suv = f"observation:{P2}:recovered:car-003120"
    old_red_slot = ident(P1, "5692549928996307028")
    old_suv = ident(P1, "5692549928996307186")
    old_silver_mpv = ident(P1, "5692549928996307026")
    new_silver_mpv = ident(P2, "5692549928996306971")
    old_departed = ident(P1, "5692549928996307129")
    audit = read_json(RUN / "additional-vehicle-review.json")
    ref = source("additional-vehicle-review.json")
    corroboration = read_json(RUN / "existing-run-comparison.json")["bus"]
    lightweight = read_json(project_path(f"{PROJ}/phase1-gdino-sam2/phase2-0827-incremental.json"))
    bus_raw = {r["frame_after"]: r for r in lightweight["appeared_events"] if r["class_name"] == "bus"}
    bus_model = model("bus-model-review.json")
    assert bus_model["confidence"] == "high" and all(bus_model[k] is True for k in (
        "same_place", "box_is_target_bus", "both_history_views_clear",
        "empty_of_bus_before", "same_target_in_later_views",
    ))
    depth = next(r for r in corroboration["light_candidates"] if r["event_id"].endswith("03570"))
    checked = depth["historical_depth_at_snapshot_position"]
    assert all(r["valid_ratio"] >= 0.6 and r["closer_ratio"] <= 0.15 for r in checked)
    red_views = audit["307028_near_pair"]["evidence"]
    suv_views = audit["307186"]["evidence"]
    n1, n2 = red_views[1], suv_views[1]
    decisions = [
        {"new_key": corroboration["id"], "review": {
            "kind": "independent_dual_view_appearance", "verdict": "appeared", "human_review": "evidence_rechecked",
            "vlm": bus_model, "summary_zh": "第 1 期两张图的停车标牌旁位置可见且无大巴。第 2 期两张图记录到同一辆蓝白大巴。",
            "depth_checks": checked, "review_cache": source("bus-model-review.json"),
            "evidence_sheet": source("bus-model-input.jpg"),
            "views": [view(P1, r["frame"], anchor=r["pixel"]) for r in checked] +
                     [view(P2, f, bus_raw[f]["boxes_after"][0]) for f in (3570, 3600)],
        }},
        {"old_id": old_suv, "new_key": suv, "force_pair": True, "reviewed_outside_gate": True,
         "review": {
             "kind": "direct_identity_evidence", "verdict": "same", "human_review": "evidence_rechecked",
             "summary_zh": "两期的深色 SUV 有相同号牌和尾部备胎。第 2 期出现在相邻位置，金色轿车与其同时可见。",
             "review_cache": ref, "evidence_sheet": source("307186-adjacent-suv.jpg"),
             "views": [evidence_view(e) for e in suv_views],
         }},
        {"old_id": old_silver_mpv, "new_key": new_silver_mpv, "force_pair": True,
         "reviewed_outside_gate": True, "review": {
             "kind": "direct_identity_evidence", "verdict": "same", "human_review": "evidence_rechecked",
             "summary_zh": "银色 MPV 的号牌、车标和车身一致。第 2 期在另一段园区道路拍到同一辆车。",
             "review_cache": ref, "evidence_sheet": source("307129-307026-vehicle-identity.jpg"),
             "views": [evidence_view(e) for e in audit["307026"]["evidence"]],
         }},
    ]
    red_vlm = model("307028-near-model-review.json")
    assert red_vlm["same_specific_parking_bay"] is True and red_vlm["same_vehicle"] is False
    decisions.append({"old_id": old_red_slot, "new_key": red, "force_pair": True, "review": {
        "kind": "prior_human_corrected_pair", "verdict": "replaced", "human_review": "prior_human_correction",
        "summary_zh": "同一路段近侧车位由白色轿车换成红色大众。第 2 期红车由原图和深度补录。",
        "vlm": red_vlm, "review_cache": source("307028-near-model-review.json"),
        "human_annotation_path": f"{PROJ}/review-corrections-0813-0827.json",
        "views": [evidence_view(e) for e in red_views],
    }})
    prior = read_json(project_path(f"{PROJ}/recheck-20261207/cross-session-changes-0813-vs-0827.json"))
    entries = {r["short_id"]: r for r in prior["events"]}
    earlier = entries["306986"]
    terminal_vlm = model("306986-model-review.json")
    assert terminal_vlm["same_specific_parking_bay"] is True and terminal_vlm["same_vehicle"] is False
    decisions.append({
        "old_id": ident(P1, "5692549928996306986"), "new_key": ident(P2, "5692549928996306985"),
        "force_pair": True, "review": {
            "kind": "same_bay_assessment", "verdict": "replaced", "human_review": "evidence_rechecked",
            "summary_zh": "道路转角和最后一道横向车位线旁的深色轿车被带白色车顶行李箱的银色车替代。",
            "vlm": terminal_vlm, "review_cache": source("306986-model-review.json"),
            "views": [view(P1, earlier["frame_before"], earlier["boxes_before"][0]),
                      view(P2, earlier["frame_after"], earlier["boxes_after"][0])],
        },
    })
    narrow_name = "307129-narrow-model-review.json"
    raw_departure = model(narrow_name) if (RUN / narrow_name).is_file() else model("307129-model-review.json")
    departure_checks = audit["307129"]["old_position_depth_windows"]
    conclusion = raw_departure.get("exact_old_slot_empty_both_views") is True
    conclusion &= raw_departure.get("same_place") is True and raw_departure.get("confidence") == "high"
    source_name = narrow_name if (RUN / narrow_name).is_file() else "307129-model-review.json"
    old_source = audit["307129"]["evidence"][0]
    decisions.append({"old_id": old_departed, "review": {
        "kind": "local_departure_recheck", "verdict": "departed" if conclusion else "insufficient",
        "reason": None if conclusion else "vlm_could_not_confirm_empty",
        "human_review": "evidence_rechecked", "vlm": raw_departure, "review_cache": source(source_name),
        "initial_review_cache": source("307129-model-review.json"),
        "summary_zh": "旧车位两帧深度有效，附近银色 MPV 有独立身份。仅审计旧车原停车位置。",
        "depth_checks": departure_checks,
        "views": [evidence_view(old_source)] + [view(P2, row["frame"], anchor=row["pixel"]) for row in departure_checks],
    }})
    recoveries = [
        {"observation_id": "car-002945", "key": red, "session_id": P2, "frame": n1["frame"],
         "class_name": "car", "mobility": "movable", "desc_zh": "红色大众轿车，由第 2 期原图和深度补录。",
         "box": n1["bbox_2d"], "position_master_m": n1["position_m"]},
        {"observation_id": "car-003120", "key": suv, "session_id": P2, "frame": n2["frame"],
         "class_name": "car", "mobility": "movable", "desc_zh": "车尾带备胎的深色 SUV，本期在相邻位置观测到。",
         "frames": [3120, 3130], "interval": [3120, 3130], "box": n2["bbox_2d"], "position_master_m": n2["position_m"]},
    ]
    write_json(HERE / "adjudications-0813-0827.json", {"decisions": decisions, "recovered_observations": recoveries})


if __name__ == "__main__":
    generate()
