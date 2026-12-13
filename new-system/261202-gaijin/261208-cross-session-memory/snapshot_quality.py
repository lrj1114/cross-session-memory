"""Box and translation enrichment for frozen visit snapshots."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen

import numpy as np

from grate_quality import REVIEW_VERSION, assess_grate
from memory_inputs import HERE, PROJECT, alignment, compatible, project_path, read_json, snapshot, snapshot_sha256, xy
from reconcile_session import write_json
from object_evidence import validate_image_box
from visual_review import View, make_montage, rgb

OUT = HERE / "snapshot-quality"
SIGN_CLASSES = {"sign", "temporary_sign", "emergency_sign"}
SIGN_ALIASES = {
    "7998392938210001470": "7998392938210001476",
    "7998392938210001398": "7998392938210001395",
    "5692549928996307015": "7998392938210001177",
}
CHARGER = "5692549928996306983"


def source_descriptions(config):
    import sqlite3
    uri = project_path(config["snapshot_db"]).resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as con:
        return {key: json.loads(raw).get("description", "") for key, raw in
                con.execute("SELECT subject,payload FROM memory_records WHERE kind='state' ORDER BY rowid")}


def translate(config, items, descriptions):
    cache_file = OUT / f"{config['session_id']}-translations.json"
    result = read_json(cache_file) if cache_file.is_file() else {}
    for i, item in enumerate(items, 1):
        source = descriptions.get(item.key, "")
        if not source or source in result:
            continue
        system = "把英文物品描述忠实译成简洁中文。保留具体外观。只输出中文译文，不要解释。/no_think"
        body = json.dumps({"model": "Qwen3-4B-Q4_K_M", "temperature": 0, "max_tokens": 210,
                           "messages": [{"role": "system", "content": system}, {"role": "user", "content": source}]}).encode()
        with urlopen(Request("http://127.0.0.1:8767/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"}), timeout=50) as response:
            text = json.load(response)["choices"][0]["message"]["content"].strip()
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        if re.search(r"[\u4e00-\u9fff]", text):
            result[source] = text
            write_json(cache_file, result)
        if i % 25 == 0:
            print("Translation progress", i, len(result), flush=True)
    return {item.native_id: result[descriptions[item.key]] for item in items if descriptions.get(item.key) in result}


def refine(dataset, items, descriptions):
    sys.path.append(str(HERE.parent))
    from build_web_viewer_gdino_sam2 import GDINOBoxRefiner, GDINO_REFINE_PROMPTS
    model = GDINOBoxRefiner(PROJECT / "daaam-runtime/models/grounding-dino-tiny")
    if not model.ok:
        raise RuntimeError("GroundingDINO model unavailable")
    GDINO_REFINE_PROMPTS["charging_station"] = "electric vehicle charging station. EV charger. charging pedestal."
    from build_cross_session_changes import call_vlm
    result = {}
    for i, item in enumerate(items, 1):
        cls = item.cls
        if item.session_id == "20260827_151638" and item.native_id == CHARGER:
            result[item.native_id] = {"class_name": "charging_station", "mobility": "immovable", "frame": 1503,
                                      "box": [1085, 245, 1201, 414], "box_source": "original_frame_review"}
            continue
        charger_candidate = item.cls in {"trash_can", "unclassified", "electrical_box"} and bool(
            re.search(r"charging station|charging cable|EV charger|充电桩", descriptions.get(item.key, ""), re.I)
        )
        if (item.box_frame is not None and validate_image_box(dataset.rgb(item.box_frame), item.box)
                and min(item.box[2]-item.box[0], item.box[3]-item.box[1]) >= 24 and not charger_candidate):
            result[item.native_id] = {"frame": item.box_frame, "box": item.box, "box_source": "existing"}
            continue
        u, v, z = dataset.project(item.p)
        valid = [f for f in item.frames if 1 <= z[f] <= 24 and
                 4 < u[f] < dataset.width-4 and 4 < v[f] < dataset.height-4
                 and dataset.rgb(f).is_file()]
        valid.sort(key=lambda f: abs(z[f]-5.5)/10+abs(u[f]/dataset.width-.5))
        attempts = []
        for f in valid:
            if any(abs(p-f)<6 for p in attempts):
                continue
            attempts.append(f)
            detected = model.refine(rgb(str(dataset.rgb(f))), "charging_station" if charger_candidate else cls, (u[f], v[f]))
            if detected:
                box, confidence = detected
                x0,y0,x1,y1 = box
                pad = min(18, max(8, min(x1-x0,y1-y0)*.15))
                if (x0-pad <= u[f] <= x1+pad and y0-pad <= v[f] <= y1+pad
                        and validate_image_box(dataset.rgb(f), box)):
                    if charger_candidate:
                        check = call_vlm(make_montage([View(dataset, f, box)]),
                                         "橙框是否明确是电动汽车充电桩？检查充电枪、线缆或充电接口。附近背景有充电桩不算。只输出 JSON {charger:true/false,confidence:'high'/'low'}")
                        if check.get("charger") is not True or check.get("confidence") != "high":
                            continue
                    result[item.native_id] = {"frame": f, "box": box, "box_source": "gdino_refined", "score": confidence}
                    if charger_candidate:
                        result[item.native_id].update(class_name="charging_station", mobility="immovable",
                                                      class_review=check)
                    break
            if len(attempts) >= (3 if charger_candidate else 12):
                break
        if i % 20 == 0:
            print("GroundingDINO progress", i, len(result), flush=True)
        if charger_candidate and item.native_id not in result:
            result[item.native_id] = {"class_review": "review_required"}
    return result


def approved_aliases(session_id, items):
    if session_id != "20260827_151638":
        return {}
    native = {i.native_id: i for i in items}
    return {a: b for a,b in SIGN_ALIASES.items() if a in native and b in native
            and compatible(native[a].cls, native[b].cls) and xy(native[a].p, native[b].p) <= 1}


def sign_review(dataset, items, boxes):
    from build_cross_session_changes import call_vlm
    aliases, audit = approved_aliases(dataset.session_id, items), []
    signs = [item for item in items if item.cls in SIGN_CLASSES]
    for i, left in enumerate(signs):
        for right in signs[:i]:
            if xy(left.p, right.p) > 1 or abs(left.p[2]-right.p[2]) > .6:
                continue
            a,b = left.native_id,right.native_id
            row = {"pair": [a,b], "xy_m": xy(left.p, right.p), "decision": "review_required"}
            if aliases.get(a) == b or aliases.get(b) == a:
                row["decision"] = "original_frame_confirmed"
            elif a in boxes and b in boxes:
                views = [View(dataset, boxes[k]["frame"], boxes[k]["box"]) for k in (a,b)]
                verdict = call_vlm(make_montage(views), "比较两个橙框。根据字样布局、支撑物和同一地标确认同一块实体标牌。相邻且同款的两块牌填 false。无足够证据填 false。只输出 JSON {same_physical_sign:true/false, confidence:'high'/'low'}")
                row["verdict"] = verdict
                if verdict.get("same_physical_sign") is True and verdict.get("confidence") == "high":
                    row["decision"] = "model_candidate"
            audit.append(row)
    return aliases,audit


def review_grates(dataset, items, boxes):
    reviews = {}
    for item in items:
        if item.cls == "drain_grate":
            review = assess_grate(dataset, item, boxes.get(item.native_id, {}))
            if review["reason"] == "review_unavailable":
                raise RuntimeError(f"Grate review service unavailable for {item.native_id}: {review['review_error']}")
            reviews[item.key] = review
            print("Grate", item.native_id, review["verdict"], review["reason"], flush=True)
    return reviews


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("--inputs", default=HERE / "session_inputs.json")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--grates-only", action="store_true", help="Refresh semantic reviews using an existing box inventory")
    parser.add_argument("--quality-base", type=Path, help="Existing inventory of boxes and translations")
    args = parser.parse_args()
    OUT = args.out
    sessions = read_json(args.inputs)["sessions"]
    config = next(s for s in sessions if s["session_id"] == args.session)
    source = {k: v for k,v in config.items() if k not in {
        "snapshot_quality_path", "require_grate_review", "rejected_background_entities"}}
    source["skip_fixed_dedup"] = True
    dataset, items = snapshot(source, alignment(config, sessions[0])[0])
    if args.grates_only:
        base = read_json(args.quality_base) if args.quality_base else {"objects": {}, "aliases": {}}
        grates = review_grates(dataset, items, base["objects"])
        write_json(OUT / f"{args.session}.json", {**base, "grate_review_version": REVIEW_VERSION,
                    "grate_review": grates, "snapshot_sha256": snapshot_sha256(config)})
        return
    descriptions = source_descriptions(config)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(translate, config, items, descriptions)
        boxes = refine(dataset, items, descriptions)
        write_json(OUT / f"{args.session}-boxes.json", boxes)
        aliases, audit = sign_review(dataset, items, boxes)
        grates = review_grates(dataset, items, boxes)
        translations = pending.result()
    rows = {i.native_id: {**boxes.get(i.native_id, {}), "desc_zh": translations.get(i.native_id)} for i in items}
    if args.session == "20260827_151638":
        rows[CHARGER]["desc_zh"] = "白色立式电动汽车充电桩，正面设有屏幕，旁边悬有充电线。"
    write_json(OUT / f"{args.session}.json", {"objects": rows, "aliases": aliases, "sign_review": audit,
                "grate_review_version": REVIEW_VERSION, "grate_review": grates,
                "snapshot_sha256": snapshot_sha256(config)})
    print("Objects",len(rows),"boxes",sum("box" in r for r in boxes.values()),"translations",len(translations),"sign candidates",len(audit),flush=True)


if __name__ == "__main__":
    main()
