"""Run the existing 25 m vehicle tracker on one session and audit all candidates."""
from __future__ import annotations

import time
from pathlib import Path

from PIL import Image, ImageDraw

from .common import PROJECT, normalized_event, read_dataset, read_json, read_transform, rgb_path, workspace_path, write_json


REVIEW_PROMPT = (
    "这是同一路段按时间顺序（左→中→右）拍摄的三帧画面，蓝框标出了系统跟踪的同一辆车。"
    "请仔细对比车辆相对地面标线、路灯杆或旁边停放车辆的位置：这辆车是在【真实行驶/开走】，还是【停在原地不动（仅相机移动）】？"
    '只输出JSON：{"is_moving":true或false,"vehicle_type":"bus/car/truck","activity_tag":"4-8字标签如大巴车行驶、汽车驶离","summary_zh":"1-2句客观中文描述"}。'
)


def review_candidate(legacy, candidate, dataset, output, index, session_id):
    roles = ("start", "mid", "end")
    combo = Image.new("RGB", (420 * len(roles), 236))
    evidence = []
    for i, role in enumerate(roles):
        path = rgb_path(dataset, candidate[f"frame_{role}"])
        with Image.open(path) as source:
            image = source.convert("RGB")
        ImageDraw.Draw(image).rectangle(candidate[f"box_{role}"], outline=(2, 132, 199), width=5)
        combo.paste(image.resize((420, 236)), (420 * i, 0))
        evidence.append(workspace_path(path))
    preview = output / "vehicle-previews" / f"{index:02d}-{candidate['frame_start']:06d}-{candidate['frame_end']:06d}.jpg"
    preview.parent.mkdir(parents=True, exist_ok=True)
    combo.save(preview, quality=85)
    verdict = legacy.call_vlm_optional(combo, REVIEW_PROMPT)
    decision = (verdict or {}).get("is_moving")
    candidate.update(preview_path=workspace_path(preview), evidence_paths=evidence, vlm=verdict,
                     review_status="moving" if decision is True else "static" if decision is False else "unverified")
    print(f"Vehicle {candidate['frame_start']}→{candidate['frame_end']}: {candidate['review_status']}", flush=True)
    if decision is not True:
        return None
    vehicle_class = verdict.get("vehicle_type")
    if vehicle_class not in legacy.CLASS_ZH:
        vehicle_class = candidate["class_name"]
    label = legacy.CLASS_ZH.get(vehicle_class, "车辆")
    description = verdict.get("summary_zh") or f"一辆{label}在 {candidate['duration_s']} 秒内沿园区道路行驶了 {candidate['displacement_m']} 米。"
    return normalized_event(session_id, f"vehicle:{candidate['frame_start']:06d}-{candidate['frame_end']:06d}",
                            "dynamic_object_motion", candidate["position"], description, evidence, None,
                            {**candidate, "vehicle_class": vehicle_class,
                             "activity_tag": verdict.get("activity_tag") or f"{label}行驶"})


def run(args):
    from . import build_vehicle_motion_events as legacy

    start = time.monotonic()
    transform = read_transform(args.session_id, args.align_json, args.ledger)
    timestamps, poses, intrinsics, width, height = read_dataset(args.dataset, transform)
    frame_start = getattr(args, "frame_start", 0)
    frame_end = getattr(args, "frame_end_exclusive", len(poses))
    bounded = frame_start != 0 or frame_end != len(poses)
    legacy.VLM_URL = args.vlm_url
    candidate_path = args.output / "vehicle-candidates.json"
    if args.reuse_scan:
        scan = read_json(candidate_path)
        if (scan["session_id"] != args.session_id or scan["T_master_from_session"] != transform.tolist()
                or (PROJECT / scan["dataset"]).resolve() != args.dataset.resolve()
                or scan.get("processed_frame_start", 0) != frame_start
                or scan.get("processed_frame_end_exclusive", len(poses)) != frame_end):
            raise ValueError("Saved vehicle scan does not match the requested session, dataset and transform")
    else:
        device = args.device or ("cuda" if legacy.torch.cuda.is_available() else "cpu")
        model_dir = str(args.grounding_dino or PROJECT / "daaam-runtime/models/grounding-dino-tiny")
        processor = legacy.AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        model = legacy.AutoModelForZeroShotObjectDetection.from_pretrained(model_dir, local_files_only=True).to(device).eval()
        candidates = legacy.scan_session(args.session_id, args.session_id, args.dataset, poses, timestamps,
                                         intrinsics, width, height, processor, model, device,
                                         frame_start=frame_start, frame_end_exclusive=frame_end)
        scan = {"session_id": args.session_id, "dataset": workspace_path(args.dataset),
                "T_master_from_session": transform.tolist(), "frame_count": frame_end - frame_start, "sampling_step_frames": 10,
                "depth_max_m": 25.0, "detector": workspace_path(Path(model_dir)),
                "scan_elapsed_s": round(time.monotonic() - start, 1), "candidates": candidates}
        if bounded:
            scan.update(processed_frame_start=frame_start, processed_frame_end_exclusive=frame_end)
        write_json(candidate_path, scan)
    events = []
    for i, candidate in enumerate(scan["candidates"], 1):
        event = review_candidate(legacy, candidate, args.dataset, args.output, i, args.session_id)
        if event is not None:
            events.append(event)
    result = {**scan, "vlm_url": args.vlm_url, "events": events,
              "unverified_count": sum(c["review_status"] == "unverified" for c in scan["candidates"]),
              "run_elapsed_s": round(time.monotonic() - start, 1)}
    write_json(args.output / "vehicle-events.json", result)
    return result
