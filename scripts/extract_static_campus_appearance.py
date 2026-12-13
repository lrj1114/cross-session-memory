"""Build target-crop-only appearance evidence for the static campus merge layer.

This reads the original registry and RGB-D maps without changing them. Missing
original crops are reconstructed from the saved source-version 3D box and depth;
they are explicitly labelled geometric proposals, not original tracker masks.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import itertools
import json
import os
from pathlib import Path
import sqlite3
import time

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quality(image):
    arr = np.asarray(image.convert("RGB"))
    height, width = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    low, high = np.percentile(gray, [10, 90])
    metrics = dict(width=width, height=height, contrast_std=float(gray.std()),
                   percentile_span=float(high - low), dark_fraction=float((gray < 16).mean()))
    if min(width, height) < 14 or width * height < 300:
        return False, "crop_too_small", metrics
    if max(width, height) / min(width, height) > 12:
        return False, "crop_too_thin", metrics
    if gray.std() < 7 or high - low < 16 or (gray < 16).mean() > .85:
        return False, "crop_uninformative", metrics
    return True, "usable", metrics


def recover(row, box, root, poses, intrinsics, cache, destination):
    if not box:
        return None, "missing_source_box", {}
    dims = np.array(box.get("dimensions", []), dtype=float)
    center = np.array(box.get("world_P_center", []), dtype=float)
    if dims.shape != (3,) or center.shape != (3,) or not np.isfinite(dims).all() or np.any(dims <= 0) or dims.max() > 12:
        return None, "invalid_or_overlarge_source_box", {}
    quat = box.get("world_R_center") or dict(x=0, y=0, z=0, w=1)
    rotation = Rotation.from_quat([quat[k] for k in ("x", "y", "z", "w")]).as_matrix()
    corners = (np.array(list(itertools.product([-1, 1], repeat=3))) * dims / 2) @ rotation.T + center
    samples = [int(sample["frame"]) for sample in row.get("samples", []) if "frame" in sample]
    # Registry samples usually store only source frames; do not search outside its
    # saved temporal evidence in order to find a superficially convenient object.
    if not samples:
        samples = [int(row["representative_frame"])]
    candidates = sorted(set(samples[int(i)] for i in np.linspace(0, len(samples) - 1, min(12, len(samples)))))
    candidates = sorted(set(candidates + [int(row["representative_frame"])]))
    height, width = 360, 640
    best = None
    for index in candidates:
        if not 0 <= index < len(poses) or not np.isfinite(poses[index]).all():
            continue
        pose = poses[index]
        projected = (corners - pose[:3, 3]) @ pose[:3, :3]
        if projected[:, 2].min() <= .10:
            continue
        uv = projected[:, :2] / projected[:, 2, None] @ intrinsics[:2, :2].T + intrinsics[:2, 2]
        lo = np.maximum([0, 0], np.floor(uv.min(0) - 4)).astype(int)
        hi = np.minimum([width, height], np.ceil(uv.max(0) + 5)).astype(int)
        x0, y0 = lo
        x1, y1 = hi
        if x1 - x0 < 14 or y1 - y0 < 14:
            continue
        if index not in cache:
            depth_path = root / "depth" / f"{index:06d}.npy"
            if not depth_path.is_file():
                continue
            cache[index] = np.load(depth_path)
            if len(cache) > 160:
                cache.popitem(last=False)
        full_depth = cache[index]
        if full_depth.shape != (height, width):
            continue
        depth = full_depth[y0:y1, x0:x1]
        vv, uu = np.mgrid[y0:y1, x0:x1]
        points = np.stack(((uu - intrinsics[0, 2]) * depth / intrinsics[0, 0],
                           (vv - intrinsics[1, 2]) * depth / intrinsics[1, 1], depth), axis=-1)
        local = (points @ pose[:3, :3].T + pose[:3, 3] - center) @ rotation
        mask = (np.abs(local) <= dims / 2 + .04).all(2) & (depth > .25) & (depth < 12)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"), 8)
        if count <= 1:
            continue
        component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = int(stats[component, cv2.CC_STAT_AREA])
        if area < 100:
            continue
        mask = labels == component
        yy, xx = np.where(mask)
        bounds = [int(x0 + xx.min()), int(y0 + yy.min()),
                  int(x0 + xx.max() + 1), int(y0 + yy.max() + 1)]
        a, b, c, d = bounds
        if min(c - a, d - b) < 14 or (c - a) * (d - b) > width * height * .72:
            continue
        compact_mask = mask[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
        fill = float(compact_mask.mean())
        if fill < .12:
            continue
        rgb_path = root / "rgb" / f"{index:06d}.png"
        if not rgb_path.is_file():
            continue
        with Image.open(rgb_path) as full:
            crop = np.asarray(full.convert("RGB"))[b:d, a:c].copy()
        ok, reason, metrics = quality(Image.fromarray(crop))
        if not ok:
            continue
        # Reject black/empty RGB even if setting its background to grey would
        # artificially create a high-contrast mask boundary.
        foreground = crop[compact_mask]
        if foreground.mean() < 14 or foreground.std() < 5:
            continue
        score = area * (.7 if a == 0 or b == 0 or c == width or d == height else 1)
        if best is None or score > best[0]:
            crop[~compact_mask] = 128
            best = (score, Image.fromarray(crop), dict(
                kind="depth_supported_saved_box_crop", source_rgb=str(rgb_path),
                source_frame=index, source_graph=row.get("source_graph"),
                pixel_bbox=bounds, mask_pixels=area, mask_fill=fill,
                source_box=box, quality=metrics,
                limitation="Recovered source-version 3D-box/depth crop, not original segmentation or verified identity."))
    if best is None:
        return None, "no_quality_depth_supported_view", {}
    _, image, evidence = best
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, quality=94)
    evidence["crop_path"] = str(destination)
    return destination, "usable", evidence


def process_session(task):
    session, subset, output, cached = task
    cv2.setNumThreads(1)
    if all(row["id"] in cached and (cached[row["id"]].get("status") != "usable"
           or Path(cached[row["id"]]["crop_path"]).is_file()) for row in subset):
        return session, [cached[row["id"]] for row in subset]
    root = Path(subset[0]["rgb_path"]).parent.parent
    source_graph = Path(subset[0]["source_graph"])
    needed_ids = {str(row["native_object_id"]) for row in subset}
    graph = json.loads(source_graph.read_text())
    boxes = {str(node["id"]): node.get("attributes", {}).get("bounding_box")
             for node in graph["nodes"] if str(node["id"]) in needed_ids}
    del graph
    intrinsics = np.array(json.loads((root / "camera_info.json").read_text())["intrinsics"])
    poses = np.loadtxt(root / "pose/poses.txt").reshape(-1, 4, 4)
    cache = OrderedDict()
    records = []
    for row in subset:
        previous = cached.get(row["id"])
        if previous and (previous.get("status") != "usable" or Path(previous["crop_path"]).is_file()):
            records.append(previous)
            continue
        record = dict(observation_id=row["id"], source_id=row["source_id"],
                      session_id=session, category=row["category"])
        crop = row.get("crop_path")
        if crop and Path(crop).is_file():
            with Image.open(crop) as im:
                ok, reason, metrics = quality(im)
            if ok:
                record.update(status="usable", kind="existing_target_crop", crop_path=crop,
                              quality=metrics, source_graph=str(source_graph))
                records.append(record)
                continue
        dest = output / "crops" / (row["id"] + ".jpg")
        path, reason, evidence = recover(row, boxes.get(str(row["native_object_id"])),
                                         root, poses, intrinsics, cache, dest)
        record.update(status=reason, **evidence)
        records.append(record)
    return session, records


def audit_background(records, features, source_rows, model, output):
    """Flag obvious wrong-subject crops; retain all raw evidence and scores."""
    targets = {
        "cone": ["A photo of a traffic cone or striped road bollard.",
                 "A photo of the base of a traffic cone."],
        "barrier": ["A photo of a fence or a road barricade."],
        "door": ["A photo of a building entrance or door."],
        "fire_equipment": ["A photo of a fire extinguisher or fire hydrant."],
        "vehicle": ["A photo of a car, bicycle, motorcycle, or truck."],
        "person": ["A photo of a person."],
        "sign": ["A photo of a signboard or traffic sign."],
        "lighting": ["A photo of a street lamp or lighting fixture."],
        "security_camera": ["A photo of a security camera."],
    }
    backgrounds = ["A photo of bare pavement or asphalt without an object.",
                   "A photo of grass, leaves, or a bush.",
                   "A photo of shadows on the road.", "A photo of blank sky.",
                   "A photo of an unrecognizable dark patch.",
                   "A photo of a concrete curb or floor."]
    alternatives = {
        "door": ["A photo of a car.", "A photo of a vehicle.",
                 "A photo of a car door, not a building door."],
        "security_camera": ["A photo of a building canopy.", "A photo of an awning.",
                            "A photo of the underside of a roof."],
    }
    prompts = sum(targets.values(), []) + backgrounds + sum(alternatives.values(), [])
    texts = model.extract_text_features(prompts, batch_size=64)
    indices, offset = {}, 0
    for category, values in targets.items():
        indices[category] = list(range(offset, offset + len(values)))
        offset += len(values)
    background_end = offset + len(backgrounds)
    alternate_indices, alternate_offset = {}, background_end
    for category, values in alternatives.items():
        alternate_indices[category] = list(range(alternate_offset, alternate_offset + len(values)))
        alternate_offset += len(values)
    scores = features @ texts.T
    rejected = []
    keep = []
    for index, record in enumerate(records):
        row = source_rows[record["observation_id"]]
        category = ("cone" if row["category"] == "barrier" and
                    "traffic cone" in row.get("description", "").lower() else row["category"])
        target_score = float(scores[index, indices[category]].max())
        background_index = offset + int(scores[index, offset:background_end].argmax())
        background_score = float(scores[index, background_index])
        alternate = alternate_indices.get(category)
        alternate_index = (alternate[int(scores[index, alternate].argmax())] if alternate else None)
        alternate_score = float(scores[index, alternate_index]) if alternate_index is not None else None
        veto_index, veto_score = background_index, background_score
        veto_kind = "background"
        if alternate_score is not None and alternate_score > veto_score:
            veto_index, veto_score, veto_kind = alternate_index, alternate_score, "wrong_category"
        veto = veto_score > target_score + .035 and veto_score > .20
        keep.append(not veto)
        if veto:
            rejected.append(dict(observation_id=record["observation_id"], source_id=record["source_id"],
                                 category=category, target_score=target_score,
                                 background_score=background_score, background_prompt=prompts[background_index],
                                 alternative_score=alternate_score,
                                 alternative_prompt=prompts[alternate_index] if alternate_index is not None else None,
                                 veto_kind=veto_kind, veto_score=veto_score, veto_prompt=prompts[veto_index],
                                 crop_path=record["crop_path"], kind=record["kind"]))
    rejected.sort(key=lambda row: row["veto_score"] - row["target_score"], reverse=True)
    report = dict(records=len(records), flagged=len(rejected),
                  by_category=dict(Counter(row["category"] for row in rejected)),
                  target_prompts=targets, background_prompts=backgrounds,
                  competing_category_prompts=alternatives,
                  by_veto_kind=dict(Counter(row["veto_kind"] for row in rejected)),
                  rule=dict(background_over_target_margin=.035, minimum_background_score=.20),
                  scope="CLIP background or narrowly specified competing-class veto; not calibrated semantic accuracy or identity labels",
                  flagged_records=rejected)
    (output / "appearance-background-audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return np.array(keep, dtype=bool), report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, default=Path("/home/jialianzheng/daaam-runtime"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/online/static-campus-20261117"))
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    source = args.runtime / "unified-safety-20261114/unified-safety-data.json"
    data = json.loads(source.read_text())
    selected = {row["id"] for row in data["observations"]}
    dbpath = Path(data["meta"]["source_registry"])
    with sqlite3.connect(dbpath.as_uri() + "?mode=ro", uri=True) as db:
        rows = [json.loads(record[0]) for record in db.execute("select payload from observations")]
    rows = [row for row in rows if row["id"] in selected]
    if args.limit:
        rows = rows[:args.limit]
    by_session = defaultdict(list)
    for row in rows:
        by_session[row["session_id"]].append(row)
    records = []
    manifest = args.output / "appearance-records.json"
    if manifest.exists():
        cached = {record["observation_id"]: record for record in json.loads(manifest.read_text())}
    else:
        cached = {}
    tasks = [(session, subset, args.output,
              {row["id"]: cached[row["id"]] for row in subset if row["id"] in cached})
             for session, subset in sorted(by_session.items())]
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        jobs = [pool.submit(process_session, task) for task in tasks]
        for job in as_completed(jobs):
            session, subset_records = job.result()
            records.extend(subset_records)
            records.sort(key=lambda record: (record["session_id"], record["observation_id"]))
            temporary = manifest.with_suffix(".tmp")
            temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2))
            temporary.replace(manifest)
            print(json.dumps(dict(session=session, processed=len(records), total=len(rows),
                                  status=dict(Counter(record["status"] for record in records)))), flush=True)
    usable = [record for record in records if record["status"] == "usable"]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from daaam.utils.embedding import CLIPHandler
    torch.set_num_threads(2)
    weight = args.runtime / "models/clip-verified/ViT-B-16-state.pt"
    model = CLIPHandler(model_name="ViT-B-16", pretrained=str(weight), device=args.device)
    embeddings = []
    for start in range(0, len(usable), 48):
        images = []
        for record in usable[start:start + 48]:
            with Image.open(record["crop_path"]) as im:
                images.append(im.convert("RGB"))
        embeddings.extend(model.extract_image_features(images, batch_size=48))
        print("encoded", min(start + 48, len(usable)), "/", len(usable), flush=True)
    features = np.array(embeddings, dtype="float32")
    assert np.isfinite(features).all() and np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-4)
    arrays = dict(source_ids=np.array([record["source_id"] for record in usable]),
                  observation_ids=np.array([record["observation_id"] for record in usable]),
                  embeddings=features, clip_image=features,
                  crop_paths=np.array([record["crop_path"] for record in usable]))
    np.savez_compressed(args.output / "appearance.npz", **arrays)
    keep, background_report = audit_background(usable, features,
                                               {row["id"]: row for row in rows}, model, args.output)
    np.savez_compressed(args.output / "appearance-filtered.npz", **{key: value[keep] for key, value in arrays.items()})
    report = dict(total_records=len(rows), appearance_records=len(usable),
                  background_filtered_records=int(keep.sum()),
                  background_flagged_records=background_report["flagged"],
                  reasons=dict(Counter(record["status"] for record in records)),
                  kinds=dict(Counter(record.get("kind", "none") for record in records)),
                  by_category=dict(Counter(record["category"] for record in usable)),
                  source_data=str(source), source_data_sha256=digest(source),
                  source_registry=str(dbpath), clip_model="OpenCLIP ViT-B-16",
                  weights=str(weight), weights_sha256=digest(weight),
                  full_frames_used_as_features=0, elapsed_s=time.monotonic() - started,
                  limitations=["Geometric crops are source-box/depth proposals and can contain wrong pixels.",
                               "Visual similarity is evidence for automatic association, not identity probability.",
                               "Records without informative target crops have no fabricated image embedding."])
    (args.output / "appearance-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
