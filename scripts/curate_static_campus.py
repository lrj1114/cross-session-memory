"""Curate whole-target thumbnails through explicit, reproducible visual review.

Automatic resolution/visibility checks and local CLIP/DAM create review candidates.
Persisted visual reviews decide admission, and can correct either model's mistakes.
When a mask clipped a real object, a reviewed bbox crops the actual source RGB;
no missing pixels are generated. Final CLIP vectors encode those exact thumbnails.
Source registry, old manifests and original images remain unchanged.
"""
import argparse
from collections import Counter
import contextlib
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from park_memory.static_entity_quality import (
    VERSION, POLICY, TARGETS, FRAGMENTS, DERIVED, basic_reasons,
    final_decision, image_metrics,
)


def save(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sheets(records, output):
    groups = {}
    for record in records:
        if record["accepted"]:
            groups.setdefault(record["visual_subtype"], []).append(record)
    files = []
    for subtype, rows in sorted(groups.items()):
        rows.sort(key=lambda row: row["quality_score"])
        for start in range(0, len(rows), 36):
            page = Image.new("RGB", (1200, 1080), "white")
            draw = ImageDraw.Draw(page)
            for index, row in enumerate(rows[start:start + 36]):
                with Image.open(row["thumbnail_path"]) as original:
                    image = original.convert("RGB")
                image.thumbnail((188, 142))
                x, y = index % 6 * 200, index // 6 * 180
                page.paste(image, (x, y))
                draw.text((x, y + 144), row["observation_id"][-8:] + " " + str(row["quality_score"]), fill="black")
                draw.text((x, y + 160), str(row["metrics"]["width"]) + "x" + str(row["metrics"]["height"]), fill="black")
            filename = output / ("accepted-" + subtype + "-" + str(start // 36 + 1) + ".jpg")
            page.save(filename, quality=93)
            files.append(str(filename))
    return files


def prepare_visual_review(observations, manifests, output):
    """Create real-RGB review candidates; no generated pixels or auto approval."""
    caption_path = output / "image-captions.json"
    prior_candidates = set(json.loads(caption_path.read_text())) if caption_path.exists() else set()
    crop_dir = output / "source-rgb-crops"
    crop_dir.mkdir(exist_ok=True)
    context_metadata = {}
    pool = []
    screened = []
    for observation in observations:
        oid = observation["id"]
        source = dict(manifests.get(oid, {}))
        crop = source.get("crop_path")
        reasons = []
        if not crop or not Path(crop).is_file():
            screened.append(dict(observation_id=oid, reasons=["missing_reliable_target_thumbnail"]))
            continue
        with Image.open(crop) as image:
            metrics = image_metrics(image)
        reasons.extend(basic_reasons(metrics, source))
        if reasons:
            screened.append(dict(observation_id=oid, reasons=reasons))
            continue
        # Preserve known frame provenance of the old unmasked context crops.
        if source.get("kind") == "existing_target_crop":
            folder = str(Path(crop).parent)
            if folder not in context_metadata:
                path = Path(folder) / "objects.json"
                context_metadata[folder] = ({row.get("crop_path"): row for row in json.loads(path.read_text())}
                                            if path.exists() else {})
            original = context_metadata[folder].get(crop)
            if original:
                source.update(source_frame=original.get("frame_index"), source_rgb=original.get("source_rgb"),
                              pixel_bbox=original.get("box"))
        if source.get("kind") == "depth_supported_saved_box_crop" and source.get("source_rgb") and source.get("pixel_bbox"):
            path = crop_dir / (oid + ".jpg")
            with Image.open(source["source_rgb"]) as original:
                image = original.convert("RGB").crop(tuple(source["pixel_bbox"]))
                image.save(path, quality=96)
                metrics = image_metrics(image)
            source.update(crop_path=str(path), kind="source_rgb_bbox_crop",
                          original_masked_crop=crop)
        if source.get("category") == "door":
            screened.append(dict(observation_id=oid, reasons=["entrance_context_handled_as_whole_facility"]))
            continue
        if source.get("category") != "barrier" and oid not in prior_candidates:
            # A missing model proposal says nothing about the image's quality.
            # It remains available for a later explicit supplemental review.
            screened.append(dict(observation_id=oid, reasons=["pending_visual_review"]))
            continue
        reasons = basic_reasons(metrics, source)
        if reasons:
            screened.append(dict(observation_id=oid, reasons=reasons))
            continue
        pool.append(dict(observation_id=oid, source_id=observation["source_id"],
                         category=source.get("category"), original_name_zh=observation.get("name_zh"),
                         thumbnail_path=source["crop_path"], source_frame=source.get("source_frame", observation.get("representative_frame")),
                         source_rgb=source.get("source_rgb"), pixel_bbox=source.get("pixel_bbox"),
                         kind=source.get("kind"), metrics=metrics, original_masked_crop=crop))
    pool.sort(key=lambda row: (row["category"], row["observation_id"]))
    for index, row in enumerate(pool):
        row["review_index"] = index + 1
    files = []
    for start in range(0, len(pool), 36):
        canvas = Image.new("RGB", (1200, 1080), "white")
        draw = ImageDraw.Draw(canvas)
        for index, row in enumerate(pool[start:start + 36]):
            with Image.open(row["thumbnail_path"]) as image:
                image = image.convert("RGB")
                image.thumbnail((188, 142))
            x, y = index % 6 * 200, index // 6 * 180
            canvas.paste(image, (x, y))
            draw.text((x, y + 144), str(row["review_index"]) + " " + row["observation_id"][-8:], fill="black")
            draw.text((x, y + 160), row["category"] + " " + str(row["metrics"]["width"]) + "x" + str(row["metrics"]["height"]), fill="black")
        path = output / ("review-candidates-" + str(start // 36 + 1).zfill(2) + ".jpg")
        canvas.save(path, quality=94)
        files.append(str(path))
    report = dict(version=VERSION, scope="Unapproved real-RGB images for explicit complete-object visual review.",
                  records=pool, screened_out=screened, contact_sheets=files,
                  counts=dict(candidates=len(pool), screened_out=len(screened)))
    save(output / "visual-review-candidates.json", report)
    print(json.dumps(report["counts"], ensure_ascii=False))


def finalize_visual_reviews(observations, manifests, output, review_files, device, supplement_review_files=None):
    candidates = json.loads((output / "visual-review-candidates.json").read_text())
    candidate_by_id = {row["observation_id"]: row for row in candidates["records"]}
    screen_by_id = {row["observation_id"]: row for row in candidates["screened_out"]}
    observation_ids = {row["id"] for row in observations}
    if len(observation_ids) != len(observations):
        raise ValueError("Source observation IDs must be unique")
    if set(candidate_by_id) - observation_ids or set(screen_by_id) - observation_ids:
        raise ValueError("Review candidate manifest contains an unknown source observation")
    reviews = {}
    review_provenance = {}
    for path in review_files:
        provenance = dict(path=str(path), sha256=sha(path), scope="base_candidate_review")
        payload = json.loads(path.read_text())
        rows = payload.get("records", []) if isinstance(payload, dict) else payload
        for review in rows:
            oid = review["observation_id"]
            if oid in reviews:
                raise ValueError("Duplicate visual review: " + oid)
            if oid not in candidate_by_id:
                raise ValueError("Reviewed record is outside the fixed candidate pool: " + oid)
            if review.get("review_index") != candidate_by_id[oid]["review_index"]:
                raise ValueError("Visual-review index does not match its source observation: " + oid)
            reviews[oid] = review
            review_provenance[oid] = provenance
    if set(reviews) != set(candidate_by_id):
        raise ValueError("Every candidate must have an explicit visual review")
    base_review_count = len(reviews)
    supplement_review_files = supplement_review_files or []
    user_negative_ids = {"obs-c46bfa80b694fda2efd19ce3", "obs-bd3796a0fcea332b2136b63b", "obs-87696764f78e8b75750fb6a6"}
    supplemental_ids = set()
    for path in supplement_review_files:
        provenance = dict(path=str(path), sha256=sha(path), scope="supplemental_source_image_review")
        payload = json.loads(path.read_text())
        rows = payload.get("records", []) if isinstance(payload, dict) else payload
        for source_review in rows:
            review = dict(source_review)
            oid = review["observation_id"]
            if oid not in observation_ids:
                raise ValueError("Supplemental review has an unknown source observation: " + oid)
            if oid in reviews:
                raise ValueError("Duplicate or conflicting supplemental visual review: " + oid)
            if not isinstance(review.get("accepted"), bool):
                raise ValueError("Supplemental review must explicitly accept or reject its target: " + oid)
            reasons = review.get("reason_codes")
            if not isinstance(reasons, list) or not reasons or not all(isinstance(reason, str) and reason.strip() for reason in reasons):
                raise ValueError("Supplemental review needs explicit visual-review reason codes: " + oid)
            if oid in user_negative_ids and review["accepted"]:
                raise ValueError("Explicit user-negative fragment cannot be restored: " + oid)
            source_rgb = review.get("source_rgb")
            bbox = review.get("thumbnail_bbox") or review.get("pixel_bbox") or review.get("bbox")
            source_crop = review.get("thumbnail_path_reviewed")
            if source_rgb and bbox:
                with Image.open(source_rgb) as original:
                    width, height = original.size
                    original.verify()
                if (not isinstance(bbox, (list, tuple)) or len(bbox) != 4
                        or not all(isinstance(value, (int, float)) and np.isfinite(value) for value in bbox)
                        or not (0 <= bbox[0] < bbox[2] <= width and 0 <= bbox[1] < bbox[3] <= height)):
                    raise ValueError("Invalid supplemental reviewed source bbox: " + oid)
                review["thumbnail_bbox"] = bbox
            elif source_crop and Path(source_crop).is_file():
                with Image.open(source_crop) as original:
                    original.verify()
            else:
                raise ValueError("Supplemental review needs an actual source RGB bbox or explicitly reviewed crop: " + oid)
            # This number is only for contact-sheet ordering, never source identity.
            review.setdefault("review_index", base_review_count + len(supplemental_ids) + 1)
            reviews[oid] = review
            review_provenance[oid] = provenance
            supplemental_ids.add(oid)
    destination = output / "reviewed-rgb-crops"
    destination.mkdir(exist_ok=True)
    records = []
    for observation in observations:
        oid = observation["id"]
        review = reviews.get(oid)
        candidate = candidate_by_id.get(oid, {})
        record = dict(observation_id=oid, source_id=observation["source_id"],
                      source_entity_id=observation["entity_id"], accepted=False,
                      thumbnail_path=None, quality_score=0, metrics={},
                      source_frame=observation.get("representative_frame"),
                      kind=manifests.get(oid, {}).get("kind"),
                      original_category=observation.get("category"),
                      original_name_zh=observation.get("name_zh"),
                      original_description=observation.get("description"),
                      visual_subtype=None, derived_category=None, derived_name_zh=None)
        original_screening_reasons = screen_by_id.get(oid, {}).get("reasons", [])
        record["original_screening_reasons"] = original_screening_reasons
        record["original_screening_reason_codes"] = original_screening_reasons
        if review:
            record["review_provenance"] = review_provenance[oid]
        if oid in supplemental_ids:
            for key in ("description_zh", "scene", "visual_instance_key",
                        "visual_instance_authority", "visual_instance_basis",
                        "co_visible_sign_bboxes", "co_visible_sign_count"):
                if key in review:
                    record[key] = review[key]
        if not review:
            reasons = original_screening_reasons or ["not_visually_admitted"]
            # Preserve the original decision in provenance, while correcting the
            # earlier misleading label for candidates never recalled by DAM.
            pending = any(reason in ("pending_visual_review", "insufficient_independent_whole_target_support") for reason in reasons)
            record["reason_codes"] = ["pending_visual_review"] if pending else reasons
            record["review_status"] = "pending_visual_review" if pending else "machine_screened_out"
        elif not review.get("accepted"):
            record.update(reason_codes=review.get("reason_codes", ["explicit_visual_review_rejected"]),
                          visual_review=review, review_status="reviewed_rejected")
        else:
            source_rgb = review.get("source_rgb") or candidate.get("source_rgb")
            bbox = review.get("thumbnail_bbox") or review.get("pixel_bbox") or candidate.get("pixel_bbox")
            path = destination / (oid + ".jpg")
            if source_rgb and bbox:
                with Image.open(source_rgb) as image:
                    width, height = image.size
                    if not (0 <= bbox[0] < bbox[2] <= width and 0 <= bbox[1] < bbox[3] <= height):
                        raise ValueError("Invalid reviewed source bbox: " + oid)
                    crop = image.convert("RGB").crop(tuple(bbox))
                kind = "explicitly_reviewed_source_rgb_bbox_crop"
            else:
                source_crop = review.get("thumbnail_path_reviewed") or candidate.get("thumbnail_path")
                if not source_crop or not Path(source_crop).is_file():
                    raise ValueError("Reviewed target has no real thumbnail: " + oid)
                with Image.open(source_crop) as image:
                    crop = image.convert("RGB")
                kind = "explicitly_reviewed_existing_target_crop"
            crop.save(path, quality=96)
            metrics = image_metrics(crop)
            source_frame = review.get("source_frame", candidate.get("source_frame"))
            if source_rgb and Path(source_rgb).stem.isdigit():
                source_frame = int(Path(source_rgb).stem)
            subtype = review.get("visual_subtype")
            if not subtype:
                raise ValueError("Accepted visual review needs an observed subtype: " + oid)
            default_type = DERIVED.get(subtype, (None, None))
            category = review.get("derived_category") or review.get("category") or default_type[0]
            name = review.get("derived_name_zh") or review.get("name_zh") or default_type[1]
            if not category or not name:
                raise ValueError("Accepted target needs a visually supported category and name: " + oid)
            quality_score = (.4 * min(1., min(metrics["width"], metrics["height"]) / 160)
                             + .35 * min(1., metrics["laplacian_variance"] / 400)
                             + .25 * min(1., metrics["contrast_std"] / 65))
            record.update(accepted=True, reason_codes=["explicit_visual_review_whole_target", *review.get("reason_codes", [])],
                          thumbnail_path=str(path), quality_score=round(quality_score, 5), metrics=metrics,
                          source_frame=source_frame,
                          source_rgb=source_rgb, thumbnail_bbox=bbox, kind=kind,
                          thumbnail_sha256=sha(path),
                          source_rgb_sha256=sha(source_rgb) if source_rgb else None,
                          visual_subtype=subtype, derived_category=category, derived_name_zh=name,
                          visual_review=review, review_status="reviewed_accepted",
                          quality_validated=True, entity_scope=review.get("entity_scope", "individual"))
            for key in ("visual_inscriptions", "visual_direction", "visual_colors"):
                if review.get(key):
                    record[key] = review[key]
        records.append(record)
    by_id = {row["observation_id"]: row for row in records}
    for oid in ["obs-8b3ee43817f7b1b4e3dbe2b5", "obs-262f3d763895312c78507645"]:
        if not by_id[oid]["accepted"] or by_id[oid]["visual_subtype"] != "cone":
            raise ValueError("Explicit user-positive whole-cone example was not correctly reviewed: " + oid)
    for oid in ["obs-c46bfa80b694fda2efd19ce3", "obs-bd3796a0fcea332b2136b63b", "obs-87696764f78e8b75750fb6a6"]:
        if by_id[oid]["accepted"]:
            raise ValueError("Explicit user-negative fragment cannot enter the valid layer: " + oid)
    accepted = [row for row in records if row["accepted"]]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from daaam.utils.embedding import CLIPHandler
    torch.set_num_threads(2)
    model = CLIPHandler(model_name="ViT-B-16", pretrained="/home/jialianzheng/daaam-runtime/models/clip-verified/ViT-B-16-state.pt", device=device)
    features = []
    for start in range(0, len(accepted), 48):
        images = []
        for record in accepted[start:start + 48]:
            with Image.open(record["thumbnail_path"]) as image:
                images.append(image.convert("RGB"))
        features.extend(model.extract_image_features(images, batch_size=48))
    vectors = np.asarray(features, dtype="float32")
    assert np.isfinite(vectors).all() and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
    feature_path = output / "accepted-features.npz"
    np.savez_compressed(feature_path, source_ids=np.array([row["source_id"] for row in accepted]),
                        observation_ids=np.array([row["observation_id"] for row in accepted]),
                        embeddings=vectors, crop_paths=np.array([row["thumbnail_path"] for row in accepted]))
    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font = ImageFont.truetype(str(font_path), 13) if font_path.exists() else ImageFont.load_default()
    ordered = sorted(accepted, key=lambda row: row["visual_review"]["review_index"])
    final_sheets = []
    for start in range(0, len(ordered), 36):
        page = Image.new("RGB", (1200, 1080), "white")
        draw = ImageDraw.Draw(page)
        for index, row in enumerate(ordered[start:start + 36]):
            with Image.open(row["thumbnail_path"]) as original:
                image = original.convert("RGB")
            image.thumbnail((188, 138))
            x, y = index % 6 * 200, index // 6 * 180
            page.paste(image, (x, y))
            draw.text((x, y + 140), str(row["visual_review"]["review_index"]) + " " + row["observation_id"][-8:], fill="black", font=font)
            draw.text((x, y + 159), row["derived_name_zh"], fill="black", font=font)
        path = output / ("accepted-final-" + str(start // 36 + 1).zfill(2) + ".jpg")
        page.save(path, quality=95)
        final_sheets.append(str(path))
    count = dict(records=len(records), accepted=len(accepted), rejected=len(records) - len(accepted),
                 machine_screened_out=sum(row["review_status"] == "machine_screened_out" for row in records),
                 pending_visual_review=sum(row["review_status"] == "pending_visual_review" for row in records),
                 original_automatically_screened=len(screen_by_id),
                 base_candidate_reviewed=base_review_count,
                 supplemental_visual_reviewed=len(supplemental_ids),
                 supplemental_accepted=sum(by_id[oid]["accepted"] for oid in supplemental_ids),
                 supplemental_restored_from_screening=sum(by_id[oid]["accepted"] and oid in screen_by_id for oid in supplemental_ids),
                 explicit_visual_reviewed=len(reviews),
                 visual_review_rejected=sum(not row.get("accepted") for row in reviews.values()),
                 explicit_visual_rejected=sum(not row.get("accepted") for row in reviews.values()),
                 accepted_by_subtype=dict(Counter(row["visual_subtype"] for row in accepted)))
    policy = dict(
        final_admission="Explicit per-image whole-target review; automatic models generate proposals only.",
        requirements=["Recognizable complete target, not a fragment or shadow",
                      "No true sensor-frame truncation or severe occlusion",
                      "Image-supported category; retain original incorrect labels in audit",
                      "Every accepted object has an actual reviewed thumbnail"],
        candidate_visibility_screen={key: value for key, value in POLICY.items()
                                     if key.startswith("min_crop") or key in
                                     ("min_contrast_std", "min_percentile_span", "min_laplacian_variance", "source_frame_border_px")},
        diagnostic_model_proposals=dict(binding_for_final_admission=False,
                                        whole_object_score=POLICY["min_whole_object_clip_score"],
                                        whole_vs_fragment_margin=POLICY["min_whole_vs_fragment_margin"]),
        real_image_correction="Reviewed source RGB bbox crops; no synthesized or filled pixels.",
        supplemental_admission="Explicit source-image review may restore a missed small complete target; automatic size and proposal gates do not override that review.",
        feature_encoding="Re-encode each final accepted thumbnail with local CLIP.",
        identity_scope="Picture eligibility does not confirm physical identity or surveyed map accuracy.")
    report = dict(version=VERSION, final_ready=True, policy=policy, records=records, counts=count,
                  review_files=[dict(path=str(path), sha256=sha(path)) for path in review_files],
                  supplement_review_files=[dict(path=str(path), sha256=sha(path)) for path in supplement_review_files],
                  review_manifest=str(output / "visual-reviews-final.json"),
                  source_crop_manifest="artifacts/online/static-campus-20261117/appearance-records.json",
                  original_source_preserved=True, human_identity_confirmed=False,
                  accepted_features=str(feature_path), accepted_features_sha256=sha(feature_path),
                  feature_provenance=dict(model="OpenCLIP ViT-B-16", dimension=int(vectors.shape[1]),
                                          weights="/home/jialianzheng/daaam-runtime/models/clip-verified/ViT-B-16-state.pt",
                                          input="Exactly the final reviewed thumbnail_path pixels, no old mask-vector reuse",
                                          normalization="L2"),
                  final_contact_sheets=final_sheets)
    ordered_review_ids = [row["observation_id"] for row in candidates["records"]] + sorted(supplemental_ids)
    save(output / "visual-reviews-final.json", dict(records=[reviews[oid] for oid in ordered_review_ids],
                                                  review_provenance=review_provenance,
                                                  reviewer_scope="Coding-assistant explicit visual curation, not surveyed physical identity."))
    old = output / "quality-decisions.json"
    if old.exists() and not (output / "quality-decisions-model-only.json").exists():
        (output / "quality-decisions-model-only.json").write_text(old.read_text())
    save(old, report)
    print(json.dumps(dict(final_ready=True, **count, accepted_features=str(feature_path), final_contact_sheets=final_sheets), ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("/home/jialianzheng/daaam-runtime/unified-safety-20261114/unified-safety-data.json"))
    parser.add_argument("--appearance", type=Path, default=Path("artifacts/online/static-campus-20261117"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/online/static-campus-cleanup-20261117"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--prepare-visual-review", action="store_true")
    parser.add_argument("--review-files", type=Path, nargs="+")
    parser.add_argument("--supplement-review-files", type=Path, nargs="+",
                        help="Additional explicit real-image reviews outside the fixed base candidate pool")
    parser.add_argument("--model-proposals", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    data = json.loads(args.data.read_text())
    observations = data["observations"]
    manifests = {row["observation_id"]: row for row in json.loads((args.appearance / "appearance-records.json").read_text())}
    if args.prepare_visual_review:
        prepare_visual_review(observations, manifests, args.output)
        return
    if args.review_files:
        finalize_visual_reviews(observations, manifests, args.output, args.review_files, args.device, args.supplement_review_files)
        return
    if args.supplement_review_files:
        parser.error("--supplement-review-files requires --review-files so the fixed base review coverage remains validated")
    if not args.model_proposals:
        parser.error("Choose --prepare-visual-review, --review-files, or --model-proposals; model output alone is not final admission")
    with np.load(args.appearance / "appearance.npz") as cache:
        ids = [str(value) for value in cache["observation_ids"]]
        vectors = cache["embeddings"].copy()
    vector_index = {oid: index for index, oid in enumerate(ids)}
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from daaam.utils.embedding import CLIPHandler
    torch.set_num_threads(2)
    clip = CLIPHandler(model_name="ViT-B-16", pretrained="/home/jialianzheng/daaam-runtime/models/clip-verified/ViT-B-16-state.pt", device=args.device)
    prompts = sum(TARGETS.values(), []) + FRAGMENTS
    text_features = clip.extract_text_features(prompts, batch_size=64)
    scores = vectors @ text_features.T
    target_indices, offset = {}, 0
    for subtype, values in TARGETS.items():
        target_indices[subtype] = list(range(offset, offset + len(values)))
        offset += len(values)
    whole_scores = np.column_stack([scores[:, indices].max(axis=1) for indices in target_indices.values()])
    fragment_scores = scores[:, offset:].max(axis=1)
    refs = [vector_index[oid] for oid in ["obs-8b3ee43817f7b1b4e3dbe2b5", "obs-262f3d763895312c78507645"]]
    reference_scores = (vectors @ vectors[refs].T).max(axis=1)
    del clip
    gc.collect()
    torch.cuda.empty_cache()
    metrics_by_id, visual_by_id = {}, {}
    candidates, decisions = [], {}
    subtypes = list(target_indices)
    for observation in observations:
        oid = observation["id"]
        manifest = manifests.get(oid, {})
        path = manifest.get("crop_path")
        if oid not in vector_index or not path or not Path(path).is_file():
            decisions[oid] = dict(observation_id=oid, accepted=False,
                                 reason_codes=["missing_reliable_target_thumbnail"], quality_score=0,
                                 thumbnail_path=None, source_frame=observation.get("representative_frame"),
                                 kind=manifest.get("kind"), metrics={}, source_crop_path=path,
                                 original_category=observation.get("category"),
                                 original_description=observation.get("description"))
            continue
        with Image.open(path) as original:
            metrics = image_metrics(original)
        index = vector_index[oid]
        top_index = int(whole_scores[index].argmax())
        visual = dict(subtype=subtypes[top_index], whole_score=float(whole_scores[index, top_index]),
                      fragment_score=float(fragment_scores[index]),
                      whole_margin=float(whole_scores[index, top_index] - fragment_scores[index]),
                      reference_similarity=float(reference_scores[index]),
                      type_scores={subtype: float(whole_scores[index, i]) for i, subtype in enumerate(subtypes)})
        metrics_by_id[oid], visual_by_id[oid] = metrics, visual
        reasons = basic_reasons(metrics, manifest)
        if visual["whole_score"] < POLICY["min_whole_object_clip_score"]:
            reasons.append("weak_whole_object_evidence")
        if visual["whole_margin"] < POLICY["min_whole_vs_fragment_margin"] and visual["reference_similarity"] < .97:
            reasons.append("fragment_or_background_more_plausible")
        if not reasons:
            candidates.append(observation)
        else:
            decision = final_decision(observation, manifest, metrics, visual, "")
            decision["reason_codes"] = sorted(set(reasons))
            decisions[oid] = decision
    save(args.output / "quality-progress.json", dict(stage="image_only_verification", total=len(observations), candidates=len(candidates)))
    captions_path = args.output / "image-captions.json"
    captions = json.loads(captions_path.read_text()) if captions_path.exists() else {}
    todo = [observation for observation in candidates if observation["id"] not in captions]
    print(json.dumps(dict(stage="candidate_screen", total=len(observations), candidates=len(candidates), to_caption=len(todo))), flush=True)
    if todo:
        from daaam.query_manager.dam.services import DAMAgentPanoptic
        model = DAMAgentPanoptic(model_path="/home/jialianzheng/DAAAM/checkpoints/dam/DAM-3B", conv_mode="v1", prompt_mode="focal_prompt")
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start:start + args.batch_size]
            images = []
            for observation in batch:
                with Image.open(manifests[observation["id"]]["crop_path"]) as image:
                    images.append(ImageOps.pad(image.convert("RGB"), (224, 224), color=(128, 128, 128)))
            pairs = [(image, [Image.new("L", image.size, 255)]) for image in images]
            with contextlib.redirect_stdout(io.StringIO()):
                answers = model.query_multi_image_multi_mask(pairs,
                    query="Identify only the actual visible object. State its physical type and visible shape. Do not infer missing objects or missing parts.",
                    batch_size=args.batch_size, temperature=0, max_new_tokens=40)
            for observation, answer in zip(batch, answers):
                oid = observation["id"]
                captions[oid] = dict(description=answer[0] if answer else "",
                                     crop_path=manifests[oid]["crop_path"], crop_sha256=sha(manifests[oid]["crop_path"]))
            save(captions_path, captions)
            save(args.output / "quality-progress.json", dict(stage="image_only_verification", processed=min(start + len(batch), len(todo)), total=len(todo)))
            print(json.dumps(dict(stage="caption", processed=min(start + len(batch), len(todo)), total=len(todo))), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    for observation in candidates:
        oid = observation["id"]
        decisions[oid] = final_decision(observation, manifests[oid], metrics_by_id[oid], visual_by_id[oid], captions.get(oid, {}).get("description", ""))
    ordered = [decisions[observation["id"]] for observation in observations]
    counts = dict(records=len(ordered), accepted=sum(record["accepted"] for record in ordered),
                  rejected=sum(not record["accepted"] for record in ordered),
                  accepted_by_subtype=dict(Counter(record.get("visual_subtype") for record in ordered if record["accepted"])),
                  reasons=dict(Counter(reason for record in ordered if not record["accepted"] for reason in record["reason_codes"])))
    report = dict(version=VERSION, final_ready=False, policy=POLICY, records=ordered, counts=counts,
                  sources=dict(data=str(args.data), data_sha256=sha(args.data),
                               crop_manifest=str(args.appearance / "appearance-records.json"),
                               crop_manifest_sha256=sha(args.appearance / "appearance-records.json"),
                               clip="OpenCLIP ViT-B-16", descriptions="local DAM-3B neutral image-only descriptions"),
                  review_sheets=sheets(ordered, args.output), elapsed_s=time.monotonic() - started,
                  limitation="Conservative image eligibility, not proof of object identity, physical condition or exhaustive scene coverage.")
    save(args.output / "quality-model-proposals.json", report)
    save(args.output / "quality-progress.json", dict(stage="complete", **counts))
    print(json.dumps(counts, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
