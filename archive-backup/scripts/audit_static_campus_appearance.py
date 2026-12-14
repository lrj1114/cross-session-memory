"""Reproduce background and narrow competing-class rejection for a crop cache.

The original appearance NPZ and crop manifest stay unchanged. Rejected records
remain in source memory; only their appearance descriptors are excluded from the
derived appearance-filtered.npz used for automatic entity association.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from extract_static_campus_appearance import audit_background, digest


def apply_manual_reviews(records, keep, reviews):
    """Apply explicit crop-usability exclusions without changing source records."""
    keep = keep.copy()
    applied = {}
    for review in reviews.get("records", []):
        if review.get("usable_for_identity") is not False:
            continue
        source_id, observation_id = review.get("source_id"), review.get("observation_id")
        if not (source_id or observation_id) or not review.get("reason"):
            raise ValueError("An explicit exclusion needs a source/observation ID and a reason")
        matches = [index for index, record in enumerate(records)
                   if (not source_id or record["source_id"] == source_id)
                   and (not observation_id or record["observation_id"] == observation_id)]
        if len(matches) != 1:
            raise ValueError("Manual crop review must identify exactly one input record: " +
                             str(observation_id or source_id))
        index = matches[0]
        if records[index]["observation_id"] in applied:
            raise ValueError("Repeated manual crop review: " + records[index]["observation_id"])
        applied[records[index]["observation_id"]] = dict(
            review, newly_rejected=bool(keep[index]))
        keep[index] = False
    return keep, list(applied.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path,
                        default=Path("artifacts/online/static-campus-20261117/appearance.npz"))
    parser.add_argument("--data", type=Path,
                        default=Path("/home/jialianzheng/daaam-runtime/unified-safety-20261114/unified-safety-data.json"))
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--review-file", type=Path,
                        help="Optional JSON records of explicit usable_for_identity:false crop reviews")
    args = parser.parse_args()
    output = args.input.parent
    with np.load(args.input) as cache:
        arrays = {key: cache[key] for key in cache.files}
    data = json.loads(args.data.read_text())
    observations = {row["id"]: row for row in data["observations"]}
    manifest = json.loads((output / "appearance-records.json").read_text())
    by_id = {row["observation_id"]: row for row in manifest}
    records = [by_id[str(oid)] for oid in arrays["observation_ids"]]
    source_rows = {record["observation_id"]: dict(
        observations[record["observation_id"]], category=record["category"])
        for record in records}
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from daaam.utils.embedding import CLIPHandler
    torch.set_num_threads(2)
    weights = Path("/home/jialianzheng/daaam-runtime/models/clip-verified/ViT-B-16-state.pt")
    model = CLIPHandler(model_name="ViT-B-16", pretrained=str(weights), device=args.device)
    keep, audit = audit_background(records, arrays["embeddings"], source_rows, model, output)
    automatic_rejected = int((~keep).sum())
    manual_reviews = []
    if args.review_file:
        keep, manual_reviews = apply_manual_reviews(
            records, keep, json.loads(args.review_file.read_text()))
    destination = output / "appearance-filtered.npz"
    temporary = destination.with_name("appearance-filtered.tmp.npz")
    np.savez_compressed(temporary, **{key: value[keep] for key, value in arrays.items()})
    temporary.replace(destination)
    report = dict(input=str(args.input), input_sha256=digest(args.input),
                  output=str(destination), output_sha256=digest(destination),
                  input_records=len(records), rejected_records=int((~keep).sum()),
                  automatic_rejected=automatic_rejected,
                  manual_rejected=sum(review["newly_rejected"] for review in manual_reviews),
                  manual_reviews=manual_reviews,
                  review_file=str(args.review_file) if args.review_file else None,
                  review_file_sha256=digest(args.review_file) if args.review_file else None,
                  usable_records=int(keep.sum()), rejected_by_category=audit["by_category"],
                  rejected_by_veto_kind=audit["by_veto_kind"],
                  model="OpenCLIP ViT-B-16", weights=str(weights), weights_sha256=digest(weights),
                  audit_file=str(output / "appearance-background-audit.json"),
                  original_npz_unchanged=True, original_manifest_unchanged=True,
                  scope="Exclude background and narrowly specified wrong-subject appearance evidence; preserve original source observations.")
    (output / "appearance-filtered-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
