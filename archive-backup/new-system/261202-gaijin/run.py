#!/usr/bin/env python3
"""Offline DAAAM event-memory entry point. Run from any working directory."""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from event_memory import EventMemoryService, SAFETY_EVENTS
from inspection import InspectionPolicy, run_inspection
from publication import canonical, digest, publish, verify_release
from recording import PHASE1_DATASET, PHASE2_DATASET, PHASE2_ID, RGBDRecording, localize_recording, prepare_segment, write_json

PHASE1_ID = "20260813_152548"
COORDINATE_FRAME = f"map:{PHASE1_ID}"
DEFAULT_BANK = ROOT / "artifacts/online/causal-localization-dense10/landmarks.sqlite3"
DEFAULT_WEIGHTS = Path("/home/jialianzheng/daaam-runtime/models/lightglue")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rule_from(path):
    if path is None:
        return InspectionPolicy()
    bundle = read_json(path)
    return InspectionPolicy(**bundle.get("policy", bundle))


def published_rule_from(path, inherited, available):
    if path is None:
        return InspectionPolicy(**inherited)
    bundle = read_json(path)
    signature = bundle.pop("policy_release_id", None)
    if bundle.get("kind") != "policy_release" or digest(bundle) != signature:
        raise ValueError("inspection requires a rule artifact accepted by evaluate-policy")
    if inherited not in (bundle.get("previous_policy"), bundle["policy"]):
        raise ValueError("approved policy is for a different active rule version")
    evaluated_through = bundle.get("evaluated_through")
    if (not isinstance(evaluated_through, (int, float)) or not math.isfinite(evaluated_through)
            or evaluated_through > available):
        raise ValueError("approved policy was evaluated after the inspection time")
    return InspectionPolicy(**bundle["policy"])


def make_baseline(args):
    from baseline import import_baseline

    spec = {
        "legacy": args.legacy, "recording_id": args.recording_id,
        "zones": read_json(args.zones) if args.zones else None,
        "anchors": read_json(args.anchors) if args.anchors else None,
        "include_background_objects": bool(getattr(args, "include_background_objects", False)),
    }
    paths = {key: getattr(args, key) for key in ("map_root", "dataset_root") if getattr(args, key) is not None}
    reviewer = None
    if args.vlm_endpoint:
        from object_quality import BilingualVLMReviewer
        reviewer = BilingualVLMReviewer(args.vlm_endpoint, args.vlm_model, log_path=args.vlm_log)
    spec["vlm_model"] = args.vlm_model if reviewer else None

    def writer(service, parent):
        options = {key: value for key, value in spec.items() if key != "vlm_model"}
        outcome = import_baseline(service, **paths, **options, mobility_classifier=reviewer)
        return {**outcome, "as_of": outcome["recording_end"], "stage": "baseline"}

    return publish(args.output, writer, recording_id=args.recording_id, evidence_root=args.evidence_root,
                   rule=asdict(InspectionPolicy()), input_sha256=digest(spec))


def run_update(args):
    data = read_json(args.segments)
    segments = data if isinstance(data, list) else data.get("segments", [data])
    if not isinstance(segments, list) or not segments:
        raise ValueError("at least one replay segment required")
    parent_rule = verify_release(args.parent)["rule"]
    policy = published_rule_from(args.policy, parent_rule, min(item["available"] for item in segments))
    recording_ids = {item.get("recording_id") for item in segments}
    if len(recording_ids) != 1 or None in recording_ids:
        raise ValueError("all segments must share one explicit recording_id")
    recording_id = recording_ids.pop()
    if len({item["id"] for item in segments}) != len(segments):
        raise ValueError("duplicate segment ID")

    def writer(service, parent):
        past = parent["as_of"]
        audits = []
        registration_versions = set()
        for segment in segments:
            if segment["available"] <= past or segment["map_id"] != parent["map_id"]:
                raise ValueError("segment availability or frozen map differs from the parent")
            audit = run_inspection(service, segment, policy)
            _pin_safety_evidence(service, audit, policy.version, segment["available"])
            audits.append(audit)
            registration_versions.add(segment.get("localization_version", "supplied-in-segment"))
            past = segment["available"]
        return {"as_of": past, "map_id": parent["map_id"], "coordinate_frame": parent["coordinate_frame"],
                "registration_version": sorted(registration_versions), "segments": audits, "stage": "inspection"}

    return publish(args.output, writer, recording_id=recording_id, evidence_root=args.evidence_root,
                   rule=asdict(policy), input_sha256=digest(segments), parent=args.parent)


def _pin_safety_evidence(service, audit, rule_version, available):
    source_ids = set()
    for episode_id in audit["event_ids"]:
        episode = service.layers.get(episode_id)
        conflict = (episode.get("conflict_resolution") or {}).get("decision")
        if (episode["episode_kind"] == "alignment_hold" or episode["status"] == "conflicting"
                or conflict in {"coexist", "await_observation"}
                or episode.get("lifecycle") == "open" and episode["event_type"] in SAFETY_EVENTS):
            source_ids.update(episode["source_ids"])
    for source_id in sorted(source_ids):
        source = service.layers.get(source_id)
        if source.get("evidence_type") in {"rgb", "depth"}:
            service.manage_retention(source_id, "full_rgbd", "protected_inspection_evidence", rule_version,
                                     available=available)


def run_review(args):
    operations = read_json(args.operations)
    if not isinstance(operations, list) or not operations:
        raise ValueError("review operations must be a nonempty JSON array")
    policy = verify_release(args.parent)["rule"]

    def writer(service, parent):
        past = parent["as_of"]
        decisions = []
        for operation in operations:
            fields = dict(operation)
            kind = fields.pop("operation")
            if kind == "conflict":
                at = fields["episode_record"]["available"]
            elif kind in {"source", "retention", "feedback"}:
                if kind == "source":
                    fields["subject"] = fields.get("subject", args.recording_id)
                at = fields["available"]
            else:
                raise ValueError(f"unknown review operation {kind}")
            if at < past or at <= parent["as_of"]:
                raise ValueError("review operations must advance the parent's as-of horizon")
            if kind == "source":
                record = service.write_observation(fields)
            elif kind == "retention":
                record = service.manage_retention(**fields)
            elif kind == "feedback":
                record = service.report_feedback(**fields)
            else:
                record = service.manage_conflict(**fields)
            if isinstance(record, (tuple, list)):
                record = record[0]
            decisions.append(record["id"])
            past = at
        return {"as_of": past, "map_id": parent["map_id"], "coordinate_frame": parent["coordinate_frame"],
                "registration_version": parent["registration_version"], "stage": "review", "decisions": decisions}

    return publish(args.output, writer, recording_id=args.recording_id, evidence_root=args.evidence_root,
                   rule=policy, input_sha256=digest(operations), parent=args.parent)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)

    base = commands.add_parser("baseline", help="import the earlier frozen DAAAM map and evidence")
    base.add_argument("output", type=Path)
    base.add_argument("--map-root", type=Path)
    base.add_argument("--dataset-root", type=Path)
    base.add_argument("--legacy", action="store_true")
    base.add_argument("--recording-id", default=PHASE1_ID)
    base.add_argument("--zones", type=Path, help="reviewed versioned passage zones JSON")
    base.add_argument("--anchors", type=Path, help="reviewed frozen structural anchors JSON")
    base.add_argument("--vlm-endpoint", help="explicit local OpenAI-compatible model endpoint")
    base.add_argument("--vlm-model")
    base.add_argument("--vlm-log", type=Path, help="optional JSONL log of VLM review outputs")
    base.add_argument("--include-background-objects", action="store_true",
                      help="promote all described (2,2) background objects into Live entities (for GDINO+SAM2 maps)")
    base.add_argument("--evidence-root", default=ROOT, type=Path)

    native = commands.add_parser("quality-config", help="write a Hydra config that preserves native object candidates")
    native.add_argument("original", type=Path)
    native.add_argument("output", type=Path)

    loc = commands.add_parser("localize", help="run raw DROID + SuperPoint/LightGlue/PnP")
    loc.add_argument("output", type=Path)
    loc.add_argument("--dataset", default=PHASE2_DATASET, type=Path)
    loc.add_argument("--recording-id", default=PHASE2_ID)
    loc.add_argument("--reference-dataset", default=PHASE1_DATASET, type=Path)
    loc.add_argument("--reference-recording-id", default=PHASE1_ID)
    loc.add_argument("--coordinate-frame", default=COORDINATE_FRAME)
    loc.add_argument("--landmarks", default=DEFAULT_BANK, type=Path)
    loc.add_argument("--weights", default=DEFAULT_WEIGHTS, type=Path)
    loc.add_argument("--device", default="cuda:0")
    loc.add_argument("--odometry", default="droid", choices=("droid", "lk"))
    loc.add_argument("--start", default=0, type=int)
    loc.add_argument("--stop", type=int)

    prepare = commands.add_parser("prepare", help="bind RGB-D, accepted poses and review annotations into a replay segment")
    prepare.add_argument("parent", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--dataset", default=PHASE2_DATASET, type=Path)
    prepare.add_argument("--recording-id", default=PHASE2_ID)
    prepare.add_argument("--segment-id")
    prepare.add_argument("--localization", type=Path)
    prepare.add_argument("--annotations", type=Path)
    prepare.add_argument("--detector-weights", "--yolo-world-weights", dest="detector_weights", type=Path)
    prepare.add_argument("--sam2-weights", type=Path)
    prepare.add_argument("--device")
    prepare.add_argument("--vlm-endpoint")
    prepare.add_argument("--vlm-model")
    prepare.add_argument("--evidence-root", default=ROOT, type=Path)
    prepare.add_argument("--start", default=0, type=int)
    prepare.add_argument("--stop", type=int)
    prepare.add_argument("--step", default=1, type=int)

    scene = commands.add_parser("propose-scenes", help="add VLM proposals for visible objects to a replay input")
    scene.add_argument("parent", type=Path)
    scene.add_argument("segment", type=Path)
    scene.add_argument("output", type=Path)
    scene.add_argument("--endpoint", required=True, help="local OpenAI-compatible multimodal endpoint")
    scene.add_argument("--model", required=True)
    scene.add_argument("--max-frames", default=8, type=int)
    scene.add_argument("--policy", type=Path)
    scene.add_argument("--evidence-root", default=ROOT, type=Path)

    inspect = commands.add_parser("inspect", help="apply checked replay segments and publish a cumulative release")
    inspect.add_argument("parent", type=Path)
    inspect.add_argument("segments", type=Path)
    inspect.add_argument("output", type=Path)
    inspect.add_argument("--policy", type=Path)
    inspect.add_argument("--evidence-root", default=ROOT, type=Path)

    verify = commands.add_parser("verify", help="check the manifest, evidence edges, revisions and file hashes")
    verify.add_argument("release", type=Path)
    verify.add_argument("--evidence-root", default=ROOT, type=Path)
    verify.add_argument("--without-evidence", action="store_true")

    query = commands.add_parser("query", help="read an as-of Live, Delta or Meta view")
    query.add_argument("release", type=Path)
    query.add_argument("mode", choices=("live", "delta", "meta"))
    query.add_argument("--as-of", type=float)
    query.add_argument("--subject")
    query.add_argument("--limit", default=50, type=int)
    evidence = commands.add_parser("evidence", help="verify relative evidence locators, sizes and SHA-256")
    evidence.add_argument("release", type=Path)
    evidence.add_argument("source_id")
    evidence.add_argument("--as-of", type=float)
    evidence.add_argument("--budget", type=int)
    evidence.add_argument("--evidence-root", default=ROOT, type=Path)

    review = commands.add_parser("review", help="publish explicit source, feedback, retention or conflict revisions")
    review.add_argument("parent", type=Path)
    review.add_argument("operations", type=Path)
    review.add_argument("output", type=Path)
    review.add_argument("--recording-id", required=True)
    review.add_argument("--evidence-root", default=ROOT, type=Path)

    suggest = commands.add_parser("suggest-policy", help="generate a local alternative from reviewed feedback")
    suggest.add_argument("release", type=Path)
    suggest.add_argument("output", type=Path)
    suggest.add_argument("--version", required=True)

    evaluate = commands.add_parser("evaluate-policy", help="compare two policy versions by independent held-out replay")
    evaluate.add_argument("dataset", type=Path)
    evaluate.add_argument("current", type=Path)
    evaluate.add_argument("candidate", type=Path)
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("--evidence-root", default=ROOT, type=Path)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.command == "baseline":
        if bool(args.vlm_endpoint) != bool(args.vlm_model):
            p.error("--vlm-endpoint and --vlm-model must be set together")
        result = make_baseline(args)
    elif args.command == "quality-config":
        import yaml

        from object_quality import preserve_native_object_candidates

        content = yaml.safe_load(args.original.read_text(encoding="utf-8"))
        copied = preserve_native_object_candidates(content)
        with args.output.open("x", encoding="utf-8") as handle:
            yaml.safe_dump(copied, handle, sort_keys=False, allow_unicode=True)
        result = {"config": str(args.output)}
    elif args.command == "localize":
        result = localize_recording(
            RGBDRecording(args.dataset, args.recording_id), args.output, landmarks=args.landmarks, weights=args.weights,
            reference_recording_id=args.reference_recording_id, reference_dataset=args.reference_dataset,
            bank_coordinate_frame=args.coordinate_frame, device=args.device, odometry=args.odometry,
            start=args.start, stop=args.stop,
        )["status_counts"]
    elif args.command == "prepare":
        parent = verify_release(args.parent)
        if bool(args.detector_weights) != bool(args.sam2_weights):
            p.error("--detector-weights and --sam2-weights must be set together")
        if bool(args.vlm_endpoint) != bool(args.vlm_model):
            p.error("--vlm-endpoint and --vlm-model must be set together")
        detector = reviewer = None
        if args.detector_weights:
            from object_quality import BilingualVLMReviewer, OpenVocabularySAM2

            detector = OpenVocabularySAM2(args.detector_weights, args.sam2_weights, device=args.device)
            if args.vlm_endpoint:
                reviewer = BilingualVLMReviewer(args.vlm_endpoint, args.vlm_model)
        segment = prepare_segment(
            RGBDRecording(args.dataset, args.recording_id),
            map_id=parent["map_id"], coordinate_frame=parent["coordinate_frame"], evidence_root=args.evidence_root,
            start=args.start, stop=args.stop, step=args.step, segment_id=args.segment_id,
            localization_path=args.localization, annotations_path=args.annotations,
            detector=detector, mobility_reviewer=reviewer,
        )
        write_json(args.output, segment)
        result = {"segment": segment["id"], "frames_with_pose": len(segment["frames"]), "sources": len(segment["source_records"])}
    elif args.command == "propose-scenes":
        from scene_proposals import propose_scenes

        parent = verify_release(args.parent)
        segment = read_json(args.segment)
        with closing(EventMemoryService(args.parent / "memory.sqlite3", evidence_root=args.evidence_root,
                                        read_only=True)) as service:
            segment = propose_scenes(service, segment, endpoint=args.endpoint, model=args.model,
                                     policy=published_rule_from(args.policy, parent["rule"], segment["available"]),
                                     max_frames=args.max_frames)
        write_json(args.output, segment)
        result = {"segment": segment["id"], "proposals": len(segment["proposals"])}
    elif args.command == "inspect":
        result = run_update(args)
    elif args.command == "review":
        result = run_review(args)
    elif args.command == "verify":
        result = verify_release(args.release, evidence_root=None if args.without_evidence else args.evidence_root)
    elif args.command == "evaluate-policy":
        from policy_replay import evaluate

        proposal = read_json(args.candidate)
        result = evaluate(args.dataset, rule_from(args.current), rule_from(args.candidate), args.output,
                          evidence_root=args.evidence_root,
                          proposal=proposal if proposal.get("kind") == "policy_proposal" else None)
    elif args.command == "suggest-policy":
        from policy_replay import propose

        manifest = verify_release(args.release)
        with closing(EventMemoryService(args.release / "memory.sqlite3", read_only=True)) as service:
            result = propose(service, InspectionPolicy(**manifest["rule"]), as_of=manifest["as_of"], version=args.version)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(canonical(result) + "\n")
    else:
        manifest = verify_release(args.release)
        with closing(EventMemoryService(args.release / "memory.sqlite3",
                                        evidence_root=getattr(args, "evidence_root", ROOT), read_only=True)) as service:
            cutoff = manifest["as_of"] if args.as_of is None else args.as_of
            if args.command == "query":
                result = service.read_memory(mode=args.mode, as_of=cutoff, subject=args.subject, limit=args.limit)
            else:
                result = service.read_evidence(args.source_id, args.budget, as_of=cutoff)
    print(canonical(result))


if __name__ == "__main__":
    main()
