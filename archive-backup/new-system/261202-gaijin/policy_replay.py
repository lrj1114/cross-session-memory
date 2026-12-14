"""Feedback-driven local rule proposals and independent causal replay."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sqlite3
import tempfile

from event_memory import EventMemoryService
from inspection import run_inspection
from publication import digest, verify_database, verify_release
from recording import hash_file, write_json


# A feedback type selects a small, predetermined neighborhood. The replay
# suite is read only by evaluate(), after the candidate is already specified.
NEIGHBORS = {
    "false_reidentification": ("min_match_score", 0.03),
    "missed_reidentification": ("min_match_score", -0.03),
    "false_movement": ("min_move_m", 0.10),
    "missed_movement": ("min_move_m", -0.10),
    "false_alignment_accept": ("tau_align_m", -0.05),
    "false_alignment_hold": ("tau_align_m", 0.05),
}


def propose(service, current, *, as_of, version):
    if not isinstance(as_of, (int, float)) or not math.isfinite(as_of) or version == current.version:
        raise ValueError("proposal requires a finite training cutoff and new rule version")
    traces = [row for row in service.layers.records("feedback", as_of=as_of) if row["outcome"] in NEIGHBORS]
    if not traces:
        raise ValueError("no matching reviewed feedback")
    counts = Counter(row["outcome"] for row in traces)
    outcome = min(counts, key=lambda key: (-counts[key], key))
    field, step = NEIGHBORS[outcome]
    candidate = replace(current, version=version, **{field: round(getattr(current, field) + step, 8)})
    return {
        "kind": "policy_proposal", "policy": asdict(candidate), "parent_version": current.version,
        "training_cutoff": as_of, "feedback_ids": [row["id"] for row in traces],
        "adjustment": {"field": field, "step": step, "outcome": outcome},
    }


def _key(event):
    return (event["event_type"], tuple(sorted(event.get("participants", []))),
            (event.get("spatial") or {}).get("zone_id"), event.get("lifecycle", "closed"))


def _source_refs(document):
    if isinstance(document, dict):
        for key, value in document.items():
            if key == "source_ids":
                yield from value
            elif key == "source_id" or key.endswith("_source_id"):
                yield value
            else:
                yield from _source_refs(value)
    elif isinstance(document, list):
        for value in document:
            yield from _source_refs(value)


def _replay(database, case, policy, *, evidence_root, temporary):
    db_path = temporary / "memory.sqlite3"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as source,             closing(sqlite3.connect(db_path)) as target:
        source.backup(target)
    parent_size = db_path.stat().st_size
    with closing(EventMemoryService(db_path, evidence_root=evidence_root)) as service:
        past = case["training_cutoff"]
        missed, unsupported, correct, bytes_read = 0, 0, 0, 0
        audits = []
        for segment, expected_rows in zip(case["segments"], case["expected"], strict=True):
            if segment["available"] <= past or any(
                row["capture_end"] <= case["training_cutoff"] for row in segment.get("source_records", [])
            ):
                raise ValueError("held-out inputs must be chronological and captured after training")
            intervals = [(src["capture_start"], src["capture_end"]) for src in segment.get("source_records", [])]
            if not intervals or any(start <= past for start, _ in intervals):
                raise ValueError("held-out segment overlaps the preceding stage")
            new_sources = {src["id"] for src in segment["source_records"]}
            referenced = set(_source_refs({key: value for key, value in segment.items() if key != "source_records"}))
            if referenced - new_sources:
                raise ValueError("held-out segment input references evidence outside its own capture window")
            truth = Counter(_key(row) for row in expected_rows)
            audit = run_inspection(service, segment, policy)
            actual = Counter(_key(event) for record_id in audit["event_ids"]
                             if (event := service.layers.get(record_id))["status"] not in {"candidate", "conflicting"})
            correct += sum((truth & actual).values())
            missed += sum((truth - actual).values())
            unsupported += sum((actual - truth).values())
            relevant = {source for event_id in audit["event_ids"] for source in service.layers.get(event_id)["source_ids"]}
            evidence = [service.read_evidence(source_id, as_of=segment["available"]) for source_id in sorted(relevant)]
            bytes_read += sum(item["size_bytes"] for item in evidence if item["availability_status"] == "retained")
            past = segment["available"]
            audits.append(audit["audit_id"])
        verify_database(service.layers.db)
    metrics = {"matched": correct, "missed": missed, "unsupported": unsupported,
               "linked_evidence_bytes": bytes_read, "database_delta_bytes": db_path.stat().st_size - parent_size,
               "audits": audits}
    db_path.unlink()
    return metrics


def evaluate(dataset, current, candidate, output, *, evidence_root, proposal=None):
    """Replay from the same sealed parents twice and publish rules only on passing."""
    dataset = Path(dataset).resolve()
    definition = json.loads(dataset.read_text(encoding="utf-8"))
    cases = definition["cases"]
    cutoff = definition["training_cutoff"]
    if not math.isfinite(cutoff) or not cases:
        raise ValueError("a finite cutoff and held-out cases are required")
    if current.version == candidate.version:
        raise ValueError("candidate must have a new version")
    if proposal and (proposal.get("kind") != "policy_proposal" or proposal.get("training_cutoff") != cutoff
                     or proposal.get("parent_version") != current.version):
        raise ValueError("proposal provenance disagrees with replay cutoff or current version")
    budgets = definition["budget"]
    for name in ("max_linked_evidence_bytes", "max_database_delta_bytes"):
        if type(budgets[name]) is not int or budgets[name] < 0:
            raise ValueError(f"invalid replay budget: {name}")
    minimum_gain = definition.get("minimum_gain", 1)
    epsilon = definition.get("unsupported_tolerance", 0)
    target_metric = definition.get("target_metric", "missed")
    if (type(minimum_gain) is not int or minimum_gain < 1 or type(epsilon) is not int or epsilon < 0
            or target_metric not in {"missed", "unsupported"}):
        raise ValueError("invalid acceptance criterion")

    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    results, labels_seen = [], set()
    evaluated_through = cutoff
    with tempfile.TemporaryDirectory(prefix=".policy-trial-", dir=output.parent) as scratch:
        for case in cases:
            parent = (dataset.parent / case["parent"]).resolve()
            manifest = verify_release(parent)
            segment_path = (dataset.parent / case["segments"]).resolve()
            segments = json.loads(segment_path.read_text(encoding="utf-8"))
            if isinstance(segments, dict):
                segments = segments.get("segments", [segments])
            candidate_case = {**case, "segments": segments, "training_cutoff": cutoff}
            if not case.get("reviewer_id") or not segments or manifest["as_of"] > cutoff:
                raise ValueError("held-out case needs independent review and an earlier published parent")
            final_capture = max(segment["available"] for segment in segments)
            reviewed = case.get("review_available", final_capture)
            if not math.isfinite(reviewed) or reviewed < final_capture:
                raise ValueError("held-out review cannot precede the inputs it labels")
            evaluated_through = max(evaluated_through, reviewed)
            identity = {(segment["recording_id"], segment["id"]) for segment in segments}
            if len(identity) != len(segments) or labels_seen & identity:
                raise ValueError("duplicate held-out segment")
            labels_seen.update(identity)
            variants = {}
            for label, policy in (("current", current), ("candidate", candidate)):
                variants[label] = _replay(parent / "memory.sqlite3", candidate_case, policy,
                                          evidence_root=evidence_root, temporary=Path(scratch))
            results.append({"parent_release_id": manifest["release_id"], "segment_sha256": hash_file(segment_path),
                            "reviewer_id": case["reviewer_id"], **variants})
    sums = {label: {key: sum(row[label][key] for row in results) for key in (
        "matched", "missed", "unsupported", "linked_evidence_bytes", "database_delta_bytes"
    )} for label in ("current", "candidate")}
    old, new = sums["current"], sums["candidate"]
    verdicts = {
        "unsupported_within_tolerance": new["unsupported"] <= old["unsupported"] + epsilon,
        "target_improved": old[target_metric] - new[target_metric] >= minimum_gain,
        "recall_preserved": target_metric == "missed" or new["missed"] <= old["missed"],
        "evidence_within_budget": new["linked_evidence_bytes"] <= budgets["max_linked_evidence_bytes"],
        "database_within_budget": new["database_delta_bytes"] <= budgets["max_database_delta_bytes"],
    }
    artifact = {
        "kind": "policy_release" if all(verdicts.values()) else "policy_rejection",
        "policy": asdict(candidate), "previous_policy": asdict(current), "training_cutoff": cutoff,
        "evaluated_through": evaluated_through,
        "acceptance": {"target_metric": target_metric, "minimum_gain": minimum_gain,
                       "unsupported_tolerance": epsilon, "budget": budgets},
        "dataset_sha256": hash_file(dataset), "verdicts": verdicts, "metrics": sums, "cases": results,
        "proposal": proposal,
    }
    artifact["policy_release_id"] = digest(artifact)
    if output.exists():
        if json.loads(output.read_text(encoding="utf-8")) != artifact:
            raise FileExistsError(output)
    else:
        # The evidence policies are never applied during testing. Replace only a
        # private temp file, then atomically link to a new versioned artifact.
        with tempfile.TemporaryDirectory(prefix=".policy-publish-", dir=output.parent) as stage:
            candidate_file = Path(stage) / "policy.json"
            write_json(candidate_file, artifact)
            output.hardlink_to(candidate_file)
    return artifact
