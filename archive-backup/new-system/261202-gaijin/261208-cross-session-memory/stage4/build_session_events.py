#!/usr/bin/env python3
"""Generate and combine the two single-session event streams."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
from common import EXPERIMENT, HERE, VLM_URL, read_json, write_json


def combine(args):
    humans = read_json(args.output / "human-events.json")
    vehicles = read_json(args.output / "vehicle-events.json")
    if humans["session_id"] != args.session_id or vehicles["session_id"] != args.session_id:
        raise ValueError("Event branch session IDs differ")
    if humans["T_master_from_session"] != vehicles["T_master_from_session"] or humans["dataset"] != vehicles["dataset"]:
        raise ValueError("Human and vehicle branches used different transforms or datasets")
    events = sorted(humans["events"] + vehicles["events"], key=lambda event: (event["event_time_s"], event["event_id"]))
    if len({event["event_id"] for event in events}) != len(events):
        raise ValueError("Duplicate event IDs")
    counts = Counter(human_object_interaction=0, human_activity=0, dynamic_object_motion=0)
    counts.update(event["event_type"] for event in events)
    result = {"session_id": args.session_id, "T_master_from_session": humans["T_master_from_session"],
              "dataset": humans["dataset"], "counts": dict(counts),
              "events": events}
    if humans.get("review_mode") == "strict_multiframe":
        result["human_review_mode"] = humans["review_mode"]
        pending = humans["pending_human_event_candidates"]
        result["pending_human_event_candidates"] = pending
        result["counts"]["pending_human_event_candidates"] = len(pending)
    write_json(args.output / "events.json", result)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("vehicles", "human-review", "humans", "combine"))
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--humans-log", type=Path)
    parser.add_argument("--strict-human-events", action="store_true",
                        help="In human-review, require independent frame evidence for human and interaction decisions")
    parser.add_argument("--episodes", type=Path)
    parser.add_argument("--evidence-reviews", type=Path, help="Apply explicit original-frame review corrections to the human branch")
    reviewed = EXPERIMENT / "master_memory-reviewed.sqlite3"
    parser.add_argument("--ledger", type=Path, default=reviewed if reviewed.exists() else EXPERIMENT / "master_memory.sqlite3")
    parser.add_argument("--align-json", type=Path, help="Use a validated transform before the master ledger exists")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--vlm-url", default=VLM_URL)
    parser.add_argument("--grounding-dino", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--reuse-scan", action="store_true", help="Reuse already scanned vehicle candidates")
    args = parser.parse_args()
    if args.output is None:
        args.output = HERE / "results" / args.session_id
    if args.mode != "combine" and args.dataset is None:
        parser.error("--dataset is required")
    if args.mode == "human-review" and args.humans_log is None:
        parser.error("--humans-log is required for visual review")
    if args.strict_human_events and args.mode != "human-review":
        parser.error("--strict-human-events applies to human-review and is recorded for association")
    return args


def main():
    args = parse_args()
    if args.mode == "vehicles":
        from vehicle_events import run
    elif args.mode in {"human-review", "humans"}:
        from human_events import review, associate
        run = review if args.mode == "human-review" else associate
    else:
        run = combine
    result = run(args)
    print(json.dumps({"session_id": args.session_id, "output": str(args.output),
                      "counts": result.get("counts", {"events": len(result.get("events", []))})}, ensure_ascii=False))


if __name__ == "__main__":
    main()
