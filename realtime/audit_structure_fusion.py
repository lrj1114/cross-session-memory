"""Read-only check of fixed-facility source preservation and old screenshot locations."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from instance_fusion import _area, _overlap
from structure_fusion import TARGETS


def _load(folder, file):
    return json.loads((folder / file).read_bytes())


def _views(t, role=None):
    for attr, name in (("observations", "main"), ("duplicate_observations", "alternate")):
        for o in t.get(attr, []):
            yield role or name, o
    for p in t.get("parts", []):
        yield from _views(p, role or "part")


def _records(tracks, held=(), *, cabinet_sources=(), reassigned_sources=()):
    for t in tracks:
        target = t["class_name"] in TARGETS or (
            t["class_name"] == "sign" and t["track_id"] in cabinet_sources
        )
        if not target and not reassigned_sources:
            continue
        for role, o in _views(t):
            if target or o.get("source_track_id", t["track_id"]) in reassigned_sources:
                yield t, role, o
    for t in held:
        for _, o in _views(t):
            yield t, "held", o


def _key(record):
    t, _, o = record
    return (
        o.get("source_track_id", t["track_id"]),
        o["frame_idx"],
        tuple(o["box"]),
        o["depth_m"],
        tuple(o["position_m"]),
        o["source"],
    )


def trace_screenshots(baseline, records, ids):
    """Report all joint best same-frame matches. Never choose by track number."""
    old = {t["track_id"]: t for t in baseline}
    frames = defaultdict(list)
    for t, role, o in records:
        frames[o["frame_idx"]].append((t, role, o))
    out = []
    for i in ids:
        if i not in old:
            out.append({"old_id": i, "status": "missing_in_baseline"})
            continue
        f, box = old[i]["best_frame"], old[i]["best_box"]
        matches = []
        best = 0.0
        for t, role, o in frames[f]:
            area = _overlap(o["box"], box)
            if area == 0:
                continue
            iou = area / (_area(o["box"]) + _area(box) - area)
            if iou < best:
                continue
            if iou > best:
                best = iou
                matches.clear()
            matches.append(
                {
                    "source_id": o.get("source_track_id", t["track_id"]),
                    "instance_id": t["track_id"] if role != "held" else None,
                    "class_name": t.get("class_name"),
                    "role": role,
                }
            )
        out.append(
            {
                "old_id": i,
                "frame": f,
                "old_box": box,
                "iou": best,
                "status": (
                    "ambiguous"
                    if len(matches) > 1
                    else "exact"
                    if best == 1.0
                    else "not_exact"
                    if matches
                    else "missing"
                ),
                "matches": matches,
            }
        )
    return out


def audit(reviewed_dir: Path, baseline: Path | None = None, ids=None):
    session = _load(reviewed_dir, "runtime.json")["session_id"]
    before = _load(reviewed_dir, "base_instances.json")
    after = _load(reviewed_dir, "tracks.json")
    log = _load(reviewed_dir, "structure_audit.json")
    # A sign can contribute a cabinet enclosure or label. Account for its
    # entire input history, including non-cabinet frames explicitly isolated
    # by the projection check. Do not exempt any source from the multiset.
    cabinet_sources, held = set(), list(log["unresolved_parts"])
    if (reviewed_dir / "asset_audit.json").is_file():
        for asset in _load(reviewed_dir, "asset_audit.json").values():
            if asset.get("kind") in {"panel", "enclosure"}:
                cabinet_sources.add(asset["track_id"])
            cabinet_sources.update(asset.get("panel_tracks", []))
            held.extend(asset.get("held", []))
    expected = Counter(map(_key, _records(before, cabinet_sources=cabinet_sources)))
    # A former railing observation may now belong to a sign, vehicle or
    # pillar. Follow its original detector ID across changes of ownership.
    source_ids = {k[0] for k in expected}
    if (reviewed_dir / "railing_audit.json").is_file():
        held.extend(_load(reviewed_dir, "railing_audit.json").get("held", []))
    records = list(_records(after, held, reassigned_sources=source_ids))
    for audit_name in ("category_audit.json", "fragment_audit.json"):
        if not (reviewed_dir / audit_name).is_file():
            continue
        later = _load(reviewed_dir, audit_name)
        retired = [r["track"] for r in later.get("rows", []) if r.get("action") == "hold"]
        retired.extend(later.get("held", []))
        for t, role, o in _records([], retired):
            if o.get("source_track_id", t["track_id"]) in source_ids:
                records.append((t, role, o))
    observed = Counter(map(_key, records))
    if expected != observed:
        raise ValueError(
            f"Fixed-facility evidence differs in final tracks. Missing {sum((expected - observed).values())}, "
            f"extra {sum((observed - expected).values())}. Check row_audit.json for later reassignment."
        )

    def counts(rows):
        return dict(sorted(Counter(t["class_name"] for t in rows if t["class_name"] in TARGETS).items()))

    report = {
        "session_id": session,
        "stage": log["summary"],
        "input_counts": counts(before),
        "final_counts": counts(after),
        "source_views": sum(expected.values()),
        "cabinet_sources": sorted(cabinet_sources),
        "assignments": dict(Counter(r[1] for r in records)),
        "facades": log["facades"],
    }
    if baseline is not None:
        if session != _load(baseline, "runtime.json")["session_id"]:
            raise ValueError("The screenshot comparison requires the same recording")
        old = _load(baseline, "tracks.json")
        requested = ids or sorted(t["track_id"] for t in old if t["class_name"] in TARGETS)
        report["screenshots"] = trace_screenshots(old, records, requested)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reviewed-dir", type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--ids", nargs="+", type=int)
    args = p.parse_args()
    if args.ids and not args.baseline:
        p.error("--ids requires --baseline")
    print(json.dumps(audit(**vars(args)), ensure_ascii=False, indent=2))
