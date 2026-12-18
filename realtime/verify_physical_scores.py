"""Compare the two 08-27 replays on both reference ledgers without changing acceptance scores."""

from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from evaluate_realtime import load_gt_phase2_objects, match_objects


ROOT = Path(__file__).resolve().parent
RUNS = {key: ROOT / "runs" / f"full-0827-v41-{key}" for key in ("views", "ground")}
DATABASES = {
    "reviewed": ROOT / "backup/master_memory-reviewed.sqlite3",
    "physical": ROOT / "runs/history-physical/ledger.sqlite3",
}


def score(refs, tracks):
    # Keep the original order, full track list and primary assignment parameters.
    pairs, matched_gt, matched_pred = match_objects(refs, tracks, class_aware=True, gate_m=2.8)
    singles = sum(not t.get("group_observation") for t in tracks)
    hits = {tracks[j]["track_id"]: dict(entity_id=refs[i]["entity_id"], class_name=refs[i]["class_name"],
                                         distance_xy_m=dist) for i, j, dist in pairs}
    if len(hits) != len(pairs):
        raise ValueError("Repeated matched track IDs")
    return dict(gt_objects=len(refs), pred_tracks=len(tracks), pred_single_tracks=singles,
                matched_pairs=len(pairs), recall_overall=round(len(matched_gt) / max(1, len(refs)), 4),
                precision_vs_gt=round(len(matched_pred) / max(1, singles), 4)), hits


def explain(before, after, aliases, absorbed):
    """Describe raw assignments after scoring. Never feed alias mappings to the matcher."""
    records = []
    for tid in sorted(before.keys() | after.keys()):
        old, new = before.get(tid), after.get(tid)
        if old == new:
            continue
        row = dict(track_id=tid, before=old, after=new)
        if not new and tid in absorbed:
            row.update(reason="并入完整物体，局部观测不再单独参评", owner_track_id=absorbed[tid])
        elif not new:
            target = aliases.get(old["entity_id"], old["entity_id"])
            owner = next((k for k, v in after.items() if v["entity_id"] == target), None)
            if owner is not None:
                row.update(reason="同一实体只分配一次，另一条轨迹已命中", owner_track_id=owner)
            else:
                row.update(reason="失去匹配")
        elif not old:
            row.update(reason="新增匹配")
        elif old["entity_id"] == new["entity_id"]:
            row.update(reason="配对不变，中心距离变化")
        elif aliases.get(old["entity_id"]) == new["entity_id"]:
            row.update(reason="旧参考已合并，轨迹匹配到同一实体的保留编号")
        else:
            row.update(reason="匹配目标改变")
        records.append(row)
    ids_before = {v["entity_id"] for v in before.values()}
    ids_after = {v["entity_id"] for v in after.values()}
    return dict(matched_pairs_delta=len(after) - len(before), added_reference_hits=sorted(ids_after - ids_before),
                lost_reference_hits=sorted(ids_before - ids_after), changed_assignments=records)


def main():
    references = {k: load_gt_phase2_objects(path) for k, path in DATABASES.items()}
    tracks = {k: json.loads((path / "tracks.json").read_bytes()) for k, path in RUNS.items()}
    scores, hits = {}, {}
    for run, rows in tracks.items():
        scores[run] = {}
        for db, refs in references.items():
            scores[run][db], hits[run, db] = score(refs, rows)
        original = json.loads((RUNS[run] / "evaluation.json").read_bytes())["object_detection"]
        if any(original[k] != v for k, v in scores[run]["reviewed"].items()):
            raise ValueError(f"{run}: failed to reproduce original evaluation")

    with closing(sqlite3.connect(f"file:{DATABASES['physical']}?mode=ro", uri=True)) as con:
        aliases = dict(con.execute("SELECT old_id,entity_id FROM physical_aliases"))
    old = {o["entity_id"]: o["class_name"] for o in references["reviewed"]}
    classes = {o["entity_id"]: o["class_name"] for o in references["physical"]}
    new = set(classes)
    retired = sorted(old.keys() - new)
    if any(aliases.get(key) not in new for key in retired):
        raise ValueError("Reference disappeared without an alias to a current reference")
    owners = {t["track_id"]: t for t in tracks["ground"]}
    parts = {part: tid for tid, t in owners.items() for part in t.get("part_track_ids", [])}
    examples = {}
    for tid in (1251, 1274):
        examples[tid] = {
            "ground_owner": tid if tid in owners else parts.get(tid),
            "independent_ground_track": tid in owners,
            "matches": {run: {db: hits[run, db].get(tid) for db in DATABASES} for run in RUNS},
        }
    report = {
        "method": "原始 load_gt_phase2_objects 和 match_objects，类别兼容，XY 门限 2.8 米，公交车沿用 5.5 米。别名只用于解释结果。",
        "reference_databases": {k: dict(path=str(p.relative_to(ROOT)), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                                for k, p in DATABASES.items()},
        "scores": scores,
        "retired_reference_counts": Counter(old[key] for key in retired),
        "reclassified": {key: [old[key], classes[key]] for key in sorted(old.keys() & new)
                         if old[key] != classes[key]},
        "retired_reference_aliases": {key: aliases[key] for key in retired},
        "added_references": sorted(new - old.keys()),
        "views_to_ground": {db: explain(hits["views", db], hits["ground", db], {}, parts) for db in DATABASES},
        "reviewed_to_physical": {run: explain(hits[run, "reviewed"], hits[run, "physical"], aliases, {})
                                 for run in RUNS},
        "grate": examples,
        "interpretation": "比较算法应固定参考库。更换参考库会改变分母、参考中心和一对一分配。物理库来自历史归并，不能作为独立人工真值。",
    }
    if hits["views", "physical"] == hits["ground", "physical"]:
        report["interpretation"] += "固定物理库后，两版逐对实体、轨迹和距离完全一致。"
    for row in report["views_to_ground"]["reviewed"]["changed_assignments"]:
        parent = row.get("owner_track_id")
        if parent not in hits["views", "reviewed"]:
            continue
        first = hits["views", "reviewed"][parent]["entity_id"]
        second = row["before"]["entity_id"]
        if aliases.get(first, first) == aliases.get(second, second):
            report["interpretation"] += (f"原库为 #{parent} 和 #{row['track_id']} 各计一次命中，"
                                         "物理库将其参考归为同一实体。该项减少来自消除重复计分。")
    target = RUNS["ground"] / "physical-scores.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(scores, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
