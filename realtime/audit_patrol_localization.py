"""Post-run comparison only. The localizer must never read the reference tracks."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = HERE / "runs"
WINDOWS = {
    7: (1371, 1512),
    8: (4486, 4931),
    11: (1822, 2435),
    15: (3860, 3938),
    17: (3450, 3524),
    18: (1499, 1649),
    20: (4500, 4745),
    21: (3550, 3618),
    22: (4250, 4313),
    24: (2131, 2309),
    26: (1551, 1770),
}


def read(file):
    return json.loads(file.read_bytes())


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(i), int(j - 1)) for i, j in edges.reshape(-1, 2)]


def poses(folder):
    path = folder / "live"
    with (path / "poses.ndjson").open() as f:
        rows = list(map(json.loads, f))
    ts = np.array(read(path / "timestamps.json"))
    assert len(rows) == len(ts) and np.all(np.diff(ts) > 0)
    assert all(
        r["frame_idx"] == i and (r["status"] == "localized") == (r["pose"] is not None)
        for i, r in enumerate(rows)
    )
    mats = np.array(
        [r["pose"] if r["pose"] is not None else np.full((4, 4), np.nan) for r in rows]
    )
    return rows, mats, ts


def vision(source, target, anchors):
    relative = target[anchors] @ np.linalg.inv(source[anchors])
    u, _, vt = np.linalg.svd(relative[:, :3, :3].mean(axis=0))
    r = u @ vt
    assert np.linalg.det(r) > 0
    fitted = source[:, :3, 3] @ r.T
    return fitted + np.median(target[anchors, :3, 3] - fitted[anchors], axis=0)


def lidar(folder, ts, target, anchors):
    times = np.array(read(folder / "timestamps.json"))
    ix = np.searchsorted(ts, times)
    assert np.array_equal(ts[ix], times) and np.all(np.diff(ix) > 0)
    src = np.full_like(target, np.nan)
    src[ix] = np.loadtxt(folder / "pose/poses.txt").reshape(-1, 4, 4)[:, :3, 3]
    common = np.intersect1d(ix, anchors)
    used = common
    for _ in range(4):
        c, d = src[used].mean(0), target[used].mean(0)
        u, _, vt = np.linalg.svd((src[used] - c).T @ (target[used] - d))
        r = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
        fitted = (src - c) @ r + d
        e = np.linalg.norm((fitted - target)[common], axis=1)
        used = common[e < 3 * np.median(e) + 0.1]
    return fitted


def reference(k, sid, old, matrices, ts):
    # Always use the same anchors from the original run for all three variants.
    anchors = np.array(
        [
            i
            for i, r in enumerate(old)
            if r["method"] in {"map_local_anchor", "map_global_reloc"}
            and r["inliers"] >= 30
        ]
    )
    if k in (15, 22):
        folder = ROOT / "data/processed-recordings" / sid / "lidar-dataset"
        return "lidar", lidar(folder, ts, matrices[:, :3, 3], anchors)
    selected = Path(
        read(ROOT / "data/processing-records/current-versions.json")[sid]["dataset"]
    )
    if not selected.exists():
        selected = ROOT / "daaam-runtime" / str(selected).split("daaam-runtime/")[1]
    assert np.array_equal(read(selected / "timestamps.json"), ts)
    raw = np.loadtxt(selected / "pose/poses.txt").reshape(-1, 4, 4)
    if k == 9:
        ref = np.full((len(raw), 3), np.nan)
        for lo, hi in ((0, 1470), (1653, len(raw))):
            keep = anchors[(anchors >= lo) & (anchors < hi)]
            ref[lo:hi] = vision(raw, matrices, keep)[lo:hi]
        return "vision_split", ref
    return "vision", vision(raw, matrices, anchors)


def metrics(base, k, partial=False):
    sid = (base / "all.txt").read_text().split()[k - 1]
    original = RUNS / "phase2-0814-current" if k == 2 else RUNS / "patrol-08-26" / sid
    check = (RUNS / "patrol-fixes" if k in (10, 11, 13) else base / "check") / sid
    old, pose, ts = poses(original)
    source, ref = reference(k, sid, old, pose, ts)
    for label, folder in (
        ("original", original),
        ("retest", check),
        ("expanded", base / sid),
    ):
        if partial and not (folder / "live/runtime.json").is_file():
            continue
        rows, matrices, t = poses(folder)
        assert np.array_equal(ts, t)
        with (folder / "live/poses_live.ndjson").open() as f:
            live = list(map(json.loads, f))
        assert len(live) == len(t)
        missing = ~np.isfinite(matrices[:, 0, 3])
        delta = np.linalg.norm(matrices[:, :3, 3] - ref, axis=1)
        lost = runs(missing)
        stat = read(folder / "live/runtime.json")
        direct = sum(r["pose"] is not None for r in live)
        if label == "expanded":
            assert (
                stat["live"] == direct and stat["localized"] == len(t) - missing.sum()
            )
            for j, (now, after) in enumerate(zip(live, rows)):
                assert j == now["frame_idx"]
                if after["pose"] != now["pose"]:
                    assert now["pose"] is None and j < after[
                        "recovered_at_frame"
                    ] < len(t)
            assert read(folder / "live/exploration/summary.json") == stat["exploration"]
        steps = np.linalg.norm(np.diff(matrices[:, :3, 3], axis=0), axis=1)
        steps[np.diff(t) > .5] = np.nan
        anchors = [r["matched_kf"] for r in rows if (r.get("matched_kf") or 0) >= 10**9]
        stats = {
            "period": k,
            "session_id": sid,
            "version": label,
            "frames": len(t),
            "direct": direct,
            "localized": int((~missing).sum()),
            "missing": int(missing.sum()),
            "longest_gap": max((b - a + 1 for a, b in lost), default=0),
            "reference": source,
            "compared": int(np.isfinite(delta).sum()),
            "p95_m": round(np.nanpercentile(delta, 95), 3),
            "max_m": round(np.nanmax(delta), 3),
            "max_step_m": round(np.nanmax(steps), 3),
            "over5": int((delta > 5).sum()),
            "over10": int((delta > 10).sum()),
            "masked": stat.get("masked_frames", 0),
            "exploration_backfills": Counter(r["method"] for r in rows)[
                "exploration_backfill"
            ],
            "extension_anchors": len(anchors),
            "distinct_extension_anchors": len(set(anchors)),
            "exploration_s": round(stat.get("explore_s", 0), 3),
            "export_s": round(stat.get("finish_s", 0), 3),
            "loc_ms": round(np.mean([r["elapsed_ms"] for r in live]), 3),
            "area_events": len(stat.get("exploration", {}).get("events", ())),
        }
        if k in WINDOWS:
            a, b = WINDOWS[k]
            seg = delta[a : b + 1]
            stats.update(
                window_start=a,
                window_end=b,
                window_missing=int(missing[a : b + 1].sum()),
                window_max_m=round(np.nanmax(seg), 3) if np.isfinite(seg).any() else "",
                window_over10=int((seg > 10).sum()),
            )
        yield stats, lost, runs(delta > 10)


def save(file, rows):
    with file.open("w", encoding="utf-8-sig", newline="") as out:
        csvfile = csv.DictWriter(
            out, fieldnames=dict.fromkeys(k for r in rows for k in r)
        )
        csvfile.writeheader()
        csvfile.writerows(rows)


def totals(rows):
    for scope in ("all", "remaining_22", "paced_3"):
        for name in ("original", "retest", "expanded"):
            group = [
                row
                for row in rows
                if row["version"] == name
                and (
                    scope == "all"
                    or (row["period"] in (10, 11, 13)) == (scope == "paced_3")
                )
            ]
            summary = {"scope": scope, "version": name, "sessions": len(group)}
            for field in (
                "frames",
                "direct",
                "localized",
                "missing",
                "compared",
                "over5",
                "over10",
                "masked",
                "exploration_backfills",
                "area_events",
            ):
                summary[field] = sum(r[field] for r in group)
            summary["direct_pct"] = round(
                100 * summary["direct"] / summary["frames"], 4
            )
            summary["localized_pct"] = round(
                100 * summary["localized"] / summary["frames"], 4
            )
            summary["max_gap"] = max(r["longest_gap"] for r in group)
            summary["max_m"] = max(r["max_m"] for r in group)
            yield summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=RUNS / "patrol-expanded")
    p.add_argument(
        "--partial",
        nargs="+",
        type=int,
        help="Only print available results without publishing CSV",
    )
    args = p.parse_args()
    rows, intervals = [], []
    for k in args.partial or range(2, 27):
        for stats, lost, outliers in metrics(args.base, k, bool(args.partial)):
            print(
                k,
                stats["version"],
                "loss",
                stats["missing"],
                "peak",
                stats["max_m"],
                ">10",
                stats["over10"],
                outliers[:3],
                "roi",
                stats.get("window_max_m", ""),
            )
            rows.append(stats)
            for kind, groups in [("lost", lost), ("over10", outliers)]:
                for a, b in groups:
                    intervals.append(
                        {
                            "period": k,
                            "version": stats["version"],
                            "kind": kind,
                            "first": a,
                            "last": b,
                            "frames": b - a + 1,
                        }
                    )
    if not args.partial:
        save(args.base / "comparison.csv", rows)
        save(args.base / "intervals.csv", intervals)
        save(args.base / "totals.csv", list(totals(rows)))


if __name__ == "__main__":
    main()
