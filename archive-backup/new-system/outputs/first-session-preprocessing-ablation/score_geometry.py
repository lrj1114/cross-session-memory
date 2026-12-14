#!/usr/bin/env python3
"""Compare saved meshes through identical held-out RealSense image views."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from numba import njit
import numpy as np


PILLAR_BOUNDS = {
    180: (8, 62, 106, 325),
    185: (4, 62, 53, 325),
    190: (93, 64, 158, 327),
}
DATASET = Path("data/processed-recordings/20260813_152548/droid-dataset")
BACKEND_MESH = Path("hydra_output/backend/mesh.ply")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def find_mesh(path):
    path = path.resolve()
    for candidate in (path, path / BACKEND_MESH, path / "map" / BACKEND_MESH):
        if candidate.is_file() and candidate.suffix.lower() == ".ply":
            return candidate
    raise FileNotFoundError(f"No backend mesh PLY at {path}")


def load_mesh(path):
    with path.open() as stream:
        if stream.readline().strip() != "ply":
            raise ValueError(f"Invalid PLY header: {path}")
        elements = {}
        current = None
        vertex_properties = []
        for line in stream:
            fields = line.split()
            if fields[:1] == ["format"] and fields[1:] != ["ascii", "1.0"]:
                raise ValueError(f"Expected ASCII PLY 1.0: {path}")
            if fields[:1] == ["element"]:
                current = fields[1]
                elements[current] = int(fields[2])
            if fields[:1] == ["property"] and current == "vertex":
                vertex_properties.append(fields[-1])
            if fields == ["end_header"]:
                break
        else:
            raise ValueError(f"Missing end_header in {path}")
        if list(elements) != ["vertex", "face"]:
            raise ValueError(f"Expected the vertex and face elements in order: {path}")

        xyz = [vertex_properties.index(axis) for axis in ("x", "y", "z")]
        vertices = np.array(
            [[float(row[k]) for k in xyz] for row in
             (next(stream).split() for _ in range(elements["vertex"]))],
            dtype=np.float64,
        ).reshape(-1, 3)
        faces = np.empty((elements["face"], 3), dtype=np.int64)
        for row in faces:
            fields = next(stream).split()
            if fields[0] != "3" or len(fields) < 4:
                raise ValueError(f"Expected a triangular face in {path}")
            row[:] = [int(i) for i in fields[1:4]]
    if not len(faces) or not np.isfinite(vertices).all():
        raise ValueError(f"Empty mesh or nonfinite vertices: {path}")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError(f"Face index outside vertex table: {path}")
    return vertices, faces


@njit
def rasterize(vertices, faces, height, width, k, near):
    """Compute optical-axis Z of the first face hit by each pixel ray."""
    depth = np.full((height, width), np.inf)
    uv = np.zeros((vertices.shape[0], 2))
    for j in range(vertices.shape[0]):
        x, y, z = vertices[j]
        if z > near:
            uv[j, 0] = k[0, 0] * x / z + k[0, 2]
            uv[j, 1] = k[1, 1] * y / z + k[1, 2]
    for i0, i1, i2 in faces:
        z0, z1, z2 = vertices[i0, 2], vertices[i1, 2], vertices[i2, 2]
        # Retain the earlier report's rule for near-plane faces.
        if min(z0, z1, z2) <= near:
            continue
        x0, y0 = uv[i0]
        x1, y1 = uv[i1]
        x2, y2 = uv[i2]
        left = max(0, int(np.ceil(min(x0, x1, x2))))
        right = min(width - 1, int(np.floor(max(x0, x1, x2))))
        top = max(0, int(np.ceil(min(y0, y1, y2))))
        bottom = min(height - 1, int(np.floor(max(y0, y1, y2))))
        denominator = (y1-y2)*(x0-x2) + (x2-x1)*(y0-y2)
        if abs(denominator) < 1e-10:
            continue
        for v in range(top, bottom + 1):
            for u in range(left, right + 1):
                a = ((y1-y2)*(u-x2) + (x2-x1)*(v-y2)) / denominator
                b = ((y2-y0)*(u-x2) + (x0-x2)*(v-y2)) / denominator
                c = 1 - a - b
                if min(a, b, c) < -1e-8:
                    continue
                z = 1 / (a/z0 + b/z1 + c/z2)
                if z < depth[v, u]:
                    depth[v, u] = z
    return depth


def frac(num, den):
    return num / den if den else None


def errors(signed):
    if not signed.size:
        return None
    absolute = np.abs(signed)
    return {
        "pixels": int(signed.size),
        "median_abs_m": float(np.median(absolute)),
        "mean_abs_m": float(np.mean(absolute)),
        "p90_abs_m": float(np.quantile(absolute, .90)),
        "median_signed_m": float(np.median(signed)),
        "fraction_within_0_10m": float(np.mean(absolute <= .10)),
    }


def summarize(sample, baselines):
    measured = sample["depth"]
    projected = sample["projected"]
    valid = sample["valid"]
    counts = int(valid.sum())
    covered = {name: valid & np.isfinite(depth) for name, depth in projected.items()}
    common = np.logical_and.reduce(list(covered.values()))
    common_count = int(common.sum())
    summary = {
        "valid_observation_pixels": counts,
        "all_case_common_pixels": common_count,
        "all_case_common_fraction": frac(common_count, counts),
        "cases": {},
        "paired_common_support": {},
    }
    for name, depth in projected.items():
        n = int(covered[name].sum())
        summary["cases"][name] = {
            "covered_valid_pixels": n,
            "coverage_of_valid_observations": frac(n, counts),
            "errors_on_all_case_common_support": errors(depth[common] - measured[common]),
        }
    for baseline in baselines:
        pair_scores = {}
        for variant in projected:
            if variant == baseline:
                continue
            both = covered[baseline] & covered[variant]
            n = int(both.sum())
            base_error = projected[baseline][both] - measured[both]
            variant_error = projected[variant][both] - measured[both]
            delta = np.abs(variant_error) - np.abs(base_error)
            pair_scores[variant] = {
                "common_pixels": n,
                "common_fraction": frac(n, counts),
                "baseline_only_pixels": int((covered[baseline] & ~both).sum()),
                "variant_only_pixels": int((covered[variant] & ~both).sum()),
                "baseline_errors": errors(base_error),
                "variant_errors": errors(variant_error),
                "median_paired_abs_error_change_m": float(np.median(delta)) if n else None,
            }
        summary["paired_common_support"][baseline] = pair_scores
    return summary


def combine(samples, case_names):
    return {
        "depth": np.concatenate([item["depth"].ravel() for item in samples]),
        "valid": np.concatenate([item["valid"].ravel() for item in samples]),
        "projected": {
            name: np.concatenate([item["projected"][name].ravel() for item in samples])
            for name in case_names
        },
    }


def load_calibration(dataset):
    camera_file = dataset / "camera_info.json"
    pose_file = dataset / "pose/poses.txt"
    camera = json.loads(camera_file.read_text())
    k = np.array(camera["intrinsics"], dtype=np.float64)
    if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("Invalid camera intrinsics")
    if k[0, 1] != 0 or k[1, 0] != 0 or not np.array_equal(k[2], [0, 0, 1]):
        raise ValueError("Expected a rectified pinhole K with zero skew")
    if any(camera.get("distortion", [])):
        raise ValueError("Expected rectified held-out reference frames")
    poses = np.loadtxt(pose_file).reshape(-1, 4, 4)
    if not np.isfinite(poses).all():
        raise ValueError("Nonfinite reference poses")
    return camera["height"], camera["width"], k, poses, camera_file, pose_file


def plot_report(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    case_names = list(result["cases"])
    labels = [name.replace("-", "\n") for name in case_names]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2), layout="constrained")
    fig.suptitle("Held-out RealSense depth | identical image views and camera poses")
    colors = plt.get_cmap("tab10")(np.arange(len(case_names)) % 10)
    for row, (name, title) in enumerate((("stone_pillar", "Selected stone pillar regions"),
                                        ("whole_image", "Whole held-out image"))):
        summary = result["regions"][name]["pooled"]
        scores = summary["cases"]
        coverage = [100 * (scores[c]["coverage_of_valid_observations"] or 0) for c in case_names]
        medians = [100 * scores[c]["errors_on_all_case_common_support"]["median_abs_m"]
                   if scores[c]["errors_on_all_case_common_support"] is not None else np.nan
                   for c in case_names]
        axes[row, 0].bar(labels, coverage, color=colors)
        axes[row, 0].set_ylim(0, 103)
        axes[row, 0].set_ylabel("Coverage of observed pixels (%)")
        axes[row, 0].set_title(title)
        axes[row, 1].bar(labels, medians, color=colors)
        axes[row, 1].set_ylabel("Median absolute depth error (cm)")
        n = summary["all_case_common_pixels"]
        axes[row, 1].set_title(f"Identical pixel support across all maps ({n:,} pixels)")
        for col in (0, 1):
            axes[row, col].grid(axis="y", alpha=.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--case", action="append", required=True, metavar="NAME=RUN_DIR_OR_PLY")
    parser.add_argument("--baseline", action="append", help="Baseline case for paired scores. Repeatable.")
    parser.add_argument("--frame", action="append", type=int, help="Held-out RGB-D frame index. Repeatable.")
    parser.add_argument("--first-unused-frame", type=int, default=180)
    parser.add_argument("--reference-kind", choices=("heldout", "fusion-input"), default="heldout")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()

    cases = {}
    for entry in args.case:
        name, sep, value = entry.partition("=")
        if not sep or not name or not value or name in cases:
            parser.error(f"Invalid or repeated case: {entry}")
        cases[name] = find_mesh(Path(value))
    if len(cases) < 2:
        parser.error("Provide at least two cases")
    baselines = args.baseline or [next(iter(cases))]
    if len(set(baselines)) != len(baselines) or not all(name in cases for name in baselines):
        parser.error("Baselines must be unique, known case names")
    indices = sorted(set(args.frame or PILLAR_BOUNDS))
    height, width, k, poses, camera_file, pose_file = load_calibration(args.dataset)
    if indices[0] < 0 or indices[-1] >= len(poses):
        parser.error("A requested frame lies outside the reference dataset")
    if args.reference_kind == "heldout" and indices[0] < args.first_unused_frame:
        parser.error("A requested frame lies inside the fusion input window")
    if args.reference_kind == "fusion-input" and indices[-1] >= args.first_unused_frame:
        parser.error("A requested frame lies outside the fusion input window")
    if (height, width) != (360, 640):
        parser.error("The predefined pillar boxes refer to the historical 640×360 camera grid")

    meshes = {name: load_mesh(path) for name, path in cases.items()}
    frames = defaultdict(list)
    near = .05
    for index in indices:
        pose = poses[index]
        measured = np.load(args.dataset / "depth" / f"{index:06d}.npy", allow_pickle=False)
        if measured.shape != (height, width):
            raise ValueError(f"Reference depth shape mismatch at frame {index}")
        projected = {
            name: rasterize((verts-pose[:3, 3]) @ pose[:3, :3], faces, height, width, k, near)
            for name, (verts, faces) in meshes.items()
        }
        valid = np.isfinite(measured) & (measured >= .25) & (measured <= 8)
        bounds = {"whole_image": (0, 0, width, height)}
        if index in PILLAR_BOUNDS:
            bounds["stone_pillar"] = PILLAR_BOUNDS[index]
        for region, (u0, v0, u1, v1) in bounds.items():
            region_slice = np.s_[v0:v1, u0:u1]
            frames[region].append({
                "frame_index": index,
                "bounds_xyxy_exclusive": [u0, v0, u1, v1],
                "depth": measured[region_slice],
                "valid": valid[region_slice],
                "projected": {name: depth[region_slice] for name, depth in projected.items()},
            })

    result = {
        "scope": {
            "reference": ("Held-out depth from the same RealSense recording and fixed DROID trajectory. No independent survey."
                          if args.reference_kind == "heldout" else
                          "Reference views are sampled from the RGB-D window used to fit all maps. This is descriptive fit, with shared input, pose and depth errors."),
            "whole_image": "Reference views might include scene content outside the mapped area, moving subjects or transparent surfaces.",
            "stone_pillar": "Previously selected region near the stone doorway. This is a local diagnostic in one scene.",
            "support": "Coverage uses all finite observed depths in 0.25–8 m. Each error comparison uses identical observed pixels with visible mesh predictions in all its participating cases.",
            "aggregation": "Pooled individual pixel errors across frames. Nearby pixels are correlated and counts are not independent validation samples.",
            "projection": "Rasterize first-hit triangle depth using identical pinhole intrinsics and camera-to-world poses. For consistency with the earlier diagnostic, skip any triangle touching or behind the 5 cm near plane.",
            "paired_median_change": "Median of per-pixel variant absolute error minus baseline absolute error, in metres. Negative means smaller absolute error on the paired pixels.",
        },
        "dataset": str(args.dataset.resolve()),
        "camera_sha256": sha256(camera_file),
        "pose_sha256": sha256(pose_file),
        "frame_indices": indices,
        "reference_kind": args.reference_kind,
        "first_unused_frame": args.first_unused_frame,
        "cases": {name: {"mesh": str(path), "sha256": sha256(path),
                        "vertices": len(meshes[name][0]), "faces": len(meshes[name][1])}
                  for name, path in cases.items()},
        "regions": {},
    }
    for region, samples in frames.items():
        result["regions"][region] = {
            "pooled": summarize(combine(samples, cases), baselines),
            "per_frame": [{"frame_index": item["frame_index"],
                           "bounds_xyxy_exclusive": item["bounds_xyxy_exclusive"],
                           **summarize(item, baselines)}
                          for item in samples],
        }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.plot:
        plot_report(result, args.plot)
    for region, report in result["regions"].items():
        pooled = report["pooled"]
        print(f"{region}: {pooled['valid_observation_pixels']} observed, {pooled['all_case_common_pixels']} common to all")
        for name, stats in pooled["cases"].items():
            print(f"  {name}: {stats['covered_valid_pixels']} covered, {stats['errors_on_all_case_common_support']}")


if __name__ == "__main__":
    main()
