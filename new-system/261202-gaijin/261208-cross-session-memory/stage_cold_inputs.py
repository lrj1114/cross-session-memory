#!/usr/bin/env python3
"""Index cold inputs by session while preserving the existing sources."""
import argparse
import hashlib
import os
from collections import Counter
from pathlib import Path

import numpy as np

from memory_inputs import HERE, alignment, path_ref, project_path, read_json, snapshot
from reconcile_session import write_json


def symlink(path, source):
    source = project_path(source)
    if not source.exists():
        raise FileNotFoundError(source)
    local = os.path.relpath(source, path.parent)
    if path.is_symlink() and os.readlink(path) == local:
        return
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.symlink_to(local, target_is_directory=source.is_dir())


def bundle(config, baseline):
    matrix, error, _ = alignment(config, baseline)
    dataset, items = snapshot(config, matrix)
    out = HERE / "sessions" / dataset.session_id
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "rgb": dataset.root / "rgb",
        "depth": dataset.root / "depth",
        "pose": dataset.root / "pose",
        "timestamps.json": dataset.root / "timestamps.json",
        "camera_info.json": dataset.root / "camera_info.json",
        "snapshot.sqlite3": config["snapshot_db"],
        "dsg.json": config.get("snapshot_dsg"),
        "mesh.ply": config.get("mesh_path") or config.get("snapshot_mesh_path"),
        "humans-detected.jsonl": config.get("humans_path"),
        "native-features.json": config.get("features_path"),
    }
    for link, src in files.items():
        if src:
            symlink(out / link, src)

    vector_rows = {}
    for modality, name in [("image", "clip.npy"), ("text", "t5.npy")]:
        values = [(item.key, item.features[modality]) for item in items if item.features.get(modality)]
        by_dim = Counter(len(v) for _, v in values)
        if not values:
            continue
        if len(by_dim) != 1:
            raise ValueError(f"{dataset.session_id} {modality} feature dimensions differ: {by_dim}")
        vectors = np.asarray([v for _, v in values], dtype=np.float32)
        tmp = out / f".{name}.tmp"
        with tmp.open("wb") as stream:
            np.save(stream, vectors, allow_pickle=False)
        tmp.replace(out / name)
        vector_rows[name] = {"shape": list(vectors.shape), "rows": [key for key, _ in values]}

    mesh = files["mesh.ply"]
    manifest = {
        "session_id": dataset.session_id, "seq_no": config["seq_no"], "frames": len(dataset.timestamps),
        "cold_links": {name: path_ref(project_path(src)) for name, src in files.items() if src},
        "vector_rows": vector_rows, "alignment_median_residual_m": error,
        "mesh_usage": "map_v1" if config["seq_no"] == 1 else "historical_candidate_comparison_only",
    }
    if mesh:
        with project_path(mesh).open("rb") as stream:
            manifest["mesh_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(out / "manifest.json", manifest)
    print(dataset.session_id, "cold input links", sum(src is not None for src in files.values()),
          "| arrays", {k: v["shape"] for k, v in vector_rows.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "session_inputs.json")
    args = parser.parse_args()
    sessions = read_json(args.inputs)["sessions"]
    baseline = min(sessions, key=lambda s: s["seq_no"])
    for config in sessions:
        bundle(config, baseline)


if __name__ == "__main__":
    main()
