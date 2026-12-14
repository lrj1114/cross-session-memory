#!/usr/bin/env python3
"""Generate the viewer clone and its read-only map_v1 display mesh."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
BACKUP_PAGE = HERE.parent / "viewer-backup/web-gdino-sam2/全期地图-20260813_152548-gdino-sam2版.html"
MAP_V1 = PROJECT / "new-system/261202-gaijin/phase1-gdino-sam2-v2-9940/map/hydra_output/backend/mesh.ply"
VOXEL_M = 0.85


def read_hydra_mesh(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = {}
    with path.open("rb") as source:
        if source.readline().rstrip() != b"ply" or source.readline().rstrip() != b"format ascii 1.0":
            raise ValueError(f"expected Hydra's ASCII PLY format in {path}")
        for line in source:
            fields = line.decode("ascii").split()
            if fields[0] == "element":
                counts[fields[1]] = int(fields[2])
            if fields == ["end_header"]:
                break
        vertices_rgb = np.loadtxt(
            source, max_rows=counts["vertex"], usecols=range(6), dtype=np.float32
        )
        faces = np.loadtxt(source, max_rows=counts["face"], dtype=np.int32)
    if len(vertices_rgb) != counts["vertex"] or len(faces) != counts["face"]:
        raise ValueError(f"truncated mesh {path}")
    if faces.shape[1] != 4 or not np.all(faces[:, 0] == 3):
        raise ValueError(f"expected a triangular mesh in {path}")
    return vertices_rgb[:, :3], vertices_rgb[:, 3:], faces[:, 1:]


def decimate_mesh_voxel(vertices: np.ndarray, rgb: np.ndarray, faces: np.ndarray) -> dict:
    # Original GDINO/SAM2 viewer's display-only vertex clustering.
    keys = np.floor(vertices / VOXEL_M).astype(np.int32)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    new_vertices = np.zeros((len(counts), 3), dtype=np.float64)
    new_rgb = np.zeros((len(counts), 3), dtype=np.float64)
    np.add.at(new_vertices, inverse, vertices)
    np.add.at(new_rgb, inverse, rgb)
    new_vertices /= counts[:, None]
    new_rgb = np.clip(np.round(new_rgb / counts[:, None]), 0, 255).astype(np.int32)
    reduced = inverse[faces]
    distinct = (
        (reduced[:, 0] != reduced[:, 1])
        & (reduced[:, 1] != reduced[:, 2])
        & (reduced[:, 0] != reduced[:, 2])
    )
    reduced = reduced[distinct]
    _, unique_indices = np.unique(np.sort(reduced, axis=1), axis=0, return_index=True)
    return {
        "v": np.round(new_vertices, 3).tolist(),
        "rgb": new_rgb.tolist(),
        "f": reduced[np.sort(unique_indices)].tolist(),
    }


def build_assets(mesh_path: Path) -> None:
    vertices, colors, faces = read_hydra_mesh(mesh_path)
    mesh = decimate_mesh_voxel(vertices, colors, faces)
    with mesh_path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    data = {
        "map_version": "map_v1",
        "display_only": True,
        "voxel_m": VOXEL_M,
        "source_sha256": digest,
        "source_vertices": len(vertices),
        "source_faces": len(faces),
        "mesh": mesh,
    }
    (HERE / "map_v1.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"map_v1 display mesh: {len(mesh['v'])} vertices / {len(mesh['f'])} faces from SHA-256 {digest}")


def build_page() -> None:
    # Keep the backup's original shell, styles and bundled offline Plotly.
    # Only the new HTML body and app scripts are injected.
    source = BACKUP_PAGE.read_text(encoding="utf-8")
    head, separator, _ = source.partition("</head>")
    if not separator or "plotly.js" not in head:
        raise ValueError("the selected backup is missing its original Plotly page shell")
    head_start, title_start, tail = head.partition("<title>")
    _, title_end, head_end = tail.partition("</title>")
    if not title_start or not title_end:
        raise ValueError("the selected backup is missing its original title")
    layout = (HERE / "layout.html").read_text(encoding="utf-8")
    target = HERE / "index.html"
    target.write_text(
        f"{head_start}<title>园区 4D 记忆 · 巡检回放</title>{head_end}"
        f'<link rel="stylesheet" href="/viewer.css"></head>{layout}',
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=MAP_V1)
    args = parser.parse_args()
    build_assets(args.mesh)
    build_page()
