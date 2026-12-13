"""Check whether RGB-D evidence exposes a location in multiple views."""

from pathlib import Path

import numpy as np


def clear_location_frames(
    dataset: Path, frame: int, position: np.ndarray, poses: np.ndarray, intrinsics: np.ndarray
) -> list[int]:
    """Return up to two clear, spatially separated frames near the comparison frame."""
    clear = []
    for offset in (0, -10, 10, -20, 20, -30, 30, -40, 40, -55, 55, -70, 70):
        index = frame + offset
        if not 0 <= index < len(poses):
            continue
        rotation, origin = poses[index, :3, :3], poses[index, :3, 3]
        if any(np.linalg.norm(origin - poses[other, :3, 3]) < 0.30 for other in clear):
            continue
        x, y, z = rotation.T @ (position - origin)
        if not 2.0 <= z <= 14.5 or not (dataset / "rgb" / f"{index:06d}.png").is_file():
            continue
        try:
            depth = np.load(dataset / "depth" / f"{index:06d}.npy", mmap_mode="r")
        except (OSError, ValueError):
            continue
        u = round(intrinsics[0, 0] * x / z + intrinsics[0, 2])
        v = round(intrinsics[1, 1] * y / z + intrinsics[1, 2])
        # Include space around the projected center to allow for registration error.
        radius = max(5, round(intrinsics[0, 0] * 0.50 / z))
        height, width = depth.shape
        if not (radius <= u < width - radius and radius <= v < height - radius):
            continue
        patch = depth[v - radius : v + radius + 1, u - radius : u + radius + 1]
        valid = np.isfinite(patch) & (patch > 0.4)
        if valid.mean() < 0.60 or (patch[valid] < z - 0.60).mean() > 0.15:
            continue
        clear.append(index)
        if len(clear) == 2:
            break
    return clear
