"""Place region labels on observed members in the map viewer."""

import numpy as np
from scipy.spatial import cKDTree


def _cross_xy(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class _MeshProjection:
    """Find whether a point in the top view lies over a displayed triangle."""

    def __init__(self, mesh):
        vertices = np.asarray(mesh["v"], dtype=float)
        faces = np.asarray(mesh["f"], dtype=int)
        triangles = vertices[faces, :2] if faces.size else np.empty((0, 3, 2))
        self.origins = triangles[:, 0]
        self.sides_a = triangles[:, 1] - self.origins
        self.sides_b = triangles[:, 2] - self.origins
        self.areas = _cross_xy(self.sides_a, self.sides_b)
        centers = triangles.mean(axis=1)
        self.index = cKDTree(centers)
        self.max_radius = np.linalg.norm(triangles - centers[:, None, :], axis=2).max(initial=0)

    def contains(self, xy):
        # A circle enclosing a triangle must also enclose any point inside it.
        indices = np.asarray(self.index.query_ball_point(xy, self.max_radius + 1e-8), dtype=int)
        indices = indices[np.abs(self.areas[indices]) > 1e-10]
        offsets = xy - self.origins[indices]
        along_a = _cross_xy(offsets, self.sides_b[indices]) / self.areas[indices]
        along_b = _cross_xy(self.sides_a[indices], offsets) / self.areas[indices]
        tolerance = 1e-8
        return bool(np.any((along_a >= -tolerance) & (along_b >= -tolerance) &
                           (along_a + along_b <= 1 + tolerance)))


def apply_region_anchors(payload, *, place_ids=None):
    """Add display coordinates without changing saved centroids or membership."""
    places = payload["places"]
    positions = np.asarray(places["xyz"], dtype=float)
    membership = np.asarray(places["region"])
    if place_ids is None:
        place_ids = places.get("ids")
    mesh = _MeshProjection(payload["mesh"])
    for region in payload["regions"]:
        members = np.flatnonzero(membership == region["id"])
        if not members.size:
            continue
        center_xy = np.asarray(region["center"][:2])
        distances = np.linalg.norm(positions[members, :2] - center_xy, axis=1)
        ranked = members[np.argsort(distances, kind="stable")]
        supported = next((index for index in ranked if mesh.contains(positions[index, :2])), None)
        index = int(ranked[0] if supported is None else supported)
        region["display_center"] = places["xyz"][index]
        region["display_place_index"] = index
        region["display_on_mesh"] = supported is not None
        if place_ids is not None:
            region["display_place_id"] = str(place_ids[index])
    return payload
