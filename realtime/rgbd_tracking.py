"""Short RGB-D motion estimates and local registration against the reference mesh.

Neither stage can initialize a global pose. Flow needs the immediately preceding
localized frame. Registration needs an existing, nearby prediction and cannot
extend tracking on a single uninformative plane.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from dynamic_mask import exclusion_mask


class RGBDFlow:
    """Bidirectionally checked sparse flow with metric depth on both images."""

    def __init__(self, intrinsics, width, height):
        scale = min(1.0, 640 / width)
        self.size = (round(width * scale), max(1, round(height * scale)))
        self.k = np.array(intrinsics, dtype=np.float64, copy=True)
        self.k[0] *= self.size[0] / width
        self.k[1] *= self.size[1] / height

    def prepare(self, rgb, depth, dynamic_boxes=None):
        gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), self.size)
        small = cv2.resize(depth, self.size, interpolation=cv2.INTER_NEAREST)
        mask = exclusion_mask(depth.shape, dynamic_boxes)
        if mask is None:
            return gray, small
        blocked = cv2.resize(mask.view(np.uint8), self.size, interpolation=cv2.INTER_NEAREST).view(bool)
        small[blocked] = 0
        return gray, small, blocked

    def _lift(self, uv, z):
        xy = (uv - self.k[:2, 2]) / self.k[[0, 1], [0, 1]]
        return np.column_stack((xy, np.ones(len(z)))) * z[:, None]

    def estimate(self, previous, current, *, max_depth=23.0):
        a, da = previous[:2]
        b, db = current[:2]
        mask = ((da > 0.6) & (da < max_depth)).astype(np.uint8)
        p = cv2.goodFeaturesToTrack(a, 600, 0.005, 9, mask=mask)
        if p is None or len(p) < 30:
            return None
        p = p.reshape(-1, 2)
        opts = {"winSize": (17, 17), "maxLevel": 3, "criteria": (3, 15, 0.03)}
        q, forward, err = cv2.calcOpticalFlowPyrLK(a, b, p, None, **opts)
        back, backward, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **opts)
        keep = (
            (forward.ravel() > 0)
            & (backward.ravel() > 0)
            & (err.ravel() < 20)
            & (np.linalg.norm(back - p, axis=1) < 0.6)
        )
        q = q[keep] - 0.5 * (back[keep] - p[keep])
        p = p[keep]
        # A new vehicle can cover previously static features. Remove those
        # correspondences before RANSAC as well as before depth refinement.
        if len(current) == 3:
            h, w = db.shape
            u, v = np.rint(q.T).astype(int)
            keep = ~current[2][v.clip(0, h - 1), u.clip(0, w - 1)]
            p, q = p[keep], q[keep]
        if len(p) < 30:
            return None
        z = da[p[:, 1].astype(int), p[:, 0].astype(int)]
        xyz = self._lift(p, z)
        ok, r, t, inliers = cv2.solvePnPRansac(
            xyz,
            q.astype(np.float64),
            self.k,
            None,
            iterationsCount=80,
            reprojectionError=1.5,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < max(30, 0.45 * len(p)):
            return None
        ids = inliers.ravel()
        ok, r, t = cv2.solvePnP(
            xyz[ids], q[ids].astype(float), self.k, None, r, t, True
        )
        if not ok:
            return None
        u, v = np.rint(q.T).astype(int)
        h, w = db.shape
        z2 = db[v.clip(0, h - 1), u.clip(0, w - 1)]
        valid = (u >= 0) & (v >= 0) & (u < w) & (v < h) & (z2 > 0.4) & (z2 < 25)
        residual = np.abs(xyz[ids] @ cv2.Rodrigues(r)[0][2] + t[2, 0] - z2[ids])
        valid = valid[ids]
        # Stereo depth error grows approximately quadratically with range.
        good = ids[valid & (residual < 0.03 + 0.006 * z[ids] ** 2)]
        if len(good) < max(20, 0.35 * len(ids)):
            return None
        # A textured moving foreground can dominate the feature count. Demand
        # support across the image, not one dense patch plus isolated outliers.
        cells = (p[good] * [4 / w, 4 / h]).astype(int)
        counts = np.bincount(4 * cells[:, 1] + cells[:, 0], minlength=16)
        spread = np.ptp(np.percentile(p[good], [15, 85], axis=0), axis=0)
        if np.count_nonzero(counts >= 3) < 6 or np.all(spread < [0.30 * w, 0.32 * h]):
            return None
        median = float(np.median(residual[valid]))
        if median > 0.38:
            # Distant stereo samples can outnumber reliable nearer features.
            # Re-detect once within the registration range, without relaxing
            # the depth, spatial distribution or bidirectional checks.
            if max_depth > 14 and np.median(z[ids]) > 10:
                return self.estimate(previous, current, max_depth=14.0)
            return None
        # Fit in each direction using the same depth-consistent tracks.
        ok, r, t = cv2.solvePnP(
            xyz[good], q[good].astype(float), self.k, None, r, t, True
        )
        if not ok:
            return None
        ok, rev, tr = cv2.solvePnP(
            self._lift(q[good], z2[good]),
            p[good].astype(float),
            self.k,
            None,
            -r,
            -cv2.Rodrigues(-r)[0] @ t,
            True,
        )
        if not ok or np.linalg.norm(rev + r) > 0.05:
            return None
        motion = np.eye(4)
        angle = (rev - r) / 2
        motion[:3, :3] = cv2.Rodrigues(angle)[0]
        motion[:3, 3] = ((tr - motion[:3, :3] @ t) / 2).ravel()
        if (
            not np.isfinite(motion).all()
            or np.linalg.norm(angle) > 0.35
            or np.linalg.norm(motion[:3, 3]) > 0.4
            or np.linalg.norm(tr + motion[:3, :3] @ t) > 0.15
        ):
            return None
        return {"pose": motion, "inliers": len(good), "depth_residual_m": median}


class SurfaceMap:
    """Small point-to-plane ICP corrections, initialized from frame-to-frame VO."""

    @classmethod
    def load(cls, path: Path):
        # Optional v1 reference mesh export. Index builds without this file
        # still use the visual anchors and retain the same VO expiry limit.
        if not path.is_file():
            return None
        with path.open("rb") as f:
            header = {}
            for _ in range(32):
                line = f.readline(256).decode("ascii").strip().split()
                if not line or line[0].startswith("#"):
                    continue
                header[line[0]] = line[1:]
                if line[0] == "DATA":
                    break
            expected = {
                "FIELDS": ["x", "y", "z"],
                "SIZE": ["4"] * 3,
                "TYPE": ["F"] * 3,
                "COUNT": ["1"] * 3,
                "DATA": ["binary"],
            }
            if any(header.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Expected binary XYZ PCD in {path}")
            xyz = np.fromfile(f, dtype="<f4").reshape(-1, 3)
        if (
            header.get("POINTS") != [str(len(xyz))]
            or len(xyz) < 10
            or not np.isfinite(xyz).all()
        ):
            raise ValueError(f"Invalid point cloud in {path}")
        return cls(xyz)

    def __init__(self, points):
        self.tree = cKDTree(points)
        self.normals = np.empty_like(points, dtype=np.float32)
        # Bound peak memory. Reject isolated points, lines and unstable normals.
        for start in range(0, len(points), 20000):
            batch = slice(start, start + 20000)
            dist, ids = self.tree.query(points[batch], k=10, workers=2)
            centered = points[ids]
            centered -= centered.mean(axis=1, keepdims=True)
            values, basis = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
            normals = basis[:, :, 0]
            normals[
                (values[:, 0] > 0.35 * values[:, 1])
                | (values[:, 1] < 1e-5)
                | (dist[:, -1] > 0.9)
            ] = 0
            self.normals[batch] = normals

    def agrees_with(self, landmarks):
        """Reject stale mesh files left alongside a rebuilt visual index."""
        if len(landmarks) < 100:
            return False
        sample = landmarks[:: max(1, len(landmarks) // 4096)]
        distances, _ = self.tree.query(sample, distance_upper_bound=0.35)
        return bool(np.mean(np.isfinite(distances)) >= 0.4)

    def align(self, prediction, depth, k):
        h, w = depth.shape
        step = max(1, round(w / 64))
        v, u = np.mgrid[step // 2 : h : step, step // 2 : w : step]
        z = depth[v, u]
        valid = (z > 0.6) & (z < 14.0)
        if valid.sum() < 180:
            return None
        rays = np.column_stack(
            (
                (u[valid] - k[0, 2]) / k[0, 0],
                (v[valid] - k[1, 2]) / k[1, 1],
                np.ones(valid.sum()),
            )
        )
        points = rays * z[valid, None]
        pose = prediction.copy()
        for _ in range(5):
            local = points @ pose[:3, :3].T
            world = local + pose[:3, 3]
            distance, index = self.tree.query(world, distance_upper_bound=0.55)
            chosen = np.flatnonzero(distance < 0.55)
            if len(chosen) < 120:
                return None
            normals = self.normals[index[chosen]]
            error = ((self.tree.data[index[chosen]] - world[chosen]) * normals).sum(
                axis=1
            )
            weights = 1 / (1 + (error / 0.14) ** 2 + (distance[chosen] / 0.4) ** 2)
            jacobian = np.column_stack((np.cross(local[chosen], normals), normals))
            weighted = jacobian.T * weights
            information = weighted @ jacobian
            # Regularize about the current camera centre, not the map origin.
            delta = np.linalg.solve(
                information + np.diag([250] * 3 + [20] * 3), weighted @ error
            )
            pose[:3, :3] = cv2.Rodrigues(delta[:3])[0] @ pose[:3, :3]
            pose[:3, 3] += delta[3:]
            if np.linalg.norm(delta) < 0.002:
                break

        angle = np.linalg.norm(cv2.Rodrigues(pose[:3, :3].T @ prediction[:3, :3])[0])
        if (
            angle > np.deg2rad(4)
            or np.linalg.norm(pose[:3, 3] - prediction[:3, 3]) > 0.4
            or np.linalg.eigvalsh(information)[0] < 1.5
        ):
            return None
        # Check the final pose, including overlap and spatial extent, independently
        # of damping. A large floor alone cannot constrain position along the road.
        world = points @ pose[:3, :3].T + pose[:3, 3]
        distances, ids = self.tree.query(world, distance_upper_bound=0.28)
        support = np.flatnonzero(distances < 0.28)
        support = support[np.linalg.norm(self.normals[ids[support]], axis=1) > 0.9]
        if (
            len(support) < max(120, 0.30 * len(points))
            or len(np.unique(ids[support])) < 80
            or np.ptp(u[valid][support]) < 0.45 * w
            or np.ptp(v[valid][support]) < 0.20 * h
        ):
            return None
        # Farther surfaces used in the initial search may not support the final
        # pose. Test observability again using only the accepted correspondences.
        local = world[support] - pose[:3, 3]
        normals = self.normals[ids[support]]
        jacobian = np.column_stack((np.cross(local, normals), normals))
        strength = np.linalg.eigvalsh(jacobian.T @ jacobian)[0]
        if strength < 1.5:
            return None
        return {
            "pose": pose,
            "surface_min_eigenvalue": round(float(strength), 4),
            "surface_inliers": len(support),
            "surface_overlap": round(len(support) / len(points), 4),
            "surface_residual_m": round(float(np.median(distances[support])), 4),
        }
