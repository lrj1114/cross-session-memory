"""Local plane observations only; no trajectory or height correction.

Extracted from daaam-tools/correct_visual_height.py:fit, with explicit arguments.
"""
import numpy as np
import cv2

def fit_plane(D, K, scale, rng, ts, i):
    d = np.load(D / 'depth' / f'{i:06d}.npy')
    h, w = d.shape
    if scale < 1:
        d = cv2.resize(d, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_NEAREST)
    h, w = d.shape
    v, u = np.mgrid[0:h:3, 0:w:3]
    z = d[::3, ::3]
    edge = cv2.dilate(d, np.ones((3, 3), np.uint8)) - cv2.erode(d, np.ones((3, 3), np.uint8))
    mask = (v > h * 0.48) & (v < h * 0.98) & (u > w * 0.04) & (u < w * 0.96) & np.isfinite(z) & (z > 0.35) & (z < 5) & (edge[::3, ::3] < 0.16)
    zz = z[mask]
    P = np.column_stack(((u[mask] - K[0, 2]) * zz / K[0, 0], (v[mask] - K[1, 2]) * zz / K[1, 1], zz))
    pixels = np.column_stack((u[mask], v[mask]))
    if len(P) < 250:
        return None
    if len(P) > 4000:
        ix = rng.choice(len(P), 4000, replace=False)
        P = P[ix]
        pixels = pixels[ix]
    ix = rng.integers(0, len(P), (240, 3))
    V = P[ix]
    norm = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    norm /= np.maximum(np.linalg.norm(norm, axis=1)[:, None], 1e-12)
    norm[norm[:, 1] > 0] *= -1
    dist = -np.einsum('ij,ij->i', norm, V[:, 0])
    good = (norm[:, 1] < -0.65) & (dist > 0.55) & (dist < 1.9)
    norm = norm[good]
    dist = dist[good]
    if not len(norm):
        return None
    scores = (np.abs(P @ norm.T + dist) < 0.045).sum(0)
    best = int(scores.argmax())
    n = norm[best]
    dd = dist[best]
    inside = np.abs(P @ n + dd) < 0.045
    for _ in range(3):
        Q = P[inside]
        if len(Q) < 200:
            return None
        center = Q.mean(0)
        _, _, vh = np.linalg.svd(Q - center, full_matrices=False)
        n = vh[-1]
        n *= -1 if n[1] > 0 else 1
        dd = -n @ center
        inside = np.abs(P @ n + dd) < 0.045
    Q = P[inside]
    uv = pixels[inside]
    fraction = float(inside.mean())
    spread = np.ptp(np.percentile(Q, [5, 95], axis=0), axis=0)
    if fraction < 0.22 or n[1] > -0.65 or (not 0.55 < dd < 1.9) or (spread[0] < 0.6) or (spread[2] < 0.5):
        return None
    return {'frame': i, 'time': float(ts[i]), 'normal_camera': n.tolist(), 'camera_ground_distance_m': float(dd), 'inliers': int(inside.sum()), 'fraction': fraction, 'residual_p95_m': float(np.percentile(np.abs(Q @ n + dd), 95)), 'holdout': int((ts[i] - ts[0]) // 4) % 5 == 4, 'inlier_pixels': uv[::max(1, len(uv) // 350)].astype(int).tolist()}
