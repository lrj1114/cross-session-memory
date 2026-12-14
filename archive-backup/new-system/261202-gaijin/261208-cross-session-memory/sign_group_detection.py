"""Recover independently measured members of a portable sign group from local RGB-D."""
from __future__ import annotations

from dataclasses import dataclass
import math
import sys

import numpy as np
from PIL import Image

from memory_inputs import LEGACY, PROJECT
from sign_group_memory import sign_site_contains


PROMPTS = (
    "a-frame parking sign",
    "portable parking sign",
    "temporary traffic sign",
    "parking sign",
)
DETECTION_THRESHOLD = .24
MEMBER_RADIUS_M = .55
MIN_VIEW_BASELINE_M = .30
MIN_MEMBER_SEPARATION_M = .45


@dataclass(frozen=True)
class Measurement:
    frame: int
    bbox: tuple[int, int, int, int]
    pixel: np.ndarray
    depth_m: float
    position_m: np.ndarray
    score: float


def _detector(device):
    for directory in (LEGACY, PROJECT / "src"):
        if str(directory) not in sys.path:
            sys.path.append(str(directory))
    from object_quality import OpenVocabularySAM2

    models = PROJECT / "daaam-runtime/models"
    return OpenVocabularySAM2(
        models / "grounding-dino-tiny", models / "sam2/sam2.1_b.pt",
        device=device, confidence=DETECTION_THRESHOLD,
    )._detect


def _project_all(dataset, point):
    camera = np.einsum("nji,nj->ni", dataset.poses[:, :3, :3], point - dataset.poses[:, :3, 3])
    pixels = camera @ dataset.k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.vstack(((pixels[:, :2] / camera[:, 2, None]).T, camera[:, 2]))


def _select_frames(dataset, site, center, axis, lateral):
    """Sample distinct viewpoints from each passage past the site."""
    half_length, half_width = site["half_length_m"], site["half_width_m"]
    points = [center + sign * half_length * axis + across * half_width * lateral + (0, 0, height)
              for sign in (-1, 1) for across in (-1, 1) for height in (-.55, .6)]
    projected = np.asarray([_project_all(dataset, point) for point in points])
    u, v, z = _project_all(dataset, center)
    origins = dataset.poses[:, :3, 3]
    # Diverse full and partial views support discovery as the camera passes the known site.
    visible = np.isfinite(dataset.poses).all(axis=(1, 2)) & np.all(projected[:, 2] > 1.0, axis=0) & (
        (projected[:, 0].max(axis=0) >= 0) & (projected[:, 0].min(axis=0) < dataset.width)
        & (projected[:, 1].max(axis=0) >= 0) & (projected[:, 1].min(axis=0) < dataset.height)
        & (z >= 2) & (z <= 10)
    )
    full = np.mean((projected[:, 0] > 12) & (projected[:, 0] < dataset.width - 12)
                   & (projected[:, 1] > 12) & (projected[:, 1] < dataset.height - 12), axis=0)
    spine = np.asarray([_project_all(dataset, center + fraction * half_length * axis)
                        for fraction in np.linspace(-.75, .75, 5)])
    row_coverage = np.mean((spine[:, 0] > 34) & (spine[:, 0] < dataset.width - 34)
                           & (spine[:, 1] > 34) & (spine[:, 1] < dataset.height - 34), axis=0)
    quality = (4 * row_coverage + 1.5 * full - abs(z - 4.5) / 5 - abs(u / dataset.width - .5)
               - abs(v / dataset.height - .55) / 4)
    limit = int(site.get("max_frames", 12))
    if limit < 1:
        raise ValueError("Sign review requires at least one candidate frame")
    visible_frames = np.flatnonzero(visible)
    passage_breaks = np.flatnonzero(np.diff(visible_frames) > 20) + 1
    passages = []
    for passage in np.split(visible_frames, passage_breaks):
        selected = []
        for frame in passage[np.argsort(-quality[passage], kind="stable")]:
            if all(np.linalg.norm(origins[frame] - origins[old]) >= MIN_VIEW_BASELINE_M for old in selected):
                selected.append(int(frame))
            if len(selected) >= limit:
                break
        if selected:
            passages.append(selected)
    passages.sort(key=lambda passage: -quality[passage[0]])
    return [passage[rank] for rank in range(limit) for passage in passages
            if rank < len(passage)][:limit], projected


def _window(dataset, projected, frame):
    u, v, z = projected[:, :, frame].T
    valid = np.isfinite(u) & np.isfinite(v) & (z > 1)
    if not np.any(valid):
        return None
    x0 = max(0, math.floor(u[valid].min()) - 18)
    y0 = max(0, math.floor(v[valid].min()) - 18)
    x1 = min(dataset.width, math.ceil(u[valid].max()) + 18)
    y1 = min(dataset.height, math.ceil(v[valid].max()) + 18)
    return (x0, y0, x1, y1) if x1 - x0 >= 40 and y1 - y0 >= 40 else None


def _measure(dataset, frame, bbox, depth, score):
    x0, y0, x1, y1 = bbox
    width, height = x1 - x0, y1 - y0
    if width < 16 or height < 24 or not .24 <= width / height <= 1.22:
        return None
    # Use the central panel, where pavement and the opening below the A-frame
    # contribute fewer pixels. The nearest well-supported band rejects backdrop.
    a, b = x0 + width // 5, x1 - width // 5
    c, d = y0 + height // 4, y0 + 3 * height // 4
    patch = depth[c:d, a:b]
    good = np.isfinite(patch) & (patch >= .45) & (patch <= 12)
    values = patch[good]
    required = max(15, int(.17 * patch.size))
    if len(values) < required:
        return None
    candidates = np.quantile(values, [.12, .25, .40, .55, .72])
    for guess in candidates:
        support = good & (abs(patch - guess) <= .13)
        if np.count_nonzero(support) >= required:
            break
    else:
        return None
    ys, xs = np.nonzero(support)
    z = float(np.median(patch[support]))
    center_distance = (xs - np.median(xs)) ** 2 + (ys - np.median(ys)) ** 2
    for index in np.argsort(center_distance, kind="stable")[:16]:
        x, y = a + xs[index], c + ys[index]
        local = depth[y - 3:y + 4, x - 3:x + 4]
        local = local[np.isfinite(local) & (local > .4)]
        if len(local) >= 10 and abs(float(np.median(local)) - z) <= .15:
            pixel = np.array([x, y])
            break
    else:
        return None
    fx, fy = dataset.k[0, 0], dataset.k[1, 1]
    if not (.15 <= width * z / fx <= 1.12 and .33 <= height * z / fy <= 1.42):
        return None
    cam = z * np.linalg.solve(dataset.k, [*pixel, 1])
    pose = dataset.poses[frame]
    point = pose[:3, :3] @ cam + pose[:3, 3]
    return Measurement(frame, bbox, pixel, z, point, score)


def _observe_frame(dataset, frame, roi, detect, inside_site):
    x0, y0, x1, y1 = roi
    frame_path = dataset.rgb(frame)
    depth_path = dataset.root / "depth" / f"{frame:06d}.npy"
    if not frame_path.is_file() or not depth_path.is_file():
        return []
    depth = np.load(depth_path, mmap_mode="r")
    if depth.shape != (dataset.height, dataset.width):
        return []
    windows = [roi]
    if x1 - x0 >= 280:
        overlap = (x1 - x0) // 6
        midpoint = (x0 + x1) // 2
        vertical_margin = (y1 - y0) // 14
        top, bottom = y0 + vertical_margin, y1 - vertical_margin
        windows += [(x0, top, midpoint + overlap, bottom), (midpoint - overlap, top, x1, bottom)]
    detections = []
    with Image.open(frame_path) as source:
        rgb = source.convert("RGB")
        for a, b, c, d in windows:
            for row in detect(np.asarray(rgb.crop((a, b, c, d))), PROMPTS):
                score = float(row["confidence"])
                if score < DETECTION_THRESHOLD or "sign" not in row["label"].casefold():
                    continue
                box = tuple(round(value) for value in np.clip(
                    np.asarray(row["bbox_xyxy"]) + [a, b, a, b],
                    [a, b, a, b], [c, d, c, d],
                ))
                if box[0] > a + 2 and box[1] > b + 2 and box[2] < c - 2 and box[3] < d - 2:
                    detections.append((score, box))
    observations = []
    for score, box in sorted(detections, key=lambda record: -record[0]):
        observation = _measure(dataset, frame, box, depth, score)
        if observation is None or not inside_site(observation.position_m):
            continue
        if any(np.linalg.norm(observation.position_m - earlier.position_m) < .35 for earlier in observations):
            continue
        observations.append(observation)
    return observations


def _project_one(dataset, frame, point):
    pose = dataset.poses[frame]
    cam = pose[:3, :3].T @ (point - pose[:3, 3])
    if cam[2] <= 0:
        return np.full(2, np.inf), cam[2]
    return (dataset.k @ cam)[:2] / cam[2], cam[2]


def _check_view(dataset, view, point):
    pixel, z = _project_one(dataset, view.frame, point)
    x0, y0, x1, y1 = view.bbox
    error_px = float(np.linalg.norm(view.pixel - pixel))
    return (z > 0 and abs(z - view.depth_m) <= .40
            and x0 - 4 <= pixel[0] <= x1 + 4 and y0 - 4 <= pixel[1] <= y1 + 4
            and error_px <= max(16, .32 * np.hypot(x1 - x0, y1 - y0))), error_px


def _independent(dataset, views):
    origins = dataset.poses[:, :3, 3]
    return any(np.linalg.norm(origins[left.frame] - origins[right.frame]) >= MIN_VIEW_BASELINE_M
               for index, left in enumerate(views) for right in views[index + 1:])


def _confirmed_members(dataset, observations):
    """Associate one observation per frame by complete-link distance, then cross-project."""
    tracks = []
    for view in sorted(observations, key=lambda row: (-row.score, row.frame, row.bbox)):
        nearby = [
            (max(np.linalg.norm(view.position_m - peer.position_m) for peer in track), idx)
            for idx, track in enumerate(tracks)
            if all(peer.frame != view.frame for peer in track)
        ]
        distance, best = min(nearby, default=(np.inf, None))
        if distance <= MEMBER_RADIUS_M:
            tracks[best].append(view)
        else:
            tracks.append([view])

    verified = []
    unresolved = 0
    for track in tracks:
        point = np.median([view.position_m for view in track], axis=0)
        inliers = [(view, error) for view in track for passed, error in [_check_view(dataset, view, point)] if passed]
        if not _independent(dataset, [view for view, _ in inliers]):
            unresolved += 1
            continue
        verified.append((point, {view.frame: (view, error) for view, error in inliers}))
    return verified, unresolved


def _union(boxes):
    return [min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes)]


def _line_error(points):
    if len(points) < 3:
        return 0.
    centered = np.asarray(points) - np.mean(points, axis=0)
    _, _, axes = np.linalg.svd(centered[:, :2], full_matrices=False)
    return float(np.abs(centered[:, :2] @ axes[1]).max())


def _site_geometry(site):
    center = np.asarray(site["center_m"], dtype=float)
    heading = np.asarray(site["axis_xy"], dtype=float)
    half_length, half_width = float(site["half_length_m"]), float(site["half_width_m"])
    if (center.shape != (3,) or heading.shape != (2,) or not np.isfinite(center).all()
            or not np.isfinite(heading).all() or np.linalg.norm(heading) < 1e-6
            or not 0 < half_length <= 10 or not 0 < half_width <= 10):
        raise ValueError("Invalid sign-group site geometry")
    axis = np.array([*(heading / np.linalg.norm(heading)), 0])
    lateral = np.array([-axis[1], axis[0], 0])

    def inside_site(point):
        return sign_site_contains(site, point)

    return center, axis, lateral, inside_site


def verify_reviewed_group(dataset, site, result):
    """Validate the geometry of reviewed raw boxes before admitting a historical group."""
    _, _, _, inside_site = _site_geometry(site)

    def evidence_box(record):
        frame = record["frame"]
        box = tuple(record["bbox"])
        if (type(frame) is not int or not 0 <= frame < len(dataset.poses)
                or not np.isfinite(dataset.poses[frame]).all() or not dataset.rgb(frame).is_file()
                or len(box) != 4 or any(type(value) is not int for value in box)
                or not (0 <= box[0] < box[2] <= dataset.width and 0 <= box[1] < box[3] <= dataset.height)):
            raise ValueError("Invalid reviewed sign evidence frame or box")
        return frame, box

    members = result["members"]
    if not members or len({member["member_key"] for member in members}) != len(members):
        raise ValueError("Reviewed sign evidence requires distinct member IDs")
    overview_frame, overview_box = evidence_box(result["thumbnail"])
    positions, overview_boxes = [], []
    for member in members:
        point = np.asarray(member["position_m"], dtype=float)
        if (point.shape != (3,) or not np.isfinite(point).all() or not inside_site(point)
                or any(np.linalg.norm(point[:2] - earlier[:2]) < MIN_MEMBER_SEPARATION_M for earlier in positions)):
            raise ValueError("Reviewed sign positions must be distinct and inside the surveyed site")
        positions.append(point)
        observations = {}
        for record in member["observations"]:
            frame, box = evidence_box(record)
            pixel = np.asarray(record["anchor_pixel"], dtype=float)
            depth_m = float(record["depth_m"])
            if (pixel.shape != (2,) or not np.isfinite(pixel).all() or not math.isfinite(depth_m)
                    or not 0 < depth_m <= 12 or frame in observations
                    or not (box[0] <= pixel[0] < box[2] and box[1] <= pixel[1] < box[3])):
                raise ValueError("Invalid reviewed sign depth anchor")
            depth = np.load(dataset.root / "depth" / f"{frame:06d}.npy", mmap_mode="r")
            if depth.shape != (dataset.height, dataset.width):
                raise ValueError("Reviewed sign RGB and depth do not share the calibrated resolution")
            x, y = np.rint(pixel).astype(int)
            patch = depth[max(0, y - 3):y + 4, max(0, x - 3):x + 4]
            valid = patch[np.isfinite(patch) & (patch > .4)]
            if len(valid) < 10 or abs(float(np.median(valid)) - depth_m) > .25:
                raise ValueError("Reviewed sign anchor is inconsistent with raw aligned depth")
            view = Measurement(frame, box, pixel, depth_m, point, 1.)
            passed, error = _check_view(dataset, view, point)
            if not passed:
                raise ValueError(f"Reviewed sign {member['member_key']} fails reprojection at frame {frame} ({error:.1f}px)")
            observations[frame] = view
        if overview_frame not in observations or not _independent(dataset, list(observations.values())):
            raise ValueError("Every sign requires an overview box and another independent calibrated view")
        member_frame, member_box = evidence_box(member)
        if member_frame not in observations or member_box != observations[member_frame].bbox:
            raise ValueError("Member thumbnail must use a reviewed sign observation")
        overview_boxes.append(observations[overview_frame].bbox)
    x0, y0, x1, y1 = _union(overview_boxes)
    if not (overview_box[0] <= x0 and overview_box[1] <= y0 and overview_box[2] >= x1 and overview_box[3] >= y1):
        raise ValueError("Sign group thumbnail must contain every member in the same image")
    return {"line_error_xy_m": _line_error(positions), "overview_frame": overview_frame}


def recover_sign_group(dataset, site, *, frame_candidates=None, device=None, detector=None):
    """Return source evidence for the actual count, or partial/unobserved for review.

    Site coordinates and axes are in the master map. A verified count requires
    usable RGB-D support from different camera viewpoints and an overview frame
    containing every recovered member. Absence of a detection is not proof of removal.
    """
    center, axis, lateral, inside_site = _site_geometry(site)
    survey_frames, projected = _select_frames(dataset, site, center, axis, lateral)
    frames = survey_frames if frame_candidates is None else list(dict.fromkeys(map(int, frame_candidates)))
    rois = {frame: _window(dataset, projected, frame) for frame in frames
            if 0 <= frame < len(dataset.poses) and np.isfinite(dataset.poses[frame]).all()}
    rois = {frame: roi for frame, roi in rois.items() if roi is not None}

    observations = []
    if rois:
        detect = detector if detector is not None else _detector(device)
        for frame, roi in rois.items():
            observations.extend(_observe_frame(dataset, frame, roi, detect, inside_site))
    verified, unresolved = _confirmed_members(dataset, observations)
    verified.sort(key=lambda record: float((record[0] - center) @ axis))
    complete_frames = set.intersection(*(set(views) for _, views in verified)) if verified else set()
    overview = max(complete_frames, default=None, key=lambda frame: (
        min(views[frame][0].score for _, views in verified), -frame,
    ))
    members = []
    for idx, (point, views) in enumerate(verified, 1):
        best, _ = max(views.values(), key=lambda record: (record[0].score, -record[1]))
        members.append({
            "member_key": f"candidate-{idx}",
            "position_m": point.tolist(),
            "frame": best.frame,
            "bbox": list(best.bbox),
            "observations": [{
                "frame": view.frame, "bbox": list(view.bbox), "anchor_pixel": view.pixel.tolist(),
                "depth_m": view.depth_m, "reprojection_px": error, "score": view.score,
            } for view, error in sorted(views.values(), key=lambda record: record[0].frame)],
        })
    thumbnail = None if overview is None else {
        "frame": overview, "bbox": _union([views[overview][0].bbox for _, views in verified]),
    }
    distinct = all(np.linalg.norm(left[:2] - right[:2]) >= MIN_MEMBER_SEPARATION_M
                   for idx, (left, _) in enumerate(verified) for right, _ in verified[idx + 1:])
    status = "verified" if thumbnail and not unresolved and distinct else "partial" if observations else "unobserved"
    return {
        "site_id": site.get("id"), "status": status, "thumbnail": thumbnail, "members": members,
        "diagnostics": {"frames": list(rois), "candidate_observations": len(observations),
                        "unconfirmed_tracks": unresolved, "line_error_xy_m": _line_error([p for p, _ in verified])},
    }


def recover_sign_groups(dataset, sites, *, device=None):
    """Share the local detector across the sites with a visible pose."""
    detector = None

    def detect(rgb, prompts):
        nonlocal detector
        if detector is None:
            detector = _detector(device)
        return detector(rgb, prompts)

    return {site_id: recover_sign_group(dataset, site, detector=detect)
            for site_id, site in sites.items()}
