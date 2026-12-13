"""Read cold inputs and match candidates in the fixed master coordinate frame."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
import re
import sqlite3

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent
PROJECT = LEGACY.parents[1]

GROUP_CLASSES = {"traffic_cone", "temporary_sign", "barrier"}
COMPATIBLE_PAIRS = {frozenset(("sign", "temporary_sign")), frozenset(("fire_cabinet", "electrical_box"))}
FIXED_RADII = {"drain_grate": 1.2, "sign": 1.2, "fire_cabinet": 1.2, "electrical_box": 1.2,
               "bench": 1.2, "pillar": 1.2, "lamp_post": 1.2}
CLASS_ZH = dict(zip(
    "car bus bicycle cart trash_can fire_cabinet electrical_box bench traffic_cone temporary_sign "
    "barrier sign drain_grate pillar lamp_post tree building railing door shelf furniture unclassified".split(),
    "汽车 大巴 自行车 手推车 垃圾桶 消防柜 电箱 长椅 路锥 临时标牌 围挡 标牌 井盖 立柱 路灯 树木 建筑 栏杆 门 货架 家具 未分类物体".split(),
))
CLASS_ZH["charging_station"] = "电动汽车充电桩"


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def read_json(path):
    return json.loads(Path(path).read_text())


def project_path(path):
    return PROJECT / path


def path_ref(path):
    path = Path(path)
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def transform(position, matrix):
    return matrix[:3, :3] @ np.asarray(position, dtype=float) + matrix[:3, 3]


def xy(a, b):
    return float(np.linalg.norm(np.asarray(a)[:2] - np.asarray(b)[:2]))


def compatible(left, right):
    left, right = canonical_class(left), canonical_class(right)
    return left == right or frozenset((left, right)) in COMPATIBLE_PAIRS


def canonical_class(name):
    return re.sub(r"[\s_-]+", "_", str(name or "").strip().casefold()).strip("_") or "unclassified"


@dataclass
class Item:
    native_id: str
    key: str
    session_id: str
    cls: str
    mobility: str
    p: np.ndarray
    desc: str
    features: dict
    interval: list[int]
    frames: list[int]
    sources: list[str]
    box: list[int] | None = None
    box_frame: int | None = None
    group: list[Item] = field(default_factory=list)
    native_ids: list[str] = field(default_factory=list)
    duplicates: list[Item] = field(default_factory=list)
    semantic_review: dict | None = None

    @property
    def label(self):
        return CLASS_ZH.get(self.cls, self.cls) + ("组" if self.group else "")


class Dataset:
    def __init__(self, config, matrix):
        self.config = config
        self.session_id = config["session_id"]
        self.root = project_path(config["dataset_path"])
        cam = read_json(self.root / "camera_info.json")
        self.k, self.width, self.height = np.array(cam["intrinsics"]), cam["width"], cam["height"]
        self.timestamps = read_json(self.root / "timestamps.json")
        self.poses = matrix @ load_poses(self.root)
        self.origins = self.poses[:, :3, 3]
        self.directions = self.poses[:, :3, 2]
        self.path_length = float(np.linalg.norm(np.diff(self.origins, axis=0), axis=1).sum())

    def rgb(self, frame):
        return self.root / "rgb" / f"{int(frame):06d}.png"

    def project(self, p):
        c = np.einsum("nji,nj->ni", self.poses[:, :3, :3], p - self.origins)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.k[0, 0] * c[:, 0] / c[:, 2] + self.k[0, 2]
            v = self.k[1, 1] * c[:, 1] / c[:, 2] + self.k[1, 2]
        z = c[:, 2]
        return u, v, z


def load_poses(path):
    return np.loadtxt(path / "pose/poses.txt").reshape(-1, 4, 4)


def snapshot_sha256(config):
    with project_path(config["snapshot_db"]).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def grate_review_status(config, sidecar):
    from grate_quality import REVIEW_VERSION
    if sidecar.get("grate_review_version") != REVIEW_VERSION or not isinstance(sidecar.get("grate_review"), dict):
        return False
    return sidecar.get("snapshot_sha256") == snapshot_sha256(config)


def fixed_near(a, b):
    radius = FIXED_RADII.get(a.cls, 0)
    return (radius > 0 and a.cls == b.cls and a.mobility == b.mobility == "immovable"
            and xy(a.p, b.p) <= radius and abs(a.p[2] - b.p[2]) <= .4)


def same_fixed_footprint(dataset, a, b):
    """Require mutual containment in measured RGB boxes and compatible surface depth."""
    if not fixed_near(a, b) or not a.box or not b.box:
        return False
    for anchor, other in ((a, b), (b, a)):
        f = anchor.box_frame
        if f is None:
            return False
        u, v, z = (axis[f] for axis in dataset.project(other.p))
        own_u, own_v, own_z = (axis[f] for axis in dataset.project(anchor.p))
        x0, y0, x1, y1 = anchor.box
        if not (z > 1 and own_z > 1 and abs(z-own_z) <= .32 and
                x0+3 <= u <= x1-3 and y0+3 <= v <= y1-3 and
                x0+3 <= own_u <= x1-3 and y0+3 <= own_v <= y1-3):
            return False
        file = dataset.root / "depth" / f"{f:06d}.npy"
        if not file.is_file():
            return False
        depth = np.load(file, mmap_mode="r")
        for px, py, expected in ((u,v,z), (own_u,own_v,own_z)):
            x, y = round(px), round(py)
            patch = depth[max(0,y-3):y+4,max(0,x-3):x+4]
            valid = patch[np.isfinite(patch) & (patch > .4)]
            if len(valid) < 12 or abs(float(np.median(valid))-expected) > .45:
                return False
    return True


def deduplicate_fixed(dataset, items, reviewed):
    by_id = {item.native_id: item for item in items}
    taken = set()
    kept = []
    approved = {canonical: [by_id[a] for a, b in reviewed.items() if b == canonical]
                for canonical in set(reviewed.values())}
    for canonical, alternatives in approved.items():
        anchor = by_id[canonical]
        if anchor.native_id in reviewed or any(not fixed_near(anchor, a) for a in alternatives):
            raise ValueError(f"Invalid reviewed fixed-facility aliases for {canonical}")
        anchor.duplicates.extend(alternatives)
        taken.update(item.native_id for item in alternatives)
    pool = [item for item in items if item.native_id not in taken]
    candidates = defaultdict(list)
    for i, item in enumerate(pool):
        for other in pool[:i]:
            if fixed_near(item, other) and same_fixed_footprint(dataset, item, other):
                candidates[item.native_id].append(other)
                candidates[other.native_id].append(item)
    for item in pool:
        if item.native_id in taken:
            continue
        peers = candidates[item.native_id]
        if len(peers) == 1 and len(candidates[peers[0].native_id]) == 1:
            peer = peers[0]
            item.duplicates.append(peer)
            item.duplicates.extend(peer.duplicates)
            taken.add(peer.native_id)
        kept.append(item)
    return kept


def snapshot(config, matrix):
    uri = project_path(config["snapshot_db"]).resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        records = defaultdict(dict)
        for kind, subject, record_id, payload in con.execute(
            "SELECT kind, subject, id, payload FROM memory_records WHERE kind IN ('source','state','meta') ORDER BY rowid"
        ):
            records[kind][record_id if kind == "source" else subject] = json.loads(payload)
    finally:
        con.close()
    viewer = {}
    if config.get("viewer_evidence_path"):
        viewer = {e["entity_subject"]: e for e in read_json(project_path(config["viewer_evidence_path"]))["objects"]}
    translations = read_json(project_path(config["desc_zh_cache"])) if config.get("desc_zh_cache") else {}
    dataset = Dataset(config, matrix)
    items = []
    for key, row in records["state"].items():
        meta = records["meta"].get(key, {})
        if meta.get("lifecycle") == "retired" or row.get("presence") in {"departed", "absent", "merged_duplicate"}:
            continue
        native = row.get("native_objects", [])
        history = sorted({int(f["frame_index"]) for obj in native for f in obj.get("history_matches", [])})
        sources, source_frames, crops = [], [], []
        for source_id in row.get("source_ids", []):
            source = records["source"].get(source_id, {})
            frame = source.get("frame_index")
            if frame is None or not dataset.rgb(frame).is_file():
                continue
            source_frames.append(frame)
            sources.append(path_ref(dataset.rgb(frame)))
            if source.get("crop_xyxy"):
                crops.append((frame, source["crop_xyxy"]))
        v = viewer.get(key, {})
        box_frame, box = crops[0] if crops else (None, None)
        if v.get("frame") is not None and v.get("box") and v.get("thumbnail_kind") in {
            "gdino_refined_crop", "tight_crop", "native_crop", "recovered_crop", "manual_corrected_crop",
        }:
            box_frame, box = int(v["frame"]), v["box"]
        frames = sorted(set(history + source_frames + ([box_frame] if box_frame is not None else [])))
        if not frames:
            raise ValueError(f"No source frame for {key}")
        cls = canonical_class(row.get("class_name"))
        desc = row.get("description") or ""
        desc_zh = translations.get(desc) or v.get("description")
        if not desc_zh or not any("\u4e00" <= c <= "\u9fff" for c in desc_zh):
            desc_zh = CLASS_ZH.get(cls, cls)
        ids = [str(obj["node_id"]) for obj in native] or [key.rsplit(":", 1)[-1]]
        p = transform(row["position_m"], matrix)
        if not np.isfinite(p).all():
            raise ValueError(f"Invalid position for {key}")
        items.append(Item(
            key.rsplit(":", 1)[-1], key, dataset.session_id, cls, row["mobility"], p,
            desc_zh, row.get("features", {}), [frames[0], frames[-1]],
            sorted({f for f in frames if 0 <= f < len(dataset.poses)}), sorted(set(sources)),
            box=box, box_frame=box_frame, native_ids=ids,
        ))
    if "expected_objects" in config and len(items) != config["expected_objects"]:
        raise ValueError(f"{dataset.session_id}: expected {config['expected_objects']} objects, got {len(items)}")
    excluded = set(config.get("rejected_background_entities", {}))
    gate = config.get("require_grate_review", False)
    if gate and not config.get("snapshot_quality_path"):
        raise ValueError("The snapshot is missing the grate-review sidecar")
    if config.get("snapshot_quality_path"):
        quality = read_json(project_path(config["snapshot_quality_path"]))
        if gate and not grate_review_status(config, quality):
            raise ValueError("The grate-review sidecar is stale or belongs to a different snapshot")
        excluded.update(quality.get("rejected_background_entities", {}))
        by_native = {}
        for item in items:
            review = quality["objects"].get(item.native_id, {})
            cls = canonical_class(review.get("class_name", item.cls))
            semantic = quality.get("grate_review", {}).get(item.key) if cls == "drain_grate" else None
            if gate and cls == "drain_grate" and item.key not in excluded:
                if not isinstance(semantic, dict) or semantic.get("verdict") not in {"pending", "rejected_paint", "verified"}:
                    raise ValueError(f"Missing grate-review decision for {item.key}")
                if semantic["verdict"] != "verified":
                    excluded.add(item.key)
                else:
                    from grate_quality import decide_grate_review
                    views = semantic.get("views", [])
                    valid_views = isinstance(views, list) and len(views) == 2 and all(
                        isinstance(v, dict) and v.get("session_id") == dataset.session_id
                        and type(v.get("frame")) is int and v["frame"] in item.frames
                        for v in views
                    )
                    if not valid_views or decide_grate_review(
                        {**semantic, "verdict": "pending"}, semantic.get("model")
                    )["verdict"] != "verified":
                        raise ValueError(f"Inconsistent verified grate evidence for {item.key}")
            if item.key in excluded:
                continue
            by_native[item.native_id] = replace(
                item, cls=cls, mobility=review.get("mobility", item.mobility), semantic_review=semantic,
                desc=review.get("desc_zh") or item.desc, box=review.get("box", item.box),
                box_frame=review.get("frame", item.box_frame),
            )
        for duplicate, preferred in quality["aliases"].items():
            if duplicate not in by_native or preferred not in by_native:
                continue
            a, b = by_native[duplicate], by_native[preferred]
            if duplicate == preferred or preferred in quality["aliases"] or not compatible(a.cls, b.cls) or xy(a.p, b.p) > 1:
                raise ValueError(f"Invalid reviewed same-visit alias {duplicate}: {preferred}")
            frames = sorted(set(a.frames + b.frames))
            by_native[preferred] = replace(b, frames=frames, interval=[frames[0], frames[-1]],
                                           native_ids=sorted(set(a.native_ids+b.native_ids)),
                                           sources=sorted(set(a.sources+b.sources)))
            del by_native[duplicate]
        items = list(by_native.values())
    items = sorted((item for item in items if item.key not in excluded), key=lambda item: item.key)
    if not config.get("skip_fixed_dedup"):
        reviewed_path = config.get("fixed_aliases_path")
        reviewed = read_json(project_path(reviewed_path)) if reviewed_path else {}
        excluded_ids = {key.rsplit(":", 1)[-1] for key in excluded}
        reviewed = {a:b for a,b in reviewed.items() if a not in excluded_ids and b not in excluded_ids}
        items = deduplicate_fixed(dataset, items, reviewed)
    return dataset, items


def split_groups(items):
    """Use complete linkage so one long chain cannot join separate dense areas."""
    singles = [item for item in items if item.cls not in GROUP_CLASSES]
    groups = []
    for cls in sorted(GROUP_CLASSES):
        clusters = [[item] for item in items if item.cls == cls]
        while True:
            candidates = [
                (max(xy(a.p, b.p) for a in left for b in right), i, j)
                for i, left in enumerate(clusters) for j, right in enumerate(clusters[:i])
            ]
            if not candidates:
                break
            distance, i, j = min(candidates)
            if distance > 10:
                break
            clusters[j].extend(clusters.pop(i))
        for members in clusters:
            if cls == "temporary_sign" and len(members) == 1:
                # A solitary temporary sign is eligible for the sign compatibility gate.
                singles.extend(members)
                continue
            first = members[0]
            frames = sorted({f for member in members for f in member.frames})
            groups.append(Item(
                first.native_id, f"group:{first.session_id}:{cls}:{first.native_id}", first.session_id,
                cls, "movable" if any(m.mobility == "movable" for m in members) else "immovable",
                np.mean([member.p for member in members], axis=0),
                f"{CLASS_ZH[cls]}组，本期物体快照检出 {len(members)} 个节点。", {},
                [frames[0], frames[-1]], frames, sorted({path for m in members for path in m.sources}),
                group=members, native_ids=[m.native_id for m in members],
            ))
    return sorted(singles, key=lambda item: item.key), sorted(groups, key=lambda item: item.key)


def similarities(a, b):
    result = {}
    for modality in ("image", "text"):
        va, vb = np.asarray(a.features.get(modality, [])), np.asarray(b.features.get(modality, []))
        if va.size and va.shape == vb.shape:
            norm = np.linalg.norm(va) * np.linalg.norm(vb)
            if norm:
                result[modality] = float(np.dot(va, vb) / norm)
    return result


def match(left, right, groups=False, position=None, exclude=()):
    """Maximize the number of gated pairs, then minimize total association cost."""
    if not left or not right:
        return {}
    n, m = len(left), len(right)
    costs = np.full((n, m + n), 1e6)
    costs[:, m:] = (n + 1) * 10
    details = {}
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            if (id(a), b.key) in exclude:
                continue
            distance = xy(position(a) if position else a.p, b.p)
            metrics = {}
            if groups:
                nearest = min(xy(x.p, y.p) for x in a.group for y in b.group)
                if a.cls != b.cls or distance > 10 or nearest > 3.5:
                    continue
                cost = 0.6 * distance / 10 + 0.4 * nearest / 3.5
                metrics["member_min_xy_m"] = nearest
            else:
                if not compatible(a.cls, b.cls) or distance > 3.5:
                    continue
                sims = similarities(a, b)
                penalty = sum(1 - s for s in sims.values()) / len(sims) if sims else 0.5
                cost = 0.65 * distance / 3.5 + 0.35 * penalty + (0.10 if a.cls != b.cls else 0)
                metrics.update(sims)
            costs[i, j] = cost
            details[i, j] = {"xy_m": distance, "cost": cost, **metrics}
    rows, columns = linear_sum_assignment(costs)
    return {j: (i, details[i, j]) for i, j in zip(rows, columns) if (i, j) in details}


def alignment(config, baseline):
    if config["seq_no"] == 1:
        return np.eye(4), 0.0, {"method": "map_v1_identity"}
    if config.get("alignment_path"):
        a = read_json(project_path(config["alignment_path"]))
        if a["source_session"] != config["session_id"] or a["target_session"] != baseline["session_id"]:
            raise ValueError("Alignment refers to different sessions")
        matrix = np.asarray(a["T_target_from_source"], dtype=float)
        residual = float(a["median_residual_m"])
        a = {**a, "method": "validated_existing_se3"}
    else:
        target = load_poses(project_path(baseline["dataset_path"]))[::5, :3, 3]
        source = load_poses(project_path(config["dataset_path"]))[::5, :3, 3]
        matrix, residual, a = fit_trajectory(source, target)
    if (
        matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
        not np.allclose(matrix[3], [0, 0, 0, 1]) or
        not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5) or
        not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-5)
    ):
        raise ValueError("Expected a rigid SE(3) transform")
    if not np.isfinite(residual) or residual < 0 or residual > config.get("max_icp_median_err", 2.5):
        raise ValueError(f"Alignment residual outside acceptance range: {residual}")
    return matrix, residual, a


def fit_trajectory(source, target):
    tree = cKDTree(target)
    center = np.median(target, axis=0)
    best = None
    for degree in range(360):
        t = np.deg2rad(degree)
        c, s = np.cos(t), np.sin(t)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        translation = center - np.median(source @ rotation.T, axis=0)
        for _ in range(3):
            moved = source @ rotation.T + translation
            _, idx = tree.query(moved)
            translation += np.median(target[idx] - moved, axis=0)
        residuals, _ = tree.query(source @ rotation.T + translation)
        score = float(np.median(residuals) + 0.25 * np.quantile(residuals, 0.75))
        if best is None or score < best[0]:
            best = score, degree, rotation, translation
    _, degree, rotation, translation = best
    for _ in range(40):
        moved = source @ rotation.T + translation
        dist, idx = tree.query(moved)
        keep = dist <= np.quantile(dist, 0.85)
        a, b = moved[keep], target[idx[keep]]
        ac, bc = a.mean(axis=0), b.mean(axis=0)
        u, _, vt = np.linalg.svd((a - ac).T @ (b - bc))
        correction = np.eye(3)
        correction[2, 2] = np.linalg.det(vt.T @ u.T)
        delta = vt.T @ correction @ u.T
        rotation = delta @ rotation
        translation = delta @ (translation - ac) + bc
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, translation
    dist, _ = tree.query(source @ rotation.T + translation)
    return matrix, float(np.median(dist)), {
        "method": "360_yaw_then_40_trimmed_se3_icp", "yaw_search_deg": degree,
        "p75_residual_m": float(np.quantile(dist, 0.75)), "inlier_ratio_2_5m": float(np.mean(dist < 2.5)),
    }
