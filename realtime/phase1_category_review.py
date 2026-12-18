"""Read-only semantic audit of ledger observations against the source recordings.

Report camera, mesh and CLIP evidence separately. A depth-projected crop is a
review view, never a new measured observation or a cabinet reference.
`corrections` and `merges` carry recommendations for entity reconciliation.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from build_memory import LEDGER
from category_review import PROMPTS, _drain_vote, _ground, _image_evidence
from instance_fusion import _area, _overlap
from memory_visual import MODEL, Clip
from railing_review import _PROMPTS as RAIL_PROMPTS
from safety_assets import _marker, _paint
from semantic_gate import PROMPTS as FACILITY_PROMPTS
from workspace_paths import PROJECT

if str(PROJECT) not in sys.path:
    sys.path.append(str(PROJECT))
from mapping.scripts.object_thumbnails import Recording, _samples, _world_points

LABELS = {
    **FACILITY_PROMPTS,
    **PROMPTS,
    **{
        k: v
        for k, v in RAIL_PROMPTS.items()
        if k not in FACILITY_PROMPTS and k not in PROMPTS
    },
    "recycling": "two side by side outdoor metal recycling bins with a round ashtray opening between them",
    "fire_label": "a red instruction label printed with fire extinguishers",
    "traffic_paint": "a painted number on a parking space",
    "direction": "an upright directional sign with an arrow",
    "handcart": "a trolley carrying a large plastic crate on wheels",
}


def _box(box, size):
    if not box or len(box) != 4:
        return None
    x, y, r, b = map(round, box)
    if min(x, y) < 0 or r > size[0] or b > size[1] or min(r - x, b - y) < 8:
        return None
    return [x, y, r, b]


def _anchor_points(recording, frame, box):
    """Back-project the central depth range of a measured static object."""
    path = recording.dataset / "depth" / f"{frame:06d}.npy"
    if not path.is_file():
        return np.empty((0, 3))
    depth = np.load(path, mmap_mode="r")
    x, y, r, b = box
    ys, xs = np.mgrid[y : b : max(1, (b - y) // 40), x : r : max(1, (r - x) // 40)]
    z = depth[ys, xs]
    valid = (z > 0.4) & (z <= 8) & np.isfinite(z)
    center = (
        valid
        & (abs(xs - (x + r) / 2) < (r - x) / 4)
        & (abs(ys - (y + b) / 2) < (b - y) / 4)
    )
    if center.sum() < 16:
        return np.empty((0, 3))
    middle = float(np.median(z[center]))
    valid &= abs(z - middle) < max(0.18, 0.06 * middle)
    if valid.mean() < 0.4:
        return np.empty((0, 3))
    uv = np.column_stack((xs[valid], ys[valid], np.ones(valid.sum())))
    camera = (uv @ np.linalg.inv(recording.intrinsics).T) * z[valid, None]
    pose = recording.poses[frame]
    return camera @ pose[:3, :3].T + pose[:3, 3]


def _candidates(row, metadata, rec, native):
    """Use observed frame indices, not Spark's one-based native frame IDs."""
    anchor = row["source_frame_path"]
    frame = int(Path(anchor).stem) if anchor and Path(anchor).stem.isdigit() else None
    box = _box(json.loads(row["bbox_2d"] or "null"), rec.image_size)
    known = {}
    if frame in rec.rgb and box:
        known[frame] = (box, "ledger")
    for v in metadata.get("review_views", []):
        b = _box(v.get("box"), rec.image_size)
        if v.get("session_id") == row["session_id"] and v.get("frame") in rec.rgb and b:
            known.setdefault(v["frame"], (b, "review"))
    for f, (b, source) in known.items():
        yield f, b, source, float(_area(b))
    node = native.get(row["native_dsg_id"], {})
    if node.get("trajectory_timestamps"):
        return
    points = _world_points((node.get("mesh") or {}).get("points", []))
    center = np.asarray(
        (node.get("bounding_box") or {}).get("world_P_center"), dtype=float
    )
    if len(points) >= 8 and center.shape == (3,) and np.isfinite(center).all():
        points += center
        source = "native_mesh_depth"
    elif known and row["mobility"] == "immovable":
        f = next(iter(known))
        points = _anchor_points(rec, f, known[f][0])
        source = "ledger_depth_projection"
    else:
        return
    if len(points) < 8:
        return
    for f in _samples(metadata.get("frames_sampled", [])):
        f = int(f)
        if f in known or f not in rec.rgb:
            continue
        crop = rec._project(f, points)
        if not crop:
            continue
        quality, b = crop
        if _box(b, rec.image_size):
            yield f, b, source, float(quality)


def _choose(candidates, rec):
    views = []
    for f, box, source, _ in sorted(
        candidates, key=lambda c: (c[2] != "ledger", c[2] != "review", -c[3], c[0])
    ):
        if not (rec.dataset / "depth" / f"{f:06d}.npy").is_file():
            continue
        pos = rec.poses[f, :3, 3]
        if any(
            abs(f - v["frame_idx"]) < 5
            or np.linalg.norm(pos - rec.poses[v["frame_idx"], :3, 3]) < 0.12
            for v in views
        ):
            continue
        views.append({"frame_idx": f, "box": box, "source": source})
        if len(views) >= 4:
            break
    return views


def _appearance(image, box, rec, frame):
    """Separate a small round red opening from a tall, partly printed label.

    Warm reflected light can tint most of a stainless cabinet orange, so
    test for white printing inside a purer red patch on the door.
    """
    x, y, r, b = box
    hue, s, v = cv2.split(cv2.cvtColor(image[y:b, x:r], cv2.COLOR_BGR2HSV))
    h, w = hue.shape
    valid = (s > 80) & (v > 60)
    colors = {
        "red": (hue < 12) | (hue > 162),
        "yellow": (hue > 12) & (hue < 38),
        "blue": (hue > 83) & (hue < 130),
    }
    ratios = {k: float((mask & valid).mean()) for k, mask in colors.items()}
    result = {
        "color": max(ratios, key=ratios.get) if max(ratios.values()) >= 0.18 else None
    }
    dark = ((hue < 10) | (hue > 165)) & (s > 85) & (v > 25)
    for a, c, dx, dy, area in cv2.connectedComponentsWithStats(dark.astype("uint8"))[2][
        1:
    ].tolist():
        if (
            0.25 < (a + dx / 2) / w < 0.78
            and 0.33 < (c + dy / 2) / h < 0.65
            and 0.04 < dx / w < 0.14
            and 0.07 < dy / h < 0.19
            and 0.55 < dx / dy < 1.35
            and area >= max(14, 0.5 * dx * dy)
        ):
            result["round_opening"] = [a + x, c + y, a + dx + x, c + dy + y]
    label = ((hue < 3) | (hue > 162)) & (s > 90) & (v > 95)
    mask = cv2.morphologyEx(
        label.astype("uint8"), cv2.MORPH_CLOSE, np.ones((4, 3), np.uint8)
    )
    white = (s < 85) & (v > 120)
    for a, c, dx, dy, area in sorted(
        cv2.connectedComponentsWithStats(mask)[2][1:].tolist(), key=lambda m: -m[4]
    ):
        if (
            0.12 < dx / w < 0.7
            and 0.2 < dy / h < 0.6
            and 0.17 < dx / dy < 0.85
            and area >= max(25, 0.32 * dx * dy)
            and white[c : c + dy, a : a + dx].mean() >= 0.06
        ):
            patch = [x + a, y + c, x + a + dx, y + c + dy]
            pts = _anchor_points(rec, frame, patch)
            if len(pts) >= 16:
                result.update(
                    printed_label=patch,
                    label_local_m=np.median(pts, axis=0).round(3).tolist(),
                )
                break
    return result


def _extract(sample, rec, transform):
    row, obs = sample
    view, crops = _image_evidence(
        row, obs, rec.dataset, rec.poses, rec.intrinsics, transform
    )
    f, box = view["frame"], view["box"]
    x, y, r, b = box
    depth = np.load(rec.dataset / "depth" / f"{f:06d}.npy", mmap_mode="r")
    patch = depth[y:b, x:r]
    valid = patch[np.isfinite(patch) & (patch > 0.3) & (patch < 25)]
    view.update(source=obs["source"], valid_ratio=round(valid.size / patch.size, 3))
    if valid.size:
        z = float(np.median(valid))
        view.update(
            depth_m=round(z, 3),
            width_m=round(float((r - x) * z / rec.intrinsics[0, 0]), 3),
            height_box_m=round(float((b - y) * z / rec.intrinsics[1, 1]), 3),
        )
        if row["class_name"] in {
            "fire_cabinet",
            "electrical_box",
            "sign",
            "temporary_sign",
            "trash_can",
            "unclassified",
            "cart",
            "car",
            "motorcycle",
            "bicycle",
        }:
            image = cv2.imread(str(rec.rgb[f]))
            red, metal = _paint(image[y:b, x:r])
            view.update(
                **_appearance(image, box, rec, f),
                marker=_marker(image, depth, box, z),
                red_ratio=round(float(red.mean()), 4),
                metal_ratio=round(float(metal.mean()), 4),
            )
    return view, crops


def _classify(samples, rec, model, text):
    """Reuse V4.1 tight, expanded and ground-rectified crops with role-specific prompts."""
    views = defaultdict(list)

    def extract(sample):
        return _extract(sample, rec, model.transform)

    def scores(vector):
        return {k: round(float(s), 5) for k, s in zip(LABELS, vector)}

    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(samples), 24):
            batch = samples[start : start + 24]
            patches = list(pool.map(extract, batch))
            encoded = model.encode(images=[p for _, crops in patches for p in crops])
            vectors = iter(encoded @ text.T)
            for (row, _), (view, crops) in zip(batch, patches):
                close, context = next(vectors), next(vectors)
                view["scores"] = scores(0.7 * close + 0.3 * context)
                view["crop"] = scores(close)
                view["context"] = scores(context)
                if len(crops) == 3:
                    view["rectified"] = scores(next(vectors))
                views[row["obs_id"]].append(view)
    return views


def _session_data(db, session, project, model, text, *, isolated):
    meta = json.loads(session["metadata_json"])
    rec = Recording(project / meta["dataset_path"])
    graph = project / meta["snapshot_dsg"]
    native = {
        str(n["id"]): n["attributes"]
        for n in json.loads(graph.read_bytes())["nodes"]
        if n["attributes"].get("type") == "KhronosObjectAttributes"
    }
    rows = [
        dict(r)
        for r in db.execute(
            """SELECT o.*, e.class_name, e.mobility FROM entity_observations o JOIN entities e USING(entity_id)
        WHERE o.session_id=? AND e.entity_kind='object' AND o.observation_kind='seen'
        ORDER BY o.obs_id""",
            (session["session_id"],),
        )
    ]
    samples = []
    for row in rows:
        evidence = json.loads(row["evidence_json"])
        if isolated:
            # An entity's current category can incorporate later visits.
            # Prefer the original observation when replaying just one visit.
            row["class_name"] = evidence.get("source_class") or row["class_name"]
            row["mobility"] = evidence.get("source_mobility") or row["mobility"]
        candidates = _candidates(row, evidence, rec, native)
        samples.extend((row, v) for v in _choose(candidates, rec))
    predictions = _classify(samples, rec, model, text)
    for row in rows:
        yield {
            **{
                k: row[k]
                for k in (
                    "session_id",
                    "entity_id",
                    "obs_id",
                    "native_dsg_id",
                    "source_frame_path",
                )
            },
            "original": row["class_name"],
            "position_m": json.loads(row["position_m"]),
            "box": json.loads(row["bbox_2d"] or "null"),
            "views": predictions[row["obs_id"]],
        }


def extract(ledger, *, project=PROJECT, device="cpu", session_id=None):
    model = Clip(device)
    with model.torch.inference_mode():
        tokens = model.tokenize(["a photo of " + p for p in LABELS.values()])
        vectors = model.model.encode_text(tokens.to(device))
        text = (
            model.torch.nn.functional.normalize(vectors.float(), dim=-1).cpu().numpy()
        )
    with closing(
        sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        sessions = list(db.execute("SELECT * FROM sessions ORDER BY seq_no"))
        selected = [
            s for s in sessions if not session_id or s["session_id"] == session_id
        ]
        if not selected:
            raise ValueError("No matching sessions")
        return [
            r
            for s in selected
            for r in _session_data(
                db, s, project, model, text, isolated=bool(session_id)
            )
        ]


def _review(row):
    cls, views = row["original"], row["views"]
    if not views:
        return "review", "no_usable_box"
    if cls == "fire_cabinet":
        if any(v.get("marker") for v in views):
            if views[0].get("height_box_m", 0) < 0.65:
                return "review", "small_reference_check_full_cabinet"
            return "keep", "cabinet_marker"
        return "review", "cabinet_marker_unverified"
    if cls in {"sign", "trash_can", "electrical_box"} and any(
        v.get("marker") or v.get("printed_label") for v in views
    ):
        return "review", "possible_cabinet_marker"
    if cls == "electrical_box" and any(v.get("round_opening") for v in views):
        return "review", "possible_recycling_bin"
    if len(views) < 2:
        return "review", "single_view"
    if cls == "drain_grate":
        n = sum(
            _ground(v) and (_drain_vote(v) >= 0 or v.get("round_cover", False))
            for v in views
        )
        return (
            ("keep", "ground_geometry") if n >= 2 else ("review", "weak_ground_support")
        )
    options = {
        "sign": ("sign", "parking", "direction", "letter", "temporary_sign", "display"),
        "temporary_sign": ("sign", "temporary_sign", "parking", "display"),
        "tree": ("tree", "potted"),
        "cart": ("cart", "handcart"),
        "railing": ("rail", "fence"),
        "lamp_post": ("lamp", "lamp_post", "pole"),
        "trash_can": ("trash_can", "bin", "waste", "recycling"),
        "car": ("car", "plate", "body"),
        "pillar": ("post", "pillar"),
    }
    if cls == "unclassified":
        return "review", "unclassified"
    accepted = options.get(cls, (cls,))
    top = Counter()
    for v in views:
        s = v["scores"]
        if max(s.values()) > max(s.get(k, 0) for k in accepted) + 0.02:
            top[max(s, key=s.get)] += 1
    if top and top.most_common(1)[0][1] > len(views) / 2:
        return "review", "competing_" + top.most_common(1)[0][0]
    return "keep", "no_consistent_contradiction"


def _projected(source, target, rec):
    anchor = source["views"][0]
    cloud = _anchor_points(rec, anchor["frame"], anchor["box"])
    hits = []
    for view in target["views"]:
        crop = rec._project(view["frame"], cloud)
        if crop is not None:
            b, p = view["box"], crop[1]
            ratio = _overlap(b, p) / max(_area(b), _area(p))
            hits.append(
                {
                    "frame": view["frame"],
                    "projected_box": p,
                    "containment": round(ratio, 4),
                }
            )
    return hits


def _bin(row):
    views = row["views"]
    return (
        len(views) >= 2
        and views[0].get("round_opening") is not None
        and all(
            not v.get("marker")
            and not v.get("printed_label")
            and v.get("red_ratio", 1) < 0.015
            for v in views
        )
        and sum(
            bool(v.get("round_opening"))
            and 0.50 < v.get("height_box_m", 0) < 1.05
            and 0.80 < v.get("width_m", 0) < 1.65
            and v["width_m"] > 1.1 * v["height_box_m"]
            for v in views
        )
        >= 2
    )


def _bin_support(rows):
    # The ashtray is small and dark. Require a repeated round opening and an
    # independently reprojected metal body plus affirmative semantic support.
    return (
        all(_bin(r) for r in rows)
        and any(v["source"] == "native_mesh_depth" for r in rows for v in r["views"])
        and any(
            v["context"]["recycling"] > 0.30
            and v["context"]["recycling"] > v["context"]["fire_cabinet"] + 0.025
            for r in rows
            for v in r["views"]
        )
    )


def _printed_centers(row):
    return [
        v["label_local_m"]
        for v in row["views"]
        if v.get("label_local_m")
        and 0.88 <= v["height_box_m"] <= 1.85
        and v["width_m"] < 1.2 * v["height_box_m"]
    ]


def _cabinet_relation(anchor, other):
    # Use actual label depth from both crops, in one session's native frame.
    # The side face and the background can have very different depth.
    a, b = _printed_centers(anchor), _printed_centers(other)
    if (
        anchor["original"] != "fire_cabinet"
        or other["original"] not in {"sign", "trash_can", "electrical_box"}
        or len(a) < 2
        or not b
        or len(b) != len(other["views"])
        or sum(bool(v.get("marker")) for v in anchor["views"]) < 2
        or not any(v["scores"]["fire_cabinet"] >= 0.29 for v in anchor["views"])
    ):
        return None
    center = np.median(a, axis=0)
    maximum = max(math.dist(p, center) for p in a + b)
    if maximum <= 0.6:
        return round(maximum, 4)
    return None


def _same_cabinet(a, b, rec):
    """Require repeated agreement of printed labels and at least one body projection.

    Nearby asset centroids can drift onto the background. The center of
    the printed label must project inside every measured label, including
    those reconstructed from a second pass over the same site.
    """
    labels = []
    for row in (a, b):
        full = [
            v
            for v in row["views"]
            if v.get("label_local_m")
            and v.get("printed_label")
            and v.get("marker")
            and 0.88 <= v.get("height_box_m", 0) <= 1.85
            and v["width_m"] < 1.2 * v["height_box_m"]
        ]
        if not full or not any(
            v["scores"].get("fire_cabinet", 0) >= 0.29 for v in full
        ):
            return None
        labels.append(full)
    views = labels[0] + labels[1]
    if len({v["frame"] for v in views}) < 4:
        return None
    centers = [np.median([v["label_local_m"] for v in side], axis=0) for side in labels]
    if math.dist(*centers) > 0.3:
        return None
    point = np.median([v["label_local_m"] for v in views], axis=0)
    radius = max(math.dist(v["label_local_m"], point) for v in views)
    if not np.isfinite(radius) or radius > 0.3:
        return None
    for v in views:
        pose = rec.poses[v["frame"]]
        uvz = rec.intrinsics @ pose[:3, :3].T @ (point - pose[:3, 3])
        if not np.isfinite(uvz).all() or uvz[2] <= 0:
            return None
        x, y = uvz[:2] / uvz[2]
        l, t, r, d = v["printed_label"]
        if not (l <= x < r and t <= y < d):
            return None
    return {
        "label_frames": sorted({v["frame"] for v in views}),
        "label_distance_m": round(math.dist(*centers), 4),
        "max_label_distance_m": round(radius, 4),
    }


def _pair(a, b, rec):
    distance = math.dist(a["position_m"], b["position_m"])
    classes = {a["original"], b["original"]}
    if a["session_id"] != b["session_id"] or a["entity_id"] == b["entity_id"]:
        return None
    if not math.isfinite(distance) or distance > (
        2.5 if classes == {"fire_cabinet"} else 1.25
    ):
        return None
    if any(not r["views"] or r["views"][0]["source"] != "ledger" for r in (a, b)):
        return None
    if any(
        p["frame"] == q["frame"] and _overlap(p["box"], q["box"]) == 0
        for p in a["views"]
        for q in b["views"]
    ):
        return None
    evidence = {
        "distance_m": round(distance, 4),
        "observations": [a["obs_id"], b["obs_id"]],
    }
    if classes == {"sign"}:
        x, y = a["views"][0], b["views"][0]
        if (
            not x.get("color")
            or x["color"] != y.get("color")
            or abs(x["frame"] - y["frame"]) < 5
        ):
            return None
        if any(
            v.get("marker") or v.get("printed_label")
            for row in (a, b)
            for v in row["views"]
        ):
            return None
        target, reason = "sign", "reciprocal_sign_surface_and_hue"
    elif classes <= {"fire_cabinet", "electrical_box", "trash_can"} and _bin_support(
        (a, b)
    ):
        target, reason = "trash_can", "reciprocal_bin_surface_and_openings"
    elif classes == {"fire_cabinet"}:
        proof = _same_cabinet(a, b, rec)
        if not proof:
            return None
        evidence.update(proof)
        target, reason = "fire_cabinet", "same_door_label_and_projected_body"
    elif "fire_cabinet" in classes:
        anchor, other = (a, b) if a["original"] == "fire_cabinet" else (b, a)
        spread = _cabinet_relation(anchor, other)
        if spread is None or distance > 0.8:
            return None
        target, reason = "fire_cabinet", "printed_door_label_depth"
        evidence["max_label_distance_m"] = spread
    else:
        return None
    fwd, rev = _projected(a, b, rec), _projected(b, a, rec)
    evidence.update(forward=fwd, reverse=rev)
    if any(h["containment"] < 0.60 for h in fwd + rev):
        return None
    if reason == "same_door_label_and_projected_body":
        if not (fwd or rev):
            return None
    elif not (fwd and rev) and (
        target != "fire_cabinet" or min(len(_printed_centers(r)) for r in (a, b)) < 2
    ):
        return None
    return target, reason, evidence


def _groups(rows, recordings):
    groups, conflicts = [], []
    by_session = defaultdict(list)
    history = defaultdict(list)
    for r in rows:
        history[r["entity_id"]].append(r)
        if r["original"] in {"fire_cabinet", "electrical_box", "trash_can", "sign"}:
            by_session[r["session_id"]].append(r)
    for sid, items in by_session.items():
        partners = defaultdict(list)
        for a, b in combinations(items, 2):
            pair = _pair(a, b, recordings[sid])
            if not pair:
                continue
            target, reason, proof = pair
            if any(
                row["original"] != target
                and any(o["session_id"] != sid for o in history[row["entity_id"]])
                for row in (a, b)
            ):
                conflicts.append({"reason": "cross_session_class_conflict", **proof})
                continue
            partners[a["entity_id"]].append((b, target, reason, proof))
            partners[b["entity_id"]].append((a, target, reason, proof))
        # Star groups require direct evidence to the anchor. An ambiguous
        # sibling cannot join two nearby assets transitively.
        used = set()

        def priority(r, partners=partners):
            return (
                -len(partners.get(r["entity_id"], [])),
                -len(history[r["entity_id"]]),
                -len(r["views"]),
                r["entity_id"],
            )

        for row in sorted(items, key=priority):
            eid = row["entity_id"]
            if eid in used or not partners[eid]:
                continue
            targets = {p[1] for p in partners[eid]}
            if len(targets) != 1:
                continue
            target = next(iter(targets))
            if target == "fire_cabinet" and row["original"] != target:
                continue
            links = [
                p
                for p in partners[eid]
                if p[0]["entity_id"] not in used
                and len(partners[p[0]["entity_id"]]) == 1
            ]
            if not links or (target != "fire_cabinet" and len(links) != 1):
                continue
            if len(links) > 1:
                centers = [p for r, *_ in links for p in _printed_centers(r)]
                if any(math.dist(p, q) > 0.60 for p, q in combinations(centers, 2)):
                    continue
            members = [eid] + [p[0]["entity_id"] for p in links]
            if len(set(members)) != len(members):
                continue
            used.update(members)
            groups.append(
                {
                    "session_id": sid,
                    "primary": eid,
                    "members": members,
                    "target": target,
                    "reason": links[0][2],
                    "evidence": [p[3] for p in links],
                }
            )
            if (
                target == "fire_cabinet"
                and row["views"][0].get("height_box_m", 0) < 0.65
            ):
                alternatives = [
                    r
                    for r, *_ in links
                    if r["original"] == target
                    and r["views"][0].get("marker")
                    and r["views"][0].get("height_box_m", 0) >= 0.88
                ]
                if alternatives:
                    groups[-1]["preferred_obs_id"] = alternatives[0]["obs_id"]
    # Multiple eligible visits cannot cast independent votes to alias the same ID twice.
    uses = Counter(e for g in groups for e in g["members"])
    return [g for g in groups if all(uses[e] == 1 for e in g["members"])], conflicts


def report(rows, ledger, project=PROJECT):
    sessions = {r["session_id"] for r in rows}
    with closing(
        sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        recordings = {
            sid: Recording(project / json.loads(meta)["dataset_path"])
            for sid, meta in db.execute("SELECT session_id,metadata_json FROM sessions")
            if sid in sessions
        }
    for r in rows:
        r["action"], r["reason"] = _review(r)
        r["target"] = r["original"]
        colors = Counter(v.get("color") for v in r["views"])
        if (
            colors
            and colors.most_common(1)[0][0]
            and colors.most_common(1)[0][1] >= max(2, len(r["views"]) * 0.75)
        ):
            r["appearance"] = {"color": colors.most_common(1)[0][0]}
    merges, conflicts = _groups(rows, recordings)
    corrections = {}
    for g in merges:
        for r in rows:
            if (
                r["session_id"] == g["session_id"]
                and r["entity_id"] in g["members"]
                and r["original"] != g["target"]
            ):
                r.update(action="suggest", reason=g["reason"], target=g["target"])
                corrections[r["entity_id"]] = {
                    "original": r["original"],
                    "target": g["target"],
                    "reason": g["reason"],
                    "evidence": sorted(
                        {obs for e in g["evidence"] for obs in e["observations"]}
                    ),
                }
    for r in rows:
        for v in r["views"]:
            for key in ("scores", "context", "crop", "rectified"):
                if key in v:
                    v[key] = dict(sorted(v[key].items(), key=lambda p: -p[1])[:5])
    summary = {}
    for sid in sorted(sessions):
        sub = [r for r in rows if r["session_id"] == sid]
        summary[sid] = {
            "observations": len(sub),
            "entities": len({r["entity_id"] for r in sub}),
            "ledger_boxes": sum(bool(r["box"]) for r in sub),
            "reviewed_views": sum(len(r["views"]) for r in sub),
            "multi_view": sum(len(r["views"]) >= 2 for r in sub),
            "without_views": sum(not r["views"] for r in sub),
            "actions": dict(Counter(r["action"] for r in sub)),
        }
    return {
        "summary": summary,
        "model": MODEL,
        "corrections": corrections,
        "merges": merges,
        "conflicts": conflicts,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--session")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".json":
        parser.error("--out must be a JSON file")
    data = report(
        extract(args.ledger, device=args.device, session_id=args.session), args.ledger
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    print(json.dumps(data["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
