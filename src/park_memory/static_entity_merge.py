"""Rebuildable identity index for the static campus map.

The source observations and registry IDs are never rewritten.  Scores are ranking
rules, not calibrated probabilities.  Complete-link constraints prevent a chain of
nearby objects from collapsing a whole row of cones into one identity.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import heapq
import json
from pathlib import Path
import re
import sqlite3

import numpy as np
from scipy.spatial import cKDTree


VERSION = "static-campus-merge-v1"
MOVING = {"人员", "车辆", "person", "vehicle"}
STOP = set("a an the with and of on in at to for is are has it its this that some one object visible appears shaped featuring surface slightly small large rectangular metal dark light colored colour color black white grey gray silver background base top bottom side front back panel frame horizontal vertical standing located near next there can be seen".split())
TYPES = [
    (r"fire extinguisher|灭火器", "extinguisher"),
    (r"fire hydrant|消火栓|消防栓", "hydrant"),
    (r"traffic cone|路锥|交通锥", "cone"),
    (r"bollard|隔离柱", "bollard"),
    (r"fenc|围栏|围挡", "fence"),
    (r"barricade|barrier|隔离设施", "barrier"),
    (r"parking|停车", "parking-sign"),
    (r"chevron|导向", "direction-sign"),
    (r"\bgate\b|大门|门禁", "gate"),
    (r"\bdoor\b|出入口", "door"),
    (r"camera|摄像头", "camera"),
    (r"\blamps?\b|\blight(?:ing|s)?\b|照明|灯", "lighting"),
]


def timestamp(value):
    if isinstance(value, (float, int)):
        return float(value)
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError):
        return None


def position(row):
    value = row.get("shared_position", row.get("position"))
    if value is None:
        return None
    a = np.asarray(value, dtype=float)
    return a if a.shape == (3,) and np.isfinite(a).all() else None


def text_signature(row):
    desc = row.get("description", "").lower()
    # Prefer the model's detailed description over broad translated labels.
    combined = desc + " " + row.get("name_zh", "")
    allowed = {"消防设施": {"extinguisher", "hydrant"},
               "隔离与施工": {"cone", "bollard", "fence", "barrier"},
               "交通与警示标识": {"parking-sign", "direction-sign"},
               "门与出入口": {"gate", "door"}, "照明设施": {"lighting"},
               "安防监控": {"camera"}}.get(row["category"])
    kind = next((name for pattern, name in TYPES if (allowed is None or name in allowed) and re.search(pattern, combined)), row.get("name_zh", row["category"]))
    if row.get('quality_validated') and row.get('visual_subtype'):
        kind = row['visual_subtype']
    tokens = set(re.findall(r"[a-z]+", desc)) - STOP
    colors = set(re.findall(r"\b(?:red|orange|yellow|green|blue|purple|brown)\b", desc))
    inscriptions = set(re.findall(r'(?:reads?|says?|lettering|number|text)\s*(?:is|of|:)?\s*["\u201c\u2018\']([^"\u201d\u2019\']+)', desc))
    if row.get('quality_validated'):
        # The source captions can call the very same clear cone a sign. Do not
        # use those hallucinated colors/letters to veto image-supported matches.
        colors = set(row.get('visual_colors') or [])
        inscriptions = set(row.get('visual_inscriptions') or [])
    return kind, tokens, colors, inscriptions


def unit_vector(value):
    if value is None:
        return None
    a = np.asarray(value, dtype=np.float32)
    norm = float(np.linalg.norm(a))
    return a / norm if a.ndim == 1 and np.isfinite(a).all() and norm > 0 else None


def annotate_merges(data, *, features=None, thresholds=(.72, .82, .9), radius_m=2.5):
    """Append a derived partition; retain the original entities and observations.

    `features` maps source_id (or observation id) to a CLIP object-crop vector.
    Without crop evidence an unreviewed pair cannot be automatically merged.
    Existing registry identities are retained, including reviewed group identities.
    """
    if radius_m <= 0 or not thresholds or any(not 0 <= t <= 1 for t in thresholds):
        raise ValueError("Positive radius and thresholds in [0, 1] are required")
    rows = data["observations"]
    originals = {a["id"]: a for a in data["entities"]}
    features = features or {}
    obs = {r["id"]: r for r in rows}
    signatures = {r["id"]: text_signature(r) for r in rows}
    vectors = {r["id"]: unit_vector(features.get(r.get("source_id"), features.get(r["id"]))) for r in rows}
    positions = {r["id"]: position(r) for r in rows}
    units = {}
    for r in rows:
        units.setdefault(r["entity_id"], []).append(r["id"])
    ids = sorted(units)
    veto_counts = Counter()
    cached = {}

    def pair(aid, bid):
        key = tuple(sorted((aid, bid)))
        if key in cached:
            return cached[key]
        a, b = obs[aid], obs[bid]
        reason = None
        if a["entity_id"] == b["entity_id"]:
            return 1., {"existing_registry_identity": True}
        if a["category"] != b["category"]:
            reason = "category"
        if (a.get('visual_scene') and a.get('visual_scene') == b.get('visual_scene')
                and a.get('visual_instance_key') and b.get('visual_instance_key')
                and a['visual_instance_key'] != b['visual_instance_key']):
            reason = 'reviewed_distinct_instances'
        ea, eb = originals.get(a["entity_id"], {}), originals.get(b["entity_id"], {})
        if ea.get('identity_lock') or eb.get('identity_lock'):
            reason = 'declared_group_boundary'
        if 'facility' in (ea.get('entity_scope'), eb.get('entity_scope')):
            reason = 'facility_identity_boundary'
        if ea.get("entity_scope", "individual") != eb.get("entity_scope", "individual"):
            reason = "group_individual"
        if a["session_id"] != b["session_id"] and a["category"] in MOVING:
            reason = "moving_object"
        qa, qb = a.get("location", {}).get("quality"), b.get("location", {}).get("quality")
        declared = [r.get("location", {}).get("coordinate_frame") for r in (a, b)]
        expected = data.get("meta", {}).get("coordinate_frame")
        if (expected and any(f and f != expected for f in declared)) or (all(declared) and declared[0] != declared[1]):
            reason = "coordinate_frame_mismatch"
        pa, pb = positions[aid], positions[bid]
        if pa is None or pb is None or qa != "stable_local" or qb != "stable_local":
            reason = "unreliable_location"
        distance = float(np.linalg.norm(pa - pb)) if pa is not None and pb is not None else float("inf")
        if distance > radius_m:
            reason = "distance"
        if a["session_id"] == b["session_id"]:
            start_a, end_a, start_b, end_b = map(timestamp, (a.get("first"), a.get("last"), b.get("first"), b.get("last")))
            # Concurrent tracks are evidence for two different physical objects.
            if None in (start_a, end_a, start_b, end_b) or max(start_a, start_b) <= min(end_a, end_b):
                reason = "concurrent_tracks"
        kind_a, words_a, colors_a, labels_a = signatures[aid]
        kind_b, words_b, colors_b, labels_b = signatures[bid]
        if kind_a != kind_b:
            reason = "subtype"
        if colors_a and colors_b and not colors_a & colors_b:
            reason = "color_conflict"
        if labels_a and labels_b and not labels_a & labels_b:
            reason = "inscription_conflict"
        va, vb = vectors[aid], vectors[bid]
        if va is None or vb is None or va.shape != vb.shape:
            reason = "missing_crop_feature"
        if reason:
            veto_counts[reason] += 1
            cached[key] = (-1., {"veto": reason})
            return cached[key]
        visual = float(np.clip(va @ vb, -1, 1))
        text = len(words_a & words_b) / max(1, len(words_a | words_b))
        # Require visual similarity independently; geometry cannot rescue bad crops.
        if visual < .78:
            veto_counts["appearance"] += 1
            cached[key] = (-1., {"veto": "appearance"})
            return cached[key]
        proximity = max(0., 1. - distance / radius_m)
        clean = a.get('quality_validated') and b.get('quality_validated')
        score = .85 * visual + .15 * proximity if clean else .72 * visual + .18 * proximity + .10 * text
        evidence = {"score": round(score, 5), "distance_m": round(distance, 3),
                    "image_cosine": round(visual, 5), "text_similarity": round(text, 5)}
        cached[key] = (score, evidence)
        return cached[key]

    # Only plausible neighbours enter the expensive all-member identity check.
    valid = [r for r in rows if positions[r["id"]] is not None]
    neighbours = cKDTree([positions[r["id"]] for r in valid]).query_pairs(radius_m) if valid else []
    candidates = set()
    for i, j in neighbours:
        a, b = valid[i], valid[j]
        if a["entity_id"] != b["entity_id"] and a["category"] == b["category"]:
            candidates.add(tuple(sorted((a["entity_id"], b["entity_id"]))))
    edges = []
    for a, b in sorted(candidates):
        checks = [(pair(x, y), x, y) for x in units[a] for y in units[b]]
        weakest = min(checks, key=lambda x: x[0][0])
        if weakest[0][0] >= min(thresholds):
            edges.append((weakest[0][0], a, b, weakest[0][1]))
    edges.sort(key=lambda x: (-x[0], x[1], x[2]))

    # One descending hierarchy means every stricter threshold refines the looser
    # partition. Each union uses ALL cross-member pairs, not single-link chaining.
    parent = {i: i for i in ids}
    members = {i: list(units[i]) for i in ids}
    sources = {i: [i] for i in ids}
    minima = {i: 1. for i in ids}
    history = {i: [] for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merges = []
    queue = [(-score, a, b) for score, a, b, _ in edges]
    heapq.heapify(queue)
    while queue:
        negative, a, b = heapq.heappop(queue)
        score = -negative
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        weakest = min(pair(x, y)[0] for x in members[ra] for y in members[rb])
        effective = min(score, weakest, minima[ra], minima[rb])
        if effective < min(thresholds):
            continue
        # Cluster growth can lower a queued edge's complete-link score. Requeue
        # it so all stronger unions are processed first (one nested hierarchy).
        if effective + 1e-9 < score:
            heapq.heappush(queue, (-effective, ra, rb))
            continue
        evidence = min((pair(x, y) for x in members[ra] for y in members[rb]), key=lambda p: p[0])[1]
        ra, rb = sorted((ra, rb))
        parent[rb] = ra
        members[ra] += members.pop(rb)
        sources[ra] += sources.pop(rb)
        minima[ra] = effective
        history[ra] += history.pop(rb) + [{"source_entity_ids": [a, b], **evidence,
                                          "complete_link_score": round(effective, 5)}]
        merges.append((effective, tuple(sorted(sources[ra]))))

    runs = []
    for threshold in sorted(set(float(t) for t in thresholds)):
        roots = {i: i for i in ids}
        def resolve(x):
            while roots[x] != x:
                roots[x] = roots[roots[x]]
                x = roots[x]
            return x
        for score, source_ids in merges:
            if score >= threshold:
                root = min(resolve(i) for i in source_ids)
                for i in source_ids:
                    roots[resolve(i)] = root
        groups = {}
        for i in ids:
            groups.setdefault(resolve(i), []).append(i)
        entities, mapping = [], {}
        for source_ids in groups.values():
            source_ids.sort()
            oids = sorted((oid for i in source_ids for oid in units[i]), key=lambda oid: (str(obs[oid].get("first", "")), oid))
            items = [obs[oid] for oid in oids]
            representative = max(items, key=lambda r: (bool(r.get("reviewed")), str(r.get("first", ""))))
            original = originals.get(representative["entity_id"], {})
            eid = source_ids[0] if len(source_ids) == 1 else "merged-" + hashlib.sha256("\n".join(source_ids).encode()).hexdigest()[:20]
            pts = [positions[oid] for oid in oids if positions[oid] is not None]
            session_ids = sorted({r["session_id"] for r in items})
            checks = [pair(x, y)[0] for ix, x in enumerate(oids) for y in oids[ix + 1:] if obs[x]["entity_id"] != obs[y]["entity_id"]]
            proofs = [h for h in history.get(find(source_ids[0]), []) if all(i in source_ids for i in h["source_entity_ids"])]
            title = original.get("name_zh", representative["name_zh"])
            if not any(r.get("reviewed") or r.get('quality_validated') for r in items) and representative["category"] == "交通与警示标识":
                arrows = sum(bool(re.search(r"arrow", r.get("description", ""), re.I) and
                                  re.search(r"paint|road|pavement|ground|floor", r.get("description", ""), re.I)) for r in items)
                if arrows > len(items) / 2:
                    title = "地面导向箭头"
            entity = {**original, "id": eid, "name_zh": original.get("name_zh", representative["name_zh"]),
                      "category": representative["category"], "observation_ids": oids,
                      "source_entity_ids": source_ids, "session_ids": session_ids,
                      "session_count": len(session_ids), "record_count": len(items),
                      "source_entity_count": len(source_ids),
                      "position": np.median(pts, axis=0).round(4).tolist() if pts else None,
                      "merge_score": round(min(checks), 5) if checks else None,
                      "reviewed": any(r.get("reviewed") for r in items),
                      "entity_scope": original.get("entity_scope", "individual"),
                      "identity_label": "位置与目标外观支持的自动合并，尚待逐条核实" if checks else original.get("identity_label", "原始实体记录"),
                      "merge_evidence": proofs}
            entity["name_zh"] = title
            entities.append(entity)
            mapping.update({oid: eid for oid in oids})
        entities.sort(key=lambda e: (-e["session_count"], e["category"], e["id"]))
        fixed = [e for e in entities if e["category"] not in MOVING]
        runs.append({"threshold": threshold, "entities": entities, "observation_entity": mapping,
                     "stats": {"source_entities": len(ids), "entities": len(entities),
                               "merged_away": len(ids) - len(entities), "static_entities": len(fixed),
                               "static_source_entities": sum(originals.get(i, {}).get("category") not in MOVING for i in ids),
                               "multi_session_entities": sum(e["session_count"] > 1 for e in entities),
                               "by_session_count": dict(Counter(e["session_count"] for e in entities)),
                               "by_category": dict(Counter(e["category"] for e in entities))}})
    data["merge"] = {"version": VERSION, "default_threshold": .82 if .82 in thresholds else min(thresholds),
                     "radius_m": radius_m, "score_is_probability": False,
                     "score_formula": ".72*crop_image_cosine + .18*(1-distance/radius) + .10*description_token_jaccard",
                     "constraints": ["same_category_and_subtype", "stable_shared_position", "complete_link_diameter",
                                     "no_concurrent_distinct_tracks", "no_cross_session_moving_objects",
                                     "no_color_or_text_conflict", "group_individual_separate", "crop_features_required"],
                     "feature_observations": sum(v is not None for v in vectors.values()),
                     "candidate_entity_pairs": len(candidates), "eligible_edges": len(edges),
                     "veto_counts": dict(veto_counts), "runs": runs}
    return data


def load_features(path):
    if not path or not Path(path).exists():
        return {}
    a = np.load(path, allow_pickle=False)
    ids = a["source_ids"] if "source_ids" in a else a["ids"]
    values = a["embeddings"] if "embeddings" in a else a["image"]
    return dict(zip(map(str, ids), values))


def attach_feature_evidence(data, feature_path, output_directory):
    """Expose the exact crop used for a score, preserving the original photo."""
    if not feature_path or not Path(feature_path).exists():
        return
    feature_path, output_directory = Path(feature_path), Path(output_directory)
    cache = np.load(feature_path, allow_pickle=False)
    if not {"observation_ids", "crop_paths"}.issubset(cache.files):
        return
    manifest_file = feature_path.resolve().parent/'appearance-records.json'
    manifest = {r['observation_id']: r for r in json.loads(manifest_file.read_text())} if manifest_file.exists() else {}
    destination = output_directory/'unified-appearance-crops'
    destination.mkdir(parents=True, exist_ok=True)
    crops = {}
    for oid, path in zip(cache['observation_ids'], cache['crop_paths']):
        oid, source = str(oid), Path(str(path)).resolve()
        if not source.is_file():
            continue
        name = hashlib.sha256(oid.encode()).hexdigest()[:24]+'.jpg'
        link = destination/name
        if link.is_symlink() and link.resolve() != source:
            link.unlink()
        if not link.exists():
            link.symlink_to(source)
        record = manifest.get(oid, {})
        crops[oid] = {'file': '/online/static-campus-crops/'+name,
                      'kind': record.get('kind', 'existing_target_crop'),
                      'source_frame': record.get('source_frame'),
                      'pixel_bbox': record.get('pixel_bbox')}
    data['merge']['appearance_crops'] = crops
    policy = feature_path.resolve().parent/'appearance-filtered-report.json'
    if policy.exists():
        data['merge']['appearance_policy'] = json.loads(policy.read_text())


def save_index(path, data):
    """Replace only the rebuildable index; no access to the source memory DB."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.sqlite3")
    if temp.exists():
        temp.unlink()
    with sqlite3.connect(temp) as db:
        db.executescript("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);"
                         "CREATE TABLE entities(threshold REAL,id TEXT,payload TEXT NOT NULL,PRIMARY KEY(threshold,id));"
                         "CREATE TABLE members(threshold REAL,observation_id TEXT,entity_id TEXT NOT NULL,PRIMARY KEY(threshold,observation_id));"
                         "CREATE TABLE observations(id TEXT PRIMARY KEY,payload TEXT NOT NULL);"
                         "CREATE TABLE exclusions(observation_id TEXT PRIMARY KEY,payload TEXT NOT NULL);")
        db.execute("INSERT INTO metadata VALUES(?,?)", ("provenance", json.dumps({k: v for k, v in data["merge"].items() if k != "runs"}, ensure_ascii=False)))
        db.executemany("INSERT INTO observations VALUES(?,?)", [(r['id'], json.dumps(r, ensure_ascii=False)) for r in data['observations']])
        db.executemany("INSERT INTO exclusions VALUES(?,?)", [(r['observation_id'], json.dumps(r, ensure_ascii=False)) for r in data.get('catalog', {}).get('exclusions', [])])
        for run in data["merge"]["runs"]:
            db.executemany("INSERT INTO entities VALUES(?,?,?)", [(run["threshold"], e["id"], json.dumps(e, ensure_ascii=False)) for e in run["entities"]])
            db.executemany("INSERT INTO members VALUES(?,?,?)", [(run["threshold"], oid, eid) for oid, eid in run["observation_entity"].items()])
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--index", type=Path)
    args = parser.parse_args()
    source = json.loads(args.data.read_text())
    if source.get('merge', {}).get('quality') or source.get('catalog', {}).get('version'):
        raise ValueError('A curated inventory must be rebuilt with static_campus_catalog and its final quality decisions')
    data = annotate_merges(source, features=load_features(args.features))
    attach_feature_evidence(data, args.features, args.output.parent)
    data["merge"]["source_json_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    data["merge"]["feature_file"] = str(args.features) if args.features else None
    data["merge"]["feature_sha256"] = hashlib.sha256(args.features.read_bytes()).hexdigest() if args.features else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    temporary.replace(args.output)
    if args.index:
        save_index(args.index, data)
    print(json.dumps({"features": data["merge"]["feature_observations"],
                      "runs": [{"threshold": r["threshold"], **r["stats"]} for r in data["merge"]["runs"]]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
