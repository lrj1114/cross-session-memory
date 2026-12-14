"""Deterministic post-mapping inspection and evidence gates for the DAAAM ledger."""

from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from itertools import combinations
import json
import math
import numpy as np

from object_quality import normalize_label


@dataclass(frozen=True)
class InspectionPolicy:
    version: str = "daaam-inspection-v1"
    tau_align_m: float = 0.30
    min_anchors: int = 3
    min_views: int = 2
    min_view_baseline_m: float = 0.25
    depth_tolerance_m: float = 0.15
    min_move_m: float = 0.60
    stable_radius_m: float = 0.35
    hypothesis_radius_m: float = 0.40
    volatility_motion_scale_m: float = 1.0
    min_match_score: float = 0.66
    min_feature_score: float = 0.88
    min_reid_margin: float = 0.08
    reid_weight_spatial: float = 0.05
    reid_weight_temporal: float = 0.20
    reid_weight_feature: float = 0.45
    reid_weight_motion: float = 0.15
    reid_weight_occlusion: float = 0.15
    reid_temporal_half_life_s: float = 7 * 86400

    def __post_init__(self):
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("policy version is required")
        for field in fields(self):
            name = field.name
            if name == "version":
                continue
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"invalid policy parameter {name}")
            if value < 0 or (name.startswith("min_") and value == 0):
                raise ValueError(f"invalid policy parameter {name}")
        if type(self.min_anchors) is not int or type(self.min_views) is not int or self.min_views < 2:
            raise ValueError("anchor and view counts must be integers, with at least two views")
        if self.reid_temporal_half_life_s <= 0 or self.min_move_m <= self.stable_radius_m:
            raise ValueError("invalid temporal or movement policy")
        if max(self.min_match_score, self.min_feature_score, self.min_reid_margin) > 1:
            raise ValueError("identity thresholds must be in [0, 1]")
        if not math.isclose(sum(self.weights), 1.0, abs_tol=1e-6):
            raise ValueError("Re-ID weights must sum to one")

    @property
    def weights(self):
        return (self.reid_weight_spatial, self.reid_weight_temporal, self.reid_weight_feature,
                self.reid_weight_motion, self.reid_weight_occlusion)


def _policy(policy=None):
    return policy if isinstance(policy, InspectionPolicy) else InspectionPolicy(**(policy or {}))


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _id(prefix, *parts):
    return f"{prefix}:{sha256(_json(parts).encode()).hexdigest()[:32]}"


def _number(value, field, minimum=None):
    if (not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value)
            or (minimum is not None and value < minimum)):
        raise ValueError(f"{field} must be a finite number in range")
    return float(value)


def _position(value, name="position_m"):
    xyz = np.asarray(value, dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError(f"{name} requires three finite world coordinates")
    return xyz


def _distance(a, b):
    return float(np.linalg.norm(_position(a) - _position(b)))


def _uniq(values):
    return sorted(set(values))


def _refs(record, name="source_ids"):
    values = record.get(name, [])
    if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"{name} must be a list of source identifiers")
    return _uniq(values)


def _by_id(records, key):
    result = {}
    for record in records:
        value = record.get(key)
        valid = (isinstance(value, str) and bool(value)) or (key == "frame_id" and type(value) is int and value >= 0)
        if not valid or value in result:
            raise ValueError(f"missing or duplicate {key}")
        result[value] = record
    return result


def _frame_ids(record):
    values = record.get("frame_ids", [])
    if not isinstance(values, list):
        raise ValueError("frame_ids must be a list")
    rows = _by_id(({"frame_id": value} for value in values), "frame_id")
    return sorted(rows, key=lambda value: (isinstance(value, str), value))


_LIKELIHOODS = {
    "NONE": (0.20, 0.85),
    "MOVE": (0.85, 0.15),
    "APPEAR": (0.70, 0.30),
    "DISAPPEAR": (0.80, 0.20),
    "RE-APPEAR": (0.75, 0.25),
}


def update_volatility(previous, evidence):
    """Apply a Bayesian update using the likelihood of the verified observation."""
    value = _number(previous, "volatility", 0)
    if value > 1 or evidence not in _LIKELIHOODS:
        raise ValueError("unsupported volatility evidence")
    if value in (0, 1):
        value = 1e-12 if value == 0 else 1 - 1e-12
    volatile, stable = _LIKELIHOODS[evidence]
    return (volatile * value) / (volatile * value + stable * (1 - value))


def check_structural_integrity(anchor_drifts_m, tau_align_m=0.30, min_anchors=3):
    if type(min_anchors) is not int or min_anchors < 1:
        raise ValueError("minimum anchor count must be a positive integer")
    drifts = [_number(value, "anchor drift", 0) for value in anchor_drifts_m]
    mean = sum(drifts) / len(drifts) if drifts else None
    threshold = _number(tau_align_m, "alignment threshold", 0)
    passed = len(drifts) >= min_anchors and mean <= threshold
    if len(drifts) < min_anchors:
        reason = "insufficient_matched_anchors"
    else:
        reason = "within_threshold" if passed else "anchor_drift_exceeds_threshold"
    return {"passed": passed, "action": "PROCEED" if passed else "SESSION_HOLD",
            "reason": reason, "mean_anchor_drift_m": mean, "tau_align_m": threshold,
            "anchor_count": len(drifts), "min_anchors": min_anchors}


def _camera(frame):
    pose = np.asarray(frame["camera_to_world"], dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("camera_to_world requires a finite 4x4 matrix")
    rotation = pose[:3, :3]
    if (not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            or not math.isclose(float(np.linalg.det(rotation)), 1, abs_tol=1e-3)):
        raise ValueError("camera_to_world must be a rigid transform")
    intrinsics = frame["intrinsics"]
    fx, fy, cx, cy = [_number(intrinsics[k], k) for k in ("fx", "fy", "cx", "cy")]
    if fx <= 0 or fy <= 0:
        raise ValueError("focal lengths must be positive")
    return pose, (fx, fy, cx, cy)


def project_visibility(position_m, frame, depth_m=None, *, tolerance_m=0.15, radius_m=0.0):
    """Classify the projected location using camera-z depth in meters."""
    pose, (fx, fy, cx, cy) = _camera(frame)
    point = pose[:3, :3].T @ (_position(position_m) - pose[:3, 3])
    if point[2] <= 0:
        return {"status": "out_of_view"}
    depth = np.asarray(frame.get("depth_m") if depth_m is None else depth_m, dtype=float)
    if depth.ndim != 2 or not depth.size:
        return {"status": "depth_unavailable"}
    u = fx * point[0] / point[2] + cx
    v = fy * point[1] / point[2] + cy
    height, width = depth.shape
    if not (0 <= u <= width - 1 and 0 <= v <= height - 1):
        return {"status": "out_of_view"}
    x, y = int(round(u)), int(round(v))
    measured = float(depth[y, x])
    if not math.isfinite(measured) or measured <= 0:
        return {"status": "invalid_depth", "pixel": [x, y]}
    tolerance = _number(tolerance_m, "depth tolerance", 0) + _number(radius_m, "object radius", 0)
    if measured < point[2] - tolerance:
        status = "occluded"
    elif measured > point[2] + tolerance:
        # A ray falling through a single depth hole or silhouette edge cannot support absence.
        stencil = depth[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
        usable = stencil[np.isfinite(stencil) & (stencil > 0)]
        if usable.size < 0.67 * stencil.size:
            status = "invalid_depth"
        elif float(usable.min()) < point[2] - tolerance:
            status = "occluded"
        elif float(usable.min()) <= point[2] + tolerance:
            status = "visible_surface"
        else:
            status = "clear_behind_prior"
    else:
        status = "visible_surface"
    return {"status": status, "pixel": [x, y], "expected_depth_m": float(point[2]),
            "measured_depth_m": measured, "camera_origin_m": pose[:3, 3].tolist()}


def _cosine(a, b):
    row, other = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if row.ndim != 1 or row.shape != other.shape or not np.isfinite(row).all() or not np.isfinite(other).all():
        return None
    denominator = float(np.linalg.norm(row) * np.linalg.norm(other))
    if not denominator or not math.isfinite(denominator):
        return None
    return max(0.0, min(1.0, 0.5 + 0.5 * float(np.dot(row, other)) / denominator))


def score_reid(previous, observation, volatility, occlusion_score=0.5, policy=None):
    policy = _policy(policy)
    distance = _distance(previous["position_m"], observation["position_m"])
    age = max(0, observation["observed_at"] - previous["valid_interval"][1])
    scale = policy.stable_radius_m + volatility * policy.volatility_motion_scale_m
    old_features = previous.get("features", {})
    new_features = observation.get("features", {})
    similarities = [_cosine(old_features[k], new_features[k]) for k in sorted(old_features.keys() & new_features.keys())]
    similarities = [value for value in similarities if value is not None]
    cues = {
        "E1_spatial": math.exp(-distance / max(scale, 1e-6)),
        "E2_temporal": 2 ** (-age / policy.reid_temporal_half_life_s),
        "E3_feature": sum(similarities) / len(similarities) if similarities else 0.5,
        "E4_motion": math.exp(-max(0, distance - scale) / max(scale + policy.min_move_m, 1e-6)),
        "E5_occlusion": occlusion_score,
    }
    return {**cues, "volatility_vt": volatility, "distance_m": distance, "shared_feature_count": len(similarities),
            "score": sum(weight * cue for weight, cue in zip(policy.weights, cues.values()))}


def _human(observation):
    return observation.get("kind") == "human" or _class(observation) in {"person", "人", "男性", "女性"}


def _fragment(observation):
    return _class(observation) in {
        "human_fragment", "vehicle_fragment", "t shirt", "coats", "person clothing", "car part", "car light", "tail light",
    }


def _mobility(row):
    if row.get("mobility") is None:
        return None
    value = row["mobility"]
    reason = row.get("mobility_reason")
    if value not in {"movable", "immovable"} or not isinstance(reason, str) or not reason.strip():
        raise ValueError("mobility requires a valid value and a documented basis")
    return value, reason


def _class(row):
    raw = str(row.get("class_name", "")).strip().casefold()
    normalized = normalize_label(raw)
    return normalized if normalized != "unclassified" else " ".join(raw.replace("_", " ").split())


def _state_position(state):
    if state.get("position_m") is not None:
        return _position(state["position_m"]).tolist()
    for hypothesis in state.get("hypotheses", []):
        if hypothesis["hypothesis_id"] == state.get("active_hypothesis_id"):
            return _position(hypothesis["position_m"]).tolist()
    return None


def _independent_views(views, policy):
    def independent(group):
        return all(a[0] != b[0] and _distance(a[1], b[1]) >= policy.min_view_baseline_m
                   for a, b in combinations(group, 2))
    return any(independent(group) for group in combinations(views, policy.min_views))


class _Inspection:
    def __init__(self, memory, segment, policy):
        self.memory = memory
        self.layers = memory.layers
        self.segment = segment
        self.policy = policy
        self.segment_id = segment["id"]
        if not isinstance(self.segment_id, str) or not self.segment_id:
            raise ValueError("inspection id is required")
        self.available = _number(segment["available"], "segment availability")
        self.map = self.layers.get(segment["map_id"])
        if self.map["kind"] != "map" or self.map["available"] > self.available:
            raise ValueError("inspection refers to an unavailable map")
        self.spatial = {"map_id": self.map["id"], "coordinate_frame": self.map["coordinate_frame"]}
        if segment.get("coordinate_frame", self.map["coordinate_frame"]) != self.map["coordinate_frame"]:
            raise ValueError("inspection coordinate frame must match the map")
        self.marker = _id("inspection", self.map["id"], self.segment_id)
        self.digest = sha256(_json([segment, asdict(policy)]).encode()).hexdigest()
        self.frames = _by_id(segment.get("frames", []), "frame_id")
        self.depths = {}
        self.observations = _by_id(segment.get("observations", []), "id")
        self.tracks = {}
        self.seen = set()
        self.sources = {}
        self.open_events = {}
        self.event_ids = []
        self.state_ids = []
        self.meta_ids = []
        self.decisions = []

    def _source(self, source_id):
        if source_id not in self.sources:
            source = self.layers.get(source_id)
            if source["kind"] != "source" or source["available"] > self.available:
                raise ValueError(f"inspection source unavailable: {source_id}")
            self.sources[source_id] = source
        return self.sources[source_id]

    def _interval(self, sources, interval=None):
        if not sources:
            raise ValueError("inspection evidence requires at least one source")
        evidence = [self._source(source_id) for source_id in sources]
        low = min(source["capture_start"] for source in evidence)
        high = max(source["capture_end"] for source in evidence)
        if interval is None:
            return [low, high]
        start, end = [_number(value, "valid interval") for value in interval]
        if not low <= start <= end <= high:
            raise ValueError("inspection interval exceeds causal evidence")
        return [start, end]

    def _review(self, record, key="review"):
        review = record.get(key) or {}
        if review.get("decision") != "accepted" or not review.get("reviewer_id") or not _refs(review):
            return None
        for source in _refs(review):
            self._source(source)
        return review

    def _zone(self, zone_id):
        if not zone_id:
            return self.spatial
        zones = self.map.get("zones", [])
        valid = zone_id in zones if isinstance(zones, dict) else any(
            zone.get("zone_id", zone.get("id")) == zone_id for zone in zones)
        if not valid:
            raise ValueError(f"unknown map zone: {zone_id}")
        return {**self.spatial, "zone_id": zone_id}

    def _alignment(self):
        anchors = self.map.get("structural_anchors", [])
        if isinstance(anchors, list):
            anchors = _by_id(anchors, "anchor_id")
        observed = _by_id(self.segment.get("anchors", []), "anchor_id")
        details = []
        for anchor_id, anchor in sorted(observed.items()):
            if anchor_id not in anchors or not _refs(anchor):
                raise ValueError("registered anchors require frozen identity and supporting evidence")
            for source_id in _refs(anchor):
                self._source(source_id)
            baseline = anchors[anchor_id]
            point = baseline["position_m"] if isinstance(baseline, dict) else baseline
            details.append({"anchor_id": anchor_id, "source_ids": _refs(anchor),
                            "drift_m": _distance(point, anchor["position_m"])})
        gate = check_structural_integrity([detail["drift_m"] for detail in details], self.policy.tau_align_m,
                                          self.policy.min_anchors)
        return {**gate, "anchors": details}

    def _frame(self, frame_id):
        frame = self.frames[frame_id]
        source = self._source(frame["source_id"])
        timestamp = _number(frame.get("timestamp", source["capture_end"]), "frame timestamp")
        if not source["capture_start"] <= timestamp <= source["capture_end"]:
            raise ValueError("frame timestamp is outside source coverage")
        _camera(frame)
        return frame, timestamp

    def _depth(self, frame_id, frame):
        if frame_id in self.depths:
            return self.depths[frame_id]
        if "depth_m" in frame:
            depth = np.asarray(frame["depth_m"], dtype=float)
        elif frame.get("depth_source_id"):
            depth_source = self._source(frame["depth_source_id"])
            frame_source = self._source(frame["source_id"])
            if (depth_source["capture_start"] > frame_source["capture_end"]
                    or frame_source["capture_start"] > depth_source["capture_end"]):
                raise ValueError("depth must have been captured with the RGB frame")
            evidence = self.memory.read_evidence(frame["depth_source_id"], as_of=self.available)
            if evidence["availability_status"] != "retained" or not evidence.get("locator"):
                return None
            path = self.memory.evidence_path(evidence["locator"])
            if path.suffix.lower() == ".npy":
                depth = np.load(path, allow_pickle=False)
            else:
                from PIL import Image
                with Image.open(path) as image:
                    depth = np.asarray(image)
            scale = frame.get("depth_scale_m", depth_source.get("depth_scale_m", 1 if depth.dtype.kind == "f" else 0.001))
            scale = _number(scale, "depth scale", 0)
            if scale == 0:
                raise ValueError("depth scale must be positive")
            depth = depth.astype(float) * scale
        else:
            return None
        self.depths[frame_id] = depth
        return depth

    def _visibility(self, state, frame_id):
        frame, timestamp = self._frame(frame_id)
        if timestamp <= state["valid_interval"][1]:
            return {"status": "before_last_observation", "frame_id": frame_id, "timestamp": timestamp,
                    "source_ids": [frame["source_id"]]}
        depth = self._depth(frame_id, frame)
        position = _state_position(state)
        if position is None or depth is None:
            result = {"status": "depth_or_position_unavailable"}
        else:
            uncertainty = state.get("uncertainty_m")
            radius = _number(state.get("radius_m", 0), "object radius", 0)
            tolerance = self.policy.depth_tolerance_m + (uncertainty if uncertainty is not None else 0)
            result = project_visibility(position, frame, depth, tolerance_m=tolerance, radius_m=radius)
        sources = [frame["source_id"]]
        if frame.get("depth_source_id"):
            sources.append(frame["depth_source_id"])
        return {**result, "frame_id": frame_id, "timestamp": timestamp, "source_ids": _uniq(sources)}

    def _persist_event(self, event, state=None, meta=None):
        if state is not None:
            self.memory.commit_change_transition(event, state, meta=meta)
            self.state_ids.append(state["id"])
        elif event["status"] == "candidate":
            self.memory.write_candidate(event)
        elif event["episode_kind"] == "action":
            self.memory.write_execution(event)
        else:
            self.memory.commit_standalone_episode(event)
        if meta is not None:
            self.meta_ids.append(meta["id"])
        self.event_ids.append(event["id"])

    def _event(self, event_type, key, sources, *, kind, status, interval=None, subject=None, previous=None, **extra):
        event_subject = subject or _id("event", self.map["id"], self.segment_id, event_type, key)
        return {"id": _id("episode", event_subject, self.segment_id, event_type, key), "kind": "episode",
                "subject": event_subject, "previous_episode_id": previous, "episode_kind": kind,
                "event_type": event_type, "status": status, "label": extra.pop("label", event_type),
                "spatial": self.spatial, "source_ids": _uniq(sources), "valid_interval": self._interval(sources, interval),
                "available": self.available, "lifecycle": "closed", "rule_version": self.policy.version,
                "segment_id": self.segment_id, "alignment_context": self.gate, **extra}

    def _meta(self, entity, previous, sources, interval, evidence, initial=None, episode_id=None):
        value = initial if previous is None else previous["volatility_vt"]
        posterior = value if evidence == "BASELINE" else update_volatility(value, evidence)
        counts = dict(previous.get("counts", {})) if previous else {}
        counts[evidence] = counts.get(evidence, 0) + 1
        record = {"id": _id("meta", self.segment_id, entity, evidence, previous["id"] if previous else None),
                "kind": "meta", "subject": entity,
                "previous_id": previous["id"] if previous else None, "available": self.available,
                "volatility_vt": posterior, "counts": counts, "evidence_label": evidence,
                "source_ids": _uniq(sources), "valid_interval": interval, "rule_version": self.policy.version}
        if episode_id:
            record["episode_ids"] = [episode_id]
        return record

    def _previous_meta(self, entity):
        return next(reversed(self.layers.records("meta", entity, as_of=self.available)), None)

    def _state(self, entity, observation, prior=None, *, action="OVERWRITE", hypotheses=None, mobility=None):
        position = _position(observation["position_m"]).tolist()
        uncertainty = observation.get("uncertainty_m")
        if uncertainty is not None:
            uncertainty = _number(uncertainty, "observation uncertainty", 0)
        chosen = {"hypothesis_id": _id("hyp", entity, self.segment_id, observation["id"]),
                  "position_m": position, "uncertainty_m": uncertainty, "confidence": observation.get("confidence", 0.5),
                  "source_ids": _refs(observation), "support_segment_ids": [self.segment_id]}
        initial, current, reason, changed = mobility
        state = {"id": _id("state", self.segment_id, entity, observation["id"]), "kind": "state",
                 "subject": entity, "field": "location_and_condition", "previous_id": prior["id"] if prior else None,
                 "available": self.available, "valid_interval": observation["valid_interval"],
                 "source_ids": _refs(observation), "status": "observed", "class_name": _class(observation),
                 "category": _class(observation),
                 "description": observation.get("description", ""),
                 "key_facility": prior.get("key_facility", False) if prior else observation.get("key_facility") is True,
                 "spatial": self._zone(observation.get("zone_id") or (prior or {}).get("spatial", {}).get("zone_id")),
                 "position_m": position, "uncertainty_m": uncertainty, "features": observation.get("features", (prior or {}).get("features", {})),
                 "radius_m": observation.get("radius_m", (prior or {}).get("radius_m", 0)), "presence": "observed",
                 "mobility_initial": initial, "mobility": current, "mobility_reason": reason, "mobility_changed": changed,
                 "update_action": action, "hypotheses": hypotheses or [chosen], "active_hypothesis_id": chosen["hypothesis_id"],
                 "transition_id": None, "rule_version": self.policy.version}
        mobility_method = observation.get("mobility_method") if prior is None else prior.get("mobility_method")
        if mobility_method:
            state["mobility_method"] = mobility_method
        if "appearance_condition" in observation:
            state["appearance_condition"] = observation["appearance_condition"]
        elif prior and "appearance_condition" in prior:
            state["appearance_condition"] = prior["appearance_condition"]
        return state

    def _observation(self, raw):
        observation = dict(raw)
        sources = _refs(observation)
        frame_ids = _frame_ids(observation)
        for frame_id in frame_ids:
            frame, _ = self._frame(frame_id)
            sources.append(frame["source_id"])
        observation["source_ids"] = _uniq(sources)
        observation["valid_interval"] = self._interval(sources, observation.get("valid_interval"))
        observation["observed_at"] = observation["valid_interval"][1]
        if "confidence" in observation:
            confidence = _number(observation["confidence"], "confidence", 0)
            if confidence > 1:
                raise ValueError("confidence must not exceed one")
        features = observation.get("features", {})
        if not isinstance(features, dict) or any(
            np.asarray(value, dtype=float).ndim != 1 or not np.isfinite(np.asarray(value, dtype=float)).all()
            for value in features.values()
        ):
            raise ValueError("observations require finite feature vectors by modality")
        return observation

    def _record_decision(self, observation, decision, entity=None, evidence=None):
        self.decisions.append({"observation_id": observation["id"], "decision": decision,
                               "entity_id": entity, "reid_evidence": evidence})
        if entity is not None and decision == "MATCH":
            self.tracks[observation["id"]] = entity
            self.seen.add(entity)

    def _read_live(self):
        rows = self.memory.read_memory({"map_id": self.map["id"]}, mode="live",
                                       as_of=self.available, budget=1_000_000)["records"]
        result = {}
        for state in rows:
            if (state.get("spatial", {}).get("map_id") == self.map["id"]
                    and state["field"] == "location_and_condition"):
                result[state["subject"]] = state
        return result

    def _match(self, observation, live):
        candidates = []
        for entity, state in sorted(live.items()):
            if _class(state) != _class(observation):
                continue
            position = _state_position(state)
            if position is None or state["valid_interval"][1] > observation["observed_at"]:
                continue
            meta = self._previous_meta(entity)
            volatility = meta["volatility_vt"] if meta else (0.05 if state.get("mobility") == "immovable" else 0.30)
            views = [self._visibility(state, frame_id)["status"] for frame_id in _frame_ids(observation)
                     if self._frame(frame_id)[1] <= observation["observed_at"]]
            visibility = 1.0 if "visible_surface" in views else 0.8 if "clear_behind_prior" in views else 0.3 if "occluded" in views else 0.5
            cues = score_reid({**state, "position_m": position}, observation, volatility, visibility, self.policy)
            candidates.append((entity, state, meta, cues))
        candidates.sort(key=lambda item: (-item[3]["score"], item[3]["distance_m"], item[0]))
        hint = observation.get("entity_id")
        review = self._review(observation, "reid_review")
        if review:
            selected = next((item for item in candidates if item[0] == hint), None)
            if selected is None:
                return "HOLD", None, candidates
            return "MATCH", selected, candidates
        if not candidates:
            return ("HOLD" if hint else "NEW-TRACK"), None, candidates
        best = candidates[0]
        nearby = [item for item in candidates if item[3]["distance_m"] <= self.policy.stable_radius_m]
        margin = best[3]["score"] - candidates[1][3]["score"] if len(candidates) > 1 else 1.0
        cues = best[3]
        feature_match = (cues["shared_feature_count"] > 0 and cues["E3_feature"] >= self.policy.min_feature_score
                         and cues["score"] >= self.policy.min_match_score and margin >= self.policy.min_reid_margin)
        stable_match = (len(nearby) == 1 and nearby[0] == best
                        and (not cues["shared_feature_count"] or cues["E3_feature"] >= 0.60))
        if (feature_match or stable_match) and hint in (None, best[0]):
            return "MATCH", best, candidates
        plausibles = [item for item in candidates if item[3]["distance_m"] <= self.policy.min_move_m
                      or (item[3]["shared_feature_count"] and item[3]["E3_feature"] >= self.policy.min_feature_score)]
        if hint or plausibles:
            return "MULTI-HYPOTHESIS", None, plausibles or candidates[:3]
        return "NEW-TRACK", None, candidates

    def _positive_views(self, observation):
        origins = []
        sources = []
        for frame_id in _frame_ids(observation):
            frame, timestamp = self._frame(frame_id)
            if not observation["valid_interval"][0] <= timestamp <= observation["observed_at"]:
                continue
            depth = self._depth(frame_id, frame)
            if depth is None:
                continue
            uncertainty = observation.get("uncertainty_m") or 0
            radius = observation.get("radius_m", 0)
            result = project_visibility(observation["position_m"], frame, depth,
                                        tolerance_m=self.policy.depth_tolerance_m + uncertainty, radius_m=radius)
            if result["status"] == "visible_surface":
                origins.append((frame["source_id"], result["camera_origin_m"]))
                sources.append(frame["source_id"])
                if frame.get("depth_source_id"):
                    sources.append(frame["depth_source_id"])
        return _uniq(sources) if _independent_views(origins, self.policy) else []

    def _motion(self, observation, entity, state):
        trajectory = []
        for point in observation.get("trajectory", []):
            sources = _refs(point)
            timestamp = _number(point["timestamp"], "trajectory timestamp")
            self._interval(sources, [timestamp, timestamp])
            trajectory.append({"position_m": _position(point["position_m"]).tolist(), "timestamp": timestamp,
                               "source_ids": sources, "uncertainty_m": _number(point.get("uncertainty_m", 0), "trajectory uncertainty", 0)})
        trajectory.sort(key=lambda item: item["timestamp"])
        if len(trajectory) < 2 or trajectory[0]["timestamp"] == trajectory[-1]["timestamp"]:
            return False
        first, last = trajectory[0], trajectory[-1]
        if first["timestamp"] < observation["valid_interval"][0] or last["timestamp"] > observation["observed_at"]:
            raise ValueError("motion trajectory is outside the observation interval")
        points = np.asarray([point["position_m"] for point in trajectory])
        max_from_start = int(np.argmax(np.linalg.norm(points - points[0], axis=1)))
        extremes = {0, len(trajectory) - 1, max_from_start, *points.argmax(axis=0), *points.argmin(axis=0)}
        point_a, point_b = max(
            combinations((trajectory[idx] for idx in sorted(extremes)), 2),
            key=lambda pair: _distance(pair[0]["position_m"], pair[1]["position_m"]),
        )
        traveled = _distance(point_a["position_m"], point_b["position_m"])
        if traveled < self.policy.min_move_m:
            return False
        review = self._review(observation, "motion_review")
        bound = traveled - point_a["uncertainty_m"] - point_b["uncertainty_m"]
        explicit_calibration = all(item.get("uncertainty_m") is not None for item in observation["trajectory"])
        confirmed = review is not None or (bound >= self.policy.min_move_m and explicit_calibration
                                          and len({source_id for item in trajectory for source_id in item["source_ids"]}) >= 2)
        sources = _uniq(_refs(observation) + [source_id for point in trajectory for source_id in point["source_ids"]] + _refs(review or {}))
        event = self._event("dynamic_object_motion", observation["id"], sources, kind="action",
                            status="inferred" if confirmed else "candidate", interval=[first["timestamp"], last["timestamp"]],
                            participants=[entity], involved_objects=[{"entity_id": entity, "role": "moving_object", "mobility": state["mobility"]}],
                            actions=[observation.get("motion_action") or "observed_motion"], trajectory=trajectory,
                            displacement_m=traveled, review=review, label="可移动物体运动")
        self._persist_event(event)
        return event if confirmed else None

    def _new_track(self, observation, live):
        mobility = _mobility(observation)
        if mobility is None:
            self._record_decision(observation, "HOLD")
            event = self._event("new_track_candidate", observation["id"], _refs(observation), kind="change",
                                status="candidate", interval=observation["valid_interval"], lifecycle="open",
                                transition={"reason": "mobility_initial_missing", "rule_version": self.policy.version},
                                observation_id=observation["id"], occurrence={"mode": "unknown"})
            self._persist_event(event)
            return
        entity = _id("entity", self.map["id"], self.segment_id, observation["id"])
        initial, reason = mobility
        state = self._state(entity, observation, mobility=(initial, initial, reason, False))
        meta = self._meta(entity, None, state["source_ids"], state["valid_interval"], "BASELINE", 0.05 if initial == "immovable" else 0.30)
        self.memory.write_state(state, meta=meta)
        self.state_ids.append(state["id"])
        self.meta_ids.append(meta["id"])
        live[entity] = state
        self.tracks[observation["id"]] = entity
        self.seen.add(entity)
        self._record_decision(observation, "NEW-TRACK", entity)
        motion = self._motion(observation, entity, state) if initial == "movable" else None
        if motion:
            motion_meta = self._meta(entity, meta, motion["source_ids"], observation["valid_interval"],
                                     "MOVE", episode_id=motion["id"])
            self.memory.write_meta(motion_meta)
            self.meta_ids.append(motion_meta["id"])

    def _identity_candidate(self, observation, decision, candidates):
        alternatives = [{"entity_id": entity, "reid_evidence": cues} for entity, _, _, cues in candidates]
        self._record_decision(observation, decision, evidence=alternatives)
        identity_review = self._review(observation, "reid_review")
        event = self._event("entity_identity_candidate", observation["id"], _refs(observation) + _refs(identity_review or {}), kind="change",
                            status="candidate", interval=observation["valid_interval"], lifecycle="open",
                            transition={"reason": decision, "rule_version": self.policy.version},
                            hypotheses=alternatives,
                            conflict_resolution={"decision": "coexist" if alternatives else "await_observation"},
                            observation_id=observation["id"], occurrence={"mode": "unknown"}, reid_review=identity_review)
        self._persist_event(event)

    def _hypotheses(self, prior, observation):
        prior_position = _state_position(prior)
        active = prior.get("active_hypothesis_id") or _id("hyp", prior["id"], "prior")
        existing = [dict(hypothesis) for hypothesis in prior.get("hypotheses", [])]
        if not any(hypothesis["hypothesis_id"] == active for hypothesis in existing):
            existing.insert(0, {"hypothesis_id": active, "position_m": prior_position,
                                "uncertainty_m": prior.get("uncertainty_m"), "confidence": 0.5,
                                "source_ids": prior["source_ids"], "support_segment_ids": []})
        position = observation["position_m"]
        condition = observation.get("appearance_condition")
        match = next((hypothesis for hypothesis in existing if hypothesis["hypothesis_id"] != active
                      and _distance(hypothesis["position_m"], position) <= self.policy.hypothesis_radius_m
                      and hypothesis.get("appearance_condition") == condition), None)
        previous_sources = []
        if match is None:
            match = {"hypothesis_id": _id("hyp", prior["subject"], self.segment_id, observation["id"]),
                     "position_m": position, "uncertainty_m": observation.get("uncertainty_m"),
                     "confidence": observation.get("confidence", 0.5), "appearance_condition": condition,
                     "source_ids": [], "support_segment_ids": []}
            existing.append(match)
        elif observation.get("uncertainty_m") is not None and match.get("uncertainty_m") is not None:
            previous_sources = match.get("source_ids", [])
        match["source_ids"] = _uniq(match.get("source_ids", []) + _refs(observation))
        match["support_segment_ids"] = _uniq(match.get("support_segment_ids", []) + [self.segment_id])
        return existing, active, match, previous_sources

    def _change(self, observation, live, entity, prior, previous_meta, cues):
        initial = prior["mobility_initial"]
        current = prior["mobility"]
        mobility = (initial, current, prior["mobility_reason"], prior["mobility_changed"])
        active_state = self._last_active(prior)
        active_hypothesis = next((item for item in active_state.get("hypotheses", [])
                                  if item["hypothesis_id"] == active_state.get("active_hypothesis_id")), {})
        old_uncertainty = active_state.get("uncertainty_m", active_hypothesis.get("uncertainty_m"))
        new_uncertainty = observation.get("uncertainty_m")
        review = self._review(observation)
        review_ids = _refs(review or {})
        reviewed_attributes = set(review.get("attributes", [])) if review else set()
        if review and review.get("attribute"):
            reviewed_attributes.add(review["attribute"])
        move_review = review is not None and (not reviewed_attributes or bool(reviewed_attributes & {"position", "position_m", "location", "mobility"}))
        if move_review and old_uncertainty is None:
            old_uncertainty = review.get("prior_uncertainty_m")
        if move_review and new_uncertainty is None:
            new_uncertainty = review.get("current_uncertainty_m")
        distance = cues["distance_m"]
        if old_uncertainty is not None and new_uncertainty is not None:
            error = _number(old_uncertainty, "prior uncertainty", 0) + _number(new_uncertainty, "observation uncertainty", 0)
        else:
            error = None
        returned = prior.get("presence") == "absent_at_prior" and distance <= self.policy.stable_radius_m
        calibrated_move = error is not None and distance - error >= self.policy.min_move_m
        movement_signal = distance >= self.policy.min_move_m
        condition = observation.get("appearance_condition")
        before_condition = prior.get("appearance_condition")
        changed_condition = condition is not None and before_condition is not None and condition != before_condition
        if changed_condition:
            before_observation = self._last_active(prior)
            before_condition = before_observation.get("appearance_condition")
            changed_condition = before_condition is not None and condition != before_condition
        positive_sources = self._positive_views(observation) if calibrated_move else []
        hypotheses, active, hypothesis, repeated_sources = self._hypotheses(prior, observation)
        repeated = len(hypothesis["support_segment_ids"]) >= 2 and bool(set(repeated_sources) - set(_refs(observation)))
        condition_review = "appearance_condition" in reviewed_attributes
        support_move = calibrated_move and (move_review or positive_sources or repeated)
        support_change = changed_condition and condition_review
        motion = self._motion(observation, entity, prior) if current == "movable" else None
        if movement_signal and not support_move:
            support_change = False
        if support_move or support_change or returned:
            changed_mobility = bool(support_move and initial == "immovable" and current == "immovable")
            if changed_mobility:
                mobility = (initial, "movable", "配准后的三维位移超出测量误差并获得独立证据支持", True)
            event_type = ("immovable_object_moved" if changed_mobility else "facility_relocated") if support_move else (
                "facility_appearance_changed" if support_change else "facility_reobserved_after_absence")
            evidence_label = "MOVE" if support_move else "RE-APPEAR" if returned else "NONE"
            current_obs = dict(observation)
            if support_move and current_obs.get("uncertainty_m") is None:
                current_obs["uncertainty_m"] = new_uncertainty
            if "appearance_condition" in current_obs and not (support_change or before_condition is None and condition_review):
                del current_obs["appearance_condition"]
            state = self._state(entity, current_obs, prior, mobility=mobility)
            self._write_change(observation, live, prior, previous_meta, cues, state, event_type, evidence_label,
                               "inferred", review, positive_sources + (repeated_sources if repeated else []),
                               priority="high" if changed_mobility else "normal",
                               measurement={"distance_m": distance, "error_m": error, "before_condition": before_condition,
                                            "after_condition": condition if support_change else None})
        elif movement_signal or changed_condition:
            state = self._state(entity, observation, prior, action="MULTI-HYPOTHESIS", hypotheses=hypotheses, mobility=mobility)
            state.update(position_m=_state_position(prior), uncertainty_m=old_uncertainty,
                         active_hypothesis_id=active, status="conflicting", presence=prior.get("presence", "observed"),
                         description=prior.get("description", ""), features=prior.get("features", {}),
                         radius_m=prior.get("radius_m", 0),
                         source_ids=_uniq(state["source_ids"] + prior["source_ids"]))
            if "appearance_condition" in prior:
                state["appearance_condition"] = prior["appearance_condition"]
            else:
                state.pop("appearance_condition", None)
            state["active_observation_id"] = self._last_active(prior)["id"]
            self._write_change(observation, live, prior, previous_meta, cues, state, "facility_change_candidate", None,
                               "candidate", review, [], hypotheses=hypotheses,
                               conflict_resolution={"decision": "coexist"},
                               measurement={"distance_m": distance, "error_m": error, "before_condition": before_condition,
                                            "after_condition": condition})
            if motion:
                meta = self._meta(entity, previous_meta, motion["source_ids"], observation["valid_interval"], "MOVE",
                                  0.30, episode_id=motion["id"])
                self.memory.write_meta(meta)
                self.meta_ids.append(meta["id"])
        else:
            if distance > self.policy.stable_radius_m and motion is None:
                return
            evidence = "MOVE" if motion else "NONE"
            metadata_sources = motion["source_ids"] if motion else _refs(observation) + review_ids
            meta = self._meta(entity, previous_meta, metadata_sources, observation["valid_interval"], evidence,
                              0.05 if prior["mobility"] == "immovable" else 0.30, episode_id=motion["id"] if motion else None)
            if before_condition is None and condition is not None and condition_review:
                state = self._state(entity, observation, prior, mobility=mobility)
                state["source_ids"] = _uniq(state["source_ids"] + review_ids)
                self.memory.write_state(state, meta=meta)
                self.state_ids.append(state["id"])
                live[entity] = state
            else:
                self.memory.write_meta(meta)
            self.meta_ids.append(meta["id"])

    def _last_active(self, state):
        active = state.get("active_observation_id")
        return self.layers.get(active) if active else state

    def _write_change(self, observation, live, prior, previous_meta, cues, state, event_type, evidence_label,
                      status, review, supporting_sources, **extra):
        active = self._last_active(prior)
        before_end = active["valid_interval"][1]
        before_sources = active["source_ids"]
        first_seen = observation["observed_at"]
        after_start = observation["valid_interval"][0]
        if previous_meta and previous_meta.get("evidence_label") == "NONE":
            stable_end = previous_meta.get("valid_interval", [None, None])[1]
            if stable_end is not None and before_end < stable_end < after_start:
                before_end = stable_end
                before_sources = _uniq(before_sources + previous_meta["source_ids"])
        start = min(before_end, first_seen)
        identity_review = self._review(observation, "reid_review")
        sources = _uniq(prior["source_ids"] + before_sources + state["source_ids"] +
                        _refs(review or {}) + _refs(identity_review or {}) + supporting_sources)
        transition = {"before_state_id": prior["id"], "after_state_id": state["id"],
                      "before": active.get("presence", "observed"), "after": state["presence"],
                      "rule_version": self.policy.version}
        occurrence = ({"mode": "between_observations", "after": before_end, "by": after_start}
                      if before_end < after_start and status != "candidate" else {"mode": "unknown"})
        event = self._event(event_type, observation["id"], sources, kind="change", status=status,
                            interval=[start, first_seen], participants=[state["subject"]], transition=transition,
                            evidence_roles={"before": before_sources, "after": _refs(observation),
                                            "review": _refs(review or {}), "identity_review": _refs(identity_review or {}),
                                            "support": _uniq(supporting_sources)},
                            occurrence=occurrence, first_observed_at=first_seen, reid_evidence=cues, review=review,
                            reid_review=identity_review,
                            lifecycle="open", spatial=state["spatial"], **extra)
        meta = self._meta(state["subject"], previous_meta, sources, [start, first_seen], evidence_label,
                          0.05 if prior["mobility"] == "immovable" else 0.30,
                          episode_id=event["id"]) if evidence_label else None
        self._persist_event(event, state, meta)
        live[state["subject"]] = state

    def _object(self, observation, live):
        if _fragment(observation):
            self._record_decision(observation, "EXCLUDED_FRAGMENT")
            return
        if not _class(observation) or observation.get("position_m") is None:
            self._record_decision(observation, "HOLD")
            return
        _position(observation["position_m"])
        decision, selected, candidates = self._match(observation, live)
        if decision == "NEW-TRACK":
            self._new_track(observation, live)
        elif decision == "MATCH":
            entity, state, meta, cues = selected
            self._record_decision(observation, decision, entity, cues)
            self._change(observation, live, entity, state, meta, cues)
        else:
            self._identity_candidate(observation, decision, candidates)

    def _person(self, observation, live):
        participants = {}
        unresolved = []
        for reference in observation.get("involved_objects", []):
            entity = reference.get("entity_id") or self.tracks.get(reference.get("observation_id"))
            if entity not in live:
                unresolved.append(reference)
                continue
            participants[entity] = {"entity_id": entity, "role": reference.get("role", "involved_object"),
                                    "mobility": live[entity]["mobility"]}
        action = observation.get("action") or "出现；动作待判定"
        event = self._event(
            "human_object_interaction" if participants else "human_activity", observation["id"],
            _refs(observation), kind="action", status="observed", interval=observation["valid_interval"],
            actor={"kind": "human", "description": observation.get("description") or "检测到人员"},
            action=action, actions=[action], participants=sorted(participants), involved_objects=list(participants.values()),
            unresolved_object_references=unresolved, spatial=self._zone(observation.get("zone_id")),
            label=observation.get("description") or "人员活动",
        )
        self._persist_event(event)
        self._record_decision(observation, "EPISODE")

    def _coverage_gap(self, key, sources, *, reasons, participants=None, spatial=None, visibility=None):
        event = self._event("coverage_gap", key, sources, kind="coverage_gap", status="unknown",
                            participants=participants or [], spatial=spatial or self.spatial, observation_state="unknown",
                            visibility=visibility or [], reasons=reasons, lifecycle="open",
                            label="缺少核验覆盖，现场状态未知")
        self._persist_event(event)

    def _absence(self, check, live):
        entity = check["entity_id"]
        if entity not in live:
            raise ValueError(f"absence check refers to unknown entity: {entity}")
        if entity in self.seen:
            return
        prior = live[entity]
        active = self._last_active(prior)
        if prior.get("presence") == "absent_at_prior":
            # Revisit source rows remain available. An absence state certifies only its original visit.
            return
        views = []
        qualified = []
        views_by_frame = _by_id(check.get("views", []), "frame_id")
        for frame_id in _frame_ids({"frame_ids": list(views_by_frame)}):
            view = views_by_frame[frame_id]
            visibility = self._visibility(active, frame_id)
            negative = (visibility["status"] == "clear_behind_prior" and view.get("detector_opportunity") is True
                        and view.get("negative_evidence") is True)
            views.append({**visibility, "negative_evidence_eligible": negative})
            if negative:
                qualified.append(visibility)
        review = self._review(check)
        sources = _uniq(_refs(check) + _refs(review or {}) +
                        [source_id for visibility in views for source_id in visibility["source_ids"]])
        spatial = prior["spatial"]
        if not sources:
            sources = self.segment_sources
        if not _independent_views([(self.frames[view["frame_id"]]["source_id"], view["camera_origin_m"])
                                   for view in qualified], self.policy):
            self._coverage_gap(f"absence:{entity}", sources,
                               reasons=["insufficient_independent_unoccluded_negative_views"],
                               participants=[entity], spatial=spatial, visibility=views)
            return
        times = [view["timestamp"] for view in qualified]
        sources = _uniq([source_id for view in qualified for source_id in view["source_ids"]] + _refs(review or {}))
        observation = {"id": f"absence:{entity}", "position_m": _state_position(active),
                       "observed_at": max(times), "valid_interval": [min(times), max(times)],
                       "source_ids": sources, "uncertainty_m": active.get("uncertainty_m"),
                       "class_name": prior["class_name"]}
        state = self._state(entity, observation, prior, mobility=(prior["mobility_initial"], prior["mobility"],
                            prior["mobility_reason"], prior["mobility_changed"]))
        state.update(presence="absent_at_prior", status="inferred", last_positive_state_id=active["id"],
                     prior_location_last_observed_at=active["valid_interval"][1],
                     prior_location_absence_confirmed_at=observation["observed_at"])
        self._write_change(observation, live, prior, self._previous_meta(entity), None, state, "facility_absent_at_prior",
                           "DISAPPEAR", "inferred", review, [], visibility=views,
                           observation_state="absent_at_prior", label="设施在原位置缺席")

    def _passage(self, check):
        zone = check["zone_id"]
        spatial = self._zone(zone)
        if self.layers.get(zone).get("critical") is False:
            self._record_decision({"id": check.get("id", zone)}, "IGNORED_NONCRITICAL_PASSAGE")
            return
        status = check.get("status")
        if status not in {"blocked", "clear", "unknown"}:
            raise ValueError("passage status must be blocked, clear or unknown")
        review = self._review(check)
        sources = _refs(check) + _refs(review or {})
        origins = []
        for frame_id in _frame_ids(check):
            frame, _ = self._frame(frame_id)
            pose, _ = _camera(frame)
            origins.append((frame["source_id"], pose[:3, 3].tolist()))
            sources.append(frame["source_id"])
        key = check.get("id", zone)
        if status == "unknown" or (review is None and not _independent_views(origins, self.policy)):
            self._coverage_gap(f"passage:{key}", _uniq(sources) or self.segment_sources,
                               reasons=["insufficient_passage_evidence"], spatial=spatial)
            return
        if not sources:
            raise ValueError("passage change requires current evidence")
        previous = self.open_events.get(("passage_blocked", zone))
        if status == "clear" and previous is None:
            return
        # Explicit review frames may be available later than the physical inspection.
        interval = self._interval(_refs(check) or sources, check.get("valid_interval"))
        if previous is not None and interval[0] < previous["valid_interval"][1]:
            raise ValueError("passage revision must follow its previous visit")
        event_type = "passage_blocked" if status == "blocked" else "passage_recovered"
        event = self._event(
            event_type, key, sources, kind="change", status="inferred", interval=interval,
            subject=previous["subject"] if previous else None, previous=previous["id"] if previous else None,
            spatial=spatial, lifecycle="open" if status == "blocked" else "resolved",
            transition={"before": "blocked_at_last_visit" if previous else "unknown",
                        "after": status, "rule_version": self.policy.version},
            passage_status=status, between_visits="unknown", review=review, occurrence={"mode": "unknown"},
            label="通道受阻" if status == "blocked" else "通道复访已恢复通行",
        )
        self._persist_event(event)
        prior_meta = self._previous_meta(zone)
        meta = self._meta(zone, prior_meta, _uniq(sources), interval, "NONE" if previous and status == "blocked" else "MOVE",
                          0.10, episode_id=event["id"])
        counts = dict(prior_meta.get("passage_counts", {})) if prior_meta else {}
        visit = "blocked_visits" if status == "blocked" else "recovery_visits"
        counts[visit] = counts.get(visit, 0) + 1
        if previous is None:
            counts["blocked_episodes"] = counts.get("blocked_episodes", 0) + 1
        meta.update(metric="passage_frequency", passage_counts=counts)
        self.memory.write_meta(meta)
        self.meta_ids.append(meta["id"])
        if status == "blocked":
            self.open_events[("passage_blocked", zone)] = event
        else:
            self.open_events.pop(("passage_blocked", zone), None)

    def _candidate_proposal(self, proposal, live):
        action = proposal.get("operation", proposal.get("op"))
        if action not in {"ADD", "EDIT", "REMOVE"}:
            raise ValueError("VLM proposal must use ADD, EDIT or REMOVE")
        entity = proposal.get("entity_id")
        sources = _refs(proposal)
        visibility = []
        if entity in live and action in {"EDIT", "REMOVE"}:
            visibility = [self._visibility(self._last_active(live[entity]), frame_id)
                          for frame_id in _frame_ids(proposal)]
            sources += [source_id for row in visibility for source_id in row["source_ids"]]
        visible = any(row["status"] in {"clear_behind_prior", "visible_surface"} for row in visibility)
        if action in {"EDIT", "REMOVE"} and not visible:
            disposition = "await_observation"
        else:
            disposition = "pending_verification"
        event = self._event(
            "vlm_change_proposal", proposal["id"], _uniq(sources), kind="change", status="candidate",
            participants=[entity] if entity in live else [], lifecycle="open",
            transition={"rule_version": self.policy.version, "reason": "unverified_vlm_proposal"},
            proposal={**proposal, "operation": action, "disposition": disposition}, visibility=visibility,
            occurrence={"mode": "unknown"}, label="待核验的视觉变更提案",
        )
        self._persist_event(event)

    def _record_source_rows(self):
        for _, source in sorted(_by_id(self.segment.get("source_records", []), "id").items()):
            if source["available"] > self.available:
                raise ValueError("inspection cannot register evidence available only in the future")
            self.memory.write_observation(source)
        sources = _refs(self.segment)
        sources.extend(source["id"] for source in self.segment.get("source_records", []))
        for frame in self.frames.values():
            sources.append(frame["source_id"])
            if frame.get("depth_source_id"):
                sources.append(frame["depth_source_id"])
        for anchor in self.segment.get("anchors", []):
            sources.extend(_refs(anchor))
        for obs in self.observations.values():
            sources.extend(_refs(obs))
        for name in ("passages", "proposals", "absence_checks"):
            for row in self.segment.get(name, []):
                sources.extend(_refs(row))
        self.segment_sources = _uniq(sources)
        self._interval(self.segment_sources)

    def run(self):
        try:
            marker = self.layers.get(self.marker)
        except KeyError:
            marker = None
        if marker:
            if marker["input_sha256"] != self.digest:
                raise ValueError("inspection segment id has different immutable input or rules")
            return marker["result"]
        if any(row.get("audit_type") == "inspection" and row.get("map_id") == self.map["id"]
               and row["available"] >= self.available for row in self.layers.records("audit")):
            raise ValueError("inspection segments for a map must have strictly increasing availability")
        self._record_source_rows()
        self.gate = self._alignment()
        if not self.gate["passed"]:
            event = self._event("alignment_hold", self.segment_id, self.segment_sources,
                                kind="alignment_hold", status="unknown", lifecycle="open",
                                label="配准门控暂停本段状态写入", observation_state="unknown")
            self._persist_event(event)
        else:
            live = self._read_live()
            latest_episodes = {}
            for row in self.layers.records("episode", as_of=self.available):
                latest_episodes[row["subject"]] = row
            self.open_events = {(row["event_type"], row["spatial"].get("zone_id")): row
                                for row in latest_episodes.values()
                                if row.get("event_type") == "passage_blocked" and row.get("lifecycle") == "open"
                                and row.get("spatial", {}).get("map_id") == self.map["id"]}
            observations = sorted((self._observation(row) for row in self.observations.values()),
                                  key=lambda row: (row["observed_at"], row["id"]))
            for observation in observations:
                if not _human(observation):
                    self._object(observation, live)
            for observation in observations:
                if _human(observation):
                    self._person(observation, live)
            for _, check in sorted(_by_id(self.segment.get("absence_checks", []), "entity_id").items()):
                self._absence(check, live)
            for check in self.segment.get("passages", []):
                self._passage(check)
            for _, proposal in sorted(_by_id(self.segment.get("proposals", []), "id").items()):
                self._candidate_proposal(proposal, live)
        result = {"segment_id": self.segment_id, "map_id": self.map["id"], "rule_version": self.policy.version,
                  "available": self.available, "alignment": self.gate, "session_hold": not self.gate["passed"],
                  "event_ids": self.event_ids, "state_ids": self.state_ids, "meta_ids": self.meta_ids,
                  "decisions": self.decisions, "audit_id": self.marker}
        self.layers.append({"id": self.marker, "kind": "audit", "audit_type": "inspection",
                            "subject": f"inspection:{self.segment_id}", "available": self.available,
                            "source_ids": _uniq(self.sources), "map_id": self.map["id"],
                            "input_sha256": self.digest, "result": result})
        return result


def run_inspection(memory, segment, policy=None):
    """Process one causally ordered, registered inspection segment in one transaction.

    Input evidence is immutable and its availability must precede the segment's.
    The offline producer supplies RGB-D sources, camera registration, tracked
    observations, and optional reviewed checks in this interface.
    """
    with memory.transaction():
        return _Inspection(memory, segment, _policy(policy)).run()
