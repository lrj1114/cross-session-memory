"""Persistent, frame-at-a-time memory downstream of a localized DAAAM stream.

This module does not estimate camera poses or reconstruct a TSDF. The producer
must place observations in the persistent map frame and report localization.
Machine associations are evidence-supported hypotheses, never human-confirmed
identities. Missing detections do not create disappearance events.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import threading
import time


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _id(kind, *parts):
    return kind + "-" + hashlib.sha256(_json(parts).encode()).hexdigest()[:24]


def _time(value):
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError("timestamp must include a timezone")
            value = parsed.timestamp()
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return value


def _vector(value, name, *, positive=False):
    if value is None:
        return None
    if isinstance(value, dict):
        value = [value[k] for k in ("x", "y", "z")]
    if len(value) != 3:
        raise ValueError(name + " must have three coordinates")
    result = [float(v) for v in value]
    if not all(math.isfinite(v) and (not positive or v > 0) for v in result):
        raise ValueError(name + " must have finite" + (" positive" if positive else "") + " coordinates")
    return result


def _tokens(text):
    # Bigrams let descriptions in Chinese participate without an extra tokenizer.
    lower = text.casefold()
    tokens = set(re.findall(r"[a-z0-9]+", lower)) - {"a", "an", "the", "of", "is", "and", "with"}
    for run in re.findall(r"[\u3400-\u9fff]+", lower):
        tokens.update(run[i:i + 2] for i in range(max(1, len(run) - 1)))
    return tokens


def _features(a, b):
    x, y = a.get("embedding"), b.get("embedding")
    kind_a = a.get("embedding_kind") or a.get("evidence", {}).get("embedding_kind", "unspecified")
    kind_b = b.get("embedding_kind") or b.get("evidence", {}).get("embedding_kind", "unspecified")
    if x and y and len(x) == len(y) and kind_a == kind_b:
        denom = math.sqrt(sum(v * v for v in x) * sum(v * v for v in y))
        if denom:
            return max(0.0, min(1.0, sum(v * w for v, w in zip(x, y)) / denom)), "embedding"
    x, y = _tokens(a.get("description", "")), _tokens(b.get("description", ""))
    # A category word alone is not identifying evidence.
    category = _tokens(a.get("category", ""))
    x, y = x - category, y - category
    return (len(x & y) / len(x | y) if x and y else 0.0), "description"


def _size(a, b):
    if not a or not b:
        return None
    return math.exp(-sum(abs(math.log(x / y)) for x, y in zip(sorted(a), sorted(b))) / 3)


_GENERIC_CATEGORIES = {"unknown", "object", "unselected", "unknown_object", "未知", "物体"}
_SAFETY_SESSION_LOCAL_CATEGORIES = {
    "person", "pedestrian", "vehicle", "car", "truck", "motorcycle", "bicycle",
    "clothing", "shoe", "bag", "suitcase", "hair", "license_plate",
}


def _category_compatible(a, b):
    return a == b or a in _GENERIC_CATEGORIES or b in _GENERIC_CATEGORIES


def _identity_policy(evidence):
    policy = evidence.get("identity_policy", "persistent")
    if policy not in {"persistent", "session_local"}:
        raise ValueError("identity_policy must be persistent or session_local")
    return policy


class OnlineMemory:
    """A durable incremental memory with bounded local association queries.

    ``map_points`` are an optional lightweight observed-surface preview, not a
    replacement for the upstream Hydra/Khronos TSDF. No historical frames are
    re-integrated. One instance can serve multiple HTTP threads. Use one writer
    process per database; reopen the instance after another writer changes it.
    """

    def __init__(self, path, *, coordinate_frame="world", association_radius_m=2.5,
                 association_margin=0.10, map_cell_size_m=0.25, candidate_limit=256):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.radius = float(association_radius_m)
        self.margin = float(association_margin)
        self.cell_size = float(map_cell_size_m)
        self.candidate_limit = int(candidate_limit)
        if self.radius <= 0 or self.cell_size <= 0 or self.candidate_limit < 1:
            raise ValueError("spatial scales and candidate_limit must be positive")
        self._lock = threading.RLock()
        self.db = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS online_meta (key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS online_sessions (
                session_id TEXT PRIMARY KEY, first_seen REAL, last_seen REAL,
                frame_count INTEGER NOT NULL DEFAULT 0, localization TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS online_entities (
                entity_id TEXT PRIMARY KEY, category TEXT NOT NULL, last_seen REAL NOT NULL,
                identity_status TEXT NOT NULL, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS online_tracks (
                session_id TEXT NOT NULL, track_id TEXT NOT NULL,
                entity_id TEXT, quarantined_entity_id TEXT,
                PRIMARY KEY(session_id,track_id));
            CREATE TABLE IF NOT EXISTS online_aliases (
                alias_id TEXT PRIMARY KEY, entity_id TEXT NOT NULL,
                linked_at REAL NOT NULL, reason TEXT NOT NULL,
                FOREIGN KEY(alias_id) REFERENCES online_entities(entity_id),
                FOREIGN KEY(entity_id) REFERENCES online_entities(entity_id));
            CREATE TABLE IF NOT EXISTS online_semantic_revisions (
                revision_id TEXT PRIMARY KEY, entity_id TEXT NOT NULL,
                observed_at REAL NOT NULL, available_at REAL NOT NULL, data TEXT NOT NULL,
                FOREIGN KEY(entity_id) REFERENCES online_entities(entity_id));
            CREATE INDEX IF NOT EXISTS online_semantics_entity_time
                ON online_semantic_revisions(entity_id,available_at);
            CREATE TABLE IF NOT EXISTS online_frames (
                session_id TEXT NOT NULL, frame_id TEXT NOT NULL, timestamp REAL NOT NULL,
                packet_hash TEXT NOT NULL, delta TEXT NOT NULL,
                PRIMARY KEY(session_id,frame_id));
            CREATE TABLE IF NOT EXISTS online_observations (
                observation_id TEXT PRIMARY KEY, entity_id TEXT NOT NULL,
                session_id TEXT NOT NULL, frame_id TEXT NOT NULL, timestamp REAL NOT NULL,
                data TEXT NOT NULL, association TEXT NOT NULL,
                FOREIGN KEY(entity_id) REFERENCES online_entities(entity_id));
            CREATE INDEX IF NOT EXISTS online_observations_entity_time
                ON online_observations(entity_id,timestamp);
            CREATE TABLE IF NOT EXISTS online_deferred_observations (
                observation_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
                frame_id TEXT NOT NULL, timestamp REAL NOT NULL, mission TEXT NOT NULL,
                reason TEXT NOT NULL, data TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS online_deferred_session_time
                ON online_deferred_observations(session_id,timestamp);
            CREATE TABLE IF NOT EXISTS online_events (
                event_id TEXT PRIMARY KEY, entity_id TEXT NOT NULL, timestamp REAL NOT NULL,
                data TEXT NOT NULL, FOREIGN KEY(entity_id) REFERENCES online_entities(entity_id));
            CREATE INDEX IF NOT EXISTS online_events_entity_time ON online_events(entity_id,timestamp);
            CREATE INDEX IF NOT EXISTS online_events_recent ON online_events(timestamp DESC,event_id DESC);
            CREATE TABLE IF NOT EXISTS online_map_cells (
                cell_key TEXT PRIMARY KEY, first_seen REAL NOT NULL, last_seen REAL NOT NULL,
                sample_count INTEGER NOT NULL, data TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS online_map_cells_recent ON online_map_cells(last_seen DESC,cell_key);
        """)
        settings = {"coordinate_frame": str(coordinate_frame), "schema_version": "1",
                    "map_cell_size_m": str(self.cell_size)}
        for key, value in settings.items():
            prior = self.db.execute("SELECT value FROM online_meta WHERE key=?", (key,)).fetchone()
            if prior and prior[0] != value:
                self.db.close()
                raise ValueError("persistent map setting cannot change: " + key)
            self.db.execute("INSERT OR IGNORE INTO online_meta VALUES (?,?)", (key, value))
        self.db.commit()
        self.coordinate_frame = str(coordinate_frame)
        self._entities = {r["entity_id"]: json.loads(r["data"]) for r in self.db.execute("SELECT entity_id,data FROM online_entities")}
        self._identity_counts = Counter(e["identity_status"] for e in self._entities.values())
        self._grid = defaultdict(set)
        for entity in self._entities.values():
            self._add_index(entity)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        with self._lock:
            self.db.close()

    def _cell(self, position, scale=None):
        return tuple(math.floor(v / (scale or self.radius)) for v in position)

    def _add_index(self, entity):
        if entity.get("position") is not None and entity["identity_status"] not in {"quarantined", "aliased"}:
            self._grid[(entity["category"], entity.get("entity_scope", "individual"), *self._cell(entity["position"]))].add(entity["entity_id"])

    def _replace_index(self, entity):
        prior = self._entities.get(entity["entity_id"])
        if prior:
            self._identity_counts[prior["identity_status"]] -= 1
        self._identity_counts[entity["identity_status"]] += 1
        if prior and prior.get("position") is not None:
            key = (prior["category"], prior.get("entity_scope", "individual"), *self._cell(prior["position"]))
            self._grid[key].discard(entity["entity_id"])
            if not self._grid[key]:
                del self._grid[key]
        self._entities[entity["entity_id"]] = entity
        self._add_index(entity)

    def _candidates(self, observation, session):
        center = self._cell(observation["position"])
        nearby = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    key = (observation["category"], observation["entity_scope"], center[0] + dx, center[1] + dy, center[2] + dz)
                    for eid in self._grid.get(key, ()):
                        entity = self._entities[eid]
                        # Appearance and proximity are insufficient for linking
                        # people/vehicles across independent visits. Apply the
                        # restriction from either side, even if a later input
                        # omits the explicit policy.
                        restricted = (observation.get("identity_policy") == "session_local"
                                      or entity.get("identity_policy") == "session_local")
                        if restricted and entity.get("identity_session_id", entity["first_session_id"]) != session:
                            continue
                        if entity.get("entity_scope", "individual") != observation["entity_scope"]:
                            continue
                        distance = math.dist(observation["position"], entity["position"])
                        if distance <= self.radius:
                            nearby.append((distance, eid))
                            if len(nearby) > self.candidate_limit:
                                return [], True
        nearby.sort()
        result = []
        for distance, eid in nearby:
            entity = self._entities[eid]
            feature, feature_kind = _features(observation, entity)
            size = _size(observation["dimensions"], entity.get("dimensions"))
            score = .4 * (1 - distance / self.radius) + .4 * feature + .2 * (size if size is not None else .5)
            eligible = feature >= (.83 if feature_kind == "embedding" else .40) and (size is None or size >= .50) and score >= .66
            result.append({"entity_id": eid, "score": score, "eligible": eligible,
                           "distance_m": distance, "feature_similarity": feature,
                           "feature_kind": feature_kind, "size_similarity": size})
        return sorted(result, key=lambda r: (-r["score"], r["entity_id"])), False

    def _normalize(self, packet):
        # Copy also verifies JSON serializability and rejects NaN before a transaction.
        packet = json.loads(_json(packet))
        for field in ("session_id", "frame_id", "timestamp"):
            if field not in packet or packet[field] is None:
                raise ValueError("missing " + field)
        session, frame = str(packet["session_id"]), str(packet["frame_id"])
        if not session or not frame:
            raise ValueError("session_id and frame_id must not be empty")
        timestamp = _time(packet["timestamp"])
        if packet.get("coordinate_frame", self.coordinate_frame) != self.coordinate_frame:
            raise ValueError("observation frame differs from the persistent map; localize before ingest")
        localization = packet.get("localization", {"status": "unlocalized"})
        if not isinstance(localization, dict) or localization.get("status") not in {"localized", "unlocalized"}:
            raise ValueError("localization.status must be localized or unlocalized")
        observations, tracks = [], set()
        for index, raw in enumerate(packet.get("observations", [])):
            row = dict(raw)
            track = row.get("track_id")
            track = None if track is None else str(track)
            if track is not None and track in tracks:
                raise ValueError("duplicate track_id in the same frame")
            tracks.add(track)
            category = str(row.get("category", "unknown")).strip().casefold() or "unknown"
            embedding = row.get("embedding")
            if embedding is not None:
                embedding = [float(v) for v in embedding]
                if not embedding or not all(math.isfinite(v) for v in embedding):
                    raise ValueError("embedding must be a finite nonempty vector")
            attributes, evidence = row.get("attributes") or {}, row.get("evidence") or {}
            if not isinstance(attributes, dict) or not isinstance(evidence, dict):
                raise ValueError("attributes and evidence must be objects")
            observations.append({**row, "observation_id": _id("obs", session, frame, index),
                                 "track_id": track, "category": category,
                                 "description": str(row.get("description") or ""),
                                 "position": _vector(row.get("position"), "position"),
                                 "dimensions": _vector(row.get("dimensions"), "dimensions", positive=True),
                                 "embedding": embedding, "attributes": attributes, "evidence": evidence,
                                 "identity_policy": _identity_policy(evidence),
                                 "embedding_kind": row.get("embedding_kind") or evidence.get("embedding_kind", "unspecified"),
                                 "entity_scope": str(row.get("entity_scope") or "individual")})
        points = []
        for raw in packet.get("map_points", []):
            row = dict(raw) if isinstance(raw, dict) else {"position": raw}
            row["position"] = _vector(row.get("position", row.get("point", row if "x" in row else None)), "map point")
            if row["position"] is None:
                raise ValueError("map point requires position")
            points.append(row)
        return packet, session, frame, timestamp, localization, observations, points

    def ingest(self, packet, *, mission="all"):
        """Atomically ingest one frame. Same key + different content is an error."""
        if mission not in {"all", "safety"}:
            raise ValueError("mission must be all or safety")
        started = time.perf_counter()
        packet, session, frame, timestamp, localization, observations, points = self._normalize(packet)
        digest = hashlib.sha256(_json(packet).encode()).hexdigest()
        with self._lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                existing = self.db.execute("SELECT packet_hash,delta FROM online_frames WHERE session_id=? AND frame_id=?", (session, frame)).fetchone()
                if existing:
                    if existing["packet_hash"] != digest:
                        raise ValueError("frame key already exists with different content")
                    self.db.rollback()
                    return {**json.loads(existing["delta"]), "status": "duplicate", "processing_ms": round((time.perf_counter() - started) * 1000, 3)}
                from .entity_labels import classify_safety, presentation_fields
                if mission == "safety":
                    # The raw packet digest above stays unchanged. This is a
                    # processing policy for new inputs, not a rewrite of old
                    # observations or an assertion about a person's identity.
                    for obs in observations:
                        if presentation_fields(obs)["display_category"] in _SAFETY_SESSION_LOCAL_CATEGORIES:
                            obs["identity_policy"] = "session_local"
                            obs["evidence"] = {**obs["evidence"], "identity_policy": "session_local",
                                "identity_policy_source": "safety_mission_dynamic_subject"}
                classified = [(obs, classify_safety(obs)) for obs in observations]
                from .evidence_quality import assess_evidence
                for obs, _ in classified:
                    quality = assess_evidence(obs['evidence'])
                    obs['evidence'] = {**obs['evidence'], 'evidence_quality': quality}
                selected = [obs for obs, priority in classified
                    if (mission == "all" or priority["safety_relevant"])
                    and obs['evidence']['evidence_quality']['status'] != 'rejected']
                deferred = [(obs, {**priority, 'safety_reason':'invalid_visual_evidence'})
                    if obs['evidence']['evidence_quality']['status'] == 'rejected' else (obs, priority)
                    for obs, priority in classified if obs not in selected]
                association_started = time.perf_counter()
                plans = self._associate(session, localization, selected)
                association_ms = (time.perf_counter() - association_started) * 1000
                delta = {"session_id": session, "frame_id": frame, "timestamp": timestamp,
                         "status": "ingested", "created_entity_ids": [], "reused_entity_ids": [],
                         "quarantined_entity_ids": [], "associations": [], "events": [],
                         "localization": localization, "map_cells_updated": 0, "identity_links": [],
                         "mission": {"mode": mission, "received": len(observations),
                             "processed": len(selected), "deferred": len(deferred),
                             "safety_priority": sum(bool(p["safety_relevant"]) for _, p in classified)},
                         "deferred_observations": [], "association_ms": round(association_ms, 3)}
                for obs, priority in deferred:
                    reason = priority.get("safety_reason", "outside_safety_mission")
                    self.db.execute("INSERT INTO online_deferred_observations VALUES (?,?,?,?,?,?,?)",
                        (obs["observation_id"], session, frame, timestamp, mission, reason,
                         _json({**obs, "session_id": session, "frame_id": frame, "timestamp": timestamp,
                                "localization": localization, "mission_classification": priority})))
                    delta["deferred_observations"].append({"observation_id": obs["observation_id"],
                        "track_id": obs["track_id"], "category": obs["category"], "reason": reason})
                changed = []
                for obs, plan in zip(selected, plans):
                    entity, association, events, created, alias = self._store_observation(session, frame, timestamp, localization, obs, plan)
                    changed.append(entity)
                    if alias:
                        changed.append(alias)
                        delta["identity_links"].append({"alias_id": alias["entity_id"], "entity_id": entity["entity_id"], "timestamp": timestamp})
                    delta["associations"].append(association)
                    delta["events"].extend(events)
                    bucket = "quarantined_entity_ids" if association["status"] == "quarantined" else ("created_entity_ids" if created else "reused_entity_ids")
                    if entity["entity_id"] not in delta[bucket]:
                        delta[bucket].append(entity["entity_id"])
                self.db.execute("""INSERT INTO online_sessions VALUES (?,?,?,?,?)
                    ON CONFLICT(session_id) DO UPDATE SET
                    first_seen=MIN(first_seen,excluded.first_seen),
                    localization=CASE WHEN excluded.last_seen>=last_seen THEN excluded.localization ELSE localization END,
                    last_seen=MAX(last_seen,excluded.last_seen), frame_count=frame_count+1""",
                    (session, timestamp, timestamp, 1, _json(localization)))
                if localization["status"] == "localized":
                    delta["map_cells_updated"] = self._store_points(points, timestamp, session, frame)
                delta["processing_ms"] = round((time.perf_counter() - started) * 1000, 3)
                self.db.execute("INSERT INTO online_frames VALUES (?,?,?,?,?)", (session, frame, timestamp, digest, _json(delta)))
                self.db.commit()
            except Exception:
                self.db.rollback()
                raise
            for entity in changed:
                self._replace_index(entity)
            delta["processing_ms"] = round((time.perf_counter() - started) * 1000, 3)
            return delta

    def _associate(self, session, localization, observations):
        plans, reserved = [], set()
        for index, obs in enumerate(observations):
            track = self.db.execute("SELECT * FROM online_tracks WHERE session_id=? AND track_id=?", (session, obs["track_id"])).fetchone() if obs["track_id"] is not None else None
            tracked = self._entities.get(track["entity_id"]) if track and track["entity_id"] else None
            pending = self._entities.get(track["quarantined_entity_id"]) if track and track["quarantined_entity_id"] else None
            restricted_track = (obs.get("identity_policy") == "session_local" and tracked is not None
                and tracked.get("identity_session_id", tracked["first_session_id"]) != session)
            if restricted_track:
                # A mission can change halfway through a visit. Do not continue
                # an older cross-visit link via its already-bound track ID.
                # The old entity/history remain intact; only future inputs get
                # a new identity confined to this visit.
                tracked = None
            if (tracked or pending or {}).get("identity_policy") == "session_local":
                obs = {**obs, "identity_policy": "session_local"}
            plan = {"entity_id": None, "status": "new", "method": "new", "score": 0.0, "reasons": []}
            if localization["status"] != "localized" or obs["position"] is None:
                plan.update(status="quarantined", reasons=["not_localized_in_persistent_map" if localization["status"] != "localized" else "missing_position"])
            elif tracked is None and obs["category"] in _GENERIC_CATEGORIES and not obs["description"].strip():
                plan.update(status="quarantined", reasons=["awaiting_semantics"])
            elif tracked and _category_compatible(tracked["category"], obs["category"]) and tracked.get("entity_scope", "individual") == obs["entity_scope"]:
                if tracked["entity_id"] in reserved:
                    plan.update(status="quarantined", reasons=["one_entity_per_frame_conflict"])
                else:
                    plan.update(entity_id=tracked["entity_id"], status="supported", method="session_track", score=1.0, reasons=["persistent_session_track"])
                    reserved.add(tracked["entity_id"])
            elif tracked:
                plan.update(status="quarantined", reasons=["session_track_category_or_scope_conflict"])
            else:
                candidates, overflow = self._candidates(obs, session)
                if overflow:
                    plan.update(status="quarantined", reasons=["local_candidate_capacity_exceeded"])
                elif candidates:
                    best = candidates[0]
                    plan["score"] = round(best["score"], 6)
                    plan["candidates"] = [{k: v for k, v in c.items() if k != "eligible"} for c in candidates[:5]]
                    if not best["eligible"]:
                        plan.update(status="quarantined", reasons=["nearby_entity_without_sufficient_identity_evidence"])
                    elif len(candidates) > 1 and best["score"] - candidates[1]["score"] < self.margin:
                        plan.update(status="quarantined", reasons=["ambiguous_nearby_entities"])
                    else:
                        plan.update(entity_id=best["entity_id"], status="supported", method="cross_session", reasons=["shared_position_and_features", "distinct_best_candidate"])
                        if self._entities[best["entity_id"]]["last_session_id"] == session:
                            plan["reasons"].append("same_session_track_reassociation")
                else:
                    plan["reasons"] = ["no_compatible_entity_in_local_map"]
            if track and track["quarantined_entity_id"]:
                quarantined_id = track["quarantined_entity_id"]
                quarantined = self._entities[quarantined_id]
                compatible = (_category_compatible(quarantined["category"], obs["category"])
                              and quarantined.get("entity_scope", "individual") == obs["entity_scope"])
                if plan["status"] == "quarantined":
                    plan["entity_id"] = quarantined_id
                elif not compatible:
                    if tracked is None or plan["status"] != "supported":
                        plan.update(entity_id=quarantined_id, status="quarantined", method="new",
                                    reasons=["quarantined_track_category_or_scope_conflict"])
                elif plan["entity_id"] is None:
                    plan.update(entity_id=quarantined_id, status="supported", method="session_track",
                                score=1.0, reasons=["localized_previously_quarantined_track"])
                else:
                    plan["alias_id"] = quarantined_id
            if obs.get("identity_policy") == "session_local":
                plan["reasons"].append("session_local_identity_policy")
            if restricted_track:
                plan["reasons"].append("historical_track_restricted_to_current_session")
            plans.append(plan)
        contenders = defaultdict(list)
        for index, plan in enumerate(plans):
            if plan["status"] == "supported" and plan["method"] == "cross_session":
                contenders[plan["entity_id"]].append(index)
        for eid, indices in contenders.items():
            ordered = sorted(indices, key=lambda i: (-plans[i]["score"], i))
            winner = ordered[0]
            clear = len(ordered) == 1 or plans[winner]["score"] - plans[ordered[1]]["score"] >= self.margin
            for index in ordered:
                if eid in reserved or index != winner or not clear:
                    plans[index].update(entity_id=None, status="quarantined", reasons=["one_entity_per_frame_conflict"])
                    # Keep an existing unresolved track stable when association
                    # failed the frame-level one-to-one check.
                    if plans[index].get("alias_id"):
                        plans[index]["entity_id"] = plans[index].pop("alias_id")
        return plans

    def _store_observation(self, session, frame, timestamp, localization, obs, plan):
        eid = plan["entity_id"] or _id("entity", session, frame, obs["observation_id"])
        prior = self._entities.get(eid)
        alias = self._entities.get(plan.get("alias_id"))
        if alias and alias["entity_id"] != eid:
            prior = {**prior, "observation_count": prior["observation_count"] + alias["observation_count"],
                     "first_seen": min(prior["first_seen"], alias["first_seen"]),
                     "first_session_id": alias["first_session_id"] if alias["first_seen"] < prior["first_seen"] else prior["first_session_id"]}
            alias = {**alias, "identity_status": "aliased", "resolved_entity_id": eid}
            self.db.execute("UPDATE online_entities SET identity_status='aliased',data=? WHERE entity_id=?", (_json(alias), alias["entity_id"]))
            self.db.execute("INSERT INTO online_aliases VALUES (?,?,?,?)", (alias["entity_id"], eid, timestamp, "localized_track_matches_historical_entity"))
        else:
            alias = None
        created = prior is None
        current = prior is None or timestamp >= prior["last_seen"]
        state = {k: obs.get(k) for k in ("category", "description", "position", "dimensions", "embedding", "embedding_kind", "attributes", "entity_scope", "evidence")}
        state.update(entity_id=eid, session_id=session, track_id=obs.get("track_id"), frame_id=frame, timestamp=timestamp,
                     localization_status=localization["status"], coordinate_frame=self.coordinate_frame,
                     localization_version=localization.get("version"), identity_status=plan["status"])
        if obs.get("identity_policy") == "session_local":
            state["identity_policy"] = "session_local"
        if plan["status"] == "quarantined":
            # Preserve sensor/local coordinates as evidence, never label them world geometry.
            state["reported_position"] = state["position"]
            state["position"] = None
        association = {**plan, "observation_id": obs["observation_id"], "entity_id": eid, "track_id": obs["track_id"]}
        if prior and plan["status"] == "supported":
            association.update(previous_evidence=prior.get("evidence", {}),
                               previous_position=prior.get("position"),
                               previous_last_seen=prior["last_seen"], previous_session_id=prior["last_session_id"])
        if not current:
            association["reasons"] = association["reasons"] + ["historical_observation_current_state_preserved"]
        entity = {**(prior or {}), **(state if current else {}), "entity_id": eid,
                  "first_seen": min(timestamp, prior["first_seen"]) if prior else timestamp,
                  "last_seen": max(timestamp, prior["last_seen"]) if prior else timestamp,
                  "observation_count": (prior["observation_count"] if prior else 0) + 1,
                  "first_session_id": prior["first_session_id"] if prior else session,
                  "last_session_id": session if current else prior["last_session_id"]}
        if obs.get("identity_policy") == "session_local" or (prior or {}).get("identity_policy") == "session_local":
            entity["identity_policy"] = "session_local"
            entity["identity_session_id"] = (prior or {}).get("identity_session_id", session)
        if prior and current:
            # Keep explicitly labelled last-known values if this frame did not
            # measure a field. Observation history retains the actual input.
            entity["attributes"] = {**prior.get("attributes", {}), **state["attributes"]}
            for field in ("description", "dimensions", "embedding"):
                if not state.get(field):
                    entity[field] = prior.get(field)
            if not state.get("embedding"):
                entity["embedding_kind"] = prior.get("embedding_kind", "unspecified")
            if state["category"] in _GENERIC_CATEGORIES and prior["category"] not in _GENERIC_CATEGORIES:
                entity["category"] = prior["category"]
        if current and state.get("description"):
            # A tracked caption can be carried into a later geometric sighting.
            # Its original source and availability do not become this frame's.
            entity["semantic_observed_at"] = _time(obs["evidence"].get("semantic_observed_at", timestamp))
            entity["semantic_available_at"] = _time(obs["evidence"].get("semantic_available_at", timestamp))
        field_times = dict(prior.get("attribute_observed_at", {}) if prior else {})
        for key in state["attributes"]:
            field_times[key] = max(timestamp, field_times.get(key, timestamp))
        entity["attribute_observed_at"] = field_times
        events = []
        def event(kind, status, **details):
            item = {"event_id": _id("event", obs["observation_id"], kind), "type": kind,
                    "status": status, "entity_id": eid, "observation_id": obs["observation_id"],
                    "session_id": session, "frame_id": frame, "timestamp": timestamp,
                    "evidence": obs["evidence"], **details}
            events.append(item)
        if alias:
            event("identity_linked", "supported", alias_id=alias["entity_id"], reason="localized_track_matches_historical_entity")
        elif prior and prior["identity_status"] == "quarantined" and plan["status"] != "quarantined":
            event("identity_localized", "supported", reason="same_track_now_in_persistent_map")
        if created:
            event("identity_quarantined" if plan["status"] == "quarantined" else "first_observed",
                  "unresolved" if plan["status"] == "quarantined" else "observed", reasons=plan["reasons"])
        elif not current:
            event("historical_observation", "observed")
        elif plan["status"] != "quarantined":
            if prior["last_session_id"] != session:
                event("reobserved", "supported", association_method=plan["method"],
                      previous_evidence=prior.get("evidence", {}), previous_timestamp=prior["last_seen"])
            if prior.get("position") is not None and state["position"] is not None:
                distance = math.dist(prior["position"], state["position"])
                if distance > .25:
                    event("position_difference", "candidate", before=prior["position"], after=state["position"], distance_m=distance)
            if prior.get("description") and state["description"] and prior["description"] != state["description"]:
                event("description_difference", "candidate", before=prior["description"], after=state["description"])
            for key in sorted(prior.get("attributes", {}).keys() & state["attributes"].keys()):
                if key == "semantic_status":
                    continue  # Model lifecycle metadata is not a physical change.
                before, after = prior["attributes"][key], state["attributes"][key]
                if before is not None and after is not None and before != after:
                    event("attribute_difference:" + key, "candidate", attribute=key, before=before, after=after)
        self.db.execute("INSERT INTO online_entities VALUES (?,?,?,?,?) ON CONFLICT(entity_id) DO UPDATE SET category=excluded.category,last_seen=excluded.last_seen,identity_status=excluded.identity_status,data=excluded.data",
                        (eid, entity["category"], entity["last_seen"], entity["identity_status"], _json(entity)))
        self.db.execute("INSERT INTO online_observations VALUES (?,?,?,?,?,?,?)",
                        (obs["observation_id"], eid, session, frame, timestamp, _json(state), _json(association)))
        for item in events:
            self.db.execute("INSERT INTO online_events VALUES (?,?,?,?)", (item["event_id"], eid, timestamp, _json(item)))
        if obs["track_id"] is not None:
            column = "quarantined_entity_id" if plan["status"] == "quarantined" else "entity_id"
            self.db.execute(f"INSERT INTO online_tracks(session_id,track_id,{column}) VALUES (?,?,?) ON CONFLICT(session_id,track_id) DO UPDATE SET {column}=excluded.{column}", (session, obs["track_id"], eid))
            if plan["status"] != "quarantined":
                self.db.execute("UPDATE online_tracks SET quarantined_entity_id=NULL WHERE session_id=? AND track_id=?", (session, obs["track_id"]))
        return entity, association, events, created, alias

    def revise_semantics(self, session_id, track_id, description, category,
                         observed_at, available_at, evidence):
        """Record an asynchronous caption without fabricating a new sighting.

        A revision is keyed by source track/time/content/evidence, excluding its
        delivery time. Retrying the same result retains its first availability.
        Historical observations and geometry are immutable. An older semantic
        result remains in history but cannot replace a newer current caption.
        """
        observed_at, available_at = _time(observed_at), _time(available_at)
        if available_at < observed_at:
            raise ValueError("semantic availability cannot precede its source observation")
        if not isinstance(evidence, dict):
            raise ValueError("semantic evidence must be an object")
        session_id, track_id = str(session_id), str(track_id)
        description = str(description or "")
        category = str(category or "unknown").strip().casefold()
        evidence = json.loads(_json(evidence))
        policy = _identity_policy(evidence)
        revision_id = _id("semantic", session_id, track_id, description, category, observed_at, evidence)
        with self._lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                existing = self.db.execute("SELECT data FROM online_semantic_revisions WHERE revision_id=?", (revision_id,)).fetchone()
                if existing:
                    self.db.rollback()
                    return {**json.loads(existing[0]), "status": "duplicate", "events": []}
                track = self.db.execute("SELECT entity_id,quarantined_entity_id FROM online_tracks WHERE session_id=? AND track_id=?", (session_id, track_id)).fetchone()
                if not track or not (track[0] or track[1]):
                    self.db.rollback()
                    return {"status": "track_not_found", "session_id": session_id, "track_id": track_id,
                            "revision_id": revision_id, "updated_entity_ids": [], "events": []}
                eid = track[0] or track[1]
                prior = self._entities[eid]
                source = self.db.execute("""SELECT 1 FROM online_observations WHERE session_id=?
                    AND (entity_id=? OR entity_id IN (SELECT alias_id FROM online_aliases WHERE entity_id=?))
                    AND timestamp<=? LIMIT 1""", (session_id, eid, eid, observed_at)).fetchone()
                if source is None:
                    # A wrong clock/track must not silently annotate an entity
                    # before any supporting observation in that session.
                    raise ValueError("semantic revision has no prior source observation for this track")
                if evidence.get("source_observation_id"):
                    exact = self.db.execute("SELECT entity_id,timestamp FROM online_observations WHERE observation_id=? AND session_id=?",
                        (evidence["source_observation_id"], session_id)).fetchone()
                    canonical = exact[0] if exact else None
                    if canonical:
                        link = self.db.execute("SELECT entity_id FROM online_aliases WHERE alias_id=?", (canonical,)).fetchone()
                        canonical = link[0] if link else canonical
                    if canonical != eid or abs(exact[1]-observed_at) > 1e-6:
                        raise ValueError("semantic source observation belongs to another track/entity/time")
                identity_links, alias, identity_changed = [], None, False
                identity_reason = None
                if prior["identity_status"] == "quarantined":
                    obs = {**prior, "track_id": track_id, "description": description,
                           "category": category, "position": prior.get("reported_position"),
                           "evidence": {**prior.get("evidence", {}), **evidence},
                           "identity_policy": "session_local" if policy == "session_local" or prior.get("identity_policy") == "session_local" else "persistent",
                           "dimensions": prior.get("dimensions"), "entity_scope": prior.get("entity_scope", "individual")}
                    plan = self._associate(session_id, {"status": prior["localization_status"]}, [obs])[0]
                    target = plan.get("entity_id")
                    if plan["status"] == "supported" and target != eid:
                        overlap = self.db.execute("""SELECT 1 FROM online_observations a JOIN online_observations b
                            ON a.session_id=b.session_id AND a.frame_id=b.frame_id
                            WHERE a.entity_id=? AND b.entity_id=? LIMIT 1""", (eid, target)).fetchone()
                        if overlap:
                            plan["status"] = "quarantined"
                            identity_reason = "simultaneous_tracks_cannot_be_aliased"
                    if plan["status"] == "supported":
                        identity_changed = True
                        identity_reason = "semantic_identity_resolved"
                        if target != eid:
                            alias = {**prior, "identity_status": "aliased", "resolved_entity_id": target}
                            target_prior = self._entities[target]
                            latest = prior if prior["last_seen"] > target_prior["last_seen"] else target_prior
                            merged = {**target_prior, **latest, "entity_id": target,
                                      "identity_status": "supported",
                                      "first_seen": min(prior["first_seen"], target_prior["first_seen"]),
                                      "last_seen": max(prior["last_seen"], target_prior["last_seen"]),
                                      "observation_count": prior["observation_count"] + target_prior["observation_count"],
                                      "first_session_id": prior["first_session_id"] if prior["first_seen"] < target_prior["first_seen"] else target_prior["first_session_id"]}
                            if latest is prior:
                                merged["position"] = prior["reported_position"]
                            prior, eid = merged, target
                            self.db.execute("UPDATE online_entities SET identity_status='aliased',data=? WHERE entity_id=?", (_json(alias), alias["entity_id"]))
                            self.db.execute("INSERT INTO online_aliases VALUES (?,?,?,?)", (alias["entity_id"], eid, available_at, "delayed_semantics_matches_historical_entity"))
                            identity_links.append({"alias_id": alias["entity_id"], "entity_id": eid, "timestamp": available_at})
                        else:
                            prior = {**prior, "identity_status": "supported", "position": prior["reported_position"]}
                        self.db.execute("UPDATE online_tracks SET entity_id=?,quarantined_entity_id=NULL WHERE session_id=? AND track_id=?", (eid, session_id, track_id))
                compatible = _category_compatible(prior["category"], category)
                newer = (observed_at, available_at) >= (prior.get("semantic_observed_at", float('-inf')),
                                                       prior.get("semantic_available_at", float('-inf')))
                applied = compatible and newer
                reason = "current_semantics_updated" if applied else ("specific_category_conflict" if not compatible else "older_source_kept_in_history")
                entity = dict(prior)
                policy_changed = policy == "session_local" and entity.get("identity_policy") != "session_local"
                if policy_changed:
                    entity.update(identity_policy="session_local", identity_session_id=session_id)
                if applied:
                    entity.update(description=description or prior.get("description", ""),
                                  semantic_observed_at=observed_at, semantic_available_at=available_at,
                                  semantic_evidence=evidence)
                    if evidence.get("semantic_backend") == "daaam_native_dam":
                        entity["attributes"] = {**entity.get("attributes", {}), "semantic_status":"dam_description_unverified"}
                    if category not in _GENERIC_CATEGORIES or prior["category"] in _GENERIC_CATEGORIES:
                        entity["category"] = category
                if applied or identity_changed or policy_changed:
                    self.db.execute("UPDATE online_entities SET category=?,identity_status=?,last_seen=?,data=? WHERE entity_id=?", (entity["category"], entity["identity_status"], entity["last_seen"], _json(entity), eid))
                event = {"event_id": _id("event", revision_id), "type": "semantic_updated", "status": "observed",
                         "entity_id": eid, "session_id": session_id, "frame_id": prior.get("frame_id"),
                         "timestamp": available_at, "observed_at": observed_at, "available_at": available_at,
                         "description": description, "category": category, "evidence": evidence,
                         "current_applied": applied, "reason": reason, "semantic_accuracy_validated": False}
                result = {"status": "revised", "revision_id": revision_id, "entity_id": eid,
                          "session_id": session_id, "track_id": track_id, "observed_at": observed_at,
                          "available_at": available_at, "description": description, "category": category,
                          "evidence": evidence, "current_applied": applied, "reason": reason,
                          "updated_entity_ids": [eid] if applied or identity_changed or policy_changed else [], "events": [event],
                          "identity_links": identity_links, "identity_reason": identity_reason,
                          "quarantined_entity_ids": [eid] if entity["identity_status"] == "quarantined" else []}
                self.db.execute("INSERT INTO online_semantic_revisions VALUES (?,?,?,?,?)", (revision_id, eid, observed_at, available_at, _json(result)))
                self.db.execute("INSERT INTO online_events VALUES (?,?,?,?)", (event["event_id"], eid, available_at, _json(event)))
                self.db.commit()
            except Exception:
                self.db.rollback()
                raise
            if applied or identity_changed or policy_changed:
                self._replace_index(entity)
            if alias:
                self._replace_index(alias)
            return result

    def _store_points(self, points, timestamp, session, frame):
        grouped = defaultdict(list)
        for point in points:
            grouped[self._cell(point["position"], self.cell_size)].append(point)
        for cell, rows in grouped.items():
            position = [sum(r["position"][axis] for r in rows) / len(rows) for axis in range(3)]
            data = {"cell": list(cell), "position": position, "session_id": session, "frame_id": frame,
                    "timestamp": timestamp, "kind": "observed_surface_preview"}
            if rows[-1].get("color") is not None:
                data["color"] = rows[-1]["color"]
            self.db.execute("""INSERT INTO online_map_cells VALUES (?,?,?,?,?)
                ON CONFLICT(cell_key) DO UPDATE SET
                first_seen=MIN(first_seen,excluded.first_seen),
                data=CASE WHEN excluded.last_seen>=last_seen THEN excluded.data ELSE data END,
                last_seen=MAX(last_seen,excluded.last_seen), sample_count=sample_count+excluded.sample_count""",
                (",".join(map(str, cell)), timestamp, timestamp, len(rows), _json(data)))
        return len(grouped)

    def snapshot(self, *, entity_limit=None, entity_ids=None, map_limit=12000, event_limit=100):
        with self._lock:
            alias_count = self._identity_counts['aliased']
            quarantined = self._identity_counts['quarantined']
            total = len(self._entities) - alias_count
            selected = self._entities.values() if entity_ids is None else (self._entities[str(eid)] for eid in entity_ids if str(eid) in self._entities)
            entities = sorted((e for e in selected if e["identity_status"] != "aliased"), key=lambda e: (-e["last_seen"], e["entity_id"]))
            counts = {"entities": total, "canonical_entities": total - quarantined,
                      "quarantined_entities": quarantined,
                      "aliased_entities": alias_count}
            for label, table in (("frames", "online_frames"), ("observations", "online_observations"),
                                 ("events", "online_events"), ("sessions", "online_sessions"), ("map_cells", "online_map_cells"),
                                 ("deferred_observations", "online_deferred_observations")):
                counts[label] = self.db.execute("SELECT COUNT(*) FROM " + table).fetchone()[0]
            sessions = []
            for row in self.db.execute("SELECT * FROM online_sessions ORDER BY first_seen,session_id"):
                sessions.append({**dict(row), "localization": json.loads(row["localization"])})
            events = [json.loads(r[0]) for r in self.db.execute("SELECT data FROM online_events ORDER BY timestamp DESC,event_id DESC LIMIT ?", (int(event_limit),))]
            cells = [dict(json.loads(r["data"]), first_seen=r["first_seen"], last_seen=r["last_seen"], sample_count=r["sample_count"]) for r in self.db.execute("SELECT * FROM online_map_cells ORDER BY last_seen DESC,cell_key LIMIT ?", (int(map_limit),))]
            # A JSON roundtrip prevents callers from mutating the live association index.
            return json.loads(_json({"coordinate_frame": self.coordinate_frame, "map_version": 1,
                                    "map_cell_size_m": self.cell_size, "counts": counts,
                                    "sessions": sessions, "entities": entities[:entity_limit],
                                    "recent_events": events, "map_cells": cells,
                                    "map_preview_truncated": counts["map_cells"] > len(cells)}))

    def deferred_observations(self, *, session_id=None, limit=100):
        """Return retained input evidence without implying an entity association."""
        with self._lock:
            if session_id is None:
                rows = self.db.execute("SELECT data,mission,reason FROM online_deferred_observations ORDER BY timestamp DESC LIMIT ?", (int(limit),))
            else:
                rows = self.db.execute("SELECT data,mission,reason FROM online_deferred_observations WHERE session_id=? ORDER BY timestamp DESC LIMIT ?", (str(session_id), int(limit)))
            return [{**json.loads(row["data"]), "mission": row["mission"], "deferred_reason": row["reason"]} for row in rows]

    def history(self, entity_id):
        with self._lock:
            requested = str(entity_id)
            link = self.db.execute("SELECT entity_id FROM online_aliases WHERE alias_id=?", (requested,)).fetchone()
            entity_id = link[0] if link else requested
            entity = self._entities.get(entity_id)
            if entity is None:
                raise KeyError(entity_id)
            aliases = [dict(r) for r in self.db.execute("SELECT * FROM online_aliases WHERE entity_id=? ORDER BY linked_at,alias_id", (entity_id,))]
            identifiers = [entity_id] + [r["alias_id"] for r in aliases]
            placeholders = ",".join("?" for _ in identifiers)
            observations = []
            for row in self.db.execute(f"SELECT * FROM online_observations WHERE entity_id IN ({placeholders}) ORDER BY timestamp,observation_id", identifiers):
                observations.append({"observation_id": row["observation_id"], **json.loads(row["data"]),
                                     "association": json.loads(row["association"])})
            events = [json.loads(r[0]) for r in self.db.execute(f"SELECT data FROM online_events WHERE entity_id IN ({placeholders}) ORDER BY timestamp,event_id", identifiers)]
            semantics = [json.loads(r[0]) for r in self.db.execute(f"SELECT data FROM online_semantic_revisions WHERE entity_id IN ({placeholders}) ORDER BY available_at,revision_id", identifiers)]
            return json.loads(_json({"entity": entity, "observations": observations,
                                    "states": observations, "events": events, "aliases": aliases,
                                    "semantic_revisions": semantics,
                                    "requested_entity_id": requested}))
