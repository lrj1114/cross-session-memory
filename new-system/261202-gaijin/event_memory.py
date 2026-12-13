"""Append-only DAAAM event memory over the existing MemoryLayers SQLite schema."""

from contextlib import contextmanager
from hashlib import sha256
from itertools import count
import base64
import json
import math
from pathlib import Path
import re
import sqlite3

from park_memory.layers import MemoryLayers


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TIERS = {"full_rgbd", "crop", "degraded", "summary_only"}
AVAILABILITY = {"retained", "summary_only", "deleted", "restricted", "offline", "missing"}
STATUSES = {"candidate", "observed", "inferred", "confirmed", "conflicting", "stale", "unknown"}
ACTIONS = {"HOLD", "OVERWRITE", "MULTI-HYPOTHESIS"}
CONFLICTS = {"merge", "select", "coexist", "await_observation"}
EPISODE_KINDS = {"presence", "action", "user_report", "change", "alignment_hold", "coverage_gap"}
SAFETY_EVENTS = {
    "facility_relocated", "facility_absent_at_prior", "facility_damaged",
    "facility_appearance_changed", "immovable_object_moved", "passage_blocked",
}
HUMAN_CATEGORIES = {
    "human", "person", "pedestrian", "rider", "people", "clothing", "shirt",
    "trousers", "safety vest", "reflective vest", "human clothing", "person clothing",
    "人", "行人", "骑行者", "衣物", "反光背心",
}
DEFAULT_RETENTION_WEIGHTS = dict(alpha=.35, beta=.20, gamma=.25, delta=.20, lam=.15, mu=.10)
DIGEST = re.compile(r"[0-9a-f]{64}")


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _stable_id(prefix, fields):
    return prefix + ":" + sha256(_json(fields).encode()).hexdigest()[:32]


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _ids(value, name):
    if not isinstance(value, list) or any(not _text(item) for item in value) or len(set(value)) != len(value):
        raise ValueError(f"{name} must contain distinct nonempty strings")
    return value


def _fingerprint(value):
    return isinstance(value, str) and DIGEST.fullmatch(value) is not None


def _relative_path(value):
    if not _text(value) or chr(0) in value:
        raise ValueError("evidence path must be a nonempty string")
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("evidence path must stay within its configured root")
    return path.as_posix()


def _locator_asset(record):
    locator = record.get("locator")
    if isinstance(locator, dict):
        return dict(locator)
    return {
        "path": locator,
        **{key: record[key] for key in ("sha256", "size_bytes") if key in record},
    }


def _assets(record):
    primary = _locator_asset(record)
    if not _text(primary.get("path")):
        raise ValueError("primary evidence path is missing")
    listed = record.get("assets", [])
    if not isinstance(listed, list) or any(not isinstance(item, dict) for item in listed):
        raise ValueError("assets must be a list of asset objects")
    paths = [item.get("path") for item in listed]
    if any(not _text(path) for path in paths) or len(set(paths)) != len(paths):
        raise ValueError("asset paths must be distinct nonempty strings")
    indexed = {item["path"]: item for item in listed}
    if primary["path"] in indexed:
        supplied = indexed[primary["path"]]
        for key in ("sha256", "size_bytes"):
            if key in primary and key in supplied and primary[key] != supplied[key]:
                raise ValueError("primary locator and asset disagree")
        primary = {**supplied, **primary}
    return [primary, *(item for item in listed if item["path"] != primary["path"])]


def file_fingerprint(path, *, budget=None, include_content=False):
    """Hash an evidence file incrementally and optionally return the same bytes."""
    digest, total = sha256(), 0
    content = bytearray() if include_content else None
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            total += len(chunk)
            if budget is not None and total > budget:
                raise OverflowError("evidence exceeds its byte budget")
            digest.update(chunk)
            if content is not None:
                content.extend(chunk)
    details = {"sha256": digest.hexdigest(), "size_bytes": total}
    if content is not None:
        details["content_base64"] = base64.b64encode(content).decode("ascii")
    return details


def retention_utility(task_relevance, distinctiveness, conflict_value, review_value,
                      storage_cost, access_cost, weights=None):
    values = (task_relevance, distinctiveness, conflict_value, review_value, storage_cost, access_cost)
    if any(not _number(value) or not 0 <= value <= 1 for value in values):
        raise ValueError("retention utility inputs must be in [0, 1]")
    weights = DEFAULT_RETENTION_WEIGHTS if weights is None else weights
    if set(weights) != set(DEFAULT_RETENTION_WEIGHTS) or any(
        not _number(value) or value < 0 for value in weights.values()
    ):
        raise ValueError("retention weights must be finite and nonnegative")
    benefits = sum(weights[key] * value for key, value in zip(("alpha", "beta", "gamma", "delta"), values[:4]))
    costs = weights["lam"] * storage_cost + weights["mu"] * access_cost
    return round(benefits - costs, 6)


def select_retention_tier(utility_score, is_open_safety_event=False):
    if not _number(utility_score):
        raise ValueError("utility score must be finite")
    if is_open_safety_event:
        return "full_rgbd"
    if utility_score >= .35:
        return "crop"
    if utility_score >= .15:
        return "degraded"
    return "summary_only"


class EventMemoryLayers(MemoryLayers):
    """Existing tables with deterministic revisions and additional DAAAM validation."""

    def __init__(self, path, *, read_only=False):
        self.read_only = read_only
        self._savepoints = count()
        if read_only:
            uri = Path(path).resolve().as_uri() + "?mode=ro"
            self.db = sqlite3.connect(uri, uri=True)
            self.db.execute("PRAGMA foreign_keys=ON")
            return
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        super().__init__(path)
        self.db.executescript("""
            CREATE TRIGGER IF NOT EXISTS memory_no_replace
              BEFORE INSERT ON memory_records
              WHEN EXISTS(SELECT 1 FROM memory_records WHERE id=NEW.id)
              BEGIN SELECT RAISE(ABORT,'memory records are append-only'); END;
            CREATE TRIGGER IF NOT EXISTS memory_links_no_replace
              BEFORE INSERT ON memory_links
              WHEN EXISTS(SELECT 1 FROM memory_links
                          WHERE record_id=NEW.record_id AND source_id=NEW.source_id)
              BEGIN SELECT RAISE(ABORT,'memory links are append-only'); END;
        """)

    @contextmanager
    def transaction(self):
        if self.read_only:
            raise sqlite3.OperationalError("event memory is read-only")
        if not self.db.in_transaction:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                yield
            return
        name = f"event_memory_{next(self._savepoints)}"
        self.db.execute(f"SAVEPOINT {name}")
        try:
            yield
        except BaseException:
            self.db.execute(f"ROLLBACK TO {name}")
            raise
        finally:
            self.db.execute(f"RELEASE {name}")

    def records(self, kind, subject=None, *, as_of=None):
        clauses = ["kind = ?"]
        values = [kind]
        if subject is not None:
            clauses.append("subject = ?")
            values.append(subject)
        if as_of is not None:
            if not _number(as_of):
                raise ValueError("as_of must be a finite Unix timestamp")
            clauses.append("available <= ?")
            values.append(as_of)
        where = " AND ".join(clauses)
        return [
            json.loads(row[0]) for row in self.db.execute(
                f"SELECT payload FROM memory_records WHERE {where} ORDER BY available, rowid", values
            )
        ]

    def append(self, record):
        with self.transaction():
            return self._append(record)

    def append_many(self, records):
        with self.transaction():
            return [self._append(record) for record in records]

    def _reference(self, record_id, kind, available):
        if not _text(record_id):
            raise ValueError(f"invalid {kind} reference")
        target = self.get(record_id)
        if target["kind"] != kind or target["available"] > available:
            raise ValueError(f"{kind} reference is unavailable at record time")
        return target

    def _append(self, record, *, pending_state=None):
        r = json.loads(_json(dict(record)))
        r.pop("committed", None)
        for key in ("id", "kind", "subject", "available"):
            if key not in r:
                raise ValueError(f"missing {key}")
        if any(not _text(r[key]) for key in ("id", "subject")) or not _number(r["available"]):
            raise ValueError("nonempty identifiers and finite availability time are required")
        existing = self.db.execute("SELECT payload FROM memory_records WHERE id=?", (r["id"],)).fetchone()
        if existing:
            old = json.loads(existing[0])
            if {k: v for k, v in old.items() if k != "committed"} != r:
                raise ValueError("immutable ID content conflict")
            return old

        source_ids = _ids(r.get("source_ids", []), "source_ids")
        sources = [self._reference(sid, "source", r["available"]) for sid in source_ids]
        kind = r["kind"]
        if kind == "source":
            self._validate_source(r)
        elif kind == "map":
            self._validate_map(r)
        elif kind in ("state", "episode"):
            self._validate_observed(r, sources)
            if kind == "state":
                self._validate_state(r)
            else:
                self._validate_episode(r, pending_state)
        elif kind == "meta":
            self._validate_meta(r, sources)
        elif kind in ("retention", "feedback", "audit"):
            self._validate_audit(r, sources)
        else:
            raise ValueError("unsupported event memory kind")

        # The replay's logical commit time makes fresh builds byte-reproducible.
        # SQLite insertion order disambiguates revisions with equal availability.
        r["committed"] = r["available"]
        self.db.execute(
            "INSERT INTO memory_records(id,kind,subject,available,committed,payload) VALUES(?,?,?,?,?,?)",
            (r["id"], kind, r["subject"], r["available"], r["committed"], _json(r)),
        )
        self.db.executemany(
            "INSERT INTO memory_links(record_id,source_id) VALUES(?,?)",
            [(r["id"], sid) for sid in source_ids],
        )
        return r

    @staticmethod
    def _validate_source(r):
        start, end = r.get("capture_start"), r.get("capture_end")
        if not _number(start) or not _number(end) or not start <= end <= r["available"]:
            raise ValueError("invalid source temporal order")
        if not r.get("locator"):
            raise ValueError("source locator required")
        nanoseconds = r.get("capture_ns_str")
        if nanoseconds is not None and (
            not isinstance(nanoseconds, str) or re.fullmatch(r"-?[0-9]+", nanoseconds) is None
        ):
            raise ValueError("capture_ns_str must be a decimal string")
        if r.get("retention_tier") is not None and r["retention_tier"] not in TIERS:
            raise ValueError("unsupported retention tier")
        if r.get("availability_status") is not None and r["availability_status"] not in AVAILABILITY:
            raise ValueError("unsupported source availability status")
        if r.get("availability_status") == "retained":
            for asset in _assets(r):
                if _relative_path(asset.get("path")) != asset["path"] or not _fingerprint(asset.get("sha256")):
                    raise ValueError("retained asset requires a normalized relative path and SHA-256")
                size_bytes = asset.get("size_bytes")
                if size_bytes is not None and (type(size_bytes) is not int or size_bytes < 0):
                    raise ValueError("asset size must be a nonnegative byte count")

    def _validate_map(self, r):
        if not _text(r.get("coordinate_frame")) or not _text(r.get("version")):
            raise ValueError("coordinate frame and map version required")
        if r.get("map_id"):
            parent = self._reference(r["map_id"], "map", r["available"])
            if parent["coordinate_frame"] != r["coordinate_frame"]:
                raise ValueError("zone and map coordinate frames differ")

    @staticmethod
    def _validate_interval(r, sources):
        interval = r.get("valid_interval")
        if not isinstance(interval, list) or len(interval) != 2 or any(not _number(t) for t in interval):
            raise ValueError("valid_interval requires two finite timestamps")
        start, end = interval
        if not start <= end <= r["available"]:
            raise ValueError("invalid validity interval")
        if any(not any(s["capture_start"] <= t <= s["capture_end"] for s in sources) for t in interval):
            raise ValueError("validity extends beyond source coverage")

    def _validate_observed(self, r, sources):
        if not sources or r.get("status") not in STATUSES:
            raise ValueError("evidence sources and an explicit status are required")
        self._validate_interval(r, sources)
        if r.get("identity_confirmed") or r.get("safety_confirmed"):
            review = r.get("review") or {}
            if (not isinstance(review, dict) or review.get("decision") != "accepted"
                    or not _text(review.get("reviewer_id"))):
                raise ValueError("confirmation requires an accepted review with reviewer identity")

        spatial = r.get("spatial")
        if spatial:
            if not isinstance(spatial, dict):
                raise ValueError("spatial context must be an object")
            mapped = self._reference(spatial.get("map_id"), "map", r["available"])
            if mapped["coordinate_frame"] != spatial.get("coordinate_frame"):
                raise ValueError("map/frame mismatch")
            if spatial.get("zone_id"):
                zone = self._reference(spatial["zone_id"], "map", r["available"])
                if zone.get("map_id") != mapped["id"] or zone["coordinate_frame"] != mapped["coordinate_frame"]:
                    raise ValueError("zone does not belong to the referenced map version")

        roles = r.get("evidence_roles")
        if roles is not None:
            if not isinstance(roles, dict):
                raise ValueError("evidence roles must be an object")
            for role, role_sources in roles.items():
                if not set(_ids(role_sources, role)).issubset(r["source_ids"]):
                    raise ValueError("evidence role refers to an unlinked source")
        review = r.get("review")
        if review is not None and (
            not isinstance(review, dict) or not set(_ids(review.get("source_ids", []), "review source IDs"))
            .issubset(r["source_ids"])
        ):
            raise ValueError("review evidence must be linked to the record")

    @staticmethod
    def _validate_chain(r, previous, key):
        if r.get(key) != (previous["id"] if previous else None):
            raise ValueError(f"{r['kind']} revision conflict")
        if previous and r["available"] < previous["available"]:
            raise ValueError("out-of-order revision")

    def _validate_state(self, r):
        field = r.get("field")
        if not _text(field):
            raise ValueError("state field required")
        category = r.get("class_name") or r.get("category") or ""
        if not isinstance(category, str):
            raise ValueError("state class must be a string")
        category = category.strip().lower().replace("_", " ").replace("-", " ")
        if category in HUMAN_CATEGORIES or r.get("entity_kind") in {"human", "person"} or r.get("is_human") is True:
            raise ValueError("human and clothing observations belong in action episodes")
        previous = next(
            (row for row in reversed(self.records("state", r["subject"])) if row["field"] == field), None
        )
        self._validate_chain(r, previous, "previous_id")
        action = r.get("update_action")
        if action is not None and action not in ACTIONS:
            raise ValueError("unsupported state update action")
        if previous and action == "OVERWRITE" and r["status"] in {"candidate", "conflicting", "unknown"}:
            raise ValueError("an unresolved state cannot overwrite established state")
        position = r.get("position_m")
        if position is not None and (
            not isinstance(position, list) or len(position) != 3 or any(not _number(v) for v in position)
        ):
            raise ValueError("state position must contain three finite coordinates")
        hypotheses = r.get("hypotheses", [])
        if not isinstance(hypotheses, list) or any(not isinstance(h, dict) for h in hypotheses):
            raise ValueError("hypotheses must be a list of objects")
        if action == "MULTI-HYPOTHESIS" and len(hypotheses) < 2:
            raise ValueError("MULTI-HYPOTHESIS requires alternatives")
        hypothesis_ids = _ids([h.get("hypothesis_id") for h in hypotheses], "hypothesis IDs")
        if r.get("active_hypothesis_id") is not None and r["active_hypothesis_id"] not in hypothesis_ids:
            raise ValueError("active hypothesis must appear in the hypothesis list")
        for hypothesis in hypotheses:
            confidence, uncertainty = hypothesis.get("confidence"), hypothesis.get("uncertainty_m")
            if not _number(confidence) or not 0 <= confidence <= 1:
                raise ValueError("hypothesis confidence must be in [0, 1]")
            if uncertainty is not None and (not _number(uncertainty) or uncertainty < 0):
                raise ValueError("hypothesis uncertainty must be finite and nonnegative")
            position = hypothesis.get("position_m")
            if position is not None and (
                not isinstance(position, list) or len(position) != 3 or any(not _number(v) for v in position)
            ):
                raise ValueError("hypothesis position must contain three finite coordinates")
            for source_id in _ids(hypothesis.get("source_ids", []), "hypothesis source IDs"):
                self._reference(source_id, "source", r["available"])

        if action in {"HOLD", "MULTI-HYPOTHESIS"} and previous:
            for field in ("value", "position_m", "presence", "condition", "appearance_condition", "mobility",
                          "active_hypothesis_id"):
                if field in previous and r.get(field) != previous[field]:
                    raise ValueError(f"{action} cannot overwrite established {field}")
        for ref_key in ("active_observation_id", "last_positive_state_id"):
            if r.get(ref_key):
                state = self._reference(r[ref_key], "state", r["available"])
                if state["subject"] != r["subject"]:
                    raise ValueError(f"{ref_key} must refer to the same entity")

        transition = None
        if r.get("transition_id"):
            transition = self._reference(r["transition_id"], "episode", r["available"])
            if r["subject"] not in transition.get("participants", []):
                raise ValueError("state subject must participate in the transition")

        mobility_fields = {"mobility", "mobility_initial", "mobility_reason", "mobility_changed"}
        if mobility_fields.intersection(r) or previous and "mobility" in previous:
            initial, current = r.get("mobility_initial"), r.get("mobility")
            changed = r.get("mobility_changed")
            if initial not in {"movable", "immovable"} or current not in {"movable", "immovable"}:
                raise ValueError("unrecognized mobility classification")
            if not _text(r.get("mobility_reason")) or type(changed) is not bool:
                raise ValueError("mobility reason and change flag required")
            if changed != (initial != current or bool(previous and previous.get("mobility_changed"))):
                raise ValueError("mobility change flag must preserve mobility history")
            if previous and "mobility" in previous and initial != previous["mobility_initial"]:
                raise ValueError("initial mobility cannot change")
            if not previous and changed:
                raise ValueError("initial state cannot contain a mobility change")
            if (previous and previous.get("mobility") == "immovable" and initial == "immovable"
                    and current == "movable" and (
                        not transition or transition.get("event_type") != "immovable_object_moved"
                        or transition.get("status") in {"candidate", "conflicting", "unknown"}
                    )):
                raise ValueError("immovable mobility change requires a supported move episode")

    def _validate_episode(self, r, pending_state):
        kind = r.get("episode_kind")
        if kind not in EPISODE_KINDS:
            raise ValueError("episode kind required")
        prior = self.records("episode", r["subject"])
        previous = prior[-1] if prior else None
        if "previous_episode_id" in r or previous and "previous_episode_id" in previous:
            self._validate_chain(r, previous, "previous_episode_id")
        if previous and "previous_episode_id" in r:
            before_type, after_type = previous.get("event_type"), r.get("event_type")
            recovery = (
                before_type == "passage_blocked" and after_type == "passage_recovered"
                and r.get("lifecycle") == "resolved"
            )
            if previous["episode_kind"] != kind or before_type and after_type and before_type != after_type and not recovery:
                raise ValueError("episode revision changes event type")
        participants = _ids(r.get("participants", []), "participants")
        for entity in participants:
            known = self.records("state", entity, as_of=r["available"])
            if not known and not (
                pending_state and pending_state["subject"] == entity and pending_state["available"] <= r["available"]
            ):
                raise ValueError("unknown or unavailable participant")
        involved = r.get("involved_objects", [])
        if not isinstance(involved, list) or any(
            not isinstance(item, dict) or item.get("entity_id") not in participants for item in involved
        ):
            raise ValueError("involved objects must be linked participants")

        if kind == "presence" and (r.get("action") or r.get("actions") or r.get("outcome")):
            raise ValueError("presence alone cannot establish an action or outcome")
        if kind == "action" and not (r.get("action") or r.get("actions")):
            raise ValueError("action evidence required")
        if kind == "change" and not r.get("transition"):
            raise ValueError("change episode requires an evidence-linked transition")
        transition = r.get("transition") or {}
        if not isinstance(transition, dict):
            raise ValueError("transition must be an object")
        for key in ("before_state_id", "after_state_id"):
            if transition.get(key):
                state = pending_state if pending_state and transition[key] == pending_state["id"] else self._reference(
                    transition[key], "state", r["available"]
                )
                if state["subject"] not in participants or state["available"] > r["available"]:
                    raise ValueError("transition refers to an unavailable or unrelated state")
                if not set(state.get("source_ids", [])).intersection(r["source_ids"]):
                    raise ValueError("transition state does not share evidence with the event")
        conflict = r.get("conflict_resolution")
        if conflict is not None and (not isinstance(conflict, dict) or conflict.get("decision") not in CONFLICTS):
            raise ValueError("invalid conflict resolution decision")
        proposal = r.get("proposal")
        if proposal is not None and (
            not isinstance(proposal, dict) or proposal.get("operation") not in {"ADD", "EDIT", "REMOVE"}
        ):
            raise ValueError("proposal operation must be ADD, EDIT, or REMOVE")
        if proposal is not None and r["status"] not in {"candidate", "conflicting", "unknown"}:
            review = r.get("review") or {}
            if (not previous or review.get("decision") != "accepted"
                    or not _text(review.get("reviewer_id")) or not review.get("source_ids")):
                raise ValueError("a proposal needs an accepted evidence review revision")

        start, end = r["valid_interval"]
        first_seen = r.get("first_observed_at")
        if first_seen is not None and (not _number(first_seen) or not start <= first_seen <= end):
            raise ValueError("first observation must be within the event validity interval")
        occurrence = r.get("occurrence")
        if occurrence is not None:
            if not isinstance(occurrence, dict):
                raise ValueError("occurrence must be an object")
            for key in ("after", "by", "at"):
                value = occurrence.get(key)
                if value is not None and (not _number(value) or not start <= value <= end):
                    raise ValueError("occurrence time must be within the validity interval")
            if occurrence.get("after") is not None and occurrence.get("by") is not None:
                if occurrence["after"] > occurrence["by"]:
                    raise ValueError("occurrence interval is reversed")

    def _validate_meta(self, r, sources):
        vt = r.get("volatility_vt")
        if not sources or not _number(vt) or not 0 <= vt <= 1:
            raise ValueError("meta requires causal evidence and volatility_vt in [0, 1]")
        if "valid_interval" in r:
            self._validate_interval(r, sources)
        prior = self.records("meta", r["subject"])
        self._validate_chain(r, prior[-1] if prior else None, "previous_id")
        episode_ids = _ids(r.get("episode_ids", []), "episode_ids")
        episodes = [self._reference(eid, "episode", r["available"]) for eid in episode_ids]
        if r.get("transition_id"):
            self._reference(r["transition_id"], "episode", r["available"])
        if r.get("promoted_rule") and len({e["subject"] for e in episodes}) < 2:
            raise ValueError("promoted rules require multiple independent events")

    def _validate_audit(self, r, sources):
        if not sources:
            raise ValueError("audit records must link their evidence")
        if r["kind"] == "retention":
            if (r.get("source_id") not in r["source_ids"] or r.get("target_tier") not in TIERS
                    or not _text(r.get("reason")) or not _text(r.get("rule_version"))):
                raise ValueError("invalid evidence retention audit")
        if r["kind"] == "feedback":
            decision = self.get(r.get("decision_id"))
            if decision["available"] > r["available"] or not all(
                _text(r.get(key)) for key in ("outcome", "reviewer_id")
            ):
                raise ValueError("feedback must cite an available decision and identified reviewer")

    def _commit_transition(self, episode, state, meta=None):
        if episode.get("kind") != "episode" or state.get("kind") != "state":
            raise ValueError("transition requires an episode and a state")
        if episode.get("episode_kind") not in {"action", "change"}:
            raise ValueError("only action and change episodes can carry state transitions")
        if state["subject"] not in episode.get("participants", []):
            raise ValueError("state subject must participate in the transition")
        if not set(state.get("source_ids", [])).issubset(episode.get("source_ids", [])):
            raise ValueError("transition state requires episode evidence")
        if state["available"] < episode["available"]:
            raise ValueError("state cannot precede its transition")
        if (episode.get("status") in {"candidate", "conflicting", "unknown"}
                and state.get("update_action") not in {"MULTI-HYPOTHESIS", "HOLD"}):
            raise ValueError("an unresolved episode cannot overwrite live state")
        if meta is not None and episode.get("status") in {"candidate", "conflicting", "unknown"}:
            raise ValueError("an unresolved episode cannot update volatility")
        refs = episode.get("transition") or {}
        if refs.get("before_state_id") is not None and refs["before_state_id"] != state.get("previous_id"):
            raise ValueError("transition before state does not match state revision")
        if refs.get("after_state_id") is not None and refs["after_state_id"] != state["id"]:
            raise ValueError("transition after state does not match state revision")
        if meta is not None and (
            meta.get("kind") != "meta" or meta.get("subject") != state["subject"]
            or meta["available"] < state["available"]
        ):
            raise ValueError("meta update must match the state subject and availability")

        state = dict(state, transition_id=episode["id"])
        with self.transaction():
            event = self._append(episode, pending_state=state)
            revision = self._append(state)
            if meta is not None:
                return event, revision, self._append(dict(meta, transition_id=episode["id"]))
        return event, revision

    def transition(self, episode, state):
        if episode.get("episode_kind") != "action":
            raise ValueError("action episode required")
        return self._commit_transition(episode, state)

    def commit_change_transition(self, episode, state, meta=None):
        if episode.get("episode_kind") != "change":
            raise ValueError("change episode required")
        return self._commit_transition(episode, state, meta)

    def commit_standalone_episode(self, episode):
        if episode.get("kind") != "episode" or "previous_episode_id" not in episode:
            raise ValueError("standalone episode requires kind=episode and previous_episode_id")
        return self.append(episode)


def _positive_budget(value, name, *, allow_zero=False):
    if type(value) is not int or value < (0 if allow_zero else 1):
        raise ValueError(f"{name} must be a {'nonnegative' if allow_zero else 'positive'} integer")
    return value


class EventMemoryService:
    """Timeline-aware Live, Delta, Meta and evidence operations."""

    def __init__(self, layers, *, evidence_root=None, evidence_roots=(), read_only=False):
        if isinstance(layers, EventMemoryLayers):
            if read_only and not layers.read_only:
                raise ValueError("read-only service requires read-only layers")
            self.layers = layers
        else:
            self.layers = EventMemoryLayers(layers, read_only=read_only)
        self.evidence_root = Path(evidence_root or PROJECT_ROOT).absolute()
        self.evidence_roots = (self.evidence_root.resolve(), *(Path(p).resolve() for p in evidence_roots))

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def close(self):
        self.layers.close()

    def transaction(self):
        return self.layers.transaction()

    def evidence_path(self, locator):
        if isinstance(locator, dict):
            locator = locator.get("path")
        relative = _relative_path(locator)
        resolved = (self.evidence_root / relative).resolve()
        if not any(root == resolved or root in resolved.parents for root in self.evidence_roots):
            raise ValueError("evidence path escapes the configured roots")
        return resolved

    def _evidence_relative(self, path):
        if not _text(path):
            raise ValueError("evidence path required")
        candidate = Path(path)
        if candidate.is_absolute():
            candidate = candidate.relative_to(self.evidence_root)
        return _relative_path(candidate.as_posix())

    def _verified_registration(self, source):
        locator = source.get("locator")
        if isinstance(locator, dict):
            locator = dict(locator, path=self._evidence_relative(locator.get("path")))
        else:
            locator = self._evidence_relative(locator)
        record = dict(source, locator=locator)
        listed = record.get("assets", [])
        if not isinstance(listed, list) or any(not isinstance(item, dict) for item in listed):
            raise ValueError("assets must be a list of asset objects")
        if listed:
            record["assets"] = [dict(item, path=self._evidence_relative(item.get("path"))) for item in listed]
        assets = _assets(record)
        verified = []
        for asset in assets:
            path = self.evidence_path(asset["path"])
            if not path.is_file():
                raise FileNotFoundError(path)
            actual = file_fingerprint(path)
            if any(key in asset and asset[key] != actual[key] for key in ("sha256", "size_bytes")):
                raise ValueError(f"evidence fingerprint differs for {asset['path']}")
            verified.append(dict(asset, **actual))
        record.update({key: verified[0][key] for key in ("sha256", "size_bytes")})
        if isinstance(locator, dict):
            record["locator"] = verified[0]
        if listed:
            record["assets"] = verified
        record["availability_status"] = "retained"
        return record

    def write_observation(self, source_record):
        """Register an immutable source and verify every file declared retained."""
        if source_record.get("kind") != "source":
            raise ValueError("write_observation requires kind=source")
        status = source_record.get("availability_status")
        if status == "retained":
            source_record = self._verified_registration(source_record)
        elif status is None:
            try:
                source_record = self._verified_registration(source_record)
            except FileNotFoundError:
                source_record = dict(source_record, availability_status="offline")
        return self.layers.append(source_record)

    def write_state(self, state, meta=None):
        if state.get("kind") != "state":
            raise ValueError("state record required")
        if meta is None:
            return self.layers.append(state)
        if (meta.get("kind") != "meta" or meta.get("subject") != state.get("subject")
                or meta["available"] < state["available"]):
            raise ValueError("meta update must match the state subject and availability")
        return tuple(self.layers.append_many((state, meta)))

    def write_meta(self, meta):
        if meta.get("kind") != "meta":
            raise ValueError("meta record required")
        return self.layers.append(meta)

    def write_execution(self, episode, state=None, meta=None):
        """Commit an evidenced episode, optionally with state and Meta together."""
        if episode.get("proposal") and episode.get("status") in {"candidate", "conflicting", "unknown"}:
            raise ValueError("unresolved proposals enter through write_candidate")
        if state is not None:
            return self.layers._commit_transition(episode, state, meta)
        if meta is not None:
            raise ValueError("meta updates accompanying an execution require a state")
        return self.commit_standalone_episode(episode)

    def write_candidate(self, episode, state=None, meta=None):
        """Record a proposal, optionally preserving competing live hypotheses."""
        if meta is not None:
            raise ValueError("unverified proposals cannot update volatility")
        proposal = dict(episode, status="candidate")
        if state is not None:
            return self.commit_change_transition(proposal, state)
        return self.commit_standalone_episode(proposal)

    def commit_standalone_episode(self, episode):
        return self.layers.commit_standalone_episode(episode)

    def commit_change_transition(self, episode, state, meta=None):
        return self.layers.commit_change_transition(episode, state, meta)

    @staticmethod
    def _mode(mode, query):
        if mode is None:
            mode = query.get("mode")
        if mode is None:
            if any(key in query for key in ("event_type", "participant", "zone_id")):
                return "delta"
            if query.get("metric") == "volatility_vt":
                return "meta"
            return "live"
        if isinstance(mode, str) and mode.lower() in {"live", "delta", "meta"}:
            return mode.lower()
        raise ValueError("mode must be Live, Delta or Meta")

    def read_memory(self, query=None, mode=None, as_of=None, budget=None, *, subject=None, limit=None):
        """Read causal revisions with optional record and UTF-8 byte budgets."""
        if isinstance(query, str):
            query = {"subject": query}
        elif query is None:
            query = {}
        elif not isinstance(query, dict):
            raise ValueError("query must be a subject string or an object")
        mode = self._mode(mode, query)
        subject = subject if subject is not None else query.get("subject")
        if subject is not None and not _text(subject):
            raise ValueError("subject must be a nonempty string")
        if type(budget) is int:
            budget = {"max_records": budget}
        if budget is not None and not isinstance(budget, dict):
            raise ValueError("memory budget must specify record and/or byte caps")
        budget = budget or {}
        count_cap = _positive_budget(budget.get("max_records", limit if limit is not None else 50), "max_records")
        if limit is not None:
            count_cap = min(count_cap, _positive_budget(limit, "limit"))
        byte_cap = budget.get("max_bytes")
        if byte_cap is not None:
            byte_cap = _positive_budget(byte_cap, "max_bytes", allow_zero=True)

        kind = {"live": "state", "delta": "episode", "meta": "meta"}[mode]
        rows = self.layers.records(kind, subject, as_of=as_of)
        if mode in {"live", "meta"} or query.get("latest"):
            def chain(row):
                return row["subject"], row.get("field") if mode == "live" else None
            latest = {chain(row): row["id"] for row in rows}
            rows = [row for row in rows if latest[chain(row)] == row["id"]]
        if "event_type" in query:
            rows = [row for row in rows if row.get("event_type") == query["event_type"]]
        if "participant" in query:
            rows = [row for row in rows if query["participant"] in row.get("participants", [])]
        if "zone_id" in query:
            rows = [row for row in rows if (row.get("spatial") or {}).get("zone_id") == query["zone_id"]]
        items = []
        remaining = byte_cap
        for row in reversed(rows[-count_cap:]):
            if remaining is not None:
                size = len(_json(row).encode("utf-8"))
                if size > remaining:
                    break
                remaining -= size
            items.append(row)
        return dict(mode=mode, as_of=as_of, count=len(items), omitted=len(rows) - len(items), records=items[::-1])

    def _source(self, source_id):
        source = self.layers.get(source_id)
        if source["kind"] != "source":
            raise ValueError("record does not identify an evidence source")
        return source

    def _latest_retention(self, source_id, as_of=None):
        rows = self.layers.records("retention", source_id, as_of=as_of)
        return next((row for row in reversed(rows) if row.get("applied")), None)

    def read_evidence(self, source_id, budget=None, *, as_of=None, include_content=False,
                      original=False, retention_id=None, budget_bytes=None):
        """Read verified evidence and its availability separately from the ledger view."""
        if isinstance(budget, dict):
            budget = budget.get("max_bytes")
        if budget_bytes is not None:
            budget = budget_bytes if budget is None else min(
                _positive_budget(budget, "budget", allow_zero=True),
                _positive_budget(budget_bytes, "budget_bytes", allow_zero=True),
            )
        if budget is not None:
            _positive_budget(budget, "budget", allow_zero=True)
        elif include_content:
            budget = 16 * 1024 * 1024
        source = self._source(source_id)
        if as_of is not None:
            if not _number(as_of):
                raise ValueError("as_of must be a finite Unix timestamp")
            if source["available"] > as_of:
                return dict(source_id=source_id, availability_status="not_available", locator=None, assets=[])

        if retention_id is not None:
            if original:
                raise ValueError("select either the original evidence or an archive revision")
            retention = self.layers.get(retention_id)
            if (retention["kind"] != "retention" or retention.get("source_id") != source_id
                    or not retention.get("applied")):
                raise ValueError("retention revision does not identify applied evidence for this source")
            if as_of is not None and retention["available"] > as_of:
                return dict(source_id=source_id, availability_status="not_available", locator=None, assets=[])
        else:
            retention = None if original else self._latest_retention(source_id, as_of)
        tier = source.get("retention_tier")
        record = source
        status = source.get("availability_status", "unverified")
        if retention:
            tier = retention["target_tier"]
            if tier == "summary_only":
                status = "summary_only"
            elif retention.get("archive"):
                record = retention["archive"]
                status = "retained"
        elif source.get("retention_tier") == "summary_only":
            status = "summary_only"
        response = {
            "source_id": source_id,
            "retention_tier": tier,
            "availability_status": status,
            "capture_start": source["capture_start"],
            "capture_end": source["capture_end"],
            "available": source["available"],
            "locator": None,
            "assets": [],
        }
        if status not in {"retained", "unverified"}:
            if status == "summary_only":
                try:
                    primary = _assets(record)[0]
                    if _fingerprint(primary.get("sha256")):
                        response["sha256"] = primary["sha256"]
                except (KeyError, TypeError, ValueError):
                    pass
            return response
        try:
            assets = _assets(record)
            if any(not _fingerprint(asset.get("sha256")) for asset in assets):
                return dict(response, availability_status="unverified")
            verified = []
            remaining = budget
            for asset in assets:
                path = self.evidence_path(asset["path"])
                if not path.is_file():
                    return dict(response, availability_status="missing")
                if remaining is not None and path.stat().st_size > remaining:
                    return dict(response, availability_status="budget_exceeded")
                actual = file_fingerprint(path, budget=remaining, include_content=include_content)
                if (asset["sha256"] != actual["sha256"]
                        or asset.get("size_bytes", actual["size_bytes"]) != actual["size_bytes"]):
                    return dict(response, availability_status="hash_mismatch")
                verified.append(dict(asset, **actual))
                if remaining is not None:
                    remaining -= actual["size_bytes"]
        except OverflowError:
            return dict(response, availability_status="budget_exceeded")
        except (ValueError, RuntimeError, PermissionError):
            return dict(response, availability_status="restricted")
        except OSError:
            return dict(response, availability_status="missing")
        return dict(response, availability_status="retained", assets=verified,
                    locator=verified[0]["path"], sha256=verified[0]["sha256"],
                    size_bytes=sum(item["size_bytes"] for item in verified))

    def _protected(self, source_id, as_of):
        histories = {}
        for row in self.layers.records("episode", as_of=as_of):
            histories.setdefault(row["subject"], []).append(row)
        for history in histories.values():
            current = history[-1]
            hold = current["episode_kind"] == "alignment_hold"
            conflict = (
                current.get("status") == "conflicting"
                or (current.get("conflict_resolution") or {}).get("decision") in {"coexist", "await_observation"}
            )
            safety_open = current.get("lifecycle") == "open" and (
                current.get("event_type") in SAFETY_EVENTS or current.get("priority") in ("high", "critical")
            )
            if (hold or conflict or safety_open) and any(source_id in row["source_ids"] for row in history):
                return True
        return False

    def manage_retention(self, source_id, target_tier=None, reason=None, rule_version=None, *,
                         available=None, metrics=None, weights=None, archive=None):
        """Append a cost-utility decision and use a verified derivative when supplied."""
        from time import time

        if not _text(reason) or not _text(rule_version):
            raise ValueError("retention requires a reason and rule version")
        if target_tier is not None and target_tier not in TIERS:
            raise ValueError("unsupported target tier")
        utility = None if metrics is None else retention_utility(**metrics, weights=weights)
        if target_tier is None and utility is None:
            raise ValueError("target tier or utility inputs required")
        with self.transaction():
            source = self._source(source_id)
            at = max(time(), source["available"]) if available is None else available
            if not _number(at) or at < source["available"]:
                raise ValueError("retention time precedes source availability")
            protected = self._protected(source_id, at)
            requested = target_tier if target_tier is not None else select_retention_tier(utility, protected)
            if requested == "full_rgbd" and not protected:
                raise ValueError("full RGB-D tier requires open safety, conflict, or alignment-hold evidence")
            target = "full_rgbd" if protected else requested
            prior = self._latest_retention(source_id, at)
            previous_tier = prior["target_tier"] if prior is not None else source.get("retention_tier")
            if archive is not None:
                if target not in {"crop", "degraded"}:
                    raise ValueError("archive derivative requires the crop or degraded tier")
                archive = self._verified_registration(archive)
            keep_original = target == "full_rgbd" and self.read_evidence(
                source_id, original=True
            )["availability_status"] == "retained"
            applied = target == "summary_only" or archive is not None or keep_original
            key = (source_id, available, requested, target, reason, rule_version, metrics, weights, archive)
            audit_id = _stable_id("retention", key)
            try:
                return self.layers.get(audit_id)
            except KeyError:
                pass
            return self.layers.append({
                "id": audit_id, "kind": "retention", "subject": source_id,
                "source_id": source_id, "source_ids": [source_id], "available": at,
                "previous_tier": previous_tier, "requested_tier": requested, "target_tier": target,
                "utility": utility, "utility_inputs": metrics, "utility_weights": weights,
                "protected": protected, "reason": reason, "rule_version": rule_version,
                "archive": archive, "applied": applied,
            })

    def manage_conflict(self, decision, episode_record, *, state=None, meta=None):
        """Append an explicit, source-linked resolution of an existing episode."""
        if decision not in CONFLICTS:
            raise ValueError("invalid conflict resolution decision")
        if not episode_record.get("previous_episode_id"):
            raise ValueError("conflict handling requires the prior episode revision ID")
        details = dict(episode_record.get("conflict_resolution") or {}, decision=decision)
        revision = dict(episode_record, conflict_resolution=details)
        if decision in {"coexist", "await_observation"}:
            revision["status"] = "conflicting"
            if meta is not None:
                raise ValueError("unresolved conflicts cannot update volatility")
        if state is not None:
            return self.layers._commit_transition(revision, state, meta)
        if meta is not None:
            raise ValueError("meta updates accompanying a conflict require a state")
        return self.commit_standalone_episode(revision)

    def report_feedback(self, decision_id, outcome, source_ids, reviewer_id, notes="", *,
                        available=None, details=None):
        """Persist review feedback in the ledger for an independent policy replay."""
        from time import time

        sources = _ids(list(source_ids), "source_ids") if not isinstance(source_ids, str) else []
        if not sources or not _text(outcome) or not _text(reviewer_id):
            raise ValueError("feedback requires outcome, reviewer and sources")
        key = (decision_id, outcome, sources, reviewer_id, notes, available, details)
        trace_id = _stable_id("feedback", key)
        with self.transaction():
            try:
                return self.layers.get(trace_id)
            except KeyError:
                pass
            decision = self.layers.get(decision_id)
            latest_source = max(self._source(sid)["available"] for sid in sources)
            at = max(time(), decision["available"], latest_source) if available is None else available
            return self.layers.append({
                "id": trace_id, "kind": "feedback", "subject": decision_id,
                "available": at, "decision_id": decision_id, "outcome": outcome,
                "source_ids": sources, "reviewer_id": reviewer_id,
                "notes": notes, "details": details,
            })
