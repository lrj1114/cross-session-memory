"""Project consecutive legacy interaction slices without modifying the source ledger."""

import json
import math

# Only stationary actions that identify the object being used qualify. A shared
# landmark near two pedestrians is insufficient evidence for a continuing action.
_ACTION_OBJECTS = {"坐在长椅上": "bench", "坐在椅子上": "chair", "扶住玻璃门": "door"}


def _anchor(row, details):
    action = details.get("activity_tag")
    kind = _ACTION_OBJECTS.get(action)
    if not kind:
        return None
    objects = {
        obj["entity_id"]
        for obj in details.get("nearby_objects") or []
        if isinstance(obj, dict)
        and obj.get("class_name") == kind
        and obj.get("entity_id")
        and isinstance(obj.get("distance_m"), (int, float))
        and 0 <= obj["distance_m"] <= 2.0
    }
    if len(objects) != 1:
        return None
    start, end = details.get("frame_start"), details.get("frame_end")
    t0, t1 = details.get("timestamp"), details.get("timestamp_end")
    pos = details.get("position")
    if not (
        isinstance(start, int)
        and isinstance(end, int)
        and 0 <= start <= end
        and isinstance(t0, (int, float))
        and isinstance(t1, (int, float))
        and t0 <= t1
        and isinstance(pos, list)
        and len(pos) in (2, 3)
        and all(
            isinstance(x, (int, float)) and math.isfinite(x) for x in [t0, t1, *pos]
        )
    ):
        return None
    return (
        row["session_id"],
        action,
        objects.pop(),
        row["entity_id"],
        row["related_entity_id"],
    )


def _continues(first, second):
    # The old importer started a new slice when the camera moved 12 m. Compare
    # the person positions from the representative frames of adjacent slices.
    return (
        second["frame_start"] == first["frame_end"] + 1
        and 0 <= second["timestamp"] - first["timestamp_end"] <= 0.5
        and len(first["position"]) == len(second["position"])
        and math.dist(first["position"], second["position"]) <= 0.75
    )


def _join(kept, first, other, second):
    # Retain the first representative frame, its boxes, count and description.
    # The last detected person may be a passer-by, so no displacement is known.
    first.update(
        frame_end=second["frame_end"],
        timestamp_end=second["timestamp_end"],
        duration_s=round(second["timestamp_end"] - first["timestamp"], 1),
        position_end=None,
        displacement_m=None,
    )
    if isinstance(first.get("frame_count"), int) and isinstance(
        second.get("frame_count"), int
    ):
        first["frame_count"] += second["frame_count"]
    ids = [kept["event_id"], *(first.get("merged_event_ids") or [])]
    ids.extend([other["event_id"], *(second.get("merged_event_ids") or [])])
    first["merged_event_ids"] = list(dict.fromkeys(ids))
    first["evidence_frames"] = sorted(
        set(first.get("evidence_frames") or [])
        | set(second.get("evidence_frames") or [])
    )
    paths = list(
        dict.fromkeys(
            json.loads(kept["evidence_paths"]) + json.loads(other["evidence_paths"])
        )
    )
    if "evidence_paths" in first or "evidence_paths" in second:
        first["evidence_paths"] = paths
    kept["evidence_paths"] = json.dumps(paths, ensure_ascii=False)
    kept["details_json"] = json.dumps(first, ensure_ascii=False)


def project_history_events(rows):
    """Return ledger-shaped records and a map from removed row IDs to their survivors.

    Keep the input order and all non-merged rows intact, even when the SQL query
    returns slices out of chronological order. Historical aliases stay in details.
    """
    records = [dict(row) for row in rows]
    candidates = []
    for row in records:
        if (
            row["human_review"] != "legacy_import"
            or row["event_type"] != "human_object_interaction"
        ):
            continue
        details = json.loads(row["details_json"])
        key = _anchor(row, details) if isinstance(details, dict) else None
        if key is not None:
            candidates.append((key, row, details))

    aliases, last = {}, {}
    for key, row, details in sorted(
        candidates, key=lambda c: (c[2]["frame_start"], c[1]["event_id"])
    ):
        if key in last and _continues(last[key][1], details):
            kept, first = last[key]
            _join(kept, first, row, details)
            aliases[row["event_id"]] = kept["event_id"]
        else:
            last[key] = row, details
    return [row for row in records if row["event_id"] not in aliases], aliases
