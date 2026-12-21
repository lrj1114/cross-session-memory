"""Causal run-local map. Only the frame loop applies worker results to the ledger."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from queue import SimpleQueue

from activity_episodes import merge_activity_events
from local_window_settler import track_to_dict
from object_groups import nearby_groups
from physical_instances import match_views
from physical_memory import register_observations
from replay_updater_vlm import restore_track
from workspace_paths import PROJECT


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def write_atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(encode(data), encoding="utf-8")
    tmp.replace(path)


def record_activity(con, event):
    """Repeated observations extend the event without changing its ID or review."""
    cursor = con.execute(
        """INSERT INTO events(event_id,session_id,event_type,position_m,summary_zh,
                  evidence_paths,confidence,human_review,event_time_s,details_json)
           VALUES (?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(event_id) DO UPDATE SET event_type=excluded.event_type,
             position_m=excluded.position_m, summary_zh=excluded.summary_zh,
             evidence_paths=excluded.evidence_paths, confidence=excluded.confidence,
             event_time_s=excluded.event_time_s, details_json=excluded.details_json
           WHERE events.session_id=excluded.session_id AND events.event_type NOT IN ('object_change','new_area')
             AND excluded.event_type NOT IN ('object_change','new_area')
             AND events.human_review='pending'""",
        (
            event["event_id"],
            event["session_id"],
            event["event_type"],
            encode(event["position_m"]),
            event["summary_zh"],
            encode(event["evidence_paths"]),
            event.get("confidence"),
            event["human_review"],
            event["event_time_s"],
            encode(event["metadata"]),
        ),
    )
    if cursor.rowcount != 1:
        raise ValueError(f"Cannot revise protected event {event['event_id']}")


def sync_events(con, sid, previous, events, current):
    """Retire only pending rows absorbed by a new grouping in this session."""
    updated = {ev["event_id"]: ev for ev in events}
    if len(updated) != len(events) or any(
        ev["session_id"] != sid or ev["metadata"]["frame_end"] > current
        or ev["event_type"] in ("object_change", "new_area") for ev in events
    ):
        raise ValueError("Duplicate or invalid activity revision")
    for key in previous.keys() - updated.keys():
        if con.execute(
            "DELETE FROM events WHERE session_id=? AND event_id=? "
            "AND human_review='pending' AND event_type NOT IN ('object_change','new_area')", (sid, key)
        ).rowcount != 1:
            raise ValueError(f"Cannot retire protected event {key}")
    for key, event in updated.items():
        if previous.get(key) != event:
            record_activity(con, event)
    return updated


class IncrementalMap:
    """Own the accepted detector tracks until local fusion hands off final rows.

    A detector ID is submitted once. The originals stay in the tracker for
    association across future frames. Only canonical IDs reach the updater.
    """

    def __init__(self, updater, slow, out_dir: Path, start: int, end: int | None):
        self.updater = updater
        self.slow = slow
        self.out = out_dir
        self.sid = updater.session_id
        self.start, self.end = start, end
        self.pending = {}
        self.rows = {}
        self.tracks = {}
        self.events = {}
        self.area_events = []
        self.raw_activities = {}
        self.people = {}
        self.vehicles = None
        self._vehicle_snapshot = None
        self.activity_exclusions = []
        self.groups = []
        self.windows = SimpleQueue()
        self.actions = SimpleQueue()
        self.path = {}
        self.stats = Counter()
        self._previous = {}
        self._linked = set()
        self._aliases = {}
        self._revisited = set()
        self._published_events = 0
        (self.out / "activity").mkdir(exist_ok=True)
        (self.out / "live_progress.ndjson").write_text("", encoding="utf-8")
        # This is the changing map inside the session ledger. Confirmed
        # identities additionally use the append-only entity observations.
        updater.con.execute("""CREATE TABLE IF NOT EXISTS online_map (
            session_id TEXT NOT NULL REFERENCES sessions(session_id),
            kind TEXT NOT NULL, item_id TEXT NOT NULL, frame INTEGER NOT NULL,
            payload TEXT NOT NULL CHECK(json_valid(payload)),
            PRIMARY KEY(session_id,kind,item_id))""")

    def accept(self, tr):
        tr.committed = True
        self.pending[tr.track_id] = tr
        if nearby_groups(tr, self.updater.groups, self.updater.entities):
            # Keep competing members visible to the same-site assignment
            # until their own views have also settled.
            self.updater.held_group_tracks[tr.track_id] = tr

    def on_window(self, rows, frame, stats):
        self.windows.put((rows, frame, stats["input_ids"], stats.get("layouts", [])))

    def _fold_revisit(self, row):
        """Only extend an existing identity when exactly one old row is supported."""
        if not self.updater.require_current_layout:
            return False
        anchor = row.get("anchor_entity_id")
        candidates = [
            other for other in self.rows.values()
            if (anchor and other.get("anchor_entity_id") == anchor)
            or match_views(other, row, self.updater.query_poses, self.updater.k)
        ]
        if len(candidates) != 1:
            return False
        other = candidates[0]
        tid = other["track_id"]
        tr = self.tracks[tid]
        source_ids = row.get("merged_track_ids", [row["track_id"]])
        combined = set(other.get("merged_track_ids", [tid])) | set(source_ids)
        other["merged_track_ids"] = sorted(combined)
        for src in source_ids:
            self._aliases[src] = tid
        by_frame = {v["frame_idx"]: v for v in row["observations"]}
        by_frame.update({v["frame_idx"]: v for v in tr.observations})
        old = other.get("evidence_quality", {}).get("score")
        new = row.get("evidence_quality", {}).get("score")
        if new is not None and old is not None and new > old and not anchor:
            for key in ("best_frame", "best_box", "best_score", "best_truncated"):
                setattr(tr, key, row[key])
                other[key] = row[key]
            other["evidence_quality"] = row["evidence_quality"]
            # Two detectors can have different boxes at the same instant.
            # The selected frame and the selected measurement are one unit.
            by_frame[row["best_frame"]] = next(
                o for o in row["observations"]
                if o["frame_idx"] == row["best_frame"] and o["box"] == row["best_box"]
            )
        tr.frames = sorted(by_frame)
        tr.observations = [by_frame[f] for f in tr.frames]
        tr.first_frame, tr.last_frame = tr.frames[0], tr.frames[-1]
        tr.sum_conf = sum(o["conf"] for o in tr.observations)
        tr.max_conf = max(o["conf"] for o in tr.observations)
        other.update(frames=tr.frames, observations=tr.observations, first_frame=tr.first_frame,
                     last_frame=tr.last_frame, num_obs=len(tr.frames), max_conf=tr.max_conf,
                     mean_conf=tr.sum_conf/len(tr.frames))
        self._revisited.add(tid)
        self.stats["cross_window_merges"] += 1
        return True

    def _apply_window(self, rows, frame, input_ids, layouts, current, final):
        updater = self.updater
        sources = {tid: self.pending.pop(tid) for tid in input_ids}
        for tid in input_ids:
            updater.held_group_tracks.pop(tid, None)
        # Resolve repeat visits before any write or submission for change review.
        # Do not partially reuse a layout: its other slots still need support.
        rows = [row for row in rows if not self._fold_revisit(row)]
        kept = {t["track_id"] for t in rows}
        updater.layouts.extend(g for g in layouts if set(g["track_ids"]) <= kept)
        fresh = []
        origins = Counter(i for row in rows for i in row.get("merged_track_ids", [row["track_id"]]))
        for row in rows:
            tid = row["track_id"]
            if tid in self.rows or tid in self.pending:
                raise ValueError(f"Duplicate local object {tid}")
            tr = restore_track(row, updater.w, updater.h)
            tr.max_conf = row["max_conf"]
            tr.sum_conf = row["mean_conf"] * len(tr.frames)
            tr.motion_state = row.get("motion_state", "static")
            for key in ("subtype", "facade_geometry", "appearance", "anchor_entity_id"):
                setattr(tr, key, row.get(key))
            row["settled_frame"] = frame
            row["applied_frame"] = current
            self.tracks[tid] = tr
            self.rows[tid] = row
            # Only unambiguous detector IDs can contribute revisit evidence.
            for src in row.get("merged_track_ids", [tid]):
                if src not in sources or origins[src] != 1 or src in row.get("part_track_ids", []):
                    continue
                if row.get("row_instance"):
                    continue
                self._aliases[src] = tid
                if sources[src].last_frame > frame:
                    self.revisit(sources[src], since=frame)
            fresh.append(tr)
        # Resolve competitors in the same window jointly, before the first
        # irreversible observation. Neighbouring groups have their own barrier.
        singles = [tr for tr in fresh if not nearby_groups(tr, updater.groups, updater.entities)]
        if len(singles) > 1 or any(tr.anchor_entity_id for tr in singles):
            updater.assign_tracks(singles, exclude_seen=True)
        for tr in fresh:
            row = self.rows[tr.track_id]
            row["association"] = updater.update_from_track(
                tr, current, defer_groups=True, review_stage="local" if not final else None
            )
            updater.assignments.pop(tr.track_id, None)
        if not final:
            updater.finalize_group_matching(
                [tr.track_id for tr in fresh if tr.last_frame <= frame], current_frame=current
            )
        # Only unambiguous independent structures may create a new physical
        # observation without a change verdict. Never promote rejected boxes.
        independent = [
            r
            for r in rows
            if r["track_id"] not in updater.held_group_tracks
            and r["track_id"] not in updater.change_candidate_track_ids
        ]
        register_observations(updater, independent, fresh)
        self.stats["windows"] += 1
        self.stats["accepted_inputs"] += len(input_ids)
        self.stats["fused_outputs"] += len(rows)

    def revisit(self, source, *, since=None):
        # Keep late observations for a settled instance without generating a
        # second change proposal. Never pool a split or a dependent part.
        tid = self._aliases.get(source.track_id)
        row = self.rows.get(tid)
        if (
            not row
            or row.get("split_from") is not None
            or row.get("structure_family")
            or source.last_frame <= row["last_frame"]
        ):
            return
        tr = self.tracks[tid]
        tail = (
            source.observations[-1:]
            if since is None
            else (o for o in source.observations if o["frame_idx"] > since)
        )
        for obs in tail:
            if obs["frame_idx"] <= tr.last_frame:
                continue
            tr.observations.append(dict(obs, source_track_id=source.track_id))
            tr.frames.append(obs["frame_idx"])
            tr.last_frame = obs["frame_idx"]
            tr.max_conf = max(tr.max_conf, obs["conf"])
            tr.sum_conf += obs["conf"]
        row.update(
            last_frame=tr.last_frame,
            num_obs=len(tr.frames),
            max_conf=tr.max_conf,
            mean_conf=tr.sum_conf / len(tr.frames),
        )
        self._revisited.add(tid)

    def _sync_associations(self):
        changed = False
        for alert in [*self.slow.confirmed_alerts, *self.slow.rejected_candidates]:
            tid = alert.get("track_id")
            linked = alert.get("new_entity_id") or alert.get("continued_entity_id")
            if linked and tid in self.tracks and tid not in self._linked:
                self.tracks[tid].matched_entity_id = linked
                self._linked.add(tid)
                changed = True
        return changed

    def _register_reviewed_members(self, current):
        """Release a measured member when review confirms the object but rejects novelty."""
        updater = self.updater
        if not updater.require_current_layout:
            return False
        changed = False
        for alert in self.slow.rejected_candidates:
            tid = alert.get("track_id")
            if alert.get("change_type") != "appeared" or tid not in updater.change_candidate_track_ids:
                continue
            track = self.tracks.get(tid)
            if track is None or track.matched_entity_id or tid in updater.held_group_tracks:
                continue
            row = self.rows[tid]
            if not row.get("row_instance") or not any(tid in g["track_ids"] for g in updater.layouts):
                continue
            # A skipped/failed review, a different representative, or an
            # ambiguous comparison must stay on the normal end-of-input path.
            verdict = alert.get("verdict") or {}
            if (
                track.last_frame > current
                or alert.get("review_stage") != "local"
                or not row["applied_frame"] <= alert.get("detected_frame", -1) <= current
                or alert.get("entity_id")
                or alert.get("class_name") != track.cls
                or alert.get("first_frame") != track.first_frame
                or alert.get("best_frame") != track.best_frame
                or alert.get("best_box") != track.best_box
                or verdict.get("error")
                or verdict.get("skipped")
                or verdict.get("confidence") != "high"
                or not all(
                    verdict.get(k) is True
                    for k in ("same_place", "box_is_target", "history_visible", "history_has_target")
                )
            ):
                continue
            # Keep the ordinary multi-view and identity gates. The rejection
            # neither establishes a historical ID nor creates a change event.
            register_observations(updater, [row], [track])
            if track.matched_entity_id:
                self.stats["reviewed_members_registered"] += 1
                changed = True
        return changed

    def advance(self, current, cam_xy=None, *, final=False):
        """Called under the shared SQLite lock, never from inference threads."""
        dirty = self._sync_associations()
        if not final and self._register_reviewed_members(current):
            dirty = True
        while not self.windows.empty():
            self._apply_window(*self.windows.get(), current, final)
            dirty = True
        new_people = False
        while not self.actions.empty():
            event = self.actions.get()
            if event["session_id"] != self.sid or event["metadata"]["frame_end"] > current:
                raise ValueError("Activity evidence outside current session or frame")
            self.raw_activities[event["event_id"]] = event
            new_people = True
        passes = self.vehicles.events if self.vehicles else None
        if new_people or passes is not self._vehicle_snapshot or final:
            self._vehicle_snapshot = passes
            self.activity_exclusions = []
            raw = sorted(self.raw_activities.values(), key=lambda e: e["event_time_s"])
            episodes = merge_activity_events(
                raw, self.people, vehicles=self.vehicles.detections if self.vehicles else {},
                excluded=self.activity_exclusions,
            )
            revised = sync_events(self.updater.con, self.sid, self.events, episodes + (passes or []), current)
            if new_people or revised != self.events:
                self.stats["event_updates"] += 1
                self.stats["raw_person_events"] = len(raw)
                self.stats["person_events"] = len(episodes)
                self.stats["vehicle_events"] = len(passes or [])
                self.events = revised
                dirty = True
        if final:
            if self.pending:
                raise RuntimeError(f"Unsettled live tracks at end of input: {sorted(self.pending)}")
            self.updater.finalize_group_matching()
            self.updater.finalize_departures(settled_tracks=self.tracks.values())
        elif cam_xy is not None:
            quiet = [
                tid
                for tid in self._revisited.intersection(self.updater.held_group_tracks)
                if current - self.tracks[tid].last_frame >= 25
            ]
            if quiet and self.updater.finalize_group_matching(quiet, current_frame=current):
                dirty = True
            self.stats["departures_submitted"] += self.updater.finalize_departures(
                current_frame=current,
                cam_xy=cam_xy,
                pending_tracks=self.pending.values(),
                settled_tracks=self.tracks.values(),
            )
        if dirty or final:
            self.groups = self.updater.record_groups(self.tracks.values(), provisional=True)
        return dirty

    def finish(self):
        self._sync_associations()
        if (
            self.pending
            or self.updater.held_group_tracks
            or not self.windows.empty()
            or not self.actions.empty()
        ):
            raise RuntimeError("Cannot finish with unapplied observations")
        if any(a.get("provisional") for a in self.slow.confirmed_alerts):
            raise RuntimeError("Unresolved provisional alert at end of stream")
        # Confirmed row members have independent multi-view evidence even
        # when the old ledger has no corresponding identity. This records an
        # observation, never an "appeared" verdict.
        arrays = [r for r in self.rows.values() if r.get("row_instance")]
        register_observations(self.updater, arrays, self.tracks.values())
        self.groups = self.updater.record_groups(self.tracks.values())
        for tid, row in self.rows.items():
            tr = self.tracks[tid]
            row.update(
                class_name=tr.cls, matched_entity_id=tr.matched_entity_id, **self.updater.group_metadata(tid)
            )
            if getattr(tr, "subtype", None):
                row["subtype"] = tr.subtype
            if row["association"]["action"] == "group_pending":
                row["association"].update(
                    action="group_observation"
                    if row.get("group_observation")
                    else "continued"
                    if tr.matched_entity_id
                    else "unmatched",
                    entity_id=tr.matched_entity_id or row.get("group_entity_id"),
                )
        self.stats["revisited_tracks"] = len(self._revisited)

    def _check_ledger(self, state):
        con = self.updater.con
        saved = {
            (kind, key): payload
            for kind, key, payload in con.execute(
                "SELECT kind,item_id,payload FROM online_map WHERE session_id=?", (self.sid,)
            )
        }
        ids = {
            r[0]
            for r in con.execute(
                "SELECT event_id FROM events WHERE session_id=? AND event_type IN "
                "('human_activity','human_object_interaction','dynamic_object_motion','vehicle_sighting')",
                (self.sid,),
            )
        }
        changes = con.execute(
            "SELECT count(*) FROM events WHERE session_id=? AND event_type='object_change'", (self.sid,)
        ).fetchone()[0]
        areas = {row[0] for row in con.execute(
            "SELECT event_id FROM events WHERE session_id=? AND event_type='new_area'", (self.sid,)
        )}
        if (saved != state or ids != self.events.keys() or changes != len(self.slow.confirmed_alerts)
                or areas != {event["event_id"] for event in self.area_events}):
            raise RuntimeError("Final session ledger and online map disagree")
        if con.execute("PRAGMA foreign_key_check").fetchone():
            raise RuntimeError("Invalid entity or session reference in final ledger")
        self.stats["consistency_checked"] = True

    def map_tracks(self):
        for tid, tr in self.tracks.items():
            row = self.rows[tid]
            yield {
                "track_id": tid,
                "class_name": tr.cls,
                "position_m": row["position_m"],
                "matched_entity_id": tr.matched_entity_id,
                "best_frame": tr.best_frame,
                "best_box": tr.best_box,
                "last_frame": tr.last_frame,
                "num_obs": len(tr.frames),
                "phase": "group_pending" if tid in self.updater.held_group_tracks else "settled",
                "merged_track_ids": row.get("merged_track_ids", [tid]),
                "part_track_ids": row.get("part_track_ids", []),
                **self.updater.group_metadata(tid),
            }
        for tid, tr in self.pending.items():
            row = track_to_dict(tr)
            yield {
                **{
                    k: row[k]
                    for k in (
                        "track_id",
                        "class_name",
                        "position_m",
                        "best_frame",
                        "best_box",
                        "last_frame",
                        "num_obs",
                    )
                },
                "matched_entity_id": None,
                "phase": "tracking",
            }

    def publish(self, current, zones, stage="running"):
        con = self.updater.con
        events = sorted(self.events.values(), key=lambda x: x["event_time_s"])
        changes = [dict(row) for row in self.slow.confirmed_alerts]
        tracks = list(self.map_tracks())
        # Store only changed projections. Retire absorbed track IDs atomically
        # in the same commit as new observations and current group membership.
        state = {}
        for kind, items, key in (
            ("track", tracks, "track_id"),
            ("group", self.groups, "group_entity_id"),
            ("change", changes, "seq"),
            ("zone", zones, "id"),
            ("contested_departure", self.updater.contested_departures, "entity_id"),
        ):
            for item in items:
                state[kind, str(item[key])] = encode(item)
        con.executemany(
            "DELETE FROM online_map WHERE session_id=? AND kind=? AND item_id=?",
            [(self.sid, *k) for k in self._previous.keys() - state.keys()],
        )
        con.executemany(
            """INSERT INTO online_map VALUES (?,?,?,?,?)
                           ON CONFLICT(session_id,kind,item_id) DO UPDATE SET
                           frame=excluded.frame, payload=excluded.payload""",
            [(self.sid, *k, current, v) for k, v in state.items() if self._previous.get(k) != v],
        )
        if stage == "finished":
            self._check_ledger(state)
        con.commit()
        self._previous = state
        payload = {
            "session_id": self.sid,
            "frame": current,
            "frames_processed": current - self.start + 1,
            "total_frames": self.end - self.start if self.end is not None else None,
            "stage": stage,
            "tracks": tracks,
            "path_xy": [self.path[i] for i in sorted(self.path)],
            "groups": self.groups,
            "events": events,
            "area_events": self.area_events,
            "changes": changes,
            "zones": zones,
            "stats": dict(self.stats, area_events=len(self.area_events)),
            "contested_departures": self.updater.contested_departures,
        }
        write_atomic(self.out / "live_map.json", payload)
        if (
            self.stats["event_updates"] != self._published_events
            or stage != "running"
            or current == self.start
        ):
            dataset = self.updater.query_dataset.resolve()
            data = {
                "source": "online",
                "session_id": self.sid,
                "events": events,
                "dataset": str(dataset.relative_to(PROJECT) if dataset.is_relative_to(PROJECT) else dataset),
                "counts": dict(Counter(e["event_type"] for e in events)),
                "human_candidates": [],
                "vehicle_candidates": [],
            }
            write_atomic(self.out / "activity/events.json", data)
            write_atomic(self.out / "activity/person-windows.json", {
                "session_id": self.sid, "excluded": self.activity_exclusions,
                "events": sorted(self.raw_activities.values(), key=lambda e: e["event_time_s"]),
            })
            self._published_events = self.stats["event_updates"]
        if stage == "running":
            with (self.out / "live_progress.ndjson").open("a", encoding="utf-8") as f:
                f.write(
                    encode(
                        dict(
                            frame=current,
                            settled=len(self.rows),
                            groups=len(self.groups),
                            events=len(events),
                            changes=len(changes),
                            zones=len(zones),
                            contested_departures=len(self.updater.contested_departures),
                            **self.stats,
                        )
                    )
                    + "\n"
                )
        return payload
