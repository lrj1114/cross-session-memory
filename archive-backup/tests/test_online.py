"""Evidence and durability boundaries of the live incremental memory."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import tempfile
import unittest

from park_memory.online import OnlineMemory


def observation(track="bench-1", position=(0, 0, 0), **kwargs):
    return {"track_id": track, "category": "bench", "description": "red wooden park bench",
            "position": list(position) if position is not None else None,
            "dimensions": [2.0, .7, .9], "attributes": {"condition": "intact"},
            "evidence": {"rgb_path": "fixture/rgb/000001.png"}, **kwargs}


def packet(frame=1, timestamp=None, session="walk-1", observations=None, **kwargs):
    return {"session_id": session, "frame_id": frame,
            "timestamp": float(frame if timestamp is None else timestamp),
            "coordinate_frame": "world", "localization": {"status": "localized", "version": "map-v1"},
            "observations": [observation()] if observations is None else observations, **kwargs}


class OnlineMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "live.sqlite3"
        self.memory = OnlineMemory(self.path)

    def tearDown(self):
        self.memory.close()
        self.temp.cleanup()

    def first_id(self, **kwargs):
        delta = self.memory.ingest(packet(**kwargs))
        return (delta["created_entity_ids"] or delta["quarantined_entity_ids"])[0]

    def test_track_updates_one_entity_and_retains_history(self):
        eid = self.first_id()
        delta = self.memory.ingest(packet(2, observations=[observation(position=(.5, 0, 0), attributes={"condition": "damaged"})]))
        self.assertEqual(delta["reused_entity_ids"], [eid])
        self.assertEqual(delta["created_entity_ids"], [])
        self.assertEqual(delta["associations"][0]["method"], "session_track")
        history = self.memory.history(eid)
        self.assertEqual(len(history["observations"]), 2)
        self.assertEqual(history["entity"]["position"], [.5, 0, 0])
        self.assertEqual(history["observations"][0]["attributes"]["condition"], "intact")
        differences = [e for e in delta["events"] if "difference" in e["type"]]
        self.assertEqual({e["type"] for e in differences}, {"position_difference", "attribute_difference:condition"})
        self.assertTrue(all(e["status"] == "candidate" for e in differences))

    def test_cross_session_reuses_historical_entity(self):
        eid = self.first_id()
        delta = self.memory.ingest(packet(1, 10, "walk-2", [observation("fresh-track-7", (.1, 0, 0))]))
        self.assertEqual(delta["reused_entity_ids"], [eid])
        self.assertEqual(delta["associations"][0]["method"], "cross_session")
        self.assertEqual(delta["associations"][0]["status"], "supported")
        self.assertEqual(self.memory.snapshot()["counts"]["canonical_entities"], 1)
        self.assertEqual(self.memory.history(eid)["entity"]["first_session_id"], "walk-1")
        self.assertEqual(self.memory.history(eid)["entity"]["last_session_id"], "walk-2")
        self.assertIn("reobserved", [e["type"] for e in delta["events"]])

    def test_twins_are_quarantined_instead_of_overwriting_history(self):
        baseline = self.memory.ingest(packet(observations=[observation("left", (-.1, 0, 0)), observation("right", (.1, 0, 0))]))
        delta = self.memory.ingest(packet(1, 10, "walk-2"))
        self.assertEqual(delta["reused_entity_ids"], [])
        self.assertEqual(len(delta["quarantined_entity_ids"]), 1)
        self.assertIn("ambiguous_nearby_entities", delta["associations"][0]["reasons"])
        for eid in baseline["created_entity_ids"]:
            self.assertEqual(self.memory.history(eid)["entity"]["last_seen"], 1)

    def test_one_entity_cannot_match_two_observations_in_one_frame(self):
        eid = self.first_id()
        delta = self.memory.ingest(packet(1, 10, "walk-2", [observation("a"), observation("b")]))
        self.assertEqual(delta["reused_entity_ids"], [])
        self.assertEqual(len(delta["quarantined_entity_ids"]), 2)
        self.assertTrue(all("one_entity_per_frame_conflict" in a["reasons"] for a in delta["associations"]))
        self.assertEqual(self.memory.history(eid)["entity"]["observation_count"], 1)

    def test_existing_track_reserves_identity_before_new_track(self):
        eid = self.first_id()
        delta = self.memory.ingest(packet(2, observations=[observation("new-track"), observation()]))
        self.assertEqual(delta["reused_entity_ids"], [eid])
        self.assertEqual(len(delta["quarantined_entity_ids"]), 1)
        self.assertEqual(delta["associations"][1]["method"], "session_track")

    def test_replay_is_idempotent_and_content_conflict_rejected(self):
        original = packet(map_points=[[0, 0, 0]])
        self.memory.ingest(original)
        before = self.memory.snapshot()
        duplicate = self.memory.ingest(deepcopy(original))
        self.assertEqual(duplicate["status"], "duplicate")
        self.assertEqual(self.memory.snapshot(), before)
        changed = deepcopy(original)
        changed["observations"][0]["description"] = "different caption"
        with self.assertRaisesRegex(ValueError, "different content"):
            self.memory.ingest(changed)
        self.assertEqual(self.memory.snapshot(), before)

    def test_restart_restores_track_and_spatial_indexes(self):
        eid = self.first_id()
        self.memory.close()
        self.memory = OnlineMemory(self.path)
        self.assertEqual(self.memory.ingest(packet(2))["reused_entity_ids"], [eid])
        self.assertEqual(self.memory.ingest(packet(1, 10, "walk-2"))["reused_entity_ids"], [eid])
        self.assertEqual(self.memory.snapshot()["counts"]["entities"], 1)

    def test_unlocalized_observation_cannot_modify_map_or_old_entity(self):
        eid = self.first_id(map_points=[[0, 0, 0]])
        delta = self.memory.ingest(packet(2, localization={"status": "unlocalized"}, map_points=[[20, 0, 0]]))
        self.assertEqual(delta["reused_entity_ids"], [])
        self.assertEqual(delta["map_cells_updated"], 0)
        quarantined = self.memory.history(delta["quarantined_entity_ids"][0])["entity"]
        self.assertIsNone(quarantined["position"])
        self.assertEqual(quarantined["reported_position"], [0, 0, 0])
        self.assertEqual(self.memory.history(eid)["entity"]["last_seen"], 1)
        self.assertEqual(self.memory.snapshot()["counts"]["map_cells"], 1)
        # Localization recovery preserves the original trustworthy track binding.
        self.assertEqual(self.memory.ingest(packet(3))["reused_entity_ids"], [eid])

    def test_unknown_pose_track_is_stable_then_relocalizes_to_old_identity(self):
        eid = self.first_id()
        unknown = packet(1, 10, "walk-2", localization={"status": "unlocalized"})
        qid = self.memory.ingest(unknown)["quarantined_entity_ids"][0]
        self.memory.close()
        self.memory = OnlineMemory(self.path)
        next_unknown = packet(2, 11, "walk-2", localization={"status": "unlocalized"})
        self.assertEqual(self.memory.ingest(next_unknown)["quarantined_entity_ids"], [qid])
        self.assertEqual(self.memory.ingest(packet(3, 12, "walk-2"))["reused_entity_ids"], [eid])
        history = self.memory.history(qid)
        self.assertEqual(history["entity"]["entity_id"], eid)
        self.assertEqual(len(history["observations"]), 4)
        self.assertEqual(history["aliases"][0]["alias_id"], qid)
        self.assertEqual(history["entity"]["observation_count"], 4)
        self.assertEqual(self.memory.snapshot()["counts"]["entities"], 1)
        self.assertEqual(self.memory.snapshot()["counts"]["aliased_entities"], 1)

    def test_first_unlocalized_track_keeps_identity_when_localized(self):
        qid = self.memory.ingest(packet(localization={"status": "unlocalized"}))["quarantined_entity_ids"][0]
        delta = self.memory.ingest(packet(2))
        self.assertEqual(delta["reused_entity_ids"], [qid])
        self.assertEqual(delta["created_entity_ids"], [])
        history = self.memory.history(qid)
        self.assertEqual(history["entity"]["position"], [0, 0, 0])
        self.assertEqual(len(history["observations"]), 2)
        self.assertEqual(history["entity"]["identity_status"], "supported")
        self.assertIn("identity_localized", [e["type"] for e in delta["events"]])

    def test_delayed_category_can_upgrade_an_unknown_track_without_changing_identity(self):
        eid = self.first_id(observations=[observation(category="object", description="")])
        delta = self.memory.ingest(packet(2))
        self.assertEqual(delta["reused_entity_ids"], [eid])
        self.assertEqual(self.memory.history(eid)["entity"]["category"], "bench")
        self.assertEqual(self.memory.ingest(packet(1, 10, "walk-2"))["reused_entity_ids"], [eid])
        self.memory.ingest(packet(3, 20, observations=[observation(category="unknown")]))
        self.assertEqual(self.memory.history(eid)["entity"]["category"], "bench")

    def test_specific_category_conflict_does_not_rebind_existing_track(self):
        eid = self.first_id()
        conflict = self.memory.ingest(packet(2, observations=[observation(category="lamp")]))
        self.assertEqual(conflict["reused_entity_ids"], [])
        self.assertIn("session_track_category_or_scope_conflict", conflict["associations"][0]["reasons"])
        self.assertEqual(self.memory.history(eid)["entity"]["category"], "bench")
        self.assertEqual(self.memory.history(eid)["entity"]["last_seen"], 1)

    def test_quarantined_specific_category_conflict_cannot_promote(self):
        qid = self.memory.ingest(packet(localization={"status": "unlocalized"}))["quarantined_entity_ids"][0]
        conflict = self.memory.ingest(packet(2, observations=[observation(category="lamp")]))
        self.assertEqual(conflict["quarantined_entity_ids"], [qid])
        self.assertEqual(self.memory.snapshot()["counts"]["canonical_entities"], 0)
        self.assertIn("quarantined_track_category_or_scope_conflict", conflict["associations"][0]["reasons"])

    def test_incompatible_embedding_kinds_do_not_compare_even_when_vectors_match(self):
        self.first_id(observations=[observation(description="bench", embedding=[1, 0], evidence={"embedding_kind": "clip"})])
        delta = self.memory.ingest(packet(1, 10, "walk-2", [observation(description="bench", embedding=[1, 0], evidence={"embedding_kind": "color_histogram"})]))
        self.assertEqual(delta["reused_entity_ids"], [])
        self.assertEqual(len(delta["quarantined_entity_ids"]), 1)

    def test_embedding_type_is_retained_when_next_frame_has_no_embedding(self):
        eid = self.first_id(observations=[observation(description="bench", embedding=[1, 0], evidence={"embedding_kind": "clip"})])
        self.memory.ingest(packet(2, observations=[observation(description="bench")]))
        self.assertEqual(self.memory.history(eid)["entity"]["embedding_kind"], "clip")
        delta = self.memory.ingest(packet(1, 10, "walk-2", [observation(description="bench", embedding=[1, 0], evidence={"embedding_kind": "clip"})]))
        self.assertEqual(delta["reused_entity_ids"], [eid])

    def test_selected_entity_snapshot_has_global_counts_and_previous_evidence(self):
        initial = self.memory.ingest(packet(observations=[observation("a"), observation("b", (20, 0, 0))]))
        eid = initial["created_entity_ids"][0]
        selected = self.memory.snapshot(entity_ids=[eid], map_limit=0, event_limit=0)
        self.assertEqual([e["entity_id"] for e in selected["entities"]], [eid])
        self.assertEqual(selected["counts"]["entities"], 2)
        self.assertEqual(selected["recent_events"], [])
        delta = self.memory.ingest(packet(1, 10, "walk-2"))
        self.assertEqual(delta["associations"][0]["previous_session_id"], "walk-1")
        self.assertEqual(delta["associations"][0]["previous_evidence"]["rgb_path"], "fixture/rgb/000001.png")

    def test_late_frames_preserve_current_state_and_map(self):
        eid = self.first_id(timestamp=10)
        self.memory.ingest(packet(3, 30, observations=[observation(position=(1, 0, 0))], map_points=[[.1, 0, 0]]))
        late = self.memory.ingest(packet(2, 20, observations=[observation(position=(.5, 0, 0))], map_points=[[.05, 0, 0]]))
        history = self.memory.history(eid)
        self.assertEqual(history["entity"]["position"], [1, 0, 0])
        self.assertEqual(history["entity"]["last_seen"], 30)
        self.assertEqual([s["timestamp"] for s in history["states"]], [10, 20, 30])
        self.assertEqual([e["type"] for e in late["events"]], ["historical_observation"])
        self.assertEqual(self.memory.snapshot()["map_cells"][0]["position"], [.1, 0, 0])
        self.memory.ingest(packet(0, 5))
        self.assertEqual(self.memory.history(eid)["entity"]["first_seen"], 5)
        self.assertEqual(self.memory.history(eid)["entity"]["last_seen"], 30)

    def test_failed_commit_rolls_back_entities_history_and_index(self):
        self.memory.db.execute("CREATE TRIGGER reject_frame BEFORE INSERT ON online_frames BEGIN SELECT RAISE(ABORT,'injected failure'); END")
        self.memory.db.commit()
        with self.assertRaisesRegex(sqlite3.IntegrityError, "injected failure"):
            self.memory.ingest(packet(map_points=[[0, 0, 0]]))
        counts = self.memory.snapshot()["counts"]
        self.assertTrue(all(v == 0 for v in counts.values()))
        self.memory.db.execute("DROP TRIGGER reject_frame")
        self.memory.db.commit()
        delta = self.memory.ingest(packet(map_points=[[0, 0, 0]]))
        self.assertEqual(len(delta["created_entity_ids"]), 1)
        self.assertEqual(self.memory.snapshot()["counts"]["observations"], 1)

    def test_invalid_input_does_not_partially_insert_frame(self):
        self.first_id()
        before = self.memory.snapshot()
        bad = packet(2, observations=[observation(), observation("bad", position=(float("nan"), 0, 0))])
        with self.assertRaises(ValueError):
            self.memory.ingest(bad)
        with self.assertRaises(ValueError):
            self.memory.ingest(packet(2, coordinate_frame="new-session-local-frame"))
        with self.assertRaises(ValueError):
            self.memory.ingest(packet(2, observations=[observation(), observation()]))
        self.assertEqual(self.memory.snapshot(), before)

    def test_no_detection_is_not_disappearance(self):
        eid = self.first_id()
        delta = self.memory.ingest(packet(2, observations=[]))
        self.assertEqual(delta["events"], [])
        self.assertEqual(self.memory.history(eid)["entity"]["last_seen"], 1)
        self.assertFalse(any("disappear" in e["type"] for e in self.memory.snapshot()["recent_events"]))

    def test_missing_attributes_keep_last_known_values_with_measurement_time(self):
        eid = self.first_id()
        delta = self.memory.ingest(packet(2, observations=[observation(attributes={}, description="", dimensions=None)]))
        entity = self.memory.history(eid)["entity"]
        self.assertEqual(entity["attributes"]["condition"], "intact")
        self.assertEqual(entity["attribute_observed_at"]["condition"], 1)
        self.assertEqual(entity["description"], "red wooden park bench")
        self.assertEqual(delta["events"], [])
        self.assertEqual(self.memory.history(eid)["observations"][-1]["attributes"], {})

    def test_category_only_is_insufficient_for_cross_session_identity(self):
        self.first_id(observations=[observation(description="bench")])
        delta = self.memory.ingest(packet(1, 10, "walk-2", [observation(description="bench")]))
        self.assertEqual(delta["reused_entity_ids"], [])
        self.assertIn("nearby_entity_without_sufficient_identity_evidence", delta["associations"][0]["reasons"])

    def test_group_and_individual_do_not_merge(self):
        eid = self.first_id(observations=[observation(entity_scope="group")])
        delta = self.memory.ingest(packet(1, 10, "walk-2"))
        self.assertEqual(delta["reused_entity_ids"], [])
        self.assertNotEqual(delta["created_entity_ids"], [eid])

    def test_strong_embedding_can_match_changed_description(self):
        eid = self.first_id(observations=[observation(embedding=[1, 0, .2])])
        delta = self.memory.ingest(packet(1, 10, "walk-2", [observation(description="a newly worded description", embedding=[1, 0, .21])]))
        self.assertEqual(delta["reused_entity_ids"], [eid])
        self.assertIn("description_difference", [e["type"] for e in delta["events"]])

    def test_local_capacity_overflow_rejects_instead_of_truncating_ambiguity(self):
        self.memory.candidate_limit = 2
        self.memory.ingest(packet(observations=[observation(str(i), (i * .1, 0, 0)) for i in range(4)]))
        delta = self.memory.ingest(packet(1, 10, "walk-2"))
        self.assertEqual(delta["reused_entity_ids"], [])
        self.assertIn("local_candidate_capacity_exceeded", delta["associations"][0]["reasons"])

    def test_map_expansion_preserves_previous_cells(self):
        self.memory.ingest(packet(map_points=[[0, 0, 0], [.1, 0, 0]]))
        self.memory.ingest(packet(2, observations=[], map_points=[{"x": 10, "y": 0, "z": 0, "color": [255, 0, 0]}]))
        cells = self.memory.snapshot()["map_cells"]
        self.assertEqual(len(cells), 2)
        self.assertEqual(sum(c["sample_count"] for c in cells), 3)
        self.assertEqual({c["kind"] for c in cells}, {"observed_surface_preview"})

    def test_snapshot_cannot_mutate_the_live_identity_index(self):
        eid = self.first_id()
        snapshot = self.memory.snapshot()
        snapshot["entities"][0]["position"][0] = 999
        self.assertEqual(self.memory.ingest(packet(1, 10, "walk-2"))["reused_entity_ids"], [eid])

    def test_concurrent_duplicate_frames_commit_once(self):
        data = packet()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(self.memory.ingest, [data] * 4))
        self.assertEqual([r["status"] for r in results].count("ingested"), 1)
        self.assertEqual([r["status"] for r in results].count("duplicate"), 3)
        self.assertEqual(self.memory.snapshot()["counts"]["observations"], 1)

    def test_iso_timestamp_and_persistent_coordinate_contract(self):
        self.memory.ingest(packet(timestamp=1))
        value = packet(2)
        value["timestamp"] = "2026-11-15T12:00:00Z"
        self.memory.ingest(value)
        self.assertGreater(self.memory.snapshot()["sessions"][0]["last_seen"], 1_000_000_000)
        with self.assertRaisesRegex(ValueError, "cannot change"):
            OnlineMemory(self.path, coordinate_frame="different-world")
        with self.assertRaisesRegex(ValueError, "timezone"):
            value["timestamp"] = "2026-11-15T12:00:00"
            self.memory.ingest(value)

    def test_delayed_semantics_do_not_invent_a_new_sighting(self):
        eid = self.first_id(observations=[observation(category="object", description="")])
        before = self.memory.history(eid)
        result = self.memory.revise_semantics("walk-1", "bench-1", "red wooden park bench", "bench", 1, 10,
                                             {"rgb_path": "fixture/rgb/000001.png", "request_id": "r1"})
        after = self.memory.history(eid)
        self.assertEqual(result["status"], "revised")
        self.assertEqual(result["updated_entity_ids"], [eid])
        self.assertEqual(after["entity"]["description"], "red wooden park bench")
        self.assertEqual(after["entity"]["category"], "bench")
        self.assertEqual(after["entity"]["last_seen"], 1)
        self.assertEqual(after["entity"]["position"], before["entity"].get("reported_position", before["entity"]["position"]))
        self.assertEqual(after["observations"], before["observations"])
        self.assertEqual(after["observations"][0]["description"], "")
        self.assertEqual(after["semantic_revisions"][0]["available_at"], 10)
        self.assertEqual([e["type"] for e in result["events"]], ["semantic_updated"])
        self.assertEqual(self.memory.snapshot()["counts"]["frames"], 1)

    def test_semantic_retry_keeps_first_availability_after_restart(self):
        self.first_id(observations=[observation(category="object", description="")])
        first = self.memory.revise_semantics("walk-1", "bench-1", "red bench", "bench", 1, 10, {"request_id": "same"})
        self.memory.close()
        self.memory = OnlineMemory(self.path)
        retried = self.memory.revise_semantics("walk-1", "bench-1", "red bench", "bench", 1, 20, {"request_id": "same"})
        self.assertEqual(retried["status"], "duplicate")
        self.assertEqual(retried["revision_id"], first["revision_id"])
        self.assertEqual(retried["available_at"], 10)
        self.assertEqual(len(self.memory.history(first["entity_id"])["semantic_revisions"]), 1)

    def test_older_semantic_source_does_not_roll_back_newer_description(self):
        eid = self.first_id(observations=[observation(category="object", description="")])
        self.memory.ingest(packet(2, observations=[observation(category="object", description="")]))
        self.memory.revise_semantics("walk-1", "bench-1", "blue bench", "bench", 2, 10, {"request_id": "new"})
        result = self.memory.revise_semantics("walk-1", "bench-1", "red bench", "bench", 1, 11, {"request_id": "old"})
        self.assertFalse(result["current_applied"])
        self.assertEqual(self.memory.history(eid)["entity"]["description"], "blue bench")
        self.assertEqual(len(self.memory.history(eid)["semantic_revisions"]), 2)

    def test_semantics_reject_missing_track_and_impossible_source_clock(self):
        self.assertEqual(self.memory.revise_semantics("missing", "track", "bench", "bench", 1, 10, {})["status"], "track_not_found")
        self.first_id(timestamp=5)
        before = self.memory.snapshot()
        with self.assertRaisesRegex(ValueError, "source observation"):
            self.memory.revise_semantics("walk-1", "bench-1", "bench", "bench", 1, 10, {})
        self.assertEqual(self.memory.snapshot(), before)

    def test_delayed_semantics_can_reference_a_resolved_quarantine_alias(self):
        eid = self.first_id()
        self.memory.ingest(packet(1, 10, "walk-2", localization={"status": "unlocalized"}))
        self.memory.ingest(packet(2, 20, "walk-2"))
        revision = self.memory.revise_semantics("walk-2", "bench-1", "earlier red bench", "bench", 10, 30, {"request_id": "delayed"})
        self.assertEqual(revision["entity_id"], eid)
        self.assertEqual(len(self.memory.history(eid)["semantic_revisions"]), 1)

    def test_unknown_track_is_temporary_until_known_category_can_match_history(self):
        eid = self.first_id()
        pending = self.memory.ingest(packet(1, 10, "walk-2", [observation("late", category="object", description="")]))
        qid = pending["quarantined_entity_ids"][0]
        self.assertEqual(pending["created_entity_ids"], [])
        self.assertIn("awaiting_semantics", pending["associations"][0]["reasons"])
        delta = self.memory.ingest(packet(2, 11, "walk-2", [observation("late")]))
        self.assertEqual(delta["reused_entity_ids"], [eid])
        self.assertEqual(delta["identity_links"][0]["alias_id"], qid)
        self.assertEqual(self.memory.snapshot()["counts"]["entities"], 1)

    def test_asynchronous_caption_resolves_departed_unknown_track_to_historical_entity(self):
        eid = self.first_id()
        delta = self.memory.ingest(packet(1, 10, "walk-2", [observation("late", category="object", description="", position=(.1, 0, 0))]))
        qid = delta["quarantined_entity_ids"][0]
        self.memory.ingest(packet(2, 15, "walk-2", []))
        revision = self.memory.revise_semantics("walk-2", "late", "red wooden park bench", "bench", 10, 20, {"request_id": "late-caption"})
        self.assertEqual(revision["entity_id"], eid)
        self.assertEqual(revision["identity_links"][0]["alias_id"], qid)
        current = self.memory.history(eid)["entity"]
        self.assertEqual(current["last_seen"], 10)
        self.assertEqual(current["position"], [.1, 0, 0])
        self.assertEqual(self.memory.snapshot()["counts"]["entities"], 1)
        self.assertEqual(self.memory.snapshot()["counts"]["observations"], 2)
        self.assertEqual(len(self.memory.history(qid)["observations"]), 2)

    def test_delayed_caption_cannot_merge_two_tracks_seen_together(self):
        eid = self.first_id()
        delta = self.memory.ingest(packet(1, 10, "walk-2", [observation("known"), observation("late", category="object", description="")]))
        qid = delta["quarantined_entity_ids"][0]
        revision = self.memory.revise_semantics("walk-2", "late", "red wooden park bench", "bench", 10, 20, {"request_id": "late"})
        self.assertEqual(revision["entity_id"], qid)
        self.assertEqual(revision["identity_links"], [])
        self.assertEqual(revision["identity_reason"], "simultaneous_tracks_cannot_be_aliased")
        self.assertEqual(self.memory.history(eid)["entity"]["observation_count"], 2)

    def test_transient_category_conflict_does_not_block_original_track_recovery(self):
        eid = self.first_id()
        self.memory.ingest(packet(2, observations=[observation(category="lamp")]))
        self.assertEqual(self.memory.ingest(packet(3))["reused_entity_ids"], [eid])

    def test_session_local_policy_blocks_history_but_preserves_current_tracks(self):
        person = observation(category="person", description="man wearing white shirt")
        old_id = self.first_id(observations=[person])
        limited = {**person, "evidence": {"identity_policy": "session_local"}}
        first = self.memory.ingest(packet(1, 10, "walk-2", [limited]))
        new_id = first["created_entity_ids"][0]
        self.assertNotEqual(new_id, old_id)
        same_track = self.memory.ingest(packet(2, 11, "walk-2", [limited]))
        self.assertEqual(same_track["reused_entity_ids"], [new_id])
        reassociated = self.memory.ingest(packet(3, 12, "walk-2", [{**limited, "track_id": "new-track"}]))
        self.assertEqual(reassociated["reused_entity_ids"], [new_id])
        self.assertEqual(self.memory.history(old_id)["entity"]["last_seen"], 1)
        self.assertEqual(self.memory.history(new_id)["entity"]["identity_session_id"], "walk-2")

    def test_session_local_entity_remains_restricted_after_restart_and_missing_policy(self):
        limited = observation(category="vehicle", description="red delivery van", evidence={"identity_policy": "session_local"})
        eid = self.first_id(observations=[limited])
        self.memory.ingest(packet(2, observations=[{**limited, "evidence": {}}]))
        self.memory.close()
        self.memory = OnlineMemory(self.path)
        new = self.memory.ingest(packet(1, 10, "walk-2", [{**limited, "evidence": {}}]))
        self.assertEqual(new["reused_entity_ids"], [])
        self.assertNotEqual(new["created_entity_ids"], [eid])
        self.assertEqual(self.memory.history(eid)["entity"]["identity_policy"], "session_local")

    def test_late_session_local_semantics_cannot_alias_historical_person(self):
        person = observation(category="person", description="man wearing white shirt", embedding=[1, 0])
        old_id = self.first_id(observations=[person])
        pending = self.memory.ingest(packet(1, 10, "walk-2", [observation(category="object", description="", embedding=[1, 0])]))
        qid = pending["quarantined_entity_ids"][0]
        self.memory.ingest(packet(2, 11, "walk-2", []))
        revision = self.memory.revise_semantics("walk-2", "bench-1", person["description"], "person", 10, 20,
                                               {"identity_policy": "session_local", "request_id": "delayed-person"})
        self.assertEqual(revision["entity_id"], qid)
        self.assertEqual(revision["identity_links"], [])
        self.assertEqual(self.memory.history(old_id)["entity"]["last_seen"], 1)
        current = self.memory.history(qid)["entity"]
        self.assertEqual(current["last_seen"], 10)
        self.assertEqual(current["identity_policy"], "session_local")
        self.assertEqual(current["identity_status"], "supported")


if __name__ == "__main__":
    unittest.main()
