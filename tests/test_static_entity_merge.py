"""Behavioral checks for the derived campus-map identity merge layer."""

import copy
import itertools
import unittest

import numpy as np

from park_memory.static_entity_merge import annotate_merges


def observation(oid, session, x=0.0, *, entity=None, category="隔离与施工",
                name="交通锥", description=None, first=100.0, last=105.0,
                quality="stable_local", position=True):
    return {
        "id": oid,
        "source_id": "source:" + oid,
        "entity_id": entity or "entity:" + oid,
        "session_id": session,
        "category": category,
        "name_zh": name,
        "description": description or "An orange traffic cone with a black base.",
        "shared_position": [float(x), 0.0, 0.0] if position else None,
        "first": first,
        "last": last,
        "location": {"quality": quality},
        "reviewed": False,
    }


def dataset(rows):
    entities = {}
    for row in rows:
        entities.setdefault(row["entity_id"], {
            "id": row["entity_id"], "name_zh": row["name_zh"],
            "category": row["category"], "observation_ids": [],
        })["observation_ids"].append(row["id"])
    return {
        "entities": list(entities.values()),
        "observations": rows,
        "candidate_links": {},
        "meta": {"coordinate_frame": "shared:test-map"},
    }


def shared_features(rows):
    # Identical visual descriptors make the geometric and semantic vetoes decisive.
    return {row["source_id"]: np.array([1.0, 0.0, 0.0], dtype=np.float32)
            for row in rows}


def derive(rows, **kwargs):
    return annotate_merges(dataset(rows), features=shared_features(rows), **kwargs)


class StaticEntityMergeTests(unittest.TestCase):
    def test_old_caption_cannot_rename_a_visually_corrected_sign(self):
        row = observation('corrected-sign', 's1', category='交通与警示标识', name='施工导向牌',
                          description='a white arrow painted on the road')
        row.update(quality_validated=True, visual_subtype='chevron-sign')
        result = derive([row])
        self.assertTrue(all(run['entities'][0]['name_zh'] == '施工导向牌' for run in result['merge']['runs']))

    def test_near_identical_cross_session_records_merge_and_count_sessions_once(self):
        rows = [
            observation("a1", "session-1", entity="old-a"),
            observation("a2", "session-1", .03, entity="old-a", first=110, last=115),
            observation("b", "session-2", .10),
        ]
        result = derive(rows, thresholds=(.82,))
        run = result["merge"]["runs"][0]
        self.assertEqual(len(run["entities"]), 1)
        entity = run["entities"][0]
        self.assertEqual(set(entity["observation_ids"]), {"a1", "a2", "b"})
        self.assertEqual(set(entity["source_entity_ids"]), {"old-a", "entity:b"})
        self.assertEqual(set(entity["session_ids"]), {"session-1", "session-2"})
        self.assertEqual(entity["session_count"], 2)
        self.assertEqual(entity["record_count"], 3)
        self.assertTrue(all(run["observation_entity"][oid] == entity["id"]
                            for oid in ("a1", "a2", "b")))

    def test_appearance_and_nearby_edges_cannot_chain_distant_objects_together(self):
        rows = [observation("a", "s1", 0), observation("b", "s2", 2),
                observation("c", "s3", 4)]
        result = derive(rows, thresholds=(.72,), radius_m=2.5)
        run = result["merge"]["runs"][0]
        positions = {row["id"]: np.array(row["shared_position"]) for row in rows}
        self.assertGreaterEqual(len(run["entities"]), 2)
        self.assertNotEqual(run["observation_entity"]["a"], run["observation_entity"]["c"])
        for entity in run["entities"]:
            for a, b in itertools.combinations(entity["observation_ids"], 2):
                self.assertLessEqual(float(np.linalg.norm(positions[a] - positions[b])), 2.5)

    def test_distinct_concurrent_tracks_in_one_recording_do_not_merge(self):
        rows = [observation("left-cone", "same-session", 0, first=100, last=108),
                observation("right-cone", "same-session", .1, first=104, last=110)]
        run = derive(rows, thresholds=(.72,))["merge"]["runs"][0]
        self.assertEqual(len(run["entities"]), 2)
        self.assertNotEqual(run["observation_entity"]["left-cone"],
                            run["observation_entity"]["right-cone"])

    def test_people_and_vehicles_are_not_identified_by_repeated_location(self):
        for category, name, description in [
            ("人员", "人员", "A person wearing a blue shirt and black trousers."),
            ("车辆", "汽车", "A white sedan with dark windows."),
        ]:
            with self.subTest(category=category):
                rows = [observation("a", "s1", category=category, name=name,
                                    description=description),
                        observation("b", "s2", .02, category=category, name=name,
                                    description=description)]
                run = derive(rows, thresholds=(.72,))["merge"]["runs"][0]
                self.assertEqual(len(run["entities"]), 2)
                self.assertTrue(all(entity["session_count"] == 1
                                    for entity in run["entities"]))

    def test_unreliable_or_absent_positions_do_not_support_identity_merge(self):
        rows = [observation("stable", "s1"),
                observation("uncertain", "s2", quality="uncertain_local"),
                observation("missing", "s3", quality="unlocated", position=False)]
        run = derive(rows, thresholds=(.72,))["merge"]["runs"][0]
        self.assertEqual(len(run["entities"]), 3)
        self.assertEqual(set(run["observation_entity"]), {row["id"] for row in rows})

    def test_explicit_color_conflict_vetoes_even_identical_image_embeddings(self):
        rows = [observation("red", "s1", category="消防设施", name="灭火器",
                            description="A red metal fire extinguisher."),
                observation("blue", "s2", .02, category="消防设施", name="灭火器",
                            description="A blue metal fire extinguisher.")]
        run = derive(rows, thresholds=(.72,))["merge"]["runs"][0]
        self.assertEqual(len(run["entities"]), 2)

    def test_stricter_thresholds_never_reduce_the_number_of_displayed_objects(self):
        rows = [observation("a", "s1"), observation("b", "s2", .1),
                observation("c", "s3", .8), observation("far", "s4", 20)]
        runs = derive(rows, thresholds=(.72, .82, .9))["merge"]["runs"]
        self.assertEqual([run["threshold"] for run in runs], [.72, .82, .9])
        counts = [len(run["entities"]) for run in runs]
        self.assertEqual(counts, sorted(counts))

    def test_derived_layer_preserves_original_evidence_and_source_identifiers(self):
        rows = [observation("a", "s1"), observation("b", "s2", .1)]
        data = dataset(rows)
        original = copy.deepcopy(data)
        result = annotate_merges(data, features=shared_features(rows), thresholds=(.82,))
        self.assertEqual(result["observations"], original["observations"])
        self.assertEqual(result["entities"], original["entities"])
        self.assertEqual(result["candidate_links"], original["candidate_links"])
        self.assertEqual(result["meta"]["coordinate_frame"], original["meta"]["coordinate_frame"])
        members = [oid for entity in result["merge"]["runs"][0]["entities"]
                   for oid in entity["observation_ids"]]
        self.assertCountEqual(members, [row["id"] for row in original["observations"]])


    def test_missing_crop_evidence_never_merges_even_reviewed_similar_records(self):
        for reviewed in (False, True):
            with self.subTest(reviewed=reviewed):
                rows = [observation("a", "s1"), observation("b", "s2", .01)]
                for row in rows:
                    row["reviewed"] = reviewed
                data = dataset(rows)
                run = annotate_merges(data, features={}, thresholds=(.72,))["merge"]["runs"][0]
                self.assertEqual(len(run["entities"]), 2)
                self.assertNotEqual(run["observation_entity"]["a"],
                                    run["observation_entity"]["b"])

    def test_equipment_group_and_individual_remain_distinct(self):
        rows = [observation("group", "s1", category="消防设施", name="灭火器",
                            description="A red fire extinguisher."),
                observation("individual", "s2", .02, category="消防设施", name="灭火器",
                            description="A red fire extinguisher.")]
        data = dataset(rows)
        data["entities"][0]["entity_scope"] = "equipment_group"
        data["entities"][1]["entity_scope"] = "individual"
        run = annotate_merges(data, features=shared_features(rows), thresholds=(.72,))["merge"]["runs"][0]
        self.assertEqual(len(run["entities"]), 2)
        self.assertNotEqual(run["observation_entity"]["group"],
                            run["observation_entity"]["individual"])

    def test_missing_or_nonfinite_positions_do_not_generate_map_coordinates(self):
        rows = [observation("missing", "s1", position=False),
                observation("nan", "s2")]
        rows[1]["shared_position"] = [float("nan"), 0.0, 0.0]
        run = derive(rows, thresholds=(.72,))["merge"]["runs"][0]
        self.assertEqual(len(run["entities"]), 2)
        self.assertTrue(all(entity["position"] is None for entity in run["entities"]))
        self.assertEqual(set(run["observation_entity"]), {"missing", "nan"})

    def test_declared_shared_frame_mismatch_does_not_support_merge(self):
        for frames in [("shared:test-map", "shared:other-map"),
                       ("shared:other-map", "shared:other-map")]:
            with self.subTest(frames=frames):
                rows = [observation("a", "s1"), observation("b", "s2", .01)]
                for row, frame in zip(rows, frames):
                    row["location"]["coordinate_frame"] = frame
                run = derive(rows, thresholds=(.72,))["merge"]["runs"][0]
                self.assertEqual(len(run["entities"]), 2)

    def test_different_original_session_frames_can_merge_in_same_shared_frame(self):
        rows = [observation("a", "s1"), observation("b", "s2", .01)]
        for row in rows:
            row["location"]["coordinate_frame"] = "shared:test-map"
            row["source_coordinate_frame"] = "map:" + row["session_id"]
        run = derive(rows, thresholds=(.82,))["merge"]["runs"][0]
        self.assertEqual(len(run["entities"]), 1)

    def test_each_threshold_is_complete_partition_and_stricter_groups_refine_looser(self):
        rows = [observation("a", "s1"), observation("b", "s2", .1),
                observation("c", "s3", .8), observation("d", "s4", 2.3),
                observation("same-id", "s1", .02, entity="entity:a", first=120, last=125),
                observation("missing", "s5", position=False)]
        runs = derive(rows, thresholds=(.72, .82, .9))["merge"]["runs"]
        expected = {row["id"] for row in rows}
        for run in runs:
            members = [oid for entity in run["entities"] for oid in entity["observation_ids"]]
            self.assertCountEqual(members, expected)
            self.assertEqual(len(members), len(set(members)))
            self.assertEqual(set(run["observation_entity"]), expected)
            for entity in run["entities"]:
                self.assertEqual(entity["session_count"], len(set(entity["session_ids"])))
                self.assertTrue(all(run["observation_entity"][oid] == entity["id"]
                                    for oid in entity["observation_ids"]))
        for loose, strict in zip(runs, runs[1:]):
            for entity in strict["entities"]:
                loose_ids = {loose["observation_entity"][oid] for oid in entity["observation_ids"]}
                self.assertEqual(len(loose_ids), 1,
                                 "A stricter group must fit completely inside one looser group")

if __name__ == "__main__":
    unittest.main()
