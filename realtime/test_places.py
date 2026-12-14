"""Run from realtime with python -m unittest test_places."""
import json
import unittest
from contextlib import closing
import sqlite3

from places import FREE_SPACE, MANIFEST, REVIEWED, PlaceIndex


def square(i, x):
    return dict(place_id=i, map_version='test', position_m=[x, 0, 0],
                polygon_xy=[[x-5, -5], [x+5, -5], [x+5, 5], [x-5, 5]])


class TestBoundaries(unittest.TestCase):
    def setUp(self):
        self.idx = PlaceIndex([square("b", 10), square("a", 0)])

    def test_border_has_one_owner_and_an_alternative(self):
        self.assertEqual(self.idx.assign([5, 2]), "a")
        self.assertEqual(self.idx.locate([5.1, 2])["alternative_ids"], ["a"])
        self.assertFalse(self.idx.locate([7., 2])["ambiguous"])
        self.assertEqual(self.idx.locate([10, 0])["distance_m"], 0)

    def test_no_extrapolation(self):
        for p in ([], "0,0", None, [0, None], [True, 1], [1, float('nan')],
                  [0, 0, float('inf')], [1, 2, 8], [15.001, 0], [500, -300]):
            self.assertIsNone(self.idx.assign(p))

    def test_coverage_deduplicates_and_excludes_lost(self):
        def row(i, method, status="localized"):
            return dict(frame_idx=i, method=method, status=status,
                        pose=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

        stats = self.idx.coverage([row(10, 'map_local_anchor'), row(10, 'map_local_anchor'),
                                   row(0, 'startup_backfill'), row(11, 'vo_bridge'),
                                   row(12, 'unlocalized', 'unlocalized')])
        self.assertEqual(stats["a"], dict(frames=3, anchor_frames=1, first_frame=0, last_frame=11))
        self.assertEqual(stats["b"], dict(frames=0, anchor_frames=0, first_frame=None, last_frame=None))

    def test_mix_maps_is_invalid(self):
        with self.assertRaises(ValueError):
            PlaceIndex([square("a", 0), dict(square("b", 10), map_version='other')])


@unittest.skipUnless(all(p.is_file() for p in (MANIFEST, FREE_SPACE, REVIEWED)), "map_v1 data unavailable")
class TestMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.idx = PlaceIndex.build()

    def test_seed_reproducibility_and_custom_names(self):
        src = self.idx.places
        renamed = PlaceIndex.build(names={src[0]['place_id']: "门厅"})
        self.assertEqual(renamed.places, [dict(src[0], name="门厅"), *src[1:]])
        restored = PlaceIndex(json.loads(json.dumps(src)))
        self.assertEqual(restored.coverage(self.idx.reference_poses), self.idx.coverage(self.idx.reference_poses))
        self.assertEqual(len(set(p["name"] for p in src)), len(src))

    def test_references_and_coverage(self):
        stats = self.idx.coverage(self.idx.reference_poses)
        seen = {f"view:20260813_152548:{r['frame_idx']:06d}" for r in self.idx.reference_poses}
        with closing(sqlite3.connect(REVIEWED.as_uri() + "?mode=ro", uri=True)) as db:
            seen.update(o for o, in db.execute('SELECT obs_id FROM entity_observations'))
            events = db.execute("SELECT position_m FROM events")
            self.assertTrue(all(self.idx.assign(json.loads(pos)) for pos, in events))
        self.assertEqual(sum(r['anchor_frames'] for r in stats.values()), len(self.idx.reference_poses))
        for p in self.idx.places:
            self.assertEqual(self.idx.assign(p["position_m"]), p["place_id"])
            self.assertTrue(set(p["evidence_refs"]) <= seen)
            self.assertGreater(stats[p["place_id"]]["frames"], 0)
        nodes = json.loads(FREE_SPACE.read_text())["places"]["xyz"]
        self.assertTrue(all(self.idx.assign(p) for p in nodes))
        self.assertIsNone(self.idx.assign([0, 20]))  # unobserved courtyard

    def test_moved_vehicle_observation_uses_its_own_place(self):
        with closing(sqlite3.connect(REVIEWED.as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute("""SELECT position_m FROM entity_observations
                                 WHERE entity_id=? AND observation_kind='seen' ORDER BY session_id""",
                              ('entity:20260813_152548:dsg:5692549928996307026',))
            pids = [self.idx.assign(json.loads(pos)) for pos, in rows]
        self.assertEqual(pids, ['place:map_v1:009', 'place:map_v1:003'])


if __name__ == '__main__':
    unittest.main()
