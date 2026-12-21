"""Run from realtime with python -m unittest test_places."""
import json
import math
import sqlite3
import unittest
from collections import defaultdict
from contextlib import closing

from places import (
    FREE_SPACE,
    MANIFEST,
    REVIEWED,
    PlaceIndex,
    _boundary,
    _cluster,
    _gap,
    _owner,
    _row_weights,
)
from workspace_paths import HERE


def square(i, x):
    return {'place_id': i, 'map_version': 'test', 'position_m': [x, 0, 0],
            'polygon_xy': [[x-5, -5], [x+5, -5], [x+5, 5], [x-5, 5]]}


class TestRoadGeometry(unittest.TestCase):
    def test_paired_straights_survive_rotation_and_reversed_traversal(self):
        # Entrance set back from the road, with two traversals of the loop.
        road = ([(x, -30) for x in range(-60, 61, 5)] +
                [(60, y) for y in range(-25, 30, 5)] +
                [(x, 30) for x in range(60, -61, -5)] +
                [(-60, y) for y in range(25, -30, -5)])
        expected = [(0, -20), (30, -30), (60, -30), (60, 0), (60, 30), (20, 30),
                    (-20, 30), (-60, 30), (-60, 0), (-60, -30), (-30, -30)]
        for angle in (0., 2.4):
            ca, sa = math.cos(angle), math.sin(angle)
            for path in (road, road[::-1]):
                points = [expected[0], *(path * 2)]
                route = [(x * ca - y * sa + 90, x * sa + y * ca - 40) for x, y in points]
                seeds, roles = _cluster(route)
                self.assertEqual([points[i] for i in seeds], expected)
                self.assertEqual(roles, ("入口", "下方右段", "右下角", "右侧直路", "右上角", "上方右段",
                                         "上方左段", "左上角", "左侧直路", "左下角", "下方左段"))

    def test_missing_road_does_not_produce_a_loop(self):
        for path in ([(x, 0) for x in range(100)],
                     [(0, -20), (30, -30), (60, -30), (60, 0), (60, 30),
                      (-60, 30), (-60, 0), (-60, -30), (-30, -30)]):
            seeds, roles = _cluster(path)
            self.assertEqual(seeds[0], 0)
            self.assertFalse(any(roles))
            self.assertLess(len(seeds), 11)

    def test_row_moves_shared_border_without_splitting_another_row(self):
        centers = [(0., 0.), (20., 0.)]
        split = [(8.5, 0.), (10.3, 0.)]
        intact = [(10.5, 0.), (10.6, 0.)]
        weights = _row_weights(centers, [split, intact])
        # Shifting right by 0.55 m would cut the second row. Move left instead.
        self.assertEqual({_owner(p, centers, weights) for p in split + intact}, {1})
        cells = [_boundary([(x, 0.) for x in range(21) if _owner((x, 0.), centers, weights) == i],
                           i, centers, weights) for i in range(2)]
        self.assertAlmostEqual(max(x for x, _ in cells[0]), min(x for x, _ in cells[1]))
        for p in [*centers, *split, *intact]:
            self.assertEqual([i for i, cell in enumerate(cells) if not _gap(p, cell)],
                             [_owner(p, centers, weights)])
        self.assertEqual(_row_weights(centers, [[(6., 0.), (14., 0.)]]), [0., 0.])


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
            return {'frame_idx': i, 'method': method, 'status': status,
                    'pose': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}

        stats = self.idx.coverage([row(10, 'map_local_anchor'), row(10, 'map_local_anchor'),
                                   row(0, 'startup_backfill'), row(11, 'vo_bridge'),
                                   row(12, 'unlocalized', 'unlocalized')])
        self.assertEqual(stats["a"], {'frames': 3, 'anchor_frames': 1, 'first_frame': 0, 'last_frame': 11})
        self.assertEqual(stats["b"], {'frames': 0, 'anchor_frames': 0, 'first_frame': None, 'last_frame': None})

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
        self.assertEqual(len(src), 11)
        self.assertEqual(src[0]['name'], "玻璃门入口")
        self.assertTrue(all(p['road_role'] in p['aliases'] for p in src))
        renamed = PlaceIndex.build(names={src[0]['place_id']: "门厅"})
        self.assertEqual(renamed.places, [dict(src[0], name="门厅"), *src[1:]])
        restored = PlaceIndex(json.loads(json.dumps(src)))
        self.assertEqual(restored.coverage(self.idx.reference_poses), self.idx.coverage(self.idx.reference_poses))
        self.assertEqual(len({p["name"] for p in src}), len(src))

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

    def test_reference_and_later_rows_remain_together(self):
        owners = defaultdict(set)
        with closing(sqlite3.connect(REVIEWED.as_uri() + "?mode=ro", uri=True)) as db:
            for sid, group, pos in db.execute("""
                    SELECT g.session_id, g.dst_id, o.position_m FROM graph_edges g
                    JOIN entity_observations o ON o.entity_id=g.src_id AND o.session_id=g.session_id
                    JOIN entities e ON e.entity_id=g.dst_id
                    WHERE g.edge_type='IN_GROUP' AND o.observation_kind='seen' AND e.status!='archived'
                    """):
                owners[sid, group].add(self.idx.assign(json.loads(pos)))
        self.assertEqual(len({sid for sid, _ in owners}), 2)
        for key, places in owners.items():
            self.assertNotIn(None, places, key)
            self.assertEqual(len(places), 1, key)

    def test_live_groups_use_the_same_partition(self):
        ledger = HERE / "runs/history-v42/ledger.sqlite3"
        groups = HERE / "runs/full-0827-v42/live/instances/groups.json"
        if not (ledger.is_file() and groups.is_file()):
            self.skipTest("v42 replay unavailable")
        idx = PlaceIndex.build(reviewed=ledger)
        self.assertEqual([p["polygon_xy"] for p in idx.places],
                         [p["polygon_xy"] for p in self.idx.places])
        rows = json.loads(groups.read_text())
        self.assertTrue(rows)
        for row in rows:
            with self.subTest(group=row["group_entity_id"]):
                place = idx.assign(row["position_m"])
                self.assertIsNotNone(place)
                self.assertEqual({idx.assign(m["position_m"]) for m in row["members"]}, {place})

    def test_moved_vehicle_observation_uses_its_own_place(self):
        with closing(sqlite3.connect(REVIEWED.as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute("""SELECT position_m FROM entity_observations
                                 WHERE entity_id=? AND observation_kind='seen' ORDER BY session_id""",
                              ('entity:20260813_152548:dsg:5692549928996307026',))
            pids = [self.idx.assign(json.loads(pos)) for pos, in rows]
        self.assertEqual(pids, ['place:map_v1:007', 'place:map_v1:003'])


if __name__ == '__main__':
    unittest.main()
