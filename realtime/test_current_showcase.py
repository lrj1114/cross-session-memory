"""Latest-map contracts and optional integration checks against a staged viewer."""

import json
import os
import sqlite3
import unittest
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import urlencode

from current_showcase import (
    _current_object,
    _episode,
    apply_reviewed_frames,
    attach_parking,
    continued_runs,
)
from sync_current_showcase import install


class TestCurrentShowcase(unittest.TestCase):
    def test_reviewed_frame_requires_matching_session_track_and_entity(self):
        def period(sid, eid):
            return {
                "session_id": sid,
                "camera": [[0, 0, 0]],
                "objects": [
                    {
                        "track_id": 4,
                        "memory_entity_id": eid,
                        "frame": 3,
                        "box": [1, 2, 3, 4],
                        "dimensions": [2, 3, 4],
                        "safety": {},
                    }
                ],
            }

        with TemporaryDirectory() as tmp, closing(sqlite3.connect(":memory:")) as db:
            db.row_factory = sqlite3.Row
            db.execute(
                "CREATE TABLE nodes(id,kind,status,session_id,entity_id,x,y,z,start_s,end_s,evidence_refs,attributes)"
            )
            image = Path(tmp) / "000014.png"
            image.touch()
            db.execute(
                "INSERT INTO nodes VALUES(1,'Observation','observed','b','cabinet',3,4,0,123,124,?,?)",
                (
                    json.dumps([str(image)]),
                    json.dumps(
                        {
                            "reviewed_frame": True,
                            "track_id": 4,
                            "bbox_2d": [1, 2, 30, 60],
                        }
                    ),
                ),
            )
            earlier, unrelated, current = (
                period("a", "cabinet"),
                period("b", "other"),
                period("b", "cabinet"),
            )
            with (
                patch("current_showcase.Memory") as memory,
                patch("current_showcase._preview", return_value="corrected"),
            ):
                memory.return_value.__enter__.return_value.db = db
                apply_reviewed_frames([earlier, unrelated, current], Path(tmp), {})
            self.assertEqual(earlier, period("a", "cabinet"))
            self.assertEqual(unrelated, period("b", "other"))
            (track,) = current["objects"]
            self.assertEqual(
                (track["frame"], track["crop"], track["box"]),
                (14, "corrected", [1, 2, 30, 60]),
            )
            self.assertEqual(
                (track["first"], track["last"], track["dist_to_path_m"]), (123, 124, 5)
            )

    def test_parking_review_affects_only_selected_recording_and_keeps_original_boxes(
        self,
    ):
        def period(sid):
            return {
                "session_id": sid,
                "prefix": sid,
                "groups": [],
                "objects": [
                    {
                        "id": f"{sid}:{n}",
                        "index": n,
                        "track_id": n,
                        "frame": n,
                        "box": [n, 1, n + 10, 11],
                        "frame_url": f"/guide/{sid}-{n}.png",
                        "first": n,
                        "last": n + 1,
                        "crop": "preview",
                        "safety": {},
                    }
                    for n in (1, 2, 3, 4)
                ],
            }

        earlier, later = period("a"), period("b")
        split = [[1, 2, 3, 4], [5, 2, 7, 4]]
        obs = {
            "session_id": "b",
            "seq_no": 2,
            "track_ids": [1, 2, 3, 4],
            "aliases": {"2": 1},
            "mixed_ids": [3],
            "split_boxes": {"3": split},
            "start_s": 100,
            "end_s": 101,
            "frame": 5,
            "box": [1, 2, 50, 60],
            "position": [10, 20, 0],
            "id": "seen",
            "path": __file__,
        }
        parking = {
            "entity_id": "zone",
            "code": "O16",
            "class_name": "two_wheeler_parking",
            "mobility": "movable",
            "name": "两轮车停车区",
            "observations": [obs],
        }
        with patch("current_showcase._preview", return_value="preview"):
            aliases = attach_parking(
                [earlier, later], [parking], {"sample.png": Path(__file__)}
            )
        self.assertEqual(aliases, {"b:2": "b:1", "b:3": "b:zone"})
        self.assertEqual(earlier, period("a"))
        self.assertEqual([o["track_id"] for o in later["objects"]], [1, 4])
        (group,) = later["groups"]
        self.assertEqual(group["group_members"], ["b:1", "b:4"])
        self.assertEqual(group["box"], obs["box"])
        self.assertEqual(group["frame_url"], "/guide/sample.png")
        self.assertNotIn(__file__, json.dumps(later))
        duplicate, mixed = group["parking_reviews"]
        self.assertEqual(duplicate["alias_of"], 1)
        self.assertEqual(mixed["box"], [3, 1, 13, 11])
        self.assertEqual(mixed["split_boxes"], split)
        self.assertEqual((group["first"], group["last"]), (100, 101))

        untracked = {
            **obs,
            "track_ids": [],
            "aliases": {},
            "mixed_ids": [],
            "split_boxes": {},
        }
        no_members = period("b")
        with patch("current_showcase._preview", return_value="preview"):
            attach_parking(
                [no_members],
                [{**parking, "observations": [untracked]}],
                {"sample.png": Path(__file__)},
            )
        (standalone,) = no_members["groups"]
        self.assertEqual(standalone["group_members"], [])
        self.assertEqual(standalone["box"], untracked["box"])
        self.assertEqual(standalone["first"], 100)

    def test_one_object_keeps_distinct_position_and_evidence_sources(self):
        item = {
            "code": "O001",
            "entity_id": "seat",
            "name": "长椅",
            "class_name": "bench",
            "first_seen_seq": 1,
            "visit_count": 2,
            "position": [1, 2, 3],
            "place_id": "p",
            "mobility": "immovable",
            "anchor_id": "a",
            "observation_id": "b",
            "observations": [
                {
                    "id": oid,
                    "session_id": sid,
                    "seq_no": n,
                    "track_id": tid,
                    "frame": n,
                    "path": sid + ".png",
                    "box": None,
                }
                for n, (oid, sid, tid) in enumerate(
                    [("a", "base", 1), ("b", "recent", 137)], 1
                )
            ],
        }
        result = _current_object(
            item, {"a": (1, 2), "b": (3, 4)}, lambda name: "/guide/" + name, {}
        )
        self.assertEqual(result["index"], "O001")
        self.assertEqual(result["position"], [1, 2, 3])
        self.assertEqual(result["frame_url"], "/guide/recent.png")
        self.assertEqual(result["track_id"], 137)
        self.assertEqual([v["id"] for v in result["visits"]], ["a", "b"])
        self.assertNotIn("path", result["visits"][0])

    def test_each_event_gets_its_own_qa_id(self):
        row = {
            "id": "a",
            "class_name": "human_activity",
            "session_id": "s",
            "start_s": 1,
            "end_s": 2,
            "text": "走过",
            "place_id": None,
            "status": "pending",
            "attributes": "{}",
            "x": 0,
            "y": 1,
            "z": 2,
            "evidence_refs": '["000001.png"]',
        }
        events = [
            _episode({**row, "id": key}, {"view_id": "s"}, code, str, None)
            for key, code in [("a", "E01"), ("b", "E02")]
        ]
        self.assertEqual([e["ledger_event_id"] for e in events], ["a", "b"])
        self.assertEqual([e["index"] for e in events], ["E01", "E02"])
        self.assertEqual(events[0]["evidence_views"][0]["frame"], 1)

    def test_continue_from_approved_replays_checks_new_trajectory(self):
        with TemporaryDirectory() as tmp, closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE sessions(seq_no,session_id,metadata_json)")
            db.execute("INSERT INTO sessions VALUES(2,'old','{}')")
            poses = Path(tmp) / "poses.ndjson"
            poses.write_bytes(b"data")
            meta = {
                "localization_replay": {
                    "observation_source": "online",
                    "poses_path": str(poses),
                    "poses_sha256": sha256(b"data").hexdigest(),
                }
            }
            db.execute("INSERT INTO sessions VALUES(3,'new',?)", (json.dumps(meta),))
            self.assertEqual(
                continued_runs([Path("approved")], db), [Path("approved"), Path(tmp)]
            )
            poses.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed pose"):
                continued_runs([Path("approved")], db)

    def test_only_latest_alias_changes_after_complete_build(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage, guide, target = root / "stage", root / "guide", root / "active"
            for path in (stage / "guide", stage / "output", guide):
                path.mkdir(parents=True)
            (stage / "output/latest_showcase.html").write_bytes(b"new")
            (stage / "output/a.png").write_bytes(b"image")
            (stage / "guide/a.png").symlink_to("../output/a.png")
            (stage / "guide/history.html").write_bytes(b"overwrite")
            (guide / "history.html").write_bytes(b"old")
            (guide / "latest.html").symlink_to("history.html")
            index = root / "db"
            index.write_bytes(b"published")
            with self.assertRaisesRegex(RuntimeError, "index changed"):
                install(stage, index, "stale", guide=guide, target=target)
            self.assertEqual((guide / "latest.html").read_bytes(), b"old")
            install(
                stage,
                index,
                sha256(b"published").hexdigest(),
                guide=guide,
                target=target,
            )
            self.assertEqual((guide / "latest.html").read_bytes(), b"new")
            self.assertEqual((guide / "history.html").read_bytes(), b"old")
            self.assertEqual((guide / "a.png").resolve(), target / "a.png")


@unittest.skipUnless(os.environ.get("SHOWCASE_TEST_URL"), "requires a staged map")
class TestCurrentBrowser(unittest.TestCase):
    def test_parking_groups_and_legacy_evidence(self):
        from verify_showcase import GECKODRIVER, Browser, wait_for

        url = os.environ["SHOWCASE_TEST_URL"]
        with Browser(GECKODRIVER) as browser:
            browser.open(url)
            js = browser.in_page
            if not js("Boolean(latestMap?.groups?.length)"):
                self.skipTest("no current parking observations")
            self.assertTrue(
                js("incGroups.every(g=>isParking(g) && !periodObjects().includes(g))")
            )
            self.assertTrue(
                js("incGroups.every(g=>g.visits.at(-1).seq_no===lastPatrol.seq_no)")
            )
            for gid in js("incGroups.map(g=>g.id)"):
                browser.execute(
                    "const el=document.getElementById('inc-group-menu');el.value=arguments[0];el.onchange()",
                    gid,
                )
                self.assertEqual(js("currentObject.id"), gid)
                self.assertTrue(
                    js(
                        "currentMode && $('period-summary').textContent.includes('停车区')"
                    )
                )
                self.assertTrue(
                    js(
                        "Boolean(currentObject.group_members.length) === $('entity-history').textContent.includes('组内观测')"
                    )
                )
                browser.execute(
                    "document.querySelector('#entity-history button').click()"
                )
                wait_for(
                    lambda: js(
                        "$('ev-modal-img').naturalWidth>0 && $('ev-modal-img').src.startsWith('data:image/')"
                    ),
                    "parking evidence",
                )
                self.assertTrue(
                    js("$('ev-modal-title').textContent.includes('停车区')")
                )
                browser.execute(
                    "document.getElementById('ev-modal').classList.remove('open')"
                )
            for source, target in js("Object.entries(MAP.parking_aliases)"):
                browser.open(url + "?" + urlencode({"object_id": source}))
                self.assertEqual(js("currentObject.id"), target)
                self.assertTrue(
                    js(
                        "!currentMode && !periodObjects().some(o=>o.id==params.get('object_id'))"
                    )
                )
                if js(
                    "isParking(currentObject) && currentObject.parking_reviews.some(r=>r.split_boxes.length)"
                ):
                    browser.execute(
                        "Array.from(document.querySelectorAll('#entity-history button')).find(b=>b.textContent.includes('复核分框')).click()"
                    )
                    wait_for(
                        lambda: js(
                            "$('ev-modal-img').naturalWidth>0 && $('ev-modal-img').src.startsWith('data:image/')"
                        ),
                        "split review",
                    )
                    self.assertTrue(
                        js("$('ev-modal-title').textContent.includes('分车复核')")
                    )

    def test_toggle_events_and_open_history(self):
        from verify_showcase import GECKODRIVER, Browser, wait_for

        url = os.environ["SHOWCASE_TEST_URL"]
        with Browser(GECKODRIVER) as browser:
            browser.open(url)
            js = browser.in_page
            if not js("Boolean(latestMap)"):
                self.skipTest("requires a cumulative QA index")
            self.assertTrue(
                js(
                    "currentMode && !$('layer-events').checked && !selectedIncrementals().length"
                )
            )
            ids = js("periodObjects().map(o=>o.memory_entity_id)")
            self.assertEqual(len(ids), len(set(ids)))
            sessions = js("latestMap.sessions.map(p=>p.session_id)")
            self.assertEqual(
                js("$('current-events').options.length"), len(sessions) + 1
            )
            all_events = []
            for sid in sessions:
                browser.execute(
                    "const menu=document.getElementById('current-events');menu.value=arguments[0];menu.dispatchEvent(new Event('change'))",
                    sid,
                )
                self.assertTrue(
                    js(
                        "currentMode && $('layer-events').checked && $('events-grid').children.length===periodEvents().length"
                    )
                )
                self.assertEqual(js("periodObjects().map(o=>o.memory_entity_id)"), ids)
                self.assertTrue(
                    js("mapEvents.every(e=>e.session_id===eventPatrol.session_id)")
                )
                all_events.extend(js("mapEvents.map(e=>e.ledger_event_id)"))
            self.assertEqual(len(all_events), len(set(all_events)))
            self.assertEqual(len(all_events), js("latestMap.events.length"))
            event = js("latestMap.events[0].ledger_event_id")
            browser.open(
                url + "?" + urlencode({"sources": "current", "event_id": event})
            )
            self.assertEqual(js("currentEvent?.ledger_event_id"), event)
            self.assertTrue(
                js(
                    "currentMode && $('layer-objects').checked && $('layer-events').checked"
                )
            )
            bench = js(
                "periodObjects().find(o=>o.class_name==='bench' && o.visits.length>1)?.memory_entity_id"
            )
            self.assertIsNotNone(bench)
            browser.open(url + "?" + urlencode({"entity_id": bench}))
            self.assertEqual(js("currentObject?.memory_entity_id"), bench)
            self.assertTrue(
                js(
                    "document.querySelectorAll('#entity-history button').length===currentObject.visits.length"
                )
            )
            browser.execute("document.querySelector('#entity-history button').click()")
            wait_for(
                lambda: js(
                    "$('ev-modal-img').naturalWidth>0 && $('ev-modal-title').textContent.includes(currentObject.index)"
                ),
                "historical visit",
            )
