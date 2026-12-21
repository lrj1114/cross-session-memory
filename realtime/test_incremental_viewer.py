"""Map layer regressions. Set SHOWCASE_TEST_URL to also exercise an existing viewer in Firefox."""

import os
import unittest

from publish_latest_showcase import attach_incremental_session, incremental_stats, inject_incremental_controls


SID = "20260814_094002"
REFERENCE = "20260827_151638"


class IncrementalViewerTests(unittest.TestCase):
    def setUp(self):
        self.history = {"session_views": {"all": {"object_ids": ["old"]}},
                        "objects": [{"id": "old"}], "events": []}
        place = dict(place_id="A", map_version="test", position_m=[0, 0, 0],
                     polygon_xy=[[-1, -1], [1, -1], [1, 1], [-1, 1]])
        self.memory = [{"place": place, "history": [{"session_id": "20260827_151638"}]}]
        track = dict(id="t1", session_id=SID, position=[0, 0, 0])
        self.payload = dict(session_id=SID, camera=[[0, 0, 0], [20, 0, 0]],
                            objects=[track], groups=[dict(track, id="g1")],
                            events=[dict(track, id="a1", position=[20, 0, 0], is_model_change=True)])

    def test_layer_preserves_other_sessions_and_indexes_only_in_bounds(self):
        attach_incremental_session(self.history, self.memory, self.payload)
        self.assertEqual(self.history["session_views"]["all"]["object_ids"], ["old"])
        self.assertEqual(self.history["session_views"][SID]["object_ids"], ["t1"])
        self.assertEqual(self.history["session_views"][SID]["event_ids"], ["a1"])
        row = self.memory[0]["history"][0]
        self.assertEqual(row["session_id"], SID)
        self.assertEqual(row["coverage"]["frames"], 1)
        self.assertEqual([o["incremental_id"] for o in row["objects"]], ["t1", "g1"])
        self.assertEqual(row["episodes"], [])
        self.assertEqual(self.history["incremental"]["outside_places"], dict(objects=0, events=1))
        self.assertIn("1 条模型变化告警", incremental_stats(self.payload))
        self.assertEqual(incremental_stats(None), "")

    def test_rejects_cross_session_id_collisions(self):
        self.payload["objects"][0]["id"] = "old"
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            attach_incremental_session(self.history, self.memory, self.payload)

    def test_reference_and_new_incremental_layer_share_recording_but_not_view(self):
        view = REFERENCE + "-inc"
        old = {"object_ids": ["old"], "event_ids": []}
        self.history["session_views"][REFERENCE] = old
        self.payload.update(session_id=REFERENCE, phase=21)
        for key in ("objects", "groups", "events"):
            self.payload[key][0]["session_id"] = REFERENCE
        attach_incremental_session(self.history, self.memory, self.payload)
        layer = self.history["incremental"]
        self.assertEqual((layer["view_id"], layer["session_id"]), (view, REFERENCE))
        self.assertEqual(self.history["session_views"][REFERENCE], old)
        self.assertEqual(self.history["session_views"][view]["object_ids"], ["t1"])
        for record in layer["objects"] + layer["groups"] + layer["events"]:
            self.assertEqual((record["view_id"], record["session_id"]), (view, REFERENCE))
        reference, incremental = self.memory[0]["history"]
        self.assertEqual(reference, {"session_id": REFERENCE})
        self.assertEqual((incremental["view_id"], incremental["session_id"]), (view, REFERENCE))
        controls = []
        inject_incremental_controls(lambda marker, text: controls.append(text), [layer])
        self.assertIn(f'id="src-inc{REFERENCE}" data-inc-session="{REFERENCE}" data-inc-view="{view}"', controls[0])
        with self.assertRaisesRegex(ValueError, "Unexpected incremental recording"):
            attach_incremental_session(self.history, self.memory, self.payload)

    def test_same_day_controls_and_performance_links_are_scoped_to_each_session(self):
        afternoon = "20260814_152853"
        layers = [self.payload, dict(self.payload, session_id=afternoon, phase=3, events=[])]
        for layer in layers:
            layer["downloads"] = [(f'inc-{layer["session_id"]}-gpu.csv', '下载显卡采样')]
        parts = []
        inject_incremental_controls(lambda marker, text: parts.append(text), layers)
        controls, stats = parts[0], incremental_stats(layers)
        self.assertLess(controls.index("08-14 09:40"), controls.index("08-14 15:28"))
        self.assertLess(controls.index("08-14 15:28"), controls.index('id="src-p2"'))
        for key, sid in (("inc", SID), ("inc" + afternoon, afternoon)):
            self.assertIn(f'id="src-{key}" data-inc-session="{sid}"', controls)
            self.assertIn(f'id="preset-{key}"', controls)
            self.assertIn(f'data-inc-stats="{key}" hidden', stats)
            self.assertIn(f'href="/guide/inc-{sid}-gpu.csv" download', stats)
        self.assertEqual(stats.count("1 条模型变化告警"), 1)
        self.assertEqual(stats.count("0 条模型变化告警"), 1)
        self.assertEqual(incremental_stats([]), "")

    def test_observer_route_is_not_assigned_to_a_vehicle_outside_the_polygon(self):
        camera = [dict(frame=i, timestamp=i + .5, position=[0, 0, 0]) for i in (2, 4)]
        bus = dict(id="sighting", session_id=SID, position=[20, 0, 0], vehicle_type="bus",
                   event_type="vehicle_sighting", position_source="depth_backprojection",
                   position_label="车辆估计位置", observation_path=camera)
        self.payload["events"] = [bus]
        attach_incremental_session(self.history, self.memory, self.payload)
        self.assertEqual(bus["observation_label"], "01 A")
        self.assertEqual(bus["observation_segments"][0]["last"], 4.5)
        self.assertIn("巡检区外", bus["position_label"])
        self.assertEqual(self.memory[0]["history"][0]["episodes"], [])
        self.assertIn("1 段车辆出现", incremental_stats(self.payload))

    @unittest.skipUnless(os.environ.get("SHOWCASE_TEST_URL"), "requires an existing viewer")
    def test_multiple_incremental_sources(self):
        from verify_showcase import Browser, GECKODRIVER

        with Browser(GECKODRIVER) as browser:
            browser.open(os.environ["SHOWCASE_TEST_URL"])
            js = browser.in_page
            click = lambda key: browser.execute("document.getElementById(arguments[0]).click()", key)
            sessions = js("incrementalPeriods.map(i=>i.session_id)")
            if len(sessions) < 2:
                self.skipTest("requires two or more incremental sessions")
            self.assertEqual(sessions, sorted(sessions))
            for sid in sessions:
                key = "inc" if sid == SID else "inc" + sid
                click("preset-" + key)
                self.assertEqual(js("selectedViews()"), [sid + "-inc" if sid == REFERENCE else sid])
                self.assertEqual(js("new URL(location.href).searchParams.get('session_id')"), sid)
                if sid == REFERENCE:
                    self.assertEqual(js("new URL(location.href).searchParams.get('sources')"), key)
                self.assertTrue(js("selectedIncrementals().every(i=>periodObjects().length===i.objects.length && "
                                   "periodEvents().length===i.events.length && incGroups.length===i.groups.length && "
                                   "periodEvents().every(e=>e.session_id===i.session_id))"))
                self.assertEqual(js("document.querySelector('[data-inc-stats]:not([hidden])').dataset.incStats"), key)
                self.assertEqual(js("document.querySelectorAll('[data-inc-stats]:not([hidden])').length"), 1)
                self.assertTrue(js("$('inc-report').open && $('inc-report').querySelector('summary').hidden"))
                self.assertTrue(js("Array.from($('inc-vehicles').querySelectorAll('button')).every(b=>"
                                   "b.dataset.sessionId===selectedIncrementals()[0].session_id)"))
                if js("incGroups.length>0"):
                    browser.execute("let menu=document.getElementById('inc-group-menu');"
                                    "menu.selectedIndex=1;menu.dispatchEvent(new Event('change'))")
                    self.assertTrue(js("currentObject===incGroups[0]"))
                if js("mapEvents.some(e=>e.is_model_change)"):
                    if not js("$('layer-events').checked"):
                        click("layer-events")
                    js("selectEvent(mapEvents.find(e=>e.is_model_change))")
                    self.assertTrue(js("$('detail-title').textContent.includes(currentEvent.comparison_label)"))
            click("src-inc")
            self.assertEqual(js("selectedViews()"), [s + "-inc" if s == REFERENCE else s
                                                     for s in (sessions[0], sessions[-1])])
            self.assertTrue(js("periodObjects().length===selectedIncrementals().flatMap(i=>i.objects).length"))
            self.assertTrue(js("periodEvents().length===selectedIncrementals().flatMap(i=>i.events).length"))
            self.assertTrue(js("incGroups.length===$('inc-group-menu').options.length-1"))
            click("preset-all")
            self.assertEqual(js("selectedIncrementals().length"), len(sessions))
            self.assertFalse(js("$('inc-report').open"))
            browser.execute("document.querySelector('#inc-report > summary').click()")
            self.assertTrue(js("$('inc-report').open"))
            self.assertEqual(js("document.querySelectorAll('[data-inc-stats]:not([hidden])').length"), len(sessions))
            if not js("$('layer-districts').checked"):
                click("layer-districts")
            self.assertTrue(js("selectedIncrementals().every(i=>$('memory-answer').textContent.includes(incStamp(viewId(i))))"))
            self.assertTrue(js("selectedIncrementals().flatMap(i=>i.events).filter(e=>e.vehicle_type).every(e=>"
                               "decodeURIComponent($('inc-vehicles-csv').href).includes("
                               "'session_id='+e.session_id+'&event_id='+encodeURIComponent(e.id)))"))
            click("preset-slow")
            self.assertTrue(js("!incGroups.length && $('inc-vehicles').hidden && !$('inc-vehicles-csv')"))

    @unittest.skipUnless(os.environ.get("SHOWCASE_TEST_URL"), "requires an existing viewer")
    def test_exploration_routes_and_source_evidence(self):
        from verify_showcase import Browser, GECKODRIVER, wait_for

        with Browser(GECKODRIVER) as browser:
            browser.open(os.environ["SHOWCASE_TEST_URL"] + "#areas")
            js = browser.in_page
            ids = js("incrementalPeriods.flatMap(i=>i.events.filter(e=>e.area_status).map(e=>e.id))")
            if not ids:
                self.skipTest("requires a published exploration ledger")
            self.assertEqual(js("Array.from(document.querySelectorAll('[data-area-event]'),"
                                "btn=>btn.dataset.areaEvent)"), ids)
            browser.execute("document.querySelector('#inc-areas > summary').click()")
            for index, key in enumerate(ids):
                browser.execute("document.querySelectorAll('[data-area-event]')[arguments[0]].click()", index)
                self.assertEqual(js("currentEvent.id"), key)
                self.assertEqual(js("selectedViews()"), [js("viewId(currentEvent)")])
                self.assertTrue(js("periodEvents().includes(currentEvent) && $('layer-events').checked"))
                self.assertTrue(js("activeCamera().filter(p=>p===null).length === "
                                   "(periodViews[viewId(currentEvent)].camera_breaks?.length || 0)"))
                self.assertGreaterEqual(js("currentEvent.evidence_views.length"), 1)
                browser.execute("document.querySelector('#event-compare-photos img').click()")
                wait_for(lambda: js("Array.from($('ev-modal-pair').querySelectorAll('img'))"
                                    ".filter(x=>x.complete && x.naturalWidth>0).length === "
                                    "currentEvent.evidence_views.length"), "exploration evidence loaded")
                browser.execute("document.getElementById('ev-modal').classList.remove('open')")

    @unittest.skipUnless(os.environ.get("SHOWCASE_TEST_URL"), "requires an existing viewer")
    def test_legacy_and_incremental_deep_links_to_one_recording(self):
        from urllib.parse import urlencode
        from verify_showcase import Browser, GECKODRIVER

        url = os.environ["SHOWCASE_TEST_URL"]
        with Browser(GECKODRIVER) as browser:
            js = browser.in_page
            browser.open(url + "?session_id=" + REFERENCE)
            self.assertEqual(js("selectedViews()"), [REFERENCE])
            self.assertTrue(js("window.__MAP_SOURCES__.p2 && !selectedIncrementals().length"))
            if not js(f"incKeys.has('{REFERENCE}-inc')"):
                self.skipTest("requires the incremental replay of the reference recording")
            browser.open(url + "?sources=inc" + REFERENCE)
            self.assertEqual(js("selectedViews()"), [REFERENCE + "-inc"])
            self.assertTrue(js("periodEvents().every(e=>e.source==='incremental')"))
            if js("periodEvents().length"):
                event = js("periodEvents()[0].id")
                browser.open(url + "?" + urlencode({"session_id": REFERENCE, "event_id": event}))
                self.assertEqual(js("currentEvent.id"), event)
                self.assertEqual(js("selectedViews()"), [REFERENCE + "-inc"])
            browser.open(url + "?session_id=" + REFERENCE + "#v4")
            self.assertTrue(js("window.__MAP_SOURCES__.v4 && !selectedIncrementals().length"))

    @unittest.skipUnless(os.environ.get("SHOWCASE_TEST_URL"), "requires an existing viewer")
    def test_vehicle_log_and_merged_evidence(self):
        from verify_showcase import Browser, GECKODRIVER, wait_for

        with Browser(GECKODRIVER) as browser:
            browser.open(os.environ["SHOWCASE_TEST_URL"])
            js = browser.in_page
            click = lambda selector: browser.execute("document.querySelector(arguments[0]).click()", selector)
            click("#preset-inc")
            if not js("MAP.incremental.events.some(e=>e.vehicle_type==='bus')"):
                self.skipTest("published session has no bus observations")
            self.assertTrue(js("!$('inc-vehicles').hidden"))
            click("#inc-vehicles summary")
            click("#inc-vehicles button[data-vehicle]")
            self.assertTrue(js("currentEvent.vehicle_type==='bus' && $('layer-events').checked && "
                               "$('object-category').textContent.includes(currentEvent.observation_label)"))
            self.assertTrue(js("decodeURIComponent($('inc-vehicles-csv').href).includes('+08:00')"))
            click("[data-evf=bus]")
            self.assertEqual(js("$('events-grid').children.length"), js("mapEvents.filter(e=>e.vehicle_type==='bus').length"))
            click("[data-evf=all]")
            original = js("mapEvents.find(e=>e.source_event_indices?.length>1 && e.boxes.length>1)?.source_event_indices.at(-1)")
            self.assertIsNotNone(original)
            browser.execute("const box=document.getElementById('event-search');box.value=arguments[0];"
                            "box.dispatchEvent(new Event('input'))", f"A{original}")
            self.assertEqual(js("$('events-grid').children.length"), 1)
            click("#events-grid .audit-card")
            click("#event-compare-photos img")
            wait_for(lambda: js("$('ev-modal-pair').querySelectorAll('.period-evidence-box').length === "
                                "currentEvent.evidence_views.reduce((n,v)=>n+(v.boxes?.length||0),0)"),
                     "all persons marked on source images")
            click("#preset-v4")
            self.assertTrue(js("$('inc-vehicles').hidden && !$('ev-modal').classList.contains('open')"))

    @unittest.skipUnless(os.environ.get("SHOWCASE_TEST_URL"), "requires an existing viewer")
    def test_switch_sources_and_open_change(self):
        from verify_showcase import Browser, GECKODRIVER

        with Browser(GECKODRIVER) as browser:
            browser.open(os.environ["SHOWCASE_TEST_URL"])
            click = lambda key: browser.execute("document.getElementById(arguments[0]).click()", key)
            js = browser.in_page
            click("preset-inc")
            self.assertTrue(js("periodObjects().length===MAP.incremental.objects.length && "
                               "periodEvents().length===MAP.incremental.events.length && "
                               "!$('inc-stats').hidden && document.querySelector('.v4-kpis').hidden"))
            self.assertTrue(js("new URL(location.href).searchParams.get('session_id')===incSession"))
            if not js("$('layer-events').checked"):
                click("layer-events")
            js("selectEvent(mapEvents.find(e=>e.is_model_change))")
            self.assertIn("08-13→08-14", js("$('detail-title').textContent"))
            browser.execute("document.querySelector('#event-compare-photos img').click()")
            self.assertTrue(js("$('ev-modal-pair').querySelectorAll('img').length===currentEvent.evidence_views.length"))
            click("src-p1")
            self.assertTrue(js("!currentEvent && !$('ev-modal').classList.contains('open') && "
                               "periodObjects().length===MAP.incremental.objects.length+periodViews['20260813_152548'].object_ids.length"))
            click("preset-v4")
            self.assertTrue(js("$('inc-stats').hidden && !periodEvents().some(e=>e.session_id===incSession)"))
            click("preset-all")
            self.assertTrue(js("Object.values(window.__MAP_SOURCES__).every(Boolean)"))


if __name__ == "__main__":
    unittest.main()
