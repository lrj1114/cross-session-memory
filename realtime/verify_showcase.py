#!/usr/bin/env python3
"""Check the deployed page, exact asset links, old aliases and interactive evidence with Firefox."""

import argparse
import hashlib
import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from select import select
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import Request, urlopen

import cv2
import numpy as np

from history_crops import read_history_map
from workspace_paths import CROSS_SESSION, HERE, PROJECT

GUIDE = PROJECT / "daaam-runtime/multi-session-20261031/technical-guide"
INLINE_REVIEW = "#v4-grid .v4r-inline-review"
TRACK_PAGE_SIZE = 48
TRACK_NAV = ".v4-track-pagination"
TRACK_NOTE_CHOICES = [
    ["blurry_thumbnail", "缩略图模糊"],
    ["oversegmentation", "过分割（物体的一部分）"],
    ["unhelpful_box", "框选无意义"],
]
TRACK_CHOICES = [
    ["correct", "正确"],
    ["uncertain", "待核"],
    ["wrong_class", "类别错"],
    ["wrong_box", "框选错"],
    ["wrong_name", "名称错"],
    ["wrong_position", "位置错"],
    ["duplicate", "重复（可与相邻节点合并）"],
    ["weak_evidence", "证据有误"],
    *TRACK_NOTE_CHOICES,
    ["other", "其他"],
]
sys.path.insert(0, str(CROSS_SESSION / "legacy-layout-viewer"))
from verify_published import GECKODRIVER, Browser, wait_for


def click_element(browser, selector):
    element = browser.execute("return document.querySelector(arguments[0]);", selector)
    element_id = element["element-6066-11e4-a52e-4f735466cecf"]
    browser.send(browser.session + f"/element/{element_id}/click", {})


def verify_history_assets(run, get):
    """Count each view from its input identities and inspect the JPEGs served to cards."""
    from publish_latest_showcase import BASE_HTML

    before = read_history_map(BASE_HTML.read_text())[0]
    after = read_history_map((run / "latest_showcase.html").read_text())[0]
    old = {o["id"]: o for o in before["objects"]}
    objects = {o["id"]: o for o in after["objects"]}
    aliases = after["object_aliases"]

    def resolve(key):
        return aliases.get(key, key)

    assert len(objects) == len(after["objects"])
    assert set(aliases.values()) <= objects.keys() and not aliases.keys() & objects.keys()
    for key, target in before["object_aliases"].items():
        assert resolve(key) == resolve(target), key
    counts = {}
    for key, view in before["session_views"].items():
        current = after["session_views"][key]
        expected = {resolve(oid) for oid in view["object_ids"]}
        assert expected <= objects.keys() and expected == set(current["object_ids"]), key
        assert len(expected) == len(current["object_ids"]), key
        assert current["event_ids"] == view["event_ids"], key
        counts[key] = [len(expected), len(view["event_ids"])]

    @lru_cache(None)
    def crop_bytes(name):
        raw = get(name)
        assert name == "history-v41-" + hashlib.sha256(raw).hexdigest()[:20] + ".jpg", name
        return raw

    for o in objects.values():
        assert set(o.get("group_members", [])) <= objects.keys(), o["id"]
        assert set(o.get("group_visits", {}).values()) <= objects.keys(), o["id"]
        assert o["crop"].startswith("/guide/history-v41-")
        raw = crop_bytes(Path(o["crop"]).name)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        l, t, r, b = o["crop_region"]
        for box in o.get("group_member_boxes") or [o["box"]]:
            points = (np.reshape(box, (2, 2)) - [l, t]) * [w / (r - l), h / (b - t)]
            for x, y in np.rint(np.clip(points, 0, [w - 1, h - 1])).astype(int):
                patch = image[max(0, y-2):y+3, max(0, x-2):x+3]
                blue, green, red = cv2.split(patch.astype(np.int16))
                assert ((red > 145) & (red-green > 37) & (red-blue > 65)).any(), (o["id"], x, y)

    report = dict(counts=counts, records=len(objects), crops=crop_bytes.cache_info().currsize)
    physical_path = run / "history-physical.json"
    if physical_path.is_file():
        physical = json.loads(physical_path.read_text())
        for eid, target in physical["changes"].items():
            rows = [o for o in objects.values() if o.get("memory_entity_id") == eid]
            assert rows and all(o["class_name"] == target for o in rows), eid
        assert not any(o.get("memory_entity_id") in physical["aliases"] for o in objects.values())
        for group in physical["groups"]:
            view = before["session_views"][group["session_id"]]
            source = [oid for oid in view["object_ids"] if old[oid]["memory_entity_id"] in group["members"]]
            assert {old[oid]["memory_entity_id"] for oid in source} == set(group["members"])
            assert len({resolve(oid) for oid in source}) == 1, source
            record = objects[resolve(source[0])]
            assert record["memory_entity_id"] == group["entity_id"] and record["class_name"] == group["target"]
            if "frame" in group:
                assert record["frame"] == group["frame"] and record["box"] == group["box"], record["id"]
        report["physical_groups"] = len(physical["groups"])
        members = {old[oid]["memory_entity_id"] for oid in before["session_views"]["all"]["object_ids"]
                   if old[oid]["index"] in (39, 43, 199)}
        assert len(members) == 3
        report["grate_views"] = {}
        for key, view in before["session_views"].items():
            source = [oid for oid in view["object_ids"] if old[oid]["memory_entity_id"] in members]
            targets = {resolve(oid) for oid in source}
            assert len(targets) == 1, (key, source)
            o = objects[targets.pop()]
            assert o["class_name"] == "drain_grate"
            report["grate_views"][key] = dict(id=o["id"], old=source, frame=o["frame"])
        assert len({objects[v["id"]]["memory_entity_id"] for v in report["grate_views"].values()}) == 1
    return report


def verify_history_selection(browser, run, url, views):
    for period, view in views.items():
        old_id = next(oid for oid in view["old"] if oid != view["id"])
        browser.open(url + "?session_id=" + period + "&object_id=" + quote(old_id, safe=""))
        wait_for(lambda: browser.in_page("currentObject?.id === " + json.dumps(view["id"]) +
            " && $('source-image').naturalWidth > 0 && !$('crop-context').classList.contains('hidden')"),
            "historical alias and original " + old_id)
        assert browser.in_page("""(() => {
            const o=currentObject, image=$('source-image'), mark=$('crop-context');
            const card=Array.from(document.querySelectorAll('.audit-card')).find(c=>c.dataset.objectId===o.id);
            const w=image.naturalWidth, h=image.naturalHeight;
            const [x,y,r,b]=evidenceBox(o.box,w,h);
            return card?.querySelector('img')?.getAttribute('src')===o.crop &&
                image.currentSrc===new URL(o.frame_url, location.href).href &&
                [x/w,y/h,(r-x)/w,(b-y)/h].every((v,i)=>
                    Math.abs(v*100-parseFloat(mark.style[['left','top','width','height'][i]]))<.001) &&
                document.querySelectorAll('#entity-history .period-history-button').length===2;
        })()"""), period
        if period == "all":
            browser.in_page("""(() => {
                const card=Array.from(document.querySelectorAll('.audit-card'))
                    .find(c=>c.dataset.objectId===currentObject.id);
                card.scrollIntoView({block:'center',behavior:'instant'});
                return true;
            })()""")
            wait_for(lambda: browser.in_page("""Array.from(document.querySelectorAll('.audit-card'))
                .find(c=>c.dataset.objectId===currentObject.id).querySelector('img').naturalWidth>0"""),
                "selected historical crop")
            browser.screenshot(run / "history-grate-browser.png")
        browser.in_page("Array.from(document.querySelectorAll('.audit-card'))"
                        ".find(c=>c.dataset.objectId===currentObject.id).querySelector('img').click() ?? true")
        wait_for(lambda: browser.in_page(
            "$('ev-modal').classList.contains('open') && $('ev-modal-img').currentSrc.startsWith('data:image/jpeg')"
            " && $('ev-modal-img').naturalWidth===$('source-image').naturalWidth"
            " && $('ev-modal-img').naturalHeight===$('source-image').naturalHeight"
        ), "full marked original from the historical card " + old_id)


def verify_track_sidebar(browser, run_js, url):
    # Replays may renumber or consolidate the original regression examples.
    target = url + "?session_id=20260827_151638#v4"
    browser.open(target)
    wait_for(lambda: browser.execute(
        "return location.href === arguments[0] && document.readyState === 'complete' && "
        "!!window.__V4_DATA__ && document.getElementById('layer-v4').checked", target
    ), "track layer ready")
    samples = run_js("""
        const candidates = window.__V4_DATA__.tracks.filter(t=>
            t.crop && !t.group_entity_id && !t.furniture_auto && !t.furniture_reviewed);
        const examples = [903, 1235, 1035, 1037].map(id=>candidates.find(t=>t.track_id===id));
        return [...new Set([...examples.filter(Boolean), ...candidates])].slice(0,4)
               .map(t=>[t.track_id,t.best_frame]);
    """)
    assert len(samples) >= 2, "need at least two independent tracks with crops"
    frames = dict(samples)
    a, b = list(frames)[:2]

    def click_track(track_id, toggle_history=False):
        if track_id not in frames:
            frames[track_id] = browser.in_page(f"window.__V4_DATA__.tracks.find(t=>t.track_id==={track_id}).best_frame")
        assert run_js(f"""
            const track = window.__V4_DATA__.tracks.find(t=>t.track_id==={track_id});
            const [rx,ry] = rotateWorld(track.position_m);
            flatView=fitView([rx-4,rx+4,ry-4,ry+4]);
            const [x,y] = projection2D(track.position_m), rect = canvas.getBoundingClientRect();
            canvas.dispatchEvent(new MouseEvent('click', {{bubbles:true,
                clientX:rect.left+x*rect.width/900, clientY:rect.top+y*rect.height/680}}));
            if ({str(toggle_history).lower()}) {{
                $('layer-objects').click();
                $('layer-objects').click();
            }}
            return window.selectedV4Track === track &&
                $('detail-title').textContent.includes('已选中') &&
                $('object-name').textContent.startsWith('#{track_id} ') &&
                $('source-caption').textContent.includes('最佳观测帧 {frames[track_id]}') &&
                !$('source-image').hasAttribute('src') &&
                getComputedStyle($('source-image')).display === 'none';
        """), track_id

    def wait_for_photo():
        return wait_for(lambda: browser.in_page("""(() => {
            const track = window.selectedV4Track, image = $('source-image');
            if (!track) return null;
            return image.complete && image.naturalWidth > 0 &&
                image.currentSrc === new URL(track.crop, location.href).href ? image.currentSrc : null;
        })()"""), "decoded crop for the selected track")

    def wait_for_frame(extra=False):
        return wait_for(lambda: browser.in_page(f"""(() => {{
            const track = window.selectedV4Track, image = $('v4-frame-image');
            if (!image || !track) return null;
            const frame = {str(extra).lower()} ? track.asset_evidence.upper_views[0].frame_idx : track.best_frame;
            const expected = '/frame?session='+window.__V4_DATA__.review.track_session+'&index='+frame;
            return image.naturalWidth === 1280 && image.naturalHeight === 720 &&
                image.currentSrc === new URL(expected, location.href).href ? image.currentSrc : null;
        }})()"""), "full original frame for the selected track")

    def frame_requests():
        return browser.in_page("performance.getEntriesByType('resource').filter(r=>r.name.includes('/frame?')).length")

    # Deep links and hover (even if a crop fails) must not download originals.
    browser.open(url + f"?track={a}#v4")
    wait_for(lambda: browser.in_page(f"window.selectedV4Track?.track_id === {a}"), "track deep link")
    first = wait_for_photo()
    assert browser.in_page("!$('v4-frame-context').open && !$('v4-frame-image')")
    assert run_js("""
        const object=periodObjects().find(o=>o.crop && o.frame_url && o.crop!==o.frame_url);
        previewObjectSidebar(object);
        const preview=$('source-image').getAttribute('src');
        canvas.dispatchEvent(new MouseEvent('mouseleave'));
        return preview===object.crop && !!$('v4-frame-context');
    """)
    run_js(f"""
        const track = window.__V4_DATA__.tracks.find(t=>t.track_id==={b});
        window.savedCrop = track.crop;
        track.crop = 'data:image/jpeg;base64,AA==';
        const [rx,ry] = rotateWorld(track.position_m);
        flatView=fitView([rx-4,rx+4,ry-4,ry+4]);
        const [x,y]=projection2D(track.position_m), rect=canvas.getBoundingClientRect();
        canvas.matches = () => true;
        canvas.dispatchEvent(new MouseEvent('mousemove', {{clientX:rect.left+x*rect.width/900,
            clientY:rect.top+y*rect.height/680}}));
        return true;
    """)
    wait_for(lambda: browser.in_page("!!$('source-caption').querySelector('button')"), "broken hover crop")
    assert frame_requests() == 0
    run_js(f"""
        delete canvas.matches;
        window.__V4_DATA__.tracks.find(t=>t.track_id==={b}).crop=window.savedCrop;
        canvas.dispatchEvent(new MouseEvent('mouseleave'));return true;
    """)

    # Hiding historical objects during a request must not invalidate the current track.
    click_track(a, toggle_history=True)
    assert wait_for_photo() == first
    wait_for_frame()
    assert run_js("""
        const image=$('v4-frame-image'), box=$('v4-frame-box');
        const [l,t,r,b]=evidenceBox(window.selectedV4Track.best_box,image.naturalWidth,image.naturalHeight);
        const photo=image.getBoundingClientRect(), mark=box.getBoundingClientRect();
        return Math.abs(mark.left-photo.left-l*photo.width/image.naturalWidth)<1 &&
               Math.abs(mark.bottom-photo.top-b*photo.height/image.naturalHeight)<1;
    """)
    count = frame_requests()
    assert run_js("""
        $('v4-frame-photo').click();
        $('v4-frame-box-toggle').click();
        return $('v4-frame-viewer').open && $('v4-frame-box').hidden && $('v4-frame-image').width > 640;
    """)
    run_js("$('v4-frame-zoom').click();return true")
    wait_for(lambda: browser.in_page("!!$('v4-frame-context').querySelector('img')"), "return from zoom")
    assert frame_requests() == count
    run_js("$('v4-frame-context').open=false;return true")
    wait_for(lambda: browser.in_page("!$('v4-frame-image')"), "release collapsed frame")

    # An unresolved detached-image decode used to leave every subsequent click pending.
    run_js("window.savedDecode = HTMLImageElement.prototype.decode; "
           "HTMLImageElement.prototype.decode = () => new Promise(()=>{}); return true")
    click_track(b)
    assert wait_for_photo() != first
    for track_id in list(frames) * 6:
        click_track(track_id)
    click_track(a)
    assert wait_for_photo() == first
    wait_for_frame()

    # Drop one request completely. The other image must still load and retry must recover.
    for image_id, status_id in (("source-image", "source-caption"), ("v4-frame-image", "v4-frame-status")):
        run_js(f"""
            const proto = HTMLImageElement.prototype;
            const src = Object.getOwnPropertyDescriptor(proto, 'src');
            Object.defineProperty(proto, 'src', {{...src, set(value) {{
                if (this.id !== '{image_id}') return src.set.call(this, value);
                Object.defineProperty(proto, 'src', src);
            }}}});
            return true;
        """)
        click_track(b if image_id == "source-image" else a)
        if image_id == "source-image":
            wait_for_frame()
        else:
            wait_for_photo()
        wait_for(lambda: browser.in_page(f"!!$('{status_id}').querySelector('button')"), "timeout and retry")
        run_js(f"$('{status_id}').querySelector('button').click();return true")
        wait_for_photo()
        wait_for_frame()

    extra_id = browser.in_page("window.__V4_DATA__.tracks.find(t=>t.asset_evidence?.upper_views?.length)?.track_id ?? null")
    if extra_id is not None:
        click_track(extra_id)
        original = wait_for_frame()
        run_js("$('v4-frame-switch').click();return true")
        assert wait_for_frame(extra=True) != original
        run_js("$('v4-frame-switch').click();return true")
        assert wait_for_frame() == original
    rail_id = browser.in_page("window.__V4_DATA__.tracks.find(t=>t.section_boxes?.length>1)?.track_id ?? null")
    if rail_id is not None:
        click_track(rail_id)
        wait_for_frame()
        assert run_js("""
            const marks = Array.from(document.querySelectorAll('#v4-frame-box,.v4-section-box'));
            if (marks.length !== window.selectedV4Track.section_boxes.length ||
                marks.some(box => box.hidden || !box.offsetWidth)) return false;
            $('v4-frame-box-toggle').click();
            return marks.every(box=>box.hidden);
        """)
    # Historical selections still load the original and remove the V4 panel.
    run_js("""
        HTMLImageElement.prototype.decode = window.savedDecode;
        const object=periodObjects().find(o=>o.crop && o.frame_url && o.crop!==o.frame_url);
        selectObject(object.id);return true;
    """)
    wait_for(lambda: browser.in_page(
        "!$('v4-frame-context') && $('source-image').naturalWidth > 0 && $('source-caption').textContent.includes('原图第')"
    ), "historical original after switching away from tracks")
    return frames


def verify_inline_save(base):
    url = base + "/guide/latest.html#v4"
    issue = '[data-review-issue="wrong_class"]'
    other_issue = '[data-review-issue="wrong_name"]'
    duplicate = '[data-review-issue="duplicate"]'
    correct = '[data-review-status="correct"]'
    clear = '[data-review-status="unreviewed"]'
    note_field = 'textarea[name="note"]'
    first_note = "类别与画面不符"
    note = "浏览器复核测试备注"
    correction = "实际为门框"

    def saved_reviews():
        with urlopen(base + "/api/v4/reviews", timeout=10) as response:
            return json.load(response)["reviews"]

    assert saved_reviews() == []
    with Browser(GECKODRIVER) as browser:
        def click(selector):
            selector = INLINE_REVIEW + " " + selector
            wait_for(
                lambda: browser.execute(
                    "const button = document.querySelector(arguments[0]); "
                    "return !!button && !button.disabled && button.getBoundingClientRect().height > 0;",
                    selector,
                ),
                selector,
            )
            click_element(browser, selector)

        def wait_for_review(status, error_type, expected_note, expected_correction=""):
            def matches():
                rows = saved_reviews()
                if len(rows) == 1 and all(
                    rows[0][name] == value
                    for name, value in (
                        ("kind", "track"), ("status", status), ("error_type", error_type),
                        ("note", expected_note), ("correction", expected_correction),
                    )
                ):
                    return rows[0]
                return None

            return wait_for(matches, f"persisted track annotation with {status}")

        def selected(selector):
            return browser.execute(
                "return document.querySelector(arguments[0])?.getAttribute('aria-pressed') === 'true';",
                INLINE_REVIEW + " " + selector,
            )

        def set_note(value):
            browser.execute(
                "const note = document.querySelector(arguments[0]); "
                "note.value = arguments[1]; note.dispatchEvent(new Event('input', {bubbles: true}));",
                INLINE_REVIEW + " " + note_field,
                value,
            )

        def get_note():
            return browser.execute(
                "return document.querySelector(arguments[0])?.value;", INLINE_REVIEW + " " + note_field
            )

        def search(value):
            browser.execute(
                "const input = document.getElementById('v4-search'); "
                "input.value = arguments[0]; input.dispatchEvent(new Event('input', {bubbles: true}));",
                value,
            )

        def card_count():
            return browser.execute("return document.querySelectorAll(arguments[0]).length;", INLINE_REVIEW)

        browser.open(url)
        wait_for(
            lambda: browser.in_page("document.querySelector('#v4-review-list [role=status]')?.textContent.includes('已标注')"),
            "annotation API ready",
        )
        map_track = browser.in_page("window.selectedV4Track?.track_id ?? null")
        set_note(first_note)
        click(issue)
        track_id = wait_for_review("error", "wrong_class", first_note)["id"]
        wait_for(lambda: selected(issue), "saved error selected inline")
        assert browser.in_page("!document.querySelector('#v4-review-editor[open]')")
        assert browser.in_page("window.selectedV4Track?.track_id ?? null") == map_track

        click("[data-review-detail]")
        browser.execute(
            "const form = document.querySelector('#v4-review-editor[open] form'); "
            "form.querySelector('[name=correction]').value = arguments[0]; form.requestSubmit();",
            correction,
        )
        assert wait_for_review("error", "wrong_class", first_note, correction)["id"] == track_id
        wait_for(lambda: browser.in_page("!document.querySelector('#v4-review-editor[open]')"), "detail saved")
        set_note(note)
        click_element(browser, TRACK_NAV + ' [data-track-page="next"]')
        assert browser.execute(
            "return document.querySelector(arguments[0]).dataset.reviewId;", INLINE_REVIEW
        ) != track_id
        click_element(browser, TRACK_NAV + ' [data-track-page="prev"]')
        assert get_note() == note
        search("__v4_browser_verifier_no_track__")
        wait_for(lambda: card_count() == 0, "track hidden by search")
        search("")
        wait_for(card_count, "track search cleared")
        assert get_note() == note
        click(other_issue)
        assert wait_for_review("error", "wrong_name", note, correction)["id"] == track_id
        wait_for(lambda: selected(other_issue), "new error selected inline")

        set_note(first_note)
        click("[data-review-note]")
        assert wait_for_review("error", "wrong_name", first_note, correction)["id"] == track_id
        browser.send(browser.session + "/refresh", {})
        wait_for(lambda: selected(other_issue), "error still selected after reload")
        assert get_note() == first_note

        click(duplicate)
        assert wait_for_review("error", "duplicate", first_note, correction)["id"] == track_id
        wait_for(lambda: selected(duplicate), "duplicate status selected inline")

        for code, label in TRACK_NOTE_CHOICES:
            selector = f'[data-review-issue="{code}"]'
            click(selector)
            assert wait_for_review("error", code, first_note, correction)["id"] == track_id
            wait_for(lambda selector=selector: selected(selector), f"{label} selected inline")
        browser.send(browser.session + "/refresh", {})
        wait_for(lambda: selected(selector), "note-derived error selected after reload")
        assert get_note() == first_note

        click(correct)
        assert wait_for_review("correct", "", first_note, correction)["id"] == track_id
        wait_for(lambda: selected(correct), "correct status selected inline")
        click(clear)
        wait_for(lambda: saved_reviews() == [], "cleared annotation")
        wait_for(lambda: not selected(correct), "cleared inline selection")

        set_note(note)
        click("[data-review-note]")
        assert wait_for_review("uncertain", "", note)["id"] == track_id

        # Simulate an annotation saved against an older version of the page.
        legacy = {
            "kind": "track", "id": track_id, "status": "error", "error_type": "false_positive",
            "note": first_note, "correction": correction,
        }
        with urlopen(
            Request(
                base + "/api/v4/reviews",
                data=json.dumps(legacy).encode(),
                headers={"Content-Type": "application/json"},
            ),
            timeout=10,
        ) as response:
            saved_legacy = json.load(response)["review"]
        browser.send(browser.session + "/refresh", {})
        wait_for(lambda: get_note() == first_note, "previous annotation restored after reload")
        assert saved_reviews() == [saved_legacy]
        assert browser.execute(
            "return document.querySelector(arguments[0]).textContent;",
            INLINE_REVIEW + " .v4r-inline-previous",
        ) == "原标注 · 误报 / 目标不存在"
        click("[data-review-detail]")
        assert browser.in_page(
            "document.querySelector('#v4-review-editor[open] [name=error_type]').value"
        ) == "false_positive"
        assert browser.in_page(
            "document.querySelector('#v4-review-editor[open] [name=correction]').value"
        ) == correction
        browser.execute("document.querySelector('#v4-review-editor').close();")
        set_note(note)
        click("[data-review-note]")
        assert wait_for_review("error", "false_positive", note, correction)["id"] == track_id


def verify_isolated_inline_save():
    with TemporaryDirectory() as tmp, subprocess.Popen(
        [
            sys.executable, str(HERE / "web/serve_temporal_scene.py"), "--static",
            "--qa-log",str(Path(tmp)/"qa.sqlite3"),"--guide-root", str(GUIDE), "--port", "0", "--v4-review-db", str(Path(tmp) / "reviews.sqlite3"),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ) as server:
        try:
            assert select([server.stdout], [], [], 10)[0], "Timed out starting isolated annotation server"
            address = server.stdout.readline().strip()
            prefix = "Static scene service: "
            assert address.startswith(prefix), f"Could not start isolated annotation server ({address})"
            verify_inline_save(address.removeprefix(prefix))
        finally:
            server.terminate()
    print("Verified inline annotation saves and reload using a temporary SQLite database")


def verify(run, base):
    url = base + "/guide/latest.html"
    report = {}

    def get(name):
        with urlopen(base + "/guide/" + quote(name), timeout=45) as response:
            return response.read()

    digest = hashlib.sha256((run / "latest_showcase.html").read_bytes()).hexdigest()
    for name in [
        "latest.html",
        "全期地图-20260813_152548-gdino-sam2版.html",
        "全期地图-20260813-0827-两期版.html",
    ]:
        assert hashlib.sha256(get(name)).hexdigest() == digest
    for name in ["v41-live.md", "v41-report.md", "v4-showcase.html", "qa.html", "v3-showcase.html", "compare-videos.html"]:
        assert get(name)
    report["sha256"] = digest
    report["history"] = verify_history_assets(run, get)
    obj = json.loads((run / "evaluation.json").read_text())["object_detection"]
    quality = json.loads((run / "quality.json").read_text())
    live_run = Path(json.loads((run / "replay.json").read_text())["source"])
    activity_path = live_run / "activity/events.json"
    expected_candidates = {}
    for stage, source in (("live", live_run), ("replay", run)):
        alerts = json.loads((source / "alerts.json").read_text())
        expected_candidates[stage] = len(alerts["tier2_confirmed"]) + len(alerts["rejected_or_pending"])
    with urlopen(base + "/api/v4/reviews", timeout=10) as response:
        assert response.headers.get_content_type() == "application/json"
        assert isinstance(json.load(response)["reviews"], list)
    report["review_api"] = True
    with Browser(GECKODRIVER) as b:
        b.send(b.session + "/window/rect", {"width": 1490, "height": 1060})
        b.open(url + "#areas")
        wait_for(lambda: b.in_page("document.body.classList.contains('regional')"), "place panel")
        report["storage"] = b.in_page("document.querySelector('#memory-storage')?.textContent.trim() || ''")

        def run_js(script):
            result = b.in_page("(()=>{try{" + script + "}catch(e){return {error:String(e)}}})()")
            if isinstance(result, dict) and result.get("error"):
                raise RuntimeError(result)
            return result

        report["places"] = b.in_page("document.querySelectorAll('#memory-list button').length")
        assert report["places"] == 17
        assert b.in_page("$('layer-districts').parentElement.textContent.includes('巡检地区划分（17）') && "
                         "$('legacy-region-label').textContent==='旧版 Hydra 区域代表点（9）'")
        report["objects_and_events"] = b.in_page("[periodObjects().length,periodEvents().length]")
        assert report["objects_and_events"] == report["history"]["counts"]["all"]
        b.screenshot(run / "memory-browser.png")
        assert b.in_page("mode==='objects' && $('layer-districts').checked && $('layer-objects').checked && $('layer-events').checked")
        assert b.in_page("$('history-tab').textContent==='前两期建图结果' && !$('object-tab') && !$('event-tab')")
        assert b.in_page("$('qa-tab').href.endsWith('/guide/qa.html')")
        layer_ids = ("layer-districts", "layer-objects", "layer-events")
        state_js = f"{json.dumps(layer_ids)}.map(id=>$(id).checked)"
        for state in range(8):
            expected = [bool(state & (1 << i)) for i in range(3)]
            for control, checked, want in zip(layer_ids, b.in_page(state_js), expected):
                if checked != want:
                    click_element(b, f"#{control}")
            assert b.in_page(state_js) == expected
        assert run_js("""
            const clickFor = record => {
                const p=projection2D(record.position);
                const box=canvas.getBoundingClientRect();
                const event=new MouseEvent('click',{
                    clientX:box.left+p[0]*box.width/900,clientY:box.top+p[1]*box.height/680,bubbles:true
                });
                const [x,y]=canvasPoint(event);
                if (x<=viewport.left || x>=viewport.right || y<=viewport.top || y>=viewport.bottom) return null;
                return !window.hitDistrictLabel([x,y]) && historyMarkerAt([x,y],14)?.record===record ? event : null;
            };
            overview();
            const group=activePool().find(o=>o.group_members?.length===3);
            if (!group) return false;
            const [xx,yy]=rotateWorld(group.position);
            flatView=fitView([xx-4,xx+4,yy-4,yy+4]);
            drawFlat();
            const label=historyLabels.find(h=>h.record===group);
            if(!label || !historyMembers(group).every(m=>!!clickFor(m))) return false;
            const rect=canvas.getBoundingClientRect();
            canvas.dispatchEvent(new MouseEvent('click',{bubbles:true,
                clientX:rect.left+label.x*rect.width/900, clientY:rect.top+(label.y+10)*rect.height/680}));
            if (currentObject?.id!==group.id || $('entity-history').querySelectorAll('.sign-group-details li').length!==3) return false;
            overview();
            const event=mapEvents.find(e=>clickFor(e));
            if (!event) return false;
            canvas.dispatchEvent(clickFor(event));
            return currentEvent?.id===event.id && $('layer-districts').checked;
        """)
        report["independent_layer_combinations"] = 8
        assets = b.in_page(
            "window.__PLACE_HISTORY__.flatMap(p=>p.history.flatMap(s=>s.objects.map(o=>o.url)))"
        )
        for asset in set(assets):
            req = Request(base + asset, headers={"Range": "bytes=0-7"})
            with urlopen(req, timeout=10) as response:
                assert response.headers.get_content_type().startswith("image/") and response.read(8), asset
        report["object_views"] = len(assets)
        report["change_places"] = run_js("""
            const ids=[];
            for(const b of document.querySelectorAll('#memory-list button')){
              const code=b.querySelector('b').textContent;
              document.querySelectorAll('#memory-list button')[Number(code)-1].click();
              if($('memory-answer').querySelector('.change')) ids.push(code);
            }
            return ids""")
        assert report["change_places"]==["02","05","10","12"]
        run_js("document.querySelectorAll('#memory-list button')[11].click();document.querySelector('#memory-answer button.memory-record:has(.change)').click();return true")
        wait_for(
            lambda: b.in_page("document.querySelector('#ev-modal.open #ev-modal-pair img')?.naturalWidth>0"),
            "change image",
        )
        report["event_images"] = b.in_page("document.querySelectorAll('#ev-modal-pair img').length")
        run_js("""$('ev-modal').classList.remove('open');$('period-select').value='20260827_151638';
            $('period-select').dispatchEvent(new Event('change'));return true""")
        assert b.in_page("$('memory-answer').textContent.includes('大巴') && $('memory-answer').querySelectorAll('h3').length===1")
        run_js("Array.from(document.querySelectorAll('#memory-answer details button.memory-record')).find(b=>b.textContent.includes('大巴')).click();return true")
        wait_for(
            lambda: b.in_page(
                "$('ev-modal-img').naturalWidth===1280 && $('ev-modal-img').src.startsWith('data:')"
            ),
            "boxed original",
            timeout=10,
        )
        report["rgb_size"] = b.in_page("[$('ev-modal-img').naturalWidth,$('ev-modal-img').naturalHeight]")
        run_js("""$('ev-modal').classList.remove('open');$('period-select').value='all';
        $('period-select').dispatchEvent(new Event('change'));$('v4-tab').click();return true""")
        if (run/'regression.json').is_file():
            report["paired_examples"] = b.in_page("document.querySelectorAll('#regression-list article').length")
            assert report["paired_examples"]==len(json.loads((run/'regression.json').read_text())['rows'])
            assert run_js("$('reg-query').value='345';$('reg-query').oninput();return document.querySelectorAll('#regression-list article:not([hidden])').length===1")
            run_js("$('reg-query').value='';$('reg-query').oninput();return true")


        total_tracks = obj["pred_tracks"]
        page_count = (total_tracks + TRACK_PAGE_SIZE - 1) // TRACK_PAGE_SIZE
        card_count = "document.querySelectorAll('#v4-grid .v4-card').length"

        def check_track_count(count):
            assert f"{count} / {total_tracks}" in b.in_page("$('v4-count-label').textContent")
            assert b.in_page(card_count) == min(TRACK_PAGE_SIZE, count)

        assert b.in_page("$('v4-filter-quality').value") == "all"
        check_track_count(total_tracks)
        report["default_tracks"] = total_tracks
        run_js("$('v4-filter-quality').value='selected';$('v4-filter-quality').onchange();return true")
        check_track_count(quality["selected"])
        report["priority_tracks"] = quality["selected"]
        run_js("$('v4-filter-quality').value='all';$('v4-filter-quality').onchange();return true")
        check_track_count(total_tracks)
        report["change_cards"] = b.in_page("document.querySelectorAll('#v4-changes-box .v4-chg').length")
        assert report["change_cards"] == 4
        assert b.in_page("$('v4-jump').offsetWidth>0 && location.hash==='#v4'")
        run_js("$('v4-jump').click();return true")
        assert b.in_page("Math.abs($('v4-panel').getBoundingClientRect().top)<3")
        run_js("$('v4-track-title').scrollIntoView({block:'start'});return true")
        wait_for(
            lambda: b.in_page(
                "Array.from(document.querySelectorAll('#v4-grid img')).slice(0,10).filter(i=>i.naturalWidth>0).length===10"
            ),
            "first ten track crops",
        )
        zoom_selector = "#v4-grid .v4-card button.v4-track-zoom"
        map_track = b.in_page("window.selectedV4Track?.track_id ?? null")
        thumbnail_source = b.execute(
            "return document.querySelector(arguments[0]).querySelector('img').src;", zoom_selector
        )
        click_element(b, zoom_selector)
        wait_for(
            lambda: b.in_page(
                "document.querySelector('#v4-track-image-viewer[open] #v4-track-image-full')?.naturalWidth > 0"
            ),
            "enlarged track crop",
        )
        assert b.in_page("$('v4-track-image-full').src") == thumbnail_source
        assert b.execute(
            "const thumbnail = document.querySelector(arguments[0]).querySelector('img');"
            "const enlarged = document.getElementById('v4-track-image-full');"
            "return enlarged.clientWidth > thumbnail.clientWidth && enlarged.clientHeight > thumbnail.clientHeight;",
            zoom_selector,
        )
        assert b.execute(
            "const card = document.querySelector(arguments[0]).closest('.v4-card');"
            "return document.getElementById('v4-track-image-original').href === card.querySelector('.v4r-link').href;",
            zoom_selector,
        )
        assert b.in_page("window.selectedV4Track?.track_id ?? null") == map_track
        click_element(b, "#v4-track-image-close")
        assert b.in_page("!$('v4-track-image-viewer').open")
        report["inline_track_labels"] = b.in_page(
            f"Array.from(document.querySelector({json.dumps(INLINE_REVIEW)}).querySelectorAll('.v4r-inline-choices button'),"
            "button=>[button.dataset.reviewStatus ?? button.dataset.reviewIssue,button.textContent])"
        )
        assert report["inline_track_labels"] == TRACK_CHOICES
        report["inline_track_error_types"] = [code for code, _ in TRACK_CHOICES[2:]]
        assert b.in_page(
            f"Array.from(document.querySelector({json.dumps(INLINE_REVIEW)}).querySelectorAll("
            "'button[data-review-issue],button[data-review-status=correct],button[data-review-status=uncertain],"
            "button[data-review-note],textarea[name=note],button[data-review-detail],a.v4r-link')).every(control=>"
            "control.getBoundingClientRect().height>0 && getComputedStyle(control).visibility==='visible')"
        )
        b.screenshot(run / "tracks-browser.png")
        report["candidate_images"] = b.in_page(
            "Array.from(document.querySelectorAll('#v4-changes-box button')).filter(b=>b.textContent.includes('对比图')).length"
        )
        wait_for(
            lambda: b.in_page("document.querySelector('#v4-review-list [role=status]')?.textContent.includes('已标注')"),
            "saved annotation status",
        )

        def check_editor(selector):
            run_js(f"document.querySelector({json.dumps(selector)}).click();return true")
            assert b.in_page("!!document.querySelector('#v4-review-editor[open] select[name=status]')")
            wait_for(
                lambda: b.in_page("document.querySelector('#v4-review-editor[open] img')?.naturalWidth>0"),
                f"annotation evidence for {selector}",
            )
            run_js("document.querySelector('#v4-review-editor .v4r-dialog-actions button').click();return true")
            assert b.in_page("!$('v4-review-editor').open")

        check_editor(INLINE_REVIEW + " [data-review-detail]")
        visible_ids = []
        report.update(
            track_review_page_size=TRACK_PAGE_SIZE,
            track_review_pages=page_count,
            track_crops=0,
            track_zoom_buttons=0,
            inline_track_reviews=0,
        )
        for page in range(1, page_count + 1):
            if page > 1:
                click_element(b, TRACK_NAV + ' [data-track-page="next"]')
            expected_page = f"第 {page} / {page_count} 页"
            wait_for(
                lambda expected_page=expected_page: b.execute(
                    "return document.querySelector(arguments[0]).textContent.trim();",
                    TRACK_NAV + " [data-track-page-current]",
                ) == expected_page,
                expected_page,
            )
            tracks = b.execute("""
                return Array.from(document.querySelectorAll('#v4-grid .v4-card'), card => {
                  const review = card.querySelector('.v4r-inline-review');
                  const zoom = card.querySelector('.v4-track-zoom');
                  return {
                    id: review?.dataset.reviewId ?? null,
                    crop: !!card.querySelector('img'),
                    zoom: !!zoom?.querySelector('img') && zoom.textContent.includes('放大查看'),
                    form: !!review?.querySelector('button[data-review-issue=wrong_class]')
                      && !!review.querySelector('button[data-review-status=correct]')
                      && !!review.querySelector('button[data-review-status=uncertain]')
                      && !!review.querySelector('button[data-review-note]')
                      && !!review.querySelector('textarea[name=note]'),
                  };
                });
            """)
            assert len(tracks) == min(TRACK_PAGE_SIZE, total_tracks - len(visible_ids))
            visible_ids.extend(track["id"] for track in tracks)
            report["track_crops"] += sum(track["crop"] for track in tracks)
            report["track_zoom_buttons"] += sum(track["zoom"] for track in tracks)
            report["inline_track_reviews"] += sum(track["form"] for track in tracks)
        assert visible_ids == b.in_page(
            "[...window.__V4_DATA__.tracks].sort((a,b)=>a.track_id-b.track_id)"
            ".map(track=>window.__V4_DATA__.review.track_scope+':'+track.track_id)"
        )
        assert report["track_crops"] == total_tracks
        assert report["track_zoom_buttons"] == total_tracks
        assert report["inline_track_reviews"] == total_tracks
        assert b.execute(
            "return document.querySelector(arguments[0]).disabled;",
            TRACK_NAV + ' [data-track-page="next"]',
        )
        check_editor("#v4-changes-box .v4-chg .v4r-action button")
        run_js("document.querySelector('#v4-review-change summary').click();return true")
        assert b.in_page("$('v4-review-change').open")
        count_candidates = "document.querySelectorAll('#v4-review-change .v4r-entry').length"
        assert b.in_page(count_candidates) == sum(expected_candidates.values())
        report["review_candidates"] = {}
        for stage, expected in expected_candidates.items():
            run_js(
                "const stage = document.querySelector('#v4-review-change [name=category]');"
                f"stage.value={json.dumps(stage)};stage.dispatchEvent(new Event('change'));return true"
            )
            report["review_candidates"][stage] = b.in_page(count_candidates)
            assert report["review_candidates"][stage] == expected
            check_editor("#v4-review-change .v4r-entry .v4r-action button")

        run_js("document.querySelector('#v4-review-event summary').click();return true")
        assert b.in_page("$('v4-review-event').open")
        report["review_events"] = b.in_page("document.querySelectorAll('#v4-review-event .v4r-entry').length")
        assert b.in_page("document.querySelectorAll('#v4-review-event [data-event-source=history]').length") == 63
        check_editor("#v4-review-event [data-event-source=history] .v4r-action button")
        if b.in_page("window.__V4_DATA__.review.activity?.historical_run==='full-0827-v4'"):
            activity_path=HERE/'runs/full-0827-v4/activity/events.json'
        if activity_path.is_file():
            activity = json.loads(activity_path.read_text(encoding="utf-8"))
            report["v4_activity"] = b.in_page("window.__V4_DATA__.review.activity")
            assert report["v4_activity"]["events"] == len(activity["events"])
            assert report["review_events"] == 63 + sum(
                report["v4_activity"][key] for key in ("events", "candidates")
            )
            for category, count_key in (("v4_events", "events"), ("v4_candidates", "candidates")):
                run_js(
                    "const source = document.querySelector('#v4-review-event [name=category]');"
                    f"source.value={json.dumps(category)};source.dispatchEvent(new Event('change'));return true"
                )
                expected = report["v4_activity"][count_key]
                assert b.in_page("document.querySelectorAll('#v4-review-event [data-event-source=v4]').length") == expected
                if expected:
                    check_editor("#v4-review-event [data-event-source=v4] .v4r-action button")
            mask_links = b.in_page(
                "window.__V4_DATA__.review.events.filter(x=>x.source==='v4').flatMap(x=>x.evidence)"
                ".filter(x=>/^(人物|车辆|运动)掩码 /.test(x.label||'')).map(x=>x.url)"
            )
            overlay_links = b.in_page(
                "window.__V4_DATA__.review.events.filter(x=>x.source==='v4').flatMap(x=>x.evidence)"
                ".filter(x=>x.label?.startsWith('掩码叠图')).map(x=>x.url)"
            )
            if report["v4_activity"]["masks"]:
                assert mask_links and overlay_links
                assert get(Path(mask_links[0]).name).startswith(b"\x89PNG\r\n\x1a\n")
                assert get(Path(overlay_links[0]).name).startswith(b"\xff\xd8")
        else:
            assert report["review_events"] == 63
        run_js(
            "const period = document.querySelector('#v4-review-event [name=category]');"
            "period.value='20260827_151638';period.dispatchEvent(new Event('change'));return true"
        )
        report["review_events_latest_period"] = b.in_page(
            "document.querySelectorAll('#v4-review-event .v4r-entry').length"
        )
        assert report["review_events_latest_period"] == 22
        run_js(
            "$('v4-filter-match').value='hit';$('v4-filter-match').onchange();document.querySelector('#v4-grid .v4-card').click(); return true"
        )
        check_track_count(obj["matched_pairs"])
        report["track_matches"] = obj["matched_pairs"]
        assert b.in_page("$('layer-v4').checked && !!window.selectedV4Track")
        run_js("$('history-tab').click();return true")
        assert b.in_page(
            "mode==='objects' && $('v4-panel').classList.contains('hidden') && $('layer-districts').checked"
        )
        b.open(url + "?tab=legacy#events")
        assert b.in_page("$('history-tab').classList.contains('active') && $('layer-events').checked")
        if (run / "groups.json").is_file():
            layouts = json.loads((run / "groups.json").read_text())
            physical = [g for g in layouts if g.get("layout") and g["class_name"] in ("traffic_cone","temporary_sign")]
            if physical:
                assert sum(g.get("subtype") == "parking_a_frame" and len(g["member_track_ids"]) == 3 for g in physical)>=2
                assert any(g["class_name"]=="traffic_cone" and len(g["member_track_ids"])==6 for g in physical)
            report["physical_groups"] = []
            for g in physical:
                gid = g["group_entity_id"]
                b.open(url + "?group=" + quote(gid,safe="") + "#v4")
                wait_for(lambda: b.in_page("window.selectedV4Track?.group?.group_entity_id===" + json.dumps(gid)), gid)
                expected = g["member_track_ids"]
                assert b.in_page("window.selectedV4Track.group.member_track_ids") == expected
                assert b.in_page("$('layer-group-boxes').checked")
                buttons = b.in_page("Array.from(document.querySelectorAll('.v4-group-detail button'), b=>b.textContent)")
                assert {b for b in buttons if b.startswith("成员")}=={f"成员 #{tid}" for tid in expected}
                if g["overview_frame"] is not None:
                    wait_for(lambda: b.in_page("$('source-image').naturalWidth>0"), "group reference")
                if g.get("subtype")=="parking_a_frame":
                    assert b.in_page("$('object-category').textContent.includes('本期观测 3 块')")
                    b.screenshot(run / (gid.split(":")[-1]+"-browser.png"))
                if len(expected)==6:
                    b.screenshot(run / "cone-browser.png")
                for tid in expected:
                    clicked = run_js("""
                        const t=window.__V4_DATA__.tracks.find(x=>x.track_id===%d);
                        const [x,y]=projection2D(t.position_m), box=canvas.getBoundingClientRect();
                        canvas.dispatchEvent(new MouseEvent('click',{bubbles:true,
                           clientX:box.left+x*box.width/900,clientY:box.top+y*box.height/680}));
                        return window.selectedV4Track?.track_id;
                    """ % tid)
                    assert clicked == tid,(gid,tid,clicked)
                    assert b.in_page("$('object-name').textContent.includes('#"+str(tid)+" ')")
                    click_element(b, "#entity-history button")
                    assert b.in_page("window.selectedV4Track?.group?.group_entity_id===" + json.dumps(gid))
                report["physical_groups"].append({"group":gid, "members":expected})
            if physical:
                click_element(b,"#layer-group-boxes")
                assert not b.in_page("$('layer-group-boxes').checked")
                click_element(b,"#layer-group-boxes")
                assert b.in_page("$('layer-group-boxes').checked")
            elif any(g["group_entity_id"]=="group:entrance-a-frame" for g in layouts):
                b.open(url + "?group=group%3Aentrance-a-frame#v4")
                wait_for(lambda: b.in_page("$('object-name').textContent.includes('入口 A 字停车标牌组')"), "entrance group")
                assert b.in_page("$('object-category').textContent.includes('本期观测 3 块')")
                assert b.in_page("window.__V4_DATA__.tracks.find(t=>t.track_id===72).is_group_overview")
                assert b.in_page("!window.__V4_DATA__.tracks.find(t=>t.track_id===72).matched_gt")
                report["entrance_group_buttons"] = b.in_page(
                    "Array.from(document.querySelectorAll('.v4-group-detail button'), b=>b.textContent)"
                )
                assert set(report["entrance_group_buttons"]) == {"成员 #50", "成员 #70", "成员 #61", "组框证据 #72"}
                click_element(b, ".v4-group-detail button:last-child")
                assert b.in_page("$('object-name').textContent.includes('#72') && $('source-badges').textContent.includes('组全景证据')")
                click_element(b, "#entity-history button")
                assert b.in_page("window.selectedV4Track?.group?.group_entity_id === 'group:entrance-a-frame'")
                wait_for(lambda: b.in_page("$('source-image').naturalWidth>0"), "group overview image")
                b.screenshot(run / "group-browser.png")
        reviewed_furniture = [t for t in json.loads((run / "tracks.json").read_text()) if t.get("furniture_reconstructed")]
        if reviewed_furniture:
            checked = {}
            for track in reviewed_furniture:
                tid = track["track_id"]
                review = track.get("furniture_auto") or track["furniture_review"]
                b.open(url + f"?track={tid}#v4")
                wait_for(lambda: b.in_page(f"window.selectedV4Track?.track_id==={tid}"), "verified furniture link")
                wait_for(lambda: b.in_page("$('source-image').naturalWidth>0"), "reviewed foreground evidence")
                assert b.in_page(f"$('object-name').textContent.includes({json.dumps(review['name'])})")
                if track.get("furniture_auto"):
                    assert b.in_page("$('source-caption').textContent.includes('自动前景掩码')")
                    assert b.in_page("!$('source-badges').textContent.includes('已复核实例')")
                else:
                    assert b.in_page("$('source-badges').textContent.includes('已复核实例')")
                    assert b.in_page("$('source-caption').textContent.includes('复核前景掩码')")
                checked[track["instance_type"]] = {"track_id": tid, "frame": track["best_frame"]}
                b.screenshot(run / f"furniture-{track['instance_type']}-browser.png")
            assert set(checked) == {"chair", "table"} and len(reviewed_furniture) == 2
            assert b.in_page("""window.__V4_DATA__.tracks.filter(t=>t.class_name==='furniture'
                               && Math.hypot(t.position_m[0]-1.3587,t.position_m[1]+2.2099)<=1).length===2""")
            report["reviewed_furniture"] = checked
        if (run/"regression.json").is_file():
            b.open(url+"?old=345#regression")
            wait_for(lambda: b.in_page("!!document.querySelector('#regression[open]')"), "old example link")
            assert b.in_page("mode==='v4' && $('reg-query').value==='345' && $('reg-count').textContent==='1 项'")
            wait_for(lambda: b.in_page("document.querySelector('#regression-list [data-old=\"345\"] img')?.naturalWidth>0"), "old image")
            report["direct_old_link"]=True
            b.screenshot(run/"regression-browser.png")
        if views := report["history"].get("grate_views"):
            verify_history_selection(b, run, url, views)
        if (run / "ground-feedback.json").is_file():
            proof = json.loads((run / "ground-feedback.json").read_bytes())["current"]
            old, owner = proof["source_part"], proof["primary"]
            b.open(url + f"?session_id=20260827_151638&track={old}#v4")
            wait_for(lambda: b.in_page(f"""window.selectedV4Track?.track_id==={owner} &&
                window.selectedV4Track.best_frame==={proof['best_frame']} &&
                window.selectedV4Track.part_track_ids.includes({old}) &&
                !window.__V4_DATA__.tracks.some(t=>t.track_id==={old}) &&
                $('source-image').naturalWidth>0 && !$('v4-frame-context').open"""), "ground part deep link")
            assert b.in_page("($('v4-frame-context').open=true,true)")
            wait_for(lambda: b.in_page(f"""!$('v4-frame-body').hidden &&
                $('v4-frame-photo').querySelector('img')?.naturalWidth===1280 &&
                new URL($('v4-frame-original').href).searchParams.get('index')==='{proof["best_frame"]}'"""),
                "ground enclosure original")
            report["ground_alias"] = [old, owner, proof["best_frame"]]
            b.screenshot(run / "ground-browser.png")
        if sidebar_frames := verify_track_sidebar(b, run_js, url):
            report["sidebar_track_frames"] = sidebar_frames
        # A fully hidden cabinet may have no marker. Verify the tab-level
        # evidence from the saved report, independently of any current track.
        blocked = [a for a in alerts["tier2_confirmed"] if a["change_type"] == "occluded"]
        if blocked:
            b.open(url + "#v4")
            wait_for(lambda: b.execute("return location.href === arguments[0] && "
                                       "document.readyState === 'complete' && "
                                       "!!document.querySelector('#v4-occlusion')?.offsetWidth", url + "#v4"),
                     "occlusion evidence")
            click_element(b, "#v4-occlusion")
            wait_for(lambda: b.in_page(
                "$('ev-modal').classList.contains('open') && $('ev-modal-img').naturalWidth > 0"
            ), "historical and current cabinet evidence")
            evidence = b.in_page("window.__V4_DATA__.review.changes.find(r=>r.stage==='replay' && "
                                 "r.change_type==='occluded' && r.machine_status==='confirmed')")
            assert b.in_page("$('ev-modal-img').getAttribute('src')") == evidence["comparison"]
            if evidence["track_id"] is not None:
                assert b.in_page("window.selectedV4Track.track_id") == evidence["track_id"]
                assert b.in_page("!!document.querySelector('#source-badges .v4-occlusion')")
            report["occlusion_comparison"] = evidence["comparison"]
            b.screenshot(run / "occluded-browser.png")
    (run / "browser-verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="http://localhost:8766")
    from publish_latest_showcase import CURRENT_RUNS, V41_DIR

    default_run = next((p for p in CURRENT_RUNS if (p / "latest_showcase.html").is_file()), V41_DIR)
    p.add_argument("--run-dir", type=Path, default=default_run)
    p.add_argument("--test-annotation-save", action="store_true", help="Check saving only against a temporary local server and annotation database")
    args = p.parse_args()
    if args.test_annotation_save:
        verify_isolated_inline_save()
    else:
        verify(args.run_dir, args.base)
