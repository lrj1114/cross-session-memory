#!/usr/bin/env python3
"""Check the deployed page, exact asset links, old aliases and interactive evidence with Firefox."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from select import select
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import Request, urlopen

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
            "--guide-root", str(GUIDE), "--port", "0", "--v4-review-db", str(Path(tmp) / "reviews.sqlite3"),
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
    for name in ["v4-live.md", "v4-report.md", "v3-showcase.html", "compare-videos.html"]:
        assert get(name)
    report["sha256"] = digest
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
        b.open(url + "#memory")
        wait_for(lambda: b.in_page("document.body.classList.contains('memory')"), "place panel")
        report["storage"] = b.in_page("document.querySelector('#memory-storage')?.textContent.trim() || ''")

        def run_js(script):
            result = b.in_page("(()=>{try{" + script + "}catch(e){return {error:String(e)}}})()")
            if isinstance(result, dict) and result.get("error"):
                raise RuntimeError(result)
            return result

        report["places"] = b.in_page("document.querySelectorAll('#memory-list button').length")
        assert report["places"] == 17
        report["objects_and_events"] = b.in_page("[periodObjects().length,periodEvents().length]")
        assert report["objects_and_events"] == [245, 67]
        b.screenshot(run / "memory-browser.png")
        for phrase, expected in [
            ("这里有什么物体", "立柱"),
            ("这里发生过什么", "等待"),
            ("这里有啥物体和发生过事件", "垃圾桶"),
            ("8月27日区域12有大巴吗", "大巴"),
            ("哪里换车了", "汽车本期发生更换"),
            ("哪里新增了大巴", "此前空出的位置看到大巴"),
        ]:
            run_js(f"$('memory-query').value='{phrase}';$('memory-search').requestSubmit();return true")
            assert expected in b.in_page("$('memory-answer').innerText"), phrase
        run_js("""$('memory-period').value='20260827_151638';
        document.querySelector('[data-example=""]').click();return true""")
        assert b.in_page(
            "$('memory-period').value==='all' && $('memory-list').querySelectorAll('button').length===17"
        )
        assets = b.in_page(
            "window.__PLACE_HISTORY__.flatMap(p=>p.history.flatMap(s=>s.objects.map(o=>o.url)))"
        )
        for asset in assets:
            assert (GUIDE / Path(asset).name).is_file()
        report["object_views"] = len(assets)
        run_js("""document.querySelector('[data-example="哪里有变化"]').click();return true""")
        report["change_places"] = b.in_page(
            "Array.from(document.querySelectorAll('#memory-list button b'),v=>v.textContent)"
        )
        assert report["change_places"] == ["02", "05", "10", "12"]
        run_js(
            "document.querySelector('#memory-list button:last-child').click();document.querySelector('#memory-answer button.memory-record:has(.change)').click();return true"
        )
        wait_for(
            lambda: b.in_page("document.querySelector('#ev-modal.open #ev-modal-pair img')?.naturalWidth>0"),
            "change image",
        )
        report["event_images"] = b.in_page("document.querySelectorAll('#ev-modal-pair img').length")
        run_js("""$('ev-modal').classList.remove('open');document.querySelector('[data-example=""]').click();
        $('memory-period').value='20260827_151638';$('memory-period').onchange();
        $('memory-query').value='大巴';$('memory-search').requestSubmit();return true""")
        assert "大巴" in b.in_page("$('memory-answer').textContent")
        run_js("document.querySelector('#memory-answer details button.memory-record').click();return true")
        wait_for(
            lambda: b.in_page(
                "$('ev-modal-img').naturalWidth===1280 && $('ev-modal-img').src.startsWith('data:')"
            ),
            "boxed original",
            timeout=10,
        )
        report["rgb_size"] = b.in_page("[$('ev-modal-img').naturalWidth,$('ev-modal-img').naturalHeight]")
        run_js("""$('ev-modal').classList.remove('open');$('v4-tab').click();return true""")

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
        run_js("$('event-tab').click();$('object-tab').click();return true")
        assert b.in_page(
            "mode==='objects' && $('v4-panel').classList.contains('hidden') && !document.body.classList.contains('memory')"
        )
    (run / "browser-verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="http://localhost:8766")
    p.add_argument("--run-dir", type=Path, default=HERE / "runs/full-0827-v4-reviewed")
    p.add_argument("--test-annotation-save", action="store_true", help="Check saving only against a temporary local server and annotation database")
    args = p.parse_args()
    if args.test_annotation_save:
        verify_isolated_inline_save()
    else:
        verify(args.run_dir, args.base)
