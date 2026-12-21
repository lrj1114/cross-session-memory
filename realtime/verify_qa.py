#!/usr/bin/env python3
"""Check the published question interface with an isolated local answer log."""

import argparse
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from select import select
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import urlopen

from build_memory import DEFAULT_READ_DB
from verify_showcase import GECKODRIVER, GUIDE, HERE, Browser, wait_for


def exercise(base, out, with_image=False):
    page = base + "/guide/qa.html"

    def get(path):
        with urlopen(base + "/api/qa/" + path, timeout=10) as response:
            return json.load(response)

    # Event numbers and region assignments change when the graph is rebuilt.
    graph = get("map")
    catalog = get("catalog")
    assert graph["snapshot"] == catalog["snapshot"]
    bus = next(o for o in graph["observations"] if o["class_name"] == "bus")
    change = next(
        e
        for e in graph["events"]
        if e["change_type"] == "appeared"
        and any(link["entity_id"] == bus["entity_id"] for link in e["links"])
    )
    entrance = next(p for p in graph["places"] if p["code"] == "P01")
    visits = [e for e in graph["events"] if e["place_id"] == entrance["id"]]
    selected = {e["id"] for e in visits if e["session_id"] == change["session_id"]}
    assert 0 < len(selected) < len(visits)

    with Browser(GECKODRIVER) as b:

        def js(expression, *args):
            return b.execute("const $ = id => document.getElementById(id); return " + expression, *args)

        def click(selector):
            b.execute("document.querySelector(arguments[0]).click()", selector)

        def until(expr, purpose, *args):
            wait_for(lambda: js(expr, *args), purpose, timeout=12)

        def question(prompt, collapse_during_request=False):
            expanded = b.execute(
                """
                document.getElementById('question').value = arguments[0];
                document.getElementById('ask').requestSubmit();
                const toggle = document.getElementById('resize-chat');
                const expanded = toggle.getAttribute('aria-expanded') === 'true';
                if (arguments[1]) toggle.click();
                return expanded;
            """,
                prompt,
                collapse_during_request,
            )
            assert expanded, "Submitting expands the conversation before the response"

        def attach(url):
            # Reuse a local citation as a real file through the upload control.
            b.execute(
                """
                const input = document.getElementById('upload');
                return fetch(arguments[0]).then(r => r.blob()).then(blob => {
                    const files = new DataTransfer();
                    files.items.add(new File([blob], 'evidence.' + blob.type.split('/')[1], {type: blob.type}));
                    input.files = files.files;
                    input.dispatchEvent(new Event('change', {bubbles: true}));
                });
            """,
                url,
            )
            until("!$('photo').hidden && $('photo').querySelector('img').naturalWidth > 0", "image preview")

        def answer(turn, code):
            until(
                "document.querySelectorAll('#thread .turn .answer')[arguments[0]]?.textContent"
                ".includes(arguments[1])",
                f"turn {turn} contains {code}",
                turn - 1,
                code,
            )

        def locate(record):
            click(f'.proof[data-id="{record["id"]}"] .locate')
            until(
                "document.querySelector('#records .record.active')?.dataset.id === arguments[0]",
                "highlight " + record["code"],
                record["id"],
            )
            until(
                """!$('location-note').hidden && $('location-note').textContent.includes(arguments[0]) &&
                Math.abs(parseFloat($('location-note').style.left) - $('scene').clientWidth / 2) < 1 &&
                Math.abs(parseFloat($('location-note').style.top) - $('scene').clientHeight / 2) < 1""",
                "center " + record["code"],
                record["code"],
            )
            assert record["time"] in js("document.querySelector('#records .record.active').textContent")

        def fit(expanded=False, map_focus=False):
            until(
                """document.documentElement.scrollHeight <= innerHeight + 1 &&
                document.documentElement.scrollWidth <= innerWidth + 1 &&
                $('resize-chat').getAttribute('aria-expanded') === String(arguments[0]) &&
                (!arguments[1] || $('resize-chat').title === '返回对话') &&
                (arguments[0] && !arguments[1] ? ['chat', 'scroll', 'ask'] : ['map', 'memory', 'scroll', 'ask']).every(id => {
                    const box = $(id).getBoundingClientRect();
                    return box.height > 0 && box.top >= 0 && box.bottom <= innerHeight + 1;
                })""",
                "expanded chat fits" if expanded else "map, records, dialogue and composer fit on screen",
                expanded,
                map_focus,
            )

        b.send(b.session + "/window/rect", {"width": 1366, "height": 860})
        b.open(page)
        label = f'.map-label[data-id="{entrance["id"]}"]'
        until("!!document.querySelector(arguments[0])?.style.transform", "entrance label", label)
        assert js("document.querySelectorAll('#legend button').length") == len(graph["sessions"])
        fit()
        b.screenshot(out / "qa-browser.png")

        # Verify the layout against the viewport, not Firefox's outer window size.
        chrome = js("[outerWidth-innerWidth, outerHeight-innerHeight]")
        for width, height in [(1024, 680), (530, 720), (1366, 768)]:
            b.send(b.session + "/window/rect", {"width": width + chrome[0], "height": height + chrome[1]})
            until("innerWidth === arguments[0] && innerHeight === arguments[1]", "viewport", width, height)
            until(
                "Math.abs($('scene').width - $('scene').clientWidth * devicePixelRatio) <= 1"
                " && document.querySelector('.map-label.active:not([hidden])') !== null",
                "resized scene",
            )
            fit()
            if width == 530:
                b.screenshot(out / "small-browser.png")
            initial_height = js("$('scroll').clientHeight")
            map_height = js("$('overview').clientHeight")
            click("#resize-chat")
            fit(expanded=True)
            assert js("$('scroll').clientHeight") >= 2 * initial_height
            assert js("$('overview').clientHeight") == map_height
            click("#resize-chat")
            fit()

        click("#flat")
        until("$('flat').getAttribute('aria-pressed') === 'true'", "top-down view")
        click("#spatial")
        until("$('spatial').getAttribute('aria-pressed') === 'true'", "2.5D view")
        click("#layers")
        until("!$('layer-menu').hidden && $('layer-menu').childElementCount > 0", "map layers")
        click("#layer-menu input")
        until("!document.querySelector('.map-label:not([hidden])')", "hide region labels")
        click("#layer-menu input")
        until("!document.querySelector(arguments[0]).hidden", "show region labels", label)
        click("#layers")
        original = js("document.querySelector(arguments[0]).style.transform", label)
        click("#zoom-in")
        until(
            "document.querySelector(arguments[0]).style.transform !== arguments[1]", "zoom", label, original
        )
        click("#reset")
        until(
            "document.querySelector(arguments[0]).style.transform === arguments[1]",
            "reset map",
            label,
            original,
        )
        click("#pick")
        click(label)
        until("!$('scope').hidden && $('scope').textContent.includes(arguments[0])", "pick", entrance["code"])
        click("#scope")
        click("#objects")
        until(
            """!!document.querySelector('#records .record[data-id^="seen:"]')""",
            "entrance observations",
        )
        click("#events")
        b.execute(
            """
            const date = document.getElementById('date');
            date.value = arguments[0];
            date.dispatchEvent(new Event('change', {bubbles: true}));
        """,
            change["date"],
        )
        assert (
            set(js("Array.from(document.querySelectorAll('#records .record'), n => n.dataset.id)"))
            == selected
        )
        click("#bring")
        until("!$('scope').hidden", "attach entrance")
        click("#scope")
        assert js("$('scope').hidden")

        click("#samples")
        until(
            "$('library').open && document.querySelectorAll('.group button').length === arguments[0]",
            "catalog",
            len(catalog["examples"]),
        )
        assert js("document.querySelectorAll('#tools > span').length===11")
        js(
            "Array.from(document.querySelectorAll('.group button'))"
            ".find(n => n.textContent.includes('大巴新增之前')).click()"
        )
        answer(1, change["code"])
        fit(expanded=True)
        assert js("$('scroll').clientHeight") >= 2 * initial_height
        assert js("document.querySelector('.answer').scrollHeight <= document.querySelector('.answer').clientHeight + 1")
        assert js("!$('library').open && document.querySelectorAll('.proof .locate').length >= 3")
        assert js(
            "document.querySelector('.proof').getBoundingClientRect().bottom <="
            "$('scroll').getBoundingClientRect().bottom + 1"
        )
        b.screenshot(out / "chat-expanded-browser.png")
        locate(change)
        fit(expanded=True, map_focus=True)
        assert js(
            "document.querySelector('.proof.active').getBoundingClientRect().bottom <= "
            "$('composer').getBoundingClientRect().top + 1"
        )
        b.screenshot(out / "answer-browser.png")
        click("#resize-chat")
        fit(expanded=True)
        reading_height = js("$('scroll').clientHeight")
        click(f'.proof[data-id="{change["id"]}"] .original')
        until("$('evidence').open && document.querySelector('#pictures img')?.naturalWidth>0", "original")
        image_url = js("Array.from(document.querySelectorAll('#pictures img')).at(-1).src")
        click("#evidence .close")
        fit(expanded=True)
        assert js("$('scroll').clientHeight") == reading_height

        attach(image_url)
        click("#photo")
        assert js("$('photo').hidden")

        question("这件事关联了哪些物体？")
        answer(2, bus["code"])
        locate(bus)
        question("这个物体关联哪些事件？")
        answer(3, change["code"])
        fit(expanded=True)
        click("#pick")
        fit(expanded=True, map_focus=True)
        click("#picking")
        fit(expanded=True)

        # An explicitly selected place should override the bus from turn 3.
        click("#reset")
        until("!document.querySelector(arguments[0]).hidden", "entrance label after evidence", label)
        click(label)
        click("#bring")
        until("!$('scope').hidden", "replace the previous subject with the entrance")
        question("这里发生过什么？")
        until("document.querySelectorAll('#thread .answer').length === 4", "new map target")
        ids = js("Array.from(document.querySelectorAll('.turn:last-child .proof'), n => n.dataset.id)")
        assert ids and set(ids) <= {e["id"] for e in visits}
        fit(expanded=True)
        click("#new")
        fit()
        click("#history")
        click("#recent button")
        until("document.querySelectorAll('.turn').length === 4", "restore parents from local history")
        fit(expanded=True)

        click(".actions .bad")
        js("($('category').value='time',$('correction').value='验证回复',$('feedback').requestSubmit(),true)")
        until("$('badge').innerText==='1'", "annotate")
        click("#errors")
        until("!!document.querySelector('.issue')", "error queue")
        click(".issue .primary")
        until("document.querySelector('.suggestion')?.textContent.includes('验证回复')", "replay")
        assert js("document.querySelectorAll('.answer').length===2")
        click("#errors")
        until("$('library').open && !$('queue').hidden", "return to queue")
        click(".issue button:last-child")
        until("Number($('badge').textContent) === 0", "resolve")
        assert not get("errors")["items"]

        b.send(b.session + "/window/rect", {"width": 1490, "height": 1060})
        b.open(page + "?" + urlencode({"place_id": entrance["id"], "session_id": change["session_id"]}))
        until(
            "!$('scope').hidden && $('scope').textContent.includes(arguments[0])", "scope", change["date"][5:]
        )
        question("这里发生过什么？", collapse_during_request=True)
        until("!!document.querySelector('.answer')", "scoped response")
        assert set(js("Array.from(document.querySelectorAll('.proof'), n => n.dataset.id)")) == selected
        fit()
        click("#resize-chat")
        fit(expanded=True)
        click("#new")
        until("!document.querySelector('#thread .turn') && !$('welcome').hidden", "new conversation")
        fit()
        if with_image:
            # The index may lack stored features. Allow time to encode the cited images once.
            attach(image_url)
            question("这件事关联了哪些物体？")
            wait_for(
                lambda: js("!!document.querySelector(arguments[0])", f'.proof[data-id="{change["id"]}"]'),
                "image search matches the source event",
                timeout=180,
            )
            locate(change)
            b.screenshot(out / "image-browser.png")


def verify(db, out, with_image=False):
    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as tmp:
        log = Path(tmp) / "qa.sqlite3"
        cmd = [
            sys.executable,
            str(HERE / "web/serve_temporal_scene.py"),
            "--static",
            "--port",
            "0",
            "--guide-root",
            str(GUIDE),
            "--qa-db",
            str(db),
            "--qa-log",
            str(log),
            "--v4-review-db",
            str(Path(tmp) / "reviews.sqlite3"),
        ]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as server:
            try:
                assert select([server.stdout], [], [], 10)[0], "server timed out"
                address = server.stdout.readline().strip()
                assert address.startswith("Static scene service: "), address
                exercise(address.removeprefix("Static scene service: "), out, with_image)
            finally:
                server.terminate()
        with sqlite3.connect(log) as con:
            assert con.execute("select status from feedback order by seq").fetchall() == [
                ("error",),
                ("resolved",),
            ]
            assert con.execute("select count(*) from answers").fetchone()[0] == 6 + int(with_image)
            if with_image:
                image_input, result = con.execute(
                    "SELECT input, result FROM answers WHERE json_type(input, '$.image_match') IS NOT NULL"
                ).fetchone()
                assert json.loads(image_input)["image_match"]["matches"]
                assert "data:image/" not in image_input + result
        print(
            "Verified map, date filter, layout, attachment preview, evidence, follow-ups, "
            "scoped lookup, feedback and replay in isolation"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_READ_DB)
    parser.add_argument("--out", type=Path, default=HERE / "runs/full-0827-v41-reviewed")
    parser.add_argument("--with-image", action="store_true", help="Also run an actual local CLIP image query")
    args = parser.parse_args()
    verify(args.db, args.out, args.with_image)
