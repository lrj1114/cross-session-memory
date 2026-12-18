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
from urllib.request import urlopen

from build_memory import DEFAULT_READ_DB
from verify_showcase import GECKODRIVER, GUIDE, HERE, Browser, wait_for


def exercise(base, out):
    page = base + "/guide/qa.html"
    with Browser(GECKODRIVER) as b:

        def js(expression):
            return b.in_page(expression)

        def click(selector):
            assert js(f"(document.querySelector({json.dumps(selector)}).click(),true)")

        def until(expr, purpose):
            wait_for(lambda: js(f"Boolean({expr})"), purpose, timeout=12)

        def question(prompt):
            assert js(f"($('question').value={json.dumps(prompt)},$('ask').requestSubmit(),true)")

        b.send(b.session + "/window/rect", {"width": 1490, "height": 1060})
        b.open(page)
        until("document.querySelectorAll('.group button').length===20", "catalog")
        assert js("document.querySelectorAll('#tools > span').length===11")
        b.screenshot(out / "qa-browser.png")
        js("(document.querySelectorAll('.group button')[5].click(),true)")
        until("document.querySelector('.answer')?.textContent.includes('E63')", "event")
        until("document.querySelector('.proof img')?.naturalWidth>0", "photo")
        b.screenshot(out / "answer-browser.png")
        click(".proof button")
        until("$('evidence').open && document.querySelector('#pictures img')?.naturalWidth>0", "original")
        click("#evidence .close")
        question("这件事关联了哪些物体？")
        until(
            "document.querySelector('.turn:nth-child(2) .answer')?.textContent.includes('O217')", "follow-up"
        )
        question("这个物体关联哪些事件？")
        until(
            "document.querySelector('.turn:nth-child(3) .answer')?.textContent.includes('E63')",
            "reverse lookup",
        )
        click(".actions .bad")
        js("($('category').value='time',$('correction').value='验证回复',$('feedback').requestSubmit(),true)")
        until("$('badge').innerText==='1'", "annotate")
        click("#errors")
        until("!!document.querySelector('.issue')", "error queue")
        click(".issue .primary")
        until("document.querySelector('.suggestion')?.textContent.includes('验证回复')", "replay")
        assert js("document.querySelectorAll('.answer').length===2")
        click("#errors")
        until("!$('queue').hidden", "return to queue")
        click(".issue button:last-child")
        until("$('badge').innerText==='0'", "resolve")
        b.open(page + "?place_id=place%3Amap_v1%3A012&session_id=20260827_151638")
        until("$('scope').innerText.includes('12') && $('scope').innerText.includes('08-27')", "scope")
        question("这里发生过什么？")
        until("document.querySelector('.answer')?.textContent.includes('E64')", "region")
        assert js("!document.querySelector('.answer').textContent.includes('E18')")
        assert not json.load(urlopen(base + "/api/qa/errors", timeout=5))["items"]


def verify(db, out):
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
                exercise(address.removeprefix("Static scene service: "), out)
            finally:
                server.terminate()
        with sqlite3.connect(log) as con:
            assert con.execute("select status from feedback order by seq").fetchall() == [
                ("error",),
                ("resolved",),
            ]
            assert con.execute("select count(*) from answers").fetchone()[0] == 5
        print(
            "Verified questions, original images, follow-ups, scoped lookup, feedback and replay in isolation"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_READ_DB)
    parser.add_argument("--out", type=Path, default=HERE / "runs/full-0827-v41-reviewed")
    args = parser.parse_args()
    verify(args.db, args.out)
