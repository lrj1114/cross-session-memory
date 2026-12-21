"""Check inline object and event photos with Firefox and a disposable answer log."""

import argparse
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from select import select
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from verify_showcase import GECKODRIVER, HERE, Browser, wait_for


def exercise(browser, base, log, out):
    with urlopen(base + "/api/qa/catalog", timeout=10) as response:
        examples = json.load(response)["examples"]

    def js(expr, *args):
        return browser.execute(
            "const one=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)];return "
            + expr,
            *args,
        )

    def click(selector):
        js("one(arguments[0]).click()", selector)

    def ask(index):
        click("#new")
        js(
            "(one('#question').value=arguments[0],one('#ask').requestSubmit())",
            examples[index - 1]["question"],
        )
        wait_for(lambda: js("!!one('.turn .util')"), "answer")
        with sqlite3.connect(log) as con:
            row = con.execute(
                "SELECT id, result FROM answers ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
        citations = json.loads(row[1])["citations"]
        expected = []
        for i, item in enumerate(citations):
            attrs = item.get("attributes", {})
            frames = attrs.get("evidence_frames") or []
            refs = item.get("evidence_refs")
            if refs:
                selected = 0
                if len(frames) == len(refs) and attrs.get("frame") in frames:
                    selected = frames.index(attrs["frame"])
                expected.append(
                    f"/api/qa/evidence?id={row[0]}&citation={i}&frame={selected}"
                )
        assert expected and not js("one('#evidence').open")
        assert js("all('.proof .locate b').map(n=>n.textContent)") == [
            x["code"] for x in citations
        ]
        assert js("all('.proof img').map(n=>n.getAttribute('src'))") == expected
        wait_for(
            lambda: js(
                "all('.proof img').every(i=>i.naturalWidth>0 && i.clientHeight>0)"
            ),
            "photos",
        )
        if out:
            browser.screenshot(out / f"q{index}.png")
        return row

    browser.send(browser.session + "/window/rect", {"width": 1366, "height": 860})
    browser.open(base + "/guide/qa.html")
    wait_for(lambda: js("!!one('#prompts button')"), "catalog")
    ident, saved = ask(12)
    assert js("!!one('.proof-frame i')")
    browser.send(browser.session + "/window/rect", {"width": 530, "height": 800})
    wait_for(lambda: js("innerWidth<=530"), "narrow window")
    assert js(
        "one('#scroll').scrollWidth <= one('#scroll').clientWidth && document.body.scrollWidth <= innerWidth"
    )
    if out:
        browser.screenshot(out / "narrow.png")

    # Replay a pre-rebuild answer with both an absent reference and a missing file.
    click("#new")
    data = json.loads(saved)
    data["citations"][0]["evidence_refs"] = []
    # A fresh citation index keeps Firefox from reusing the live answer's cached image.
    data["citations"].append(dict(data["citations"][0], evidence_refs=["missing.jpg"]))
    with sqlite3.connect(log) as con:
        con.execute(
            "UPDATE answers SET snapshot='older', result=? WHERE id=?",
            (json.dumps(data), ident),
        )
    click("#history")
    click("#recent button")
    wait_for(lambda: js("!!one('.proof:last-child')"), "saved citations")
    js("one('.proof:last-child').scrollIntoView({block:'nearest'})")
    wait_for(lambda: js("!!one('.proof .unavailable')"), "missing file")
    assert js("one('.proof').textContent.includes('暂无证据图')")
    assert js("all('.proof').length") == len(data["citations"])
    wait_for(lambda: js("one('.proof img')?.naturalWidth>0"), "old answer")

    browser.send(browser.session + "/window/rect", {"width": 1366, "height": 860})
    ask(13)
    multi = ".proof:has(.proof-step)"
    src = js("one(arguments[0]).src", multi + " img")
    click(multi + " .proof-step:last-child")
    wait_for(
        lambda: js("one(arguments[0]).naturalWidth>0", multi + " img"), "next frame"
    )
    selected = js("one(arguments[0]).src", multi + " img")
    assert selected != src
    click(multi + " .original")
    wait_for(
        lambda: js("one('#pictures .selected img')?.naturalWidth>0"), "modal photo"
    )
    assert js("one('#pictures .selected a').href") == selected


def verify(db, out):
    if out:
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
            str(HERE / "web"),
            "--qa-db",
            str(db),
            "--qa-log",
            str(log),
            "--v4-review-db",
            str(Path(tmp) / "reviews.sqlite3"),
        ]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as server:
            try:
                assert select([server.stdout], [], [], 15)[0], "server timed out"
                line = server.stdout.readline().strip()
                assert line.startswith("Static scene service: http://127.0.0.1:"), line
                with Browser(GECKODRIVER) as browser:
                    exercise(browser, line.split()[-1], log, out)
            finally:
                server.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db", type=Path, default=HERE / "runs/patrol-current/memory.sqlite3"
    )
    parser.add_argument("--out", type=Path, help="Optional screenshot directory")
    args = parser.parse_args()
    verify(args.db, args.out)
    print(
        "Verified inline photos, frame switching, original links, narrow layout and history in Firefox"
    )
