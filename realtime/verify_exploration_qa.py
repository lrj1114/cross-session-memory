"""Check the QA map, area citations and evidence via an isolated, temporary loopback service."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from select import select
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from sync_exploration import DEFAULT_RUNS
from workspace_paths import HERE

QUESTION = "有哪些新区域，哪一期发现或复访？"


def exercise(base, db, browser_dir):
    def api(path, question=None):
        payload = json.dumps({"question": question}).encode() if question else None
        request = Request(base + "/api/qa/" + path, data=payload, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=30) as response:
            return json.load(response)

    graph = api("map")
    reply = api("ask", QUESTION)
    snapshot = sha256(db.read_bytes()).hexdigest()
    if not graph["snapshot"] == reply["snapshot"] == snapshot:
        raise ValueError("QA map and answer use different snapshots")
    areas = {e["id"]: e for e in graph["events"] if e["class_name"] == "new_area"}
    if reply["intent"] != "new_area" or areas.keys() != {c["id"] for c in reply["citations"]}:
        raise ValueError("New area citations differ from the QA map")
    evidence = []
    for idx, citation in enumerate(reply["citations"]):
        event = areas[citation["id"]]
        if any(event[k] != citation[k] for k in ("session_id", "code", "x", "y")):
            raise ValueError("Map and citation disagree")
        for frame in range(len(citation["evidence_refs"])):
            query = urlencode({"id": reply["id"], "citation": idx, "frame": frame})
            with urlopen(base + "/api/qa/evidence?" + query, timeout=10) as response:
                if not response.headers.get_content_type().startswith("image/"):
                    raise ValueError("Evidence is not an image")
                evidence.append(sha256(response.read()).hexdigest())
    routes = api("ask", "各期有没有没去过的区域？")
    if routes["intent"] != "route_coverage" or routes["status"] != "ok":
        raise ValueError("No coverage response")
    result = {
        "snapshot": snapshot,
        "sessions": len(graph["sessions"]),
        "routes": sum(bool(s["route"]) for s in graph["sessions"]),
        "answer": reply["answer"],
        "coverage": routes["answer"],
        "evidence_sha256": evidence,
    }
    if browser_dir:
        from verify_showcase import GECKODRIVER, Browser, wait_for

        browser_dir.mkdir(parents=True, exist_ok=False)
        with Browser(GECKODRIVER) as browser:
            browser.send(browser.session + "/window/rect", {"width": 1440, "height": 960})
            browser.open(base + "/guide/qa.html")
            wait_for(
                lambda: (
                    browser.execute("return document.querySelectorAll('#legend button').length")
                    == len(graph["sessions"])
                ),
                "all patrols in route legend",
                timeout=20,
            )
            for expected in (1, len(graph["sessions"])):
                visible = browser.execute(
                    """document.querySelector('#legend button').dispatchEvent(new MouseEvent('click', {shiftKey:true}));
                       return document.querySelectorAll('#legend button[aria-pressed=true]').length"""
                )
                if visible != expected:
                    raise ValueError("Route isolation or restoration failed")
            browser.execute(
                """document.getElementById('question').value = arguments[0];
                               document.getElementById('ask').requestSubmit()""",
                QUESTION,
            )
            wait_for(
                lambda: (
                    browser.execute("return document.querySelector('#thread .answer')?.textContent")
                    == reply["answer"]
                ),
                "matching browser answer",
                timeout=20,
            )
            browser.screenshot(browser_dir / "answer.png")
            for event in areas.values():
                browser.execute(
                    "document.querySelector(arguments[0]).click()", f'.proof[data-id="{event["id"]}"] .original'
                )
                wait_for(
                    lambda event=event: browser.execute(
                        """return document.querySelector('#records .active')?.dataset.id === arguments[0]
                       && document.querySelector('#pictures img')?.naturalWidth > 0""",
                        event["id"],
                    ),
                    "active event and original image",
                    timeout=15,
                )
                browser.execute("document.getElementById('evidence').close()")
                browser.screenshot(browser_dir / f"map-{event['code']}.png")
            result["browser"] = "Firefox"
        (browser_dir / "check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def verify(db: Path, browser_dir: Path | None):
    with TemporaryDirectory() as tmp:
        cmd = [
            sys.executable,
            str(HERE / "web/serve_temporal_scene.py"),
            "--static",
            "--port",
            "0",
            "--qa-db",
            str(db),
            "--qa-log",
            str(Path(tmp) / "log.sqlite3"),
            "--v4-review-db",
            str(Path(tmp) / "review.sqlite3"),
        ]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as server:
            try:
                if not select([server.stdout], [], [], 20)[0]:
                    raise TimeoutError("QA service startup timed out")
                line = server.stdout.readline().strip()
                if not line.startswith("Static scene service: http://127.0.0.1:"):
                    raise RuntimeError(f"QA service failed to start {line}")
                return exercise(line.split()[-1], db, browser_dir)
            finally:
                server.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_RUNS / "memory.sqlite3")
    parser.add_argument(
        "--browser-dir", type=Path, help="Also check Firefox and save screenshots to this new directory"
    )
    args = parser.parse_args()
    print(json.dumps(verify(args.db, args.browser_dir), ensure_ascii=False, indent=2))
