"""Exercise the shared inventory, all event periods, and photographed answers in Firefox."""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from verify_showcase import GECKODRIVER, HERE, Browser, wait_for
from workspace_paths import CURRENT_PATROL


def exercise(base, out):
    with urlopen(base + "/api/qa/map", timeout=15) as response:
        graph = json.load(response)
    live = graph["current_objects"]
    ids = {row["entity_id"] for row in live}
    assert len(ids) == len(live)
    groups = graph.get("current_parking", [])
    assert all(g["entity_kind"] == "group" and g["entity_id"] not in ids
               and g["session_id"] == graph["sessions"][-1]["session_id"] for g in groups)
    shown = len(ids) + len(groups)
    inventory = Counter(row["class_name"] for row in live)
    by_session = Counter(event["session_id"] for event in graph["events"])
    assert len({e["id"] for e in graph["events"]}) == len(graph["events"])
    report = {
        "snapshot": graph["snapshot"],
        "current": len(ids),
        "parking": len(groups),
        "inventory": inventory,
        "events_by_session": by_session,
        "events": len(graph["events"]),
        "answers": {},
    }
    with Browser(GECKODRIVER) as browser:

        def js(expr, *args):
            return browser.execute(
                "const el=id=>document.getElementById(id), all=s=>Array.from(document.querySelectorAll(s));return "
                + expr,
                *args,
            )

        browser.send(browser.session + "/window/rect", {"width": 1600, "height": 1024})
        browser.open(base + "/guide/qa.html")
        wait_for(lambda: js("!!document.querySelector('#prompts button')"), "catalog")
        assert js("el('event-session').options.length") == len(graph["sessions"]) + 2
        for session in graph["sessions"]:
            sid = session["session_id"]
            js(
                "(el('event-session').value=arguments[0],el('event-session').onchange())",
                sid,
            )
            expected = {r["id"] for r in graph["events"] if r["session_id"] == sid}
            assert (
                set(js("all('#records button.record').map(b=>b.dataset.id)"))
                == expected
            )
            assert int(js("el('objects').querySelector('span').textContent")) == shown
            if session["seq_no"] == 8:
                browser.screenshot(out / "events.png")
        js("(el('event-session').value='',el('event-session').onchange())")
        assert set(js("all('#records button.record').map(b=>b.dataset.id)")) == {o["id"] for o in live + groups}
        for kind, question in [
            ("bench", "这个地图一共有几个长椅？"),
            ("traffic_cone", "当前园区有多少个交通锥？"),
        ]:
            js(
                "(el('new').click(),el('question').value=arguments[0],el('ask').requestSubmit())",
                question,
            )
            wait_for(lambda: js("!!document.querySelector('.turn .util')"), "answer")
            answer = js("document.querySelector('.answer').innerText")
            assert str(inventory[kind]) in answer, answer
            refs = js("all('.proof .locate b').map(el=>el.textContent)")
            wanted = {r["code"] for r in live if r["class_name"] == kind}
            assert len(refs) == min(32, len(wanted)) and set(refs) <= wanted
            assert js("all('.proof img').length") == len(refs)
            if kind == "bench":
                wait_for(
                    lambda: js("all('.proof img').every(i=>i.naturalWidth>0)"),
                    "bench photos",
                )
                browser.screenshot(out / "benches.png")
            js("document.querySelector('.proof .locate').click()")
            assert js("el('summary').textContent.includes(arguments[0])", refs[0])
            report["answers"][question] = {"answer": answer, "codes": refs}
    (out / "map-check.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(report)


def verify(db, out):
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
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
            tmp + "/qa.sqlite3",
            "--v4-review-db",
            tmp + "/reviews.sqlite3",
        ]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as server:
            try:
                base = server.stdout.readline().strip().split()[-1]
                exercise(base, out)
            finally:
                server.terminate()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, default=CURRENT_PATROL / "memory.sqlite3")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    verify(args.db, args.out)
