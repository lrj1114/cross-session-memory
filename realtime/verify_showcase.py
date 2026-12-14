#!/usr/bin/env python3
"""Check the deployed page, exact asset links, old aliases and interactive evidence with Firefox."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from workspace_paths import CROSS_SESSION, HERE, PROJECT

GUIDE = PROJECT / "daaam-runtime/multi-session-20261031/technical-guide"
sys.path.insert(0, str(CROSS_SESSION / "legacy-layout-viewer"))
from verify_published import GECKODRIVER, Browser, wait_for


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
        assert b.in_page(
            "document.querySelectorAll('#v4-grid .v4-card').length===window.__V4_DATA__.quality.selected"
        )
        run_js("$('v4-filter-quality').value='all';$('v4-filter-quality').onchange();return true")
        assert b.in_page("document.querySelectorAll('#v4-grid .v4-card').length") == obj["pred_tracks"]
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
        report["track_crops"] = b.in_page("document.querySelectorAll('#v4-grid img').length")
        assert report["track_crops"] == obj["pred_tracks"]
        b.screenshot(run / "tracks-browser.png")
        report["candidate_images"] = b.in_page(
            "Array.from(document.querySelectorAll('#v4-changes-box button')).filter(b=>b.textContent.includes('对比图')).length"
        )
        run_js(
            "$('v4-filter-match').value='hit';$('v4-filter-match').onchange();document.querySelector('#v4-grid .v4-card').click(); return true"
        )
        report["track_matches"] = b.in_page("document.querySelectorAll('#v4-grid .v4-card').length")
        assert report["track_matches"] == obj["matched_pairs"]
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
    args = p.parse_args()
    verify(args.run_dir, args.base)
