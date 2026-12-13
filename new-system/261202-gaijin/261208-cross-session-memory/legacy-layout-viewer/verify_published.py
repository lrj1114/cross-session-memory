#!/usr/bin/env python3
"""Exercise the published period views and source evidence in Firefox."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
from socket import socket
import subprocess
import time
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from publish import HERE, PAGE_NAME, PROJECT

LEGACY = "全期地图-20260813_152548-gdino-sam2版.html"
P1, P2 = "20260813_152548", "20260827_151638"
GECKODRIVER = Path.home() / ".cache/selenium/geckodriver/linux64/0.37.1/geckodriver"


def wait_for(call, description, timeout=30):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = call()
        if result:
            return result
        time.sleep(0.15)
    raise AssertionError(f"Timed out waiting for {description}")


class Browser:
    def __init__(self, driver: Path, *, headless=True):
        with socket() as address:
            address.bind(("127.0.0.1", 0))
            self.port = address.getsockname()[1]
        self.headless = headless
        environment = os.environ.copy()
        if headless:
            environment["MOZ_HEADLESS"] = "1"
        else:
            environment.pop("MOZ_HEADLESS", None)
        self.driver = subprocess.Popen(
            [str(driver), "--port", str(self.port)],
            env=environment,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.session = None

    def send(self, path, data=None, method=None):
        args = dict(
            data=json.dumps(data).encode() if data is not None else None,
            headers={"Content-Type": "application/json"}, method=method,
        )
        try:
            with urlopen(Request(f"http://127.0.0.1:{self.port}{path}", **args), timeout=35) as response:
                return json.load(response)["value"]
        except HTTPError as error:
            raise RuntimeError(error.read().decode()[:1600]) from error

    def __enter__(self):
        def ready():
            try:
                return self.send("/status")["ready"]
            except OSError:
                return False

        try:
            wait_for(ready, "Firefox driver")
            self.session = "/session/" + self.send("/session", {
                "capabilities": {"alwaysMatch": {
                    "browserName": "firefox",
                    "moz:firefoxOptions": {"args": ["-headless"] if self.headless else [],
                                           "prefs": {"webgl.force-enabled": not self.headless}},
                }},
            })["sessionId"]
        except BaseException:
            self.driver.terminate()
            self.driver.wait(timeout=10)
            raise
        return self

    def __exit__(self, *_):
        try:
            if self.session:
                self.send(self.session, method="DELETE")
        finally:
            self.driver.terminate()
            self.driver.wait(timeout=10)

    def open(self, url):
        self.send(self.session + "/url", {"url": url})

    def execute(self, script, *args):
        return self.send(self.session + "/execute/sync", {"script": script, "args": args})

    def in_page(self, expression):
        # Firefox runs WebDriver scripts in a separate global. Query page lexical state via a same-document script.
        return self.execute("""
            const probe = document.createElement('script');
            probe.textContent = "document.documentElement.dataset.webdriverValue=JSON.stringify(" + arguments[0] + ")";
            document.documentElement.append(probe);
            const result = document.documentElement.dataset.webdriverValue;
            delete document.documentElement.dataset.webdriverValue;
            probe.remove();
            return result === undefined ? null : JSON.parse(result);
        """, expression)

    def screenshot(self, path):
        path.write_bytes(base64.b64decode(self.send(self.session + "/screenshot")))


def read_http(url):
    with urlopen(url, timeout=30) as response:
        return response.read()


def verify_http(base):
    guide = base + "/guide/"
    backup = HERE.parent / "viewer-backup/web-gdino-sam2" / LEGACY
    body = read_http(guide + quote(LEGACY))
    old_sha = hashlib.sha256(body).hexdigest()
    assert old_sha == hashlib.sha256(backup.read_bytes()).hexdigest()
    assert read_http(guide + quote(PAGE_NAME)) == (HERE / PAGE_NAME).read_bytes()

    manifest = json.loads((HERE / "publish-manifest.json").read_text(encoding="utf-8"))["assets"]
    for name, source in manifest.items():
        assert (PROJECT / "daaam-runtime/multi-session-20261031/technical-guide" / name).resolve() == (PROJECT / source).resolve()
    wanted = {
        "new-system/261130/dataset-1280x720/rgb/003350.png",
        "new-system/261130/dataset-1280x720/rgb/003360.png",
        "daaam-runtime/multi-session-20261031/datasets/20260827_151638/rgb/003570.png",
        "daaam-runtime/multi-session-20261031/datasets/20260827_151638/rgb/003600.png",
    }
    targets = [(guide + quote(name), source) for name, source in manifest.items() if source in wanted]
    assert {source for _, source in targets} == wanted
    for url, source in targets:
        assert read_http(url) == (PROJECT / source).read_bytes()
    return {"legacy_sha256": old_sha, "published_asset_links": len(manifest), "exact_originals_checked": len(targets)}


def verify_browser(base, driver, screenshot):
    url = base + "/guide/" + quote(PAGE_NAME)
    with Browser(driver) as browser:
        browser.open(url)
        wait_for(lambda: browser.execute("""
            return document.querySelector('#period-select')?.options.length === 3;
        """), "period selector")
        counts = browser.in_page("""
            Object.fromEntries(Object.entries(MAP.session_views).map(([id, item]) => [id, [item.object_ids.length, item.event_ids.length]]))
        """)
        assert counts[P1] == [179, 41], counts
        assert counts[P2] == [151, 26] and counts["all"] == [245, 67], counts
        assert browser.in_page("""MAP.objects.every(o =>
            o.frame_url && o.crop && (o.box?.length === 4 || o.group_member_boxes?.length) &&
            !['projected_context', 'position_projection_crop', 'frame_context'].includes(o.thumbnail_kind)
        )""")
        assert browser.in_page("""objects.get('p2:7998392938210001492')?.index === 135
            && objects.get('p2:7998392938210001492')?.frame === 5095
            && !objects.has('p2:7998392938210001370') && !objects.has('p2:5692549928996307066')
        """)
        assert browser.in_page("""(() => {
            const groups = ['master:group:entrance-a-frame', 'master:group:entrance-left-a-frame']
                .map(id => periodObjects().find(o => o.id === id));
            const door = objects.get('5692549928996306949');
            const aliases = MAP.object_aliases;
            return groups.every(group => group?.group_members.length === 3 && group.group_member_boxes.length === 3)
                && groups[0].safety.name_zh !== groups[1].safety.name_zh
                && !periodObjects().some(o => o.sign_review_role === 'member')
                && aliases['7998392938210001408'] === 'p1:group:entrance-left-a-frame:member:middle'
                && aliases['p2:5692549928996307099'] === 'p2:group:entrance-left-a-frame:member:far'
                && aliases['master:entity:20260813_152548:dsg:7998392938210001408'] === groups[1].id
                && door?.frame === 202;
        })()""")
        assert browser.execute("""
            return ['flat','three','object-tab','event-tab','selection'].every(id => !!document.getElementById(id));
        """)
        browser.execute("""
            const selector = document.querySelector('#period-select');
            selector.value = arguments[0];
            selector.dispatchEvent(new Event('change', {bubbles: true}));
            document.querySelector('#event-tab').click();
        """, P2)
        wait_for(lambda: browser.execute("""
            return document.querySelectorAll('#events-grid > [data-ev-id]').length === 26;
        """), "26 events in period 2")
        browser.execute("document.querySelector('[data-evf=xchg]').click();")
        assert browser.execute("return document.querySelectorAll('#events-grid > [data-ev-id]').length") == 4
        assert browser.execute("""
            const bus = [...document.querySelectorAll('#events-grid [data-ev-id]')]
                .find(card => card.textContent.includes('大巴'));
            if (!bus) return false;
            bus.querySelector('img').click();
            return true;
        """)
        dims = wait_for(lambda: browser.execute("""
            const images = [...document.querySelectorAll('#ev-modal.open #ev-modal-pair img')];
            return images.length === 4 && images.every(image => image.naturalWidth === 1280 && image.naturalHeight === 720)
                ? images.map(image => [image.naturalWidth, image.naturalHeight]) : null;
        """), "four original bus evidence images")
        marks = browser.execute("""
            return [
                document.querySelectorAll('#ev-modal-pair .period-evidence-anchor').length,
                document.querySelectorAll('#ev-modal-pair .period-evidence-box').length
            ];
        """)
        assert marks == [2, 2], marks
        if screenshot:
            browser.screenshot(screenshot)
        browser.execute("""
            document.querySelector('#ev-modal').classList.remove('open');
            document.querySelector('#object-tab').click();
            const input = document.querySelector('#search');
            input.value = '大巴';
            input.dispatchEvent(new Event('input', {bubbles: true}));
        """)
        assert browser.execute("""
            const bus = [...document.querySelectorAll('#objects .audit-card')]
                .find(card => card.textContent.includes('大巴'));
            if (!bus) return false;
            bus.querySelector('img').click();
            return true;
        """)
        object_size = wait_for(lambda: browser.execute("""
            const image = document.querySelector('#ev-modal.open #ev-modal-img');
            return image && image.naturalWidth === 1280 && image.naturalHeight === 720
                ? [image.naturalWidth, image.naturalHeight] : null;
        """), "period 2 bus object original")
        browser.execute("""
            document.querySelector('#ev-modal').classList.remove('open');
            const input = document.querySelector('#search');
            input.value = '';
            input.dispatchEvent(new Event('input', {bubbles: true}));
            document.querySelector('[data-diag=immovable]').click();
        """)
        fixed_count = browser.execute("return document.querySelectorAll('#objects > .audit-card').length")
        assert fixed_count == 70, fixed_count
        assert "70" in browser.execute("return document.querySelector('[data-diag=immovable]').textContent")
        browser.execute("document.querySelector('[data-diag=near12]').click();")
        near_count = browser.execute("return document.querySelectorAll('#objects > .audit-card').length")
        assert near_count == browser.in_page("activePool().filter(o=>(o.dist_to_path_m??99)<=12).length")
        browser.execute("""
            document.querySelector('#event-tab').click();
            const selector = document.querySelector('#period-select');
            selector.value = arguments[0];
            selector.dispatchEvent(new Event('change', {bubbles: true}));
        """, P1)
        wait_for(lambda: browser.execute("""
            return document.querySelectorAll('#events-grid > [data-ev-id]').length === 41;
        """), "41 events after switching to period 1")
        assert re.search(r"session_id=20260813_152548", browser.execute("return location.search"))
        alias_url = url + "?" + urlencode({"session_id": P2, "object_id": "p2:7998392938210001470"})
        browser.open(alias_url)
        wait_for(lambda: browser.in_page("currentObject?.id === 'p2:7998392938210001476'"), "reviewed sign alias")
        wait_for(lambda: browser.execute("""
            return !document.querySelector('#focus-preview').classList.contains('hidden') &&
                   document.querySelector('#source-image').naturalWidth === 1280;
        """), "reviewed sign crop and original")
        assert browser.in_page("MAP.objects.every(object => !!object.crop)")
        assert browser.in_page("periodObjects().some(o=>o.id==='p2:5692549928996306983' && o.class_name==='charging_station' && o.box && o.safety.description_zh.includes('充电线'))")
        assert browser.in_page("periodObjects().filter(o=>o.memory_entity_id==='entity:20260813_152548:dsg:5692549928996307105').length") == 1
        projection_counts = browser.in_page("""
            periodObjects().reduce((counts,o)=>(counts[o.thumbnail_kind]=(counts[o.thumbnail_kind]||0)+1,counts),{})
        """)
        return {"period_counts": counts, "bus_dimensions": dims, "bus_anchors_and_boxes": marks,
                "bus_object_original_dimensions": object_size, "period_2_immovable": fixed_count,
                "period_2_within_12m": near_count, "reviewed_sign_alias": True,
                "period_2_thumbnail_types": projection_counts}


def verify_3d_and_history(base, driver):
    map_data = json.loads((HERE / "map-data.json").read_text(encoding="utf-8"))
    phase2_ids = set(map_data["session_views"][P2]["object_ids"])
    facility = next(o for o in map_data["objects"] if o["id"] in phase2_ids and
                    o["mobility"] == "immovable" and len(o["history"]) == 2)
    url = base + "/guide/" + quote(PAGE_NAME)
    with Browser(driver, headless=False) as browser:
        browser.open(url + "?" + urlencode({"session_id": P2, "object_id": facility["id"]}))
        wait_for(lambda: browser.execute("""
            return document.querySelectorAll('#entity-history button').length === 2 &&
                   document.querySelector('#source-image').naturalWidth === 1280;
        """), "period 2 evidence and history links")
        browser.execute("document.querySelector('#entity-history button').click();")
        wait_for(lambda: browser.execute("""
            return document.querySelector('#period-select').value === arguments[0] &&
                   document.querySelector('#source-image').naturalWidth === 1280;
        """, P1), "period 1 evidence for the same entity")
        browser.execute("""
            const period = document.querySelector('#period-select');
            period.value = arguments[0];
            period.dispatchEvent(new Event('change',{bubbles:true}));
            document.querySelector('#three').click();
        """, P2)
        route_length = "plotReady ? plot.data[1].x.length : 0"
        wait_for(lambda: browser.in_page(route_length) == 599, "599 route samples in period 2 3D")
        browser.execute("""
            const period = document.querySelector('#period-select');
            period.value = arguments[0];
            period.dispatchEvent(new Event('change',{bubbles:true}));
        """, P1)
        wait_for(lambda: browser.in_page(route_length) == 994, "994 route samples in period 1 3D")
        return {"fixed_entity_history_checked": facility["memory_entity_id"], "three_d_route_samples": {P1: 994, P2: 599}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8766")
    parser.add_argument("--driver", type=Path, default=GECKODRIVER)
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--with-3d", action="store_true", help="Also check WebGL with an active display or Xvfb")
    args = parser.parse_args()
    stats = {**verify_http(args.base), **verify_browser(args.base, args.driver, args.screenshot)}
    if args.with_3d:
        stats.update(verify_3d_and_history(args.base, args.driver))
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
