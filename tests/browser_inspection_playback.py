"""Read-only live checks for focused playback, map seeking and live filtering."""
import json
from pathlib import Path
import time

from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/online/browser/inspection-playback'
OUT.mkdir(parents=True, exist_ok=True)
options = Options()
options.add_argument('-headless')
options.binary_location = '/usr/lib/firefox/firefox'
driver = webdriver.Firefox(options=options, service=Service(str(
    Path.home() / '.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait = WebDriverWait(driver, 60)
checks = []


def js(code, *args):
    return driver.execute_script(code, *args)


def check(label, passed):
    assert passed, label
    checks.append(label)
    print(label, flush=True)


def seek(at):
    js('COMPARISON_TEST.seek(arguments[0])', at)
    wait.until(lambda _: js('return !COMPARISON_TEST.busy&&Math.abs(COMPARISON_TEST.state.time-arguments[0])<.001&&COMPARISON_TEST.pixelsFrameId===COMPARISON_TEST.state.frame_id', at))


try:
    driver.set_window_size(1800, 1400)
    driver.get('http://127.0.0.1:8766/online/comparison.html')
    wait.until(lambda _: js('return window.COMPARISON_TEST?.videoDrawn&&!COMPARISON_TEST.busy'))
    js('COMPARISON_TEST.stopPolling();window.__writes=[];const f=fetch;window.fetch=(url,o={})=>{if(o.method&&o.method!=="GET")__writes.push(url);return f(url,o)}')
    seek(33)
    before = js('return COMPARISON_TEST.pixelsFrameId')
    js('document.getElementById("play").click()')
    wait.until(lambda _: js('return COMPARISON_TEST.pixelsFrameId>=arguments[0]+3', before))
    js('document.getElementById("play").click()')
    wait.until(lambda _: js('return !COMPARISON_TEST.playing&&!COMPARISON_TEST.busy'))
    check('playback advances source frames and the shared time bar', js('return COMPARISON_TEST.pixelsFrameId>arguments[0]&&COMPARISON_TEST.time>33&&Number(document.getElementById("seek").value)>33', before))
    check('compact playback retains patrol filtering and map scope', js('const r=COMPARISON_TEST.state.runs.new;return r.frame.annotations.every(a=>a.inspection_visible)&&r.entities.every(e=>e.inspection_visible)&&r.focus_policy.counts.entities.visible===r.entities.length&&COMPARISON_TEST.time-COMPARISON_TEST.mapRecordedTime<1.1'))
    wait.until(lambda _: js('return COMPARISON_TEST.cameraDisplay?.hasFan'))
    check('the robot fan remains visible during frame playback', js('return COMPARISON_TEST.cameraDisplay.source==="current_raw_rgbd_pose"'))
    time.sleep(.4)
    resources = js('return performance.getEntriesByType("resource").filter(r=>r.name.includes("/comparison-source/")).length')
    time.sleep(1.2)
    check('pausing stops subsequent source-image downloads', js('return performance.getEntriesByType("resource").filter(r=>r.name.includes("/comparison-source/")).length') == resources)

    seek(363.86725)
    wait.until(lambda _: js('return COMPARISON_TEST.mapHits.length>0'))
    target = js('const hs=COMPARISON_TEST.mapHits;const h=hs.find(a=>hs.every(b=>a===b||Math.hypot(a.x-b.x,a.y-b.y)>15))||hs.at(-1);const e=COMPARISON_TEST.state.runs.new.entities.find(e=>e.entity_id===h.id);const start=COMPARISON_TEST.status.source_start_timestamp;return {id:h.id,x:h.x,y:h.y,at:e.last_seen-start}')
    js('const r=document.getElementById("map").getBoundingClientRect();document.getElementById("map").dispatchEvent(new MouseEvent("click",{bubbles:true,clientX:r.left+arguments[0],clientY:r.top+arguments[1]}))', target['x'], target['y'])
    wait.until(lambda _: js('return !COMPARISON_TEST.busy&&COMPARISON_TEST.selected?.id===arguments[0]&&Math.abs(COMPARISON_TEST.time-arguments[1])<.001', target['id'], target['at']))
    check('map click seeks video and progress to that entity observation', js('return Math.abs(Number(document.getElementById("seek").value)-arguments[0])<.02&&COMPARISON_TEST.pixelsFrameId===COMPARISON_TEST.state.frame_id', target['at']))
    check('map click never selects an observation beyond the previous time', js('return COMPARISON_TEST.time<=363.86725'))
    driver.save_screenshot(str(OUT / 'map-click-linked-video.png'))

    seek(33)
    target = js('const rows=COMPARISON_TEST.state.runs.new.entities;const e=rows.find(e=>e.last_seen-COMPARISON_TEST.status.source_start_timestamp<30)||rows[0];return {id:e.entity_id,at:e.last_seen-COMPARISON_TEST.status.source_start_timestamp}')
    js('Array.from(document.querySelectorAll("#entities [data-entity]")).find(b=>b.dataset.entity===arguments[0]).click()', target['id'])
    wait.until(lambda _: js('return !COMPARISON_TEST.busy&&COMPARISON_TEST.selected?.id===arguments[0]&&Math.abs(COMPARISON_TEST.time-arguments[1])<.001', target['id'], target['at']))
    check('entity list click links to its saved source time', js('return COMPARISON_TEST.pixelsFrameId===COMPARISON_TEST.state.frame_id'))
    check('playback and map/list inspection perform no processing writes', js('return __writes.length===0'))

    driver.get('http://127.0.0.1:8766/online/realtime.html')
    wait.until(lambda _: js('return window.RAW_MEMORY_TEST?.status?.status==="completed"&&document.querySelectorAll("#entities .entity").length>0'))
    js('RAW_MEMORY_TEST.stopPolling()')
    check('real-time native status shares the patrol filter', js('const s=RAW_MEMORY_TEST.status;return s.state.entities.length===s.focus_policy.counts.entities.visible&&s.state.entities.every(e=>e.inspection_visible&&e.observed_this_run)&&s.state.entities.every(e=>!e.has_change)&&s.focus_policy.counts.entities.hidden>0'))
    before = js('return document.querySelectorAll("#entities .entity").length')
    js('document.querySelector("[data-entity-more]").click()')
    check('real-time retained entity list can expand beyond its first page', js('return document.querySelectorAll("#entities .entity").length>arguments[0]', before))
    check('real-time live boxes contain no unnamed regions', js('return [...document.querySelectorAll("#frameOverlay .target-label")].every(e=>!/(待补充名称|等待 DAM)/.test(e.textContent))'))
    (OUT/'validation.json').write_text(json.dumps(dict(checks=checks,
        note='Read-only production checks; no processing was started or stopped.'), ensure_ascii=False, indent=2)+'\n')
    print('passed', len(checks), str(OUT))
except Exception:
    driver.save_screenshot(str(OUT / 'failure.png'))
    raise
finally:
    driver.quit()
