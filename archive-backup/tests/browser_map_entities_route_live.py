"""Verify the user's frame 555 and route gaps against the completed saved run."""
import json
from pathlib import Path
import time
import urllib.request
from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/map-review/entities-route';OUT.mkdir(exist_ok=True)
for attempt in range(30):
    try:
        with urllib.request.urlopen('http://127.0.0.1:8768/api/health', timeout=5) as r:
            if json.load(r)['status']=='ready':break
    except OSError:time.sleep(1)
options=Options();options.add_argument('-headless');options.binary_location='/usr/lib/firefox/firefox'
driver=webdriver.Firefox(options=options,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait=WebDriverWait(driver,90);checks=[]
def js(code,*args):return driver.execute_script(code,*args)
def check(label,value):
    assert value,label
    checks.append(label);print(label,flush=True)
def seek_frame(fid):
    at=js('return COMPARISON_TEST.playbackManifest.timeline[arguments[0]].time',fid)+.000001
    js('COMPARISON_TEST.seek(arguments[0])',at)
    wait.until(lambda _:js('return !COMPARISON_TEST.busy&&COMPARISON_TEST.state.frame_id===arguments[0]&&COMPARISON_TEST.pixelsFrameId===arguments[0]',fid))
    wait.until(lambda _:js('return COMPARISON_TEST.currentMapTargets.length===document.querySelectorAll("#new-overlay .target").length'))
    return at
try:
    driver.set_window_size(1920,1400);driver.get('http://127.0.0.1:8766/online/comparison.html')
    wait.until(lambda _:js('return window.COMPARISON_TEST?.playbackManifest&&COMPARISON_TEST.videoDrawn&&!COMPARISON_TEST.busy'))
    js('COMPARISON_TEST.stopPolling();window.__errors=[];window.__writes=[];addEventListener("error",e=>__errors.push(e.message));const f=fetch;window.fetch=(u,o={})=>{if(o.method&&o.method!=="GET")__writes.push(u);return f(u,o)}')
    # Keep these regression checks on the original archive branch; the new
    # reconstruction branch has its own geometry-repair acceptance suite.
    js('document.getElementById("geometry-mode").value="original";document.getElementById("geometry-mode").dispatchEvent(new Event("change"))')
    at=seek_frame(555)
    check('frame 555 shows two targets, one mapped and one lacking depth',js('return document.getElementById("frame-targets").textContent.includes("2 个目标 · 1 个有地图坐标 · 1 个未定位")'))
    check('cone coordinate comes from this exact frame and appears as an individual map hit',js('const a=COMPARISON_TEST.currentMapTargets.find(a=>a.entity_id.endsWith("17284b3c"));return a.map_status==="located"&&a.position&&COMPARISON_TEST.mapHits.some(h=>h.id===a.entity_id&&h.ids.length===1)'))
    check('bench has no invented coordinates and explains missing depth next to the map',js('const a=COMPARISON_TEST.currentMapTargets.find(a=>a.entity_id.endsWith("bd31bbe4"));return a.position===null&&a.map_status==="depth_unavailable"&&document.querySelector("#frame-targets .unlocated").textContent.includes("深度未通过")&&!COMPARISON_TEST.mapHits.some(h=>h.ids.some(id=>id.endsWith("bd31bbe4")))'))
    check('bench image box carries its missing-depth status',js('return [...document.querySelectorAll("#new-overlay .target.unlocated")].some(b=>b.textContent.includes("长椅 · 深度未通过"))'))
    driver.save_screenshot(str(OUT/'frame-555.png'))
    js('document.querySelector("#frame-targets button:not(.unlocated)").click()')
    wait.until(lambda _:js('return COMPARISON_TEST.history?.requested_entity_id?.endsWith("17284b3c")'))
    check('clicking the current cone locates its map point without changing video time',abs(js('return COMPARISON_TEST.time')-at)<.001)
    check('current cone selection is synchronized in image and map',js('return document.querySelector("#new-overlay .target.selected")?.textContent.includes("17284b3c")&&COMPARISON_TEST.mapHits.some(h=>h.id.endsWith("17284b3c"))'))
    js('document.querySelector("#frame-targets .unlocated").click()')
    wait.until(lambda _:js('return COMPARISON_TEST.history?.requested_entity_id?.endsWith("bd31bbe4")'))
    check('unlocated bench remains inspectable through its original evidence',js('return COMPARISON_TEST.history.observations.length>0&&document.querySelector("#new-overlay .target.selected")?.textContent.includes("bd31bbe4")'))
    seek_frame(5934);js('document.getElementById("fit").click()')
    events=js('return COMPARISON_TEST.routeEvents')
    check('route discontinuities describe coordinate corrections and real tracking loss separately',len([e for e in events if e['kind']=='map_correction'])==6 and len([e for e in events if e['kind']=='tracking_gap'])==5)
    check('visible major gaps carry 12.7m and 11.4m correction evidence',any(e.get('distance_m',0)>12.6 for e in events) and any(11.3<e.get('distance_m',0)<11.5 for e in events))
    check('route evidence never manufactures a connecting walking segment',all(e['connection_drawn'] is False for e in events))
    check('map archive reaches the final source frame on a direct end seek',abs(js('return COMPARISON_TEST.mapRecordedTime-COMPARISON_TEST.time'))<.001)
    driver.save_screenshot(str(OUT/'complete-route.png'))
    js("""document.getElementById('route-review').open=true;document.querySelector('[data-route="route-5"]').click()""")
    wait.until(lambda _:js('return !COMPARISON_TEST.busy&&COMPARISON_TEST.state.frame_id===1771&&COMPARISON_TEST.pixelsFrameId===1771'))
    check('route review is clickable and never presents events after the selected source time',js('return COMPARISON_TEST.routeEvents.every(e=>e.end_s<=COMPARISON_TEST.time+.00001)'))
    seek_frame(0)
    check('rewinding hides future current-frame targets and route diagnostics',js('return COMPARISON_TEST.routeEvents.length===0&&COMPARISON_TEST.currentMapTargets.every(a=>!a.entity_id.endsWith("17284b3c"))&&document.getElementById("route-review").hidden'))
    # Exercise a real native video completion, not just a final-state API seek.
    seek_frame(5925);js('document.getElementById("speed").value="4";document.getElementById("speed").dispatchEvent(new Event("change"));document.getElementById("play").click()')
    wait.until(lambda _:js('return !COMPARISON_TEST.playing&&!COMPARISON_TEST.busy&&COMPARISON_TEST.state.frame_id===5934&&Math.abs(COMPARISON_TEST.mapRecordedTime-COMPARISON_TEST.time)<.001'))
    check('native playback completion refreshes final entities, map and exact source pixels',js('return COMPARISON_TEST.pixelsFrameId===5934&&COMPARISON_TEST.state.frame_id===5934'))
    driver.set_window_size(420,900);time.sleep(.2)
    check('current target cards fit mobile viewport',js('return document.documentElement.scrollWidth<=innerWidth+1'))
    check('viewer performs no memory writes or browser script errors',js('return __writes.length===0&&__errors.length===0'))
    (OUT/'validation.json').write_text(json.dumps(dict(checks=checks,events=events),ensure_ascii=False,indent=2)+'\n')
    print('passed',len(checks),OUT)
except Exception:
    driver.save_screenshot(str(OUT/'failure.png'));print(driver.find_element('tag name','body').text[:2500]);raise
finally:driver.quit()
