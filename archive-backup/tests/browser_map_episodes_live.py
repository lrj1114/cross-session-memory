"""Read-only browser acceptance for map controls and per-episode provenance."""
import json
from pathlib import Path
import time
from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/map-review';OUT.mkdir(exist_ok=True)
options=Options();options.add_argument('-headless');options.binary_location='/usr/lib/firefox/firefox'
driver=webdriver.Firefox(options=options,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait=WebDriverWait(driver,90);checks=[];samples={}
def js(s,*args):return driver.execute_script(s,*args)
def check(label,value):
    assert value,label
    checks.append(label);print(label,flush=True)
def seek(t):
    js('COMPARISON_TEST.seek(arguments[0])',t)
    wait.until(lambda _:js('return !COMPARISON_TEST.busy&&Math.abs(COMPARISON_TEST.state.time-arguments[0])<.001',t))
def watch():
    js('window.__errors=[];window.__writes=[];addEventListener("error",e=>__errors.push(e.message));const originalFetch=fetch;window.fetch=(u,o={})=>{if(o.method&&o.method!=="GET")__writes.push(u);return originalFetch(u,o)}')
try:
    driver.set_window_size(1800,1400);driver.get('http://127.0.0.1:8766/online/comparison.html')
    wait.until(lambda _:js('return window.COMPARISON_TEST?.videoDrawn&&COMPARISON_TEST.mapContext?.available&&COMPARISON_TEST.playbackManifest&&!COMPARISON_TEST.busy'))
    watch();js('COMPARISON_TEST.stopPolling()');seek(33)
    wait.until(lambda _:js('return COMPARISON_TEST.cameraDisplay?.hasFan'))
    check('valid archived pose displays robot and camera fan',js('return !COMPARISON_TEST.cameraDisplay.stale&&COMPARISON_TEST.cameraDisplay.hfov_deg>80'))
    js('COMPARISON_TEST.setMapAngle(37)');time.sleep(.2)
    check('rotation updates complete scene coordinates',js('const t=COMPARISON_TEST.mapView,p=[12,-7],q=t.project(p),r=t.inverse(...q);return t.angle===37&&Math.hypot(r[0]-p[0],r[1]-p[1])<1e-8'))
    check('camera and map hit positions share rotated projection',js('const t=COMPARISON_TEST.mapView,c=COMPARISON_TEST.cameraDisplay,p=t.project(c.position);return Math.hypot(p[0]-c.screen[0],p[1]-c.screen[1])<.01'))
    js('document.getElementById("show-estimates").checked=false;document.getElementById("show-estimates").dispatchEvent(new Event("change"))')
    seek(71.75);wait.until(lambda _:js('return COMPARISON_TEST.cameraDisplay?.stale'))
    check('localization loss retains labelled last reliable position',js('return COMPARISON_TEST.cameraDisplay.age_s>10&&!COMPARISON_TEST.cameraDisplay.hasFan&&document.getElementById("map-camera-note").textContent.includes("最近可靠位置")&&COMPARISON_TEST.state.runs.new.camera===null'))
    samples['lost_pose']=js('return COMPARISON_TEST.cameraDisplay');driver.save_screenshot(str(OUT/'map-missing-pose.png'))
    js('COMPARISON_TEST.levelMap()');time.sleep(.3);driver.save_screenshot(str(OUT/'map-levelled.png'))
    check('automatic leveling sets a finite direction',js('return Number.isFinite(COMPARISON_TEST.mapView.angle)'))
    angle=js('return COMPARISON_TEST.mapView.angle');driver.refresh();wait.until(lambda _:js('return window.COMPARISON_TEST?.mapView'))
    check('direction survives page refresh',js('return COMPARISON_TEST.mapView.angle')==angle)
    watch();seek(33);wait.until(lambda _:js('return COMPARISON_TEST.cameraDisplay&&!COMPARISON_TEST.cameraDisplay.stale'))
    check('return to reliable frame restores current pose',js('return !COMPARISON_TEST.cameraDisplay.stale&&COMPARISON_TEST.cameraDisplay.hasFan'))
    seek(0);wait.until(lambda _:js('return COMPARISON_TEST.time===0&&!COMPARISON_TEST.busy'))
    check('rewind never retains a future last-known pose',js('const c=COMPARISON_TEST.cameraDisplay;return !c||!c.stale||c.age_s>=0'))
    check('map display filtering keeps first-session provenance',js('return COMPARISON_TEST.mapContext.rendering.empty_cells_filled===false&&COMPARISON_TEST.mapContext.source_scope==="historical_first_session_only"'))
    check('inspection makes no memory writes',js('return __writes.length===0&&__errors.length===0'))
    driver.get('http://127.0.0.1:8766/online/episode-history.html');wait.until(lambda _:js('return window.EPISODE_TEST?.state&&EPISODE_TEST.geometry'))
    watch();check('all 26 recordings are selectable',js('return EPISODE_TEST.catalog.length===26&&document.getElementById("episode").options.length===26'))
    check('first recording opens with own native frame zero',js('return EPISODE_TEST.state.session_id===EPISODE_TEST.catalog[0].id&&EPISODE_TEST.state.frame_id===0&&EPISODE_TEST.geometry.last_source_frame===0'))
    check('first map never substitutes final common mesh',js('return EPISODE_TEST.geometry.source==="same_session_archived_rgbd_and_native_poses"&&!performance.getEntriesByType("resource").some(r=>r.name.includes("campus-top"))'))
    driver.save_screenshot(str(OUT/'first-episode-start.png'))
    js('document.getElementById("end").click()');wait.until(lambda _:js('return !EPISODE_TEST.loading&&EPISODE_TEST.state.counts.events>0&&EPISODE_TEST.geometry?.stage===20'))
    check('first full archive has objects and source-linked events',js('return EPISODE_TEST.state.counts.observations>0&&EPISODE_TEST.state.events.some(e=>e.evidence.length>0)&&document.querySelectorAll("#objects .record").length>0'))
    check('change candidates are separate from observation episodes',js('return EPISODE_TEST.state.events.some(e=>e.memory_kind==="change_candidate")&&EPISODE_TEST.state.events.some(e=>e.memory_kind==="observation_episode")'))
    samples['first_full']=js('return {counts:EPISODE_TEST.state.counts,geometry:EPISODE_TEST.geometry}')
    driver.save_screenshot(str(OUT/'first-episode-full.png'))
    js('const e=EPISODE_TEST.state.events.find(e=>e.memory_kind==="change_candidate");EPISODE_TEST.showEvent(e.id)')
    check('event details show before/after and original evidence',js('return document.querySelector("#detail pre").textContent.includes("before")&&document.querySelectorAll("#detail .evidence img").length>0'))
    js('document.getElementById("mode").value="available";document.getElementById("mode").dispatchEvent(new Event("change"));EPISODE_TEST.load(100)');wait.until(lambda _:js('return !EPISODE_TEST.loading&&EPISODE_TEST.state.time===100&&EPISODE_TEST.state.mode==="available"'))
    check('strict availability hides future whole-session captions and events',js('return EPISODE_TEST.state.objects.length===0&&EPISODE_TEST.state.events.length===0'))
    js('EPISODE_TEST.selectSession(EPISODE_TEST.catalog[25].id)');wait.until(lambda _:js('return !EPISODE_TEST.loading&&EPISODE_TEST.state?.session_id===EPISODE_TEST.catalog[25].id'))
    check('episode 26 links to actual new DAM run',js('return !document.getElementById("dam-link").hidden'))
    js('EPISODE_TEST.selectSession(EPISODE_TEST.catalog[24].id)');wait.until(lambda _:js('return !EPISODE_TEST.loading&&EPISODE_TEST.state?.session_id===EPISODE_TEST.catalog[24].id'))
    check('prior episodes do not claim new DAM processing',js('return document.getElementById("dam-link").hidden'))
    js('document.getElementById("mode").value="observed";document.getElementById("end").click();document.getElementById("map-mode").value="shared";document.getElementById("map-mode").dispatchEvent(new Event("change"))')
    wait.until(lambda _:js('return EPISODE_TEST.sharedContext?.available&&!EPISODE_TEST.loading&&EPISODE_TEST.state.prior_memory?.sessions===24'))
    check('memory merge view uses only preceding recording baseline',js('return EPISODE_TEST.state.prior_memory.sessions===24&&EPISODE_TEST.state.prior_memory.observations===19342&&EPISODE_TEST.state.counts.observations>0'))
    check('final common geometry is explicitly a context for memory merge',js('return document.getElementById("map-caption").textContent.includes("最终26期融合参照")&&document.getElementById("map-caption").textContent.includes("不是逐期几何")'))
    driver.save_screenshot(str(OUT/'episode-memory-merge.png'))

    driver.set_window_size(390,1000);time.sleep(.3)
    check('mobile page has no horizontal overflow',js('return document.documentElement.scrollWidth<=innerWidth+1'))
    check('episode inspection makes no writes or script errors',js('return __writes.length===0&&__errors.length===0'))
    (OUT/'validation.json').write_text(json.dumps(dict(checks=checks,samples=samples,note='Actual archived data; no GPU run or training launched.'),ensure_ascii=False,indent=2))
    print('passed',len(checks),flush=True)
except Exception:
    driver.save_screenshot(str(OUT/'qa-failure.png'));print(driver.find_element('tag name','body').text[:2000],flush=True);raise
finally:driver.quit()
