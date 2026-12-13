"""Campus replay: session-only sightings, change highlights, and camera field of view."""
import json
from pathlib import Path
import time
from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'artifacts/online/browser/campus-replay'
OUTPUT.mkdir(parents=True,exist_ok=True)
options=Options();options.add_argument('-headless');options.binary_location='/usr/lib/firefox/firefox'
driver=webdriver.Firefox(options=options,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
checks=[];samples={}
def js(code,*values):return driver.execute_script(code,*values)
def check(name,condition):
    assert condition,name
    checks.append(name)
wait=WebDriverWait(driver,90)
def settle(at=None):
    wait.until(lambda _:js('return !ONLINE_MEMORY_TEST.busy&&!document.getElementById("video").seeking') and (at is None or abs(js('return ONLINE_MEMORY_TEST.memoryTime')-at)<.15))
    time.sleep(.1)
def seek(at):
    js('const s=document.getElementById("seek");s.value=arguments[0];s.dispatchEvent(new Event("input"));s.dispatchEvent(new Event("change"))',at)
    settle(at)
try:
    driver.set_window_size(1800,1300)
    driver.get('http://127.0.0.1:8766/online/')
    check('page JavaScript parses',js('try{new Function(document.scripts[0].textContent);return true}catch(e){return e.message}') is True)
    js('window.__errors=[];window.__writes=[];addEventListener("error",e=>{if(e.message)__errors.push(e.message)});const saved=window.fetch;window.fetch=(url,opts={})=>{if(opts.method==="POST")__writes.push(url);return saved(url,opts)}')
    wait.until(lambda _:js('return !!window.ONLINE_MEMORY_TEST'))
    wait.until(lambda _:js('return document.getElementById("video").readyState>=2'))
    wait.until(lambda _:js('return !!ONLINE_MEMORY_TEST.campusContext?.available&&!!ONLINE_MEMORY_TEST.cameraDisplay'))
    check('published campus geometry is available',js('return ONLINE_MEMORY_TEST.campusContext.image_url==="/campus-top.png"&&ONLINE_MEMORY_TEST.campusContext.bounds.length===4'))
    check('facility-only filter defaults off',js('return !document.getElementById("taskOnly").checked'))
    check('baseline-only entities are absent at start',js('return ONLINE_MEMORY_TEST.snapshot.entities.length===0&&ONLINE_MEMORY_TEST.mapHits.length===0'))
    for at in [30,140,533,30]:
        seek(at)
        check('only video entities at '+str(at),js('return ONLINE_MEMORY_TEST.snapshot.entities.every(e=>e.last_session_id===ONLINE_MEMORY_TEST.manifest.session_id)'))
        check('map hits contain only displayed entities at '+str(at),js('const ids=new Set(ONLINE_MEMORY_TEST.snapshot.entities.map(e=>e.entity_id));return ONLINE_MEMORY_TEST.mapHits.every(h=>h.ids.every(id=>ids.has(id)))'))
        check('red marks require a change record at '+str(at),js('const ids=new Set(ONLINE_MEMORY_TEST.snapshot.replay.change_entity_ids);return ONLINE_MEMORY_TEST.mapHits.filter(h=>h.color==="#cb4545").every(h=>h.ids.some(id=>ids.has(id)))'))
        samples[str(at)]=js('return {entities:ONLINE_MEMORY_TEST.snapshot.entities.length,changes:ONLINE_MEMORY_TEST.snapshot.replay.change_entity_ids.length,camera:ONLINE_MEMORY_TEST.cameraDisplay}')
    check('old erroneous historical extinguisher is hidden',js('return !ONLINE_MEMORY_TEST.snapshot.entities.some(e=>e.entity_id.endsWith("7411fcc5"))'))
    check('rewind removes future change highlights',samples['30']['changes']==0 and samples['533']['changes']>0)
    check('camera direction changes with video',abs(sum(a*b for a,b in zip(samples['30']['camera']['forward'],samples['140']['camera']['forward'])))<.99)
    check('horizontal fov comes from calibrated intrinsics',88<samples['30']['camera']['hfov']<91)
    check('movement direction is present',bool(samples['30']['camera']['movement']))
    js('document.getElementById("followButton").click();document.getElementById("viewRange").value="20";document.getElementById("viewRange").dispatchEvent(new Event("change"))')
    wait.until(lambda _:js('return ONLINE_MEMORY_TEST.cameraDisplay.range===20'))
    check('field of view range is adjustable',js('return ONLINE_MEMORY_TEST.cameraDisplay.range===20'))
    check('fan states occlusion limitation',js('return document.getElementById("cameraScopeNote").textContent.includes("未计算遮挡")'))
    driver.save_screenshot(str(OUTPUT/'camera-fov.png'))
    seek(533);js('document.getElementById("fitButton").click()');time.sleep(.3)
    check('overlapping sightings cluster',js('return ONLINE_MEMORY_TEST.mapHits.some(h=>h.cluster)'))
    driver.save_screenshot(str(OUTPUT/'campus-current-video-changes.png'))
    target=js('return ONLINE_MEMORY_TEST.mapHits.find(h=>h.cluster)||ONLINE_MEMORY_TEST.mapHits[0]')
    js('const c=document.getElementById("map"),r=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent("click",{clientX:r.left+arguments[0],clientY:r.top+arguments[1],bubbles:true}))',target['x'],target['y'])
    if target['cluster']:
        check('cluster click lists actual sightings',js('return !document.getElementById("mapCluster").hidden&&document.querySelectorAll("[data-map-entity]").length>1'))
        js('document.querySelector("[data-map-entity]").click()')
    wait.until(lambda _:js('return !!ONLINE_MEMORY_TEST.history'))
    settle()
    check('selected sighting has source history',js('return ONLINE_MEMORY_TEST.history.observations.length>0'))
    check('map click keeps video and timeline aligned',js('return Math.abs(document.getElementById("video").currentTime-ONLINE_MEMORY_TEST.memoryTime)<.15'))
    check('all interactions remain read only',js('return __writes.length===0'))
    check('no browser script errors',js('return __errors.length===0'))
    driver.set_window_size(390,844);time.sleep(.3)
    check('mobile no horizontal overflow',js('return document.documentElement.scrollWidth<=innerWidth+1'))
    (OUTPUT/'validation.json').write_text(json.dumps(dict(checks=checks,samples=samples),ensure_ascii=False,indent=2))
    print(json.dumps(dict(passed=len(checks),output=str(OUTPUT)),ensure_ascii=False))
finally:driver.quit()
