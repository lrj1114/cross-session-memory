"""UI parity checks using retained live results; never launches a GPU worker."""
import json,time
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait
out=Path('artifacts/online/browser/realtime-unified');out.mkdir(parents=True,exist_ok=True)
options=Options();options.binary_location='/usr/lib/firefox/firefox';options.add_argument('-headless')
driver=webdriver.Firefox(options=options,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait=WebDriverWait(driver,60);checks=[]
def js(code,*args):return driver.execute_script(code,*args)
def check(label,condition):
    assert condition,label
    checks.append(label);print(label,flush=True)
try:
    driver.set_window_size(1800,1400)
    driver.get('http://127.0.0.1:8766/online/realtime.html')
    check('script parses',js('try{new Function(document.scripts[0].textContent);return true}catch(e){return e.message}') is True)
    wait.until(lambda _:js('return window.RAW_MEMORY_TEST?.status.processed_frames>0 && RAW_MEMORY_TEST.mapContext?.available && RAW_MEMORY_TEST.mapReady'))
    js('window.__original=structuredClone(RAW_MEMORY_TEST.status);window.__writes=[];window.__errors=[];const original=fetch;window.fetch=(u,o={})=>{if(o.method&&o.method!=="GET")__writes.push(u);return original(u,o)};addEventListener("error",e=>__errors.push(e.message))')
    check('same navigation has separate modes',js('return document.querySelector(".nav .active").textContent.includes("实时接入")&&document.querySelector(".mode-info").textContent.includes("回看")'))
    check('live map is native first-session only',js('return RAW_MEMORY_TEST.mapContext.source_scope==="historical_first_session_only"&&RAW_MEMORY_TEST.mapContext.coordinate_frame===RAW_MEMORY_TEST.state.coordinate_frame'))
    check('historical-only entities are hidden',js('return RAW_MEMORY_TEST.mapHits.every(h=>RAW_MEMORY_TEST.state.entities.find(e=>e.entity_id===h.id)?.observed_this_run)'))
    check('red means recorded changes',js('return [...document.querySelectorAll(".entity.critical")].every(n=>RAW_MEMORY_TEST.state.entities.find(e=>e.entity_id===n.dataset.entity)?.has_change)'))
    check('model limitations visible',js('return document.querySelector(".recognition").textContent.includes("Grounding DINO Tiny")&&document.querySelector(".recognition").textContent.includes("640×360")'))
    check('real throughput and skipped frames retained',js('return Number(document.getElementById("fps").textContent)===Number(RAW_MEMORY_TEST.status.fps.toFixed(1))&&document.getElementById("runDescription").textContent.includes("跳过")'))
    check('old run does not invent a camera cone',js('return RAW_MEMORY_TEST.state.camera||RAW_MEMORY_TEST.cameraDisplay===null'))
    old=js('return RAW_MEMORY_TEST.mapView.scale');driver.find_element('id','zoomIn').click()
    wait.until(lambda _:js('return RAW_MEMORY_TEST.mapView.scale>arguments[0]',old))
    check('map zoom works',True)
    eid=js('return RAW_MEMORY_TEST.state.entities.find(e=>e.observed_this_run)?.entity_id')
    js('RAW_MEMORY_TEST.selectEntity(arguments[0],true)',eid)
    wait.until(lambda _:js('return RAW_MEMORY_TEST.archiveMode&&document.querySelectorAll("#detail .history .photo").length>0'))
    check('every displayed state has its own image or missing-image label',js('return document.querySelectorAll("#detail .history").length===document.querySelectorAll("#detail .history .photo").length'))
    check('history includes translation and source English',js('return document.querySelectorAll("#detail .history .description-zh").length>0&&document.querySelector("#detail").textContent.includes("英文原始描述")'))
    check('history view explicitly distinguishes latest live map',js('return document.getElementById("mapNote").textContent.includes("最新状态")'))
    before=js('return RAW_MEMORY_TEST.status.processed_frames')
    js('document.querySelector("#detail .history .photo").click()')
    wait.until(lambda _:js('return document.getElementById("photoDialog").open'))
    check('historical image enlarges with its annotation',js('return document.querySelector("#dialogOverlay").children.length>0'))
    driver.find_element('id','closePhoto').click();driver.find_element('id','returnLive').click();driver.find_element('id','fit').click()
    driver.save_screenshot(str(out/'realtime-campus-and-history.png'))
    # Browser-only fixture validates rendering; no source pose or server state is altered.
    js('RAW_MEMORY_TEST.stopPolling();const s=structuredClone(__original);s.state.camera={source:"current_raw_rgbd_pose",forward:[1,0],hfov_deg:90};RAW_MEMORY_TEST.applyStatus(s)')
    wait.until(lambda _:js('return RAW_MEMORY_TEST.cameraDisplay?.source==="current_raw_rgbd_pose"'))
    check('current-pose cone uses supplied horizontal FOV',js('return RAW_MEMORY_TEST.cameraDisplay.hfov_deg===90&&RAW_MEMORY_TEST.cameraDisplay.range_m===10'))
    js('document.getElementById("fanRange").value="15";document.getElementById("fanRange").dispatchEvent(new Event("change"))')
    wait.until(lambda _:js('return RAW_MEMORY_TEST.cameraDisplay.range_m===15'))
    check('view distance selector works',True)
    js('RAW_MEMORY_TEST.applyStatus(__original)');time.sleep(.2)
    check('reading history did not start or change processing',js('return __writes.length===0&&RAW_MEMORY_TEST.status.processed_frames===arguments[0]',before))
    check('no browser script errors',js('return __errors.length===0'))
    driver.set_window_size(390,1000);time.sleep(.4)
    check('mobile has no horizontal overflow',js('return document.documentElement.scrollWidth<=innerWidth'))
    driver.save_screenshot(str(out/'mobile.png'))
    (out/'validation.json').write_text(json.dumps({'checks':checks,'note':'Read-only real retained branch; current-camera rendering uses browser-only fixture'},ensure_ascii=False,indent=2))
    print('passed',len(checks))
except Exception:
    driver.save_screenshot(str(out/'failure.png'));print(driver.find_element('tag name','body').text[:5000]);raise
finally:driver.quit()
