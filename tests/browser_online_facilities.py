"""UI regression for facilities, annotated history, map navigation and read-only evidence.

Only run against an isolated replay branch: preparation advances that branch to 533s.
"""
import argparse
import gzip
import json
import time
import urllib.request
from pathlib import Path

from selenium import webdriver
from selenium.webdriver import ActionChains
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8790/')
    parser.add_argument('--output', default='artifacts/online/browser/facilities')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    def api(path, body=None):
        payload = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(args.url.rstrip('/')+'/api'+path, data=payload,
                                     headers={'Content-Type': 'application/json', 'Accept-Encoding': 'gzip'})
        with urllib.request.urlopen(req, timeout=180) as response:
            raw = response.read()
            return json.loads(gzip.decompress(raw) if response.headers.get('Content-Encoding') == 'gzip' else raw)

    api('/replay/mission', {'mission': 'safety'})
    prepared = api('/replay/advance', {'time': 533})
    print('Prepared isolated replay at 533 seconds', flush=True)
    options = Options()
    options.binary_location = '/usr/lib/firefox/firefox'
    options.add_argument('-headless')
    driver = webdriver.Firefox(options=options, service=Service(str(
        Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
    wait = WebDriverWait(driver, 90)
    checks = []
    metrics = {}

    def js(script, *values):
        return driver.execute_script(script, *values)

    def check(name, condition):
        assert condition, name
        checks.append(name)

    def click(id):
        driver.find_element(By.ID, id).click()

    def settle():
        wait.until(lambda _: js('return !ONLINE_MEMORY_TEST.busy && !document.getElementById("video").seeking'))

    def same_cursor(before):
        return abs(js('return ONLINE_MEMORY_TEST.memoryTime')-before['time']) < .01 and js('return ONLINE_MEMORY_TEST.snapshot.replay.processed_frames') == before['frames']

    try:
        driver.set_window_size(1700, 1250)
        driver.get(args.url)
        wait.until(lambda _: js('return !!window.ONLINE_MEMORY_TEST'))
        wait.until(lambda _: js('return document.getElementById("video").readyState>=2'))
        settle()
        check('late replay preparation is active', abs(js('return ONLINE_MEMORY_TEST.memoryTime')-533)<.01)
        js('window.__errors=[];window.__evidenceWrites=[];addEventListener("error",e=>{if(e.message)__errors.push(e.message)});const originalFetch=window.fetch;window.fetch=(input,opts={})=>{if(opts.method==="POST")__evidenceWrites.push(String(input));return originalFetch(input,opts)}')
        before = js('return {time:ONLINE_MEMORY_TEST.memoryTime,frames:ONLINE_MEMORY_TEST.snapshot.replay.processed_frames,count:ONLINE_MEMORY_TEST.snapshot.counts.observations,video:document.getElementById("video").currentTime}')
        check('safety view defaults to facility focus', js('return document.getElementById("taskOnly").checked && ONLINE_MEMORY_TEST.snapshot.replay.mission==="safety"'))
        check('ordinary wheel and sky entities absent from focused list', js('return [...document.querySelectorAll(".entity")].every(x=>{const id=x.dataset.entity,e=ONLINE_MEMORY_TEST.snapshot.entities.find(e=>e.entity_id===id);return ["critical","focus"].includes(e.safety_priority)})'))
        check('fire infrastructure has red map markers', js('return ONLINE_MEMORY_TEST.mapHits.some(h=>h.critical&&h.color==="#cb4545")'))
        check('red legend explains mission importance', '非告警' in driver.find_element(By.CSS_SELECTOR, '.map-legend').text)

        started = time.monotonic()
        click('showBoxesButton')
        wait.until(lambda _: js('return !document.getElementById("showBoxesButton").disabled && ONLINE_MEMORY_TEST.evidenceMode && ONLINE_MEMORY_TEST.history'))
        wait.until(lambda _: js('return document.getElementById("evidenceStill").naturalWidth>0'))
        metrics['example_ms'] = round((time.monotonic()-started)*1000)
        check('late example opens without memory rewind', same_cursor(before))
        check('late example preserves video position', abs(js('return document.getElementById("video").currentTime')-before['video'])<.02)
        check('late example does not trigger sync failure', not js('return ONLINE_MEMORY_TEST.failed'))
        check('late example chooses fire equipment', js('return ONLINE_MEMORY_TEST.history.entity.safety_priority==="critical"'))
        check('late example has target annotation with matching ID', js('return [...document.querySelectorAll("#entityOverlay [data-entity]")].some(x=>x.dataset.entity===ONLINE_MEMORY_TEST.selectedId)'))
        check('example and ID inspection uses no POST requests', not js('return window.__evidenceWrites'))
        check('history thumbnails mark the selected target', js('return document.querySelectorAll(".evidence-photo .photo-annotation .evidence-box,.evidence-photo .photo-annotation .evidence-point").length>=2'))
        check('thumbnail target label identifies selected entity', js('return [...document.querySelectorAll(".photo-target")].every(x=>x.textContent.includes(ONLINE_MEMORY_TEST.selectedId.slice(-8)))'))
        js('document.getElementById("videoStage").scrollIntoView({block:"center"})')
        driver.save_screenshot(str(output/'fire-evidence-and-map.png'))
        js('document.getElementById("entityDetail").scrollTop=0;document.querySelector(".comparison").scrollIntoView({block:"center"})')
        driver.save_screenshot(str(output/'annotated-history.png'))
        driver.find_element(By.CSS_SELECTOR, '.evidence-photo button').click()
        wait.until(lambda _: js('return document.getElementById("imageDialog").open && document.getElementById("dialogImage").naturalWidth>0'))
        check('expanded history image retains target annotation', js('return !!document.querySelector("#dialogOverlay .evidence-box,#dialogOverlay .evidence-point")'))
        driver.save_screenshot(str(output/'expanded-target.png'))
        click('closeImage')

        # Zoom buttons and wheel operate on real canvas state; drag must not select an entity.
        js('document.getElementById("mapWrap").scrollIntoView({block:"center"})')
        scale = js('return ONLINE_MEMORY_TEST.mapView.scale')
        click('zoomIn')
        wait.until(lambda _: js('return ONLINE_MEMORY_TEST.mapView.scale>arguments[0]*1.2', scale))
        check('map zoom-in button changes scale', True)
        larger = js('return ONLINE_MEMORY_TEST.mapView.scale')
        canvas = driver.find_element(By.ID, 'map')
        js('const c=document.getElementById("map"),r=c.getBoundingClientRect();c.dispatchEvent(new WheelEvent("wheel",{deltaY:100,clientX:r.left+r.width*.4,clientY:r.top+r.height*.4,cancelable:true,bubbles:true}))')
        wait.until(lambda _: js('return ONLINE_MEMORY_TEST.mapView.scale<arguments[0]', larger))
        check('map wheel zoom changes scale', True)
        old = js('return {view:ONLINE_MEMORY_TEST.mapView,selected:ONLINE_MEMORY_TEST.selectedId}')
        ActionChains(driver).move_to_element(canvas).click_and_hold().move_by_offset(90, 35).release().perform()
        wait.until(lambda _: js('return Math.abs(ONLINE_MEMORY_TEST.mapView.cx-arguments[0])>.1', old['view']['cx']))
        check('map drag pans view', True)
        check('map drag does not click through to another entity', js('return ONLINE_MEMORY_TEST.selectedId')==old['selected'])
        check('manual map navigation disables camera follow', driver.find_element(By.ID, 'followButton').get_attribute('aria-pressed')=='false')
        click('fitButton')
        wait.until(lambda _: js('return document.getElementById("mapScope").textContent==="历史地图坐标系"'))
        check('fit button restores whole-map extent', True)

        # Pick a real map point with a different identity; calculate nearest overlap consistently.
        target = js('const a=ONLINE_MEMORY_TEST.mapHits.filter(h=>h.critical&&h.id!==ONLINE_MEMORY_TEST.selectedId);return a.find(h=>ONLINE_MEMORY_TEST.mapHits.filter(k=>Math.hypot(k.x-h.x,k.y-h.y)<2).length===1)||a[0]')
        check('second fire entity exists for reverse-link test', bool(target))
        js('const c=document.getElementById("map"),r=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent("click",{clientX:r.left+arguments[0],clientY:r.top+arguments[1],bubbles:true}))', target['x'],target['y'])
        wait.until(lambda _: js('return ONLINE_MEMORY_TEST.selectedId===arguments[0] && ONLINE_MEMORY_TEST.history?.entity.entity_id===arguments[0] && ONLINE_MEMORY_TEST.evidenceMode && [...document.querySelectorAll("#entityOverlay [data-entity]")].some(x=>x.dataset.entity===arguments[0])', target['id']))
        check('map click selects corresponding source image and target ID', True)
        check('map click preserves replay and memory cursor', same_cursor(before))
        check('map-selected photo is authorized stored evidence', js('return ONLINE_MEMORY_TEST.evidenceFrame.archive===true && ONLINE_MEMORY_TEST.evidenceFrame.image_width>0'))
        driver.save_screenshot(str(output/'map-to-source.png'))
        click('evidenceFrameButton')
        check('return to video restores same playback position', js('return !ONLINE_MEMORY_TEST.evidenceMode') and abs(js('return document.getElementById("video").currentTime')-before['video'])<.02)
        click('showReuseButton')
        wait.until(lambda _: js('return !document.getElementById("showReuseButton").disabled'))
        check('old-ID example also preserves late replay position', same_cursor(before))
        check('all evidence navigation remains read-only', not js('return window.__evidenceWrites'))
        check('no browser script errors', not js('return window.__errors'))
        count = js('return document.querySelectorAll("#entityList .entity").length')
        click('taskOnly')
        check('context toggle exposes additional stored objects', js('return document.querySelectorAll("#entityList .entity").length')>=count)
        click('taskOnly')
        metrics.update({'late_cursor':before,'critical_map_points':js('return ONLINE_MEMORY_TEST.mapHits.filter(h=>h.critical).length'),'mission':js('return ONLINE_MEMORY_TEST.snapshot.replay.mission_stats')})

        driver.get('about:blank')
        js('document.body.style.margin="0";const f=document.createElement("iframe");f.id="mobile";f.style="width:390px;height:900px;border:0;display:block";f.src=arguments[0];document.body.appendChild(f)',args.url)
        frame=driver.find_element(By.ID,'mobile')
        driver.switch_to.frame(frame)
        wait.until(lambda _: js('return !!window.ONLINE_MEMORY_TEST'))
        check('mobile has no horizontal overflow', js('return document.documentElement.scrollWidth<=innerWidth'))
        check('mobile map has accessible zoom controls', driver.find_element(By.ID,'zoomIn').get_attribute('aria-label')=='放大地图')
        driver.switch_to.default_content()
        frame.screenshot(str(output/'mobile-facilities.png'))
        report={'count':len(checks),'passed':checks,'metrics':metrics,'url':args.url,'source':'isolated real replay branch, Firefox headless'}
        (output/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print(json.dumps(report,ensure_ascii=False),flush=True)
    except Exception:
        driver.save_screenshot(str(output/'failure.png'))
        (output/'failure.json').write_text(json.dumps({'passed':checks,'body':driver.find_element(By.TAG_NAME,'body').text[:12000]},ensure_ascii=False,indent=2))
        raise
    finally:
        driver.quit()


if __name__=='__main__':
    main()
