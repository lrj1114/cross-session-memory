"""Read-only presentation regression against prepared, real replay records."""
import argparse
import json
from pathlib import Path
import time
from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8792/')
    parser.add_argument('--output', default='artifacts/online/browser/saved-replay')
    args = parser.parse_args()
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    options = Options(); options.add_argument('-headless'); options.binary_location='/usr/lib/firefox/firefox'
    driver = webdriver.Firefox(options=options, service=Service(str(
        Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
    wait = WebDriverWait(driver, 90)
    checks = []
    def js(code, *values): return driver.execute_script(code, *values)
    def check(name, condition):
        assert condition, name
        checks.append(name)
    def settle(target=None):
        wait.until(lambda _: js('return !ONLINE_MEMORY_TEST.busy&&!document.getElementById("video").seeking') and
                   (target is None or abs(js('return ONLINE_MEMORY_TEST.memoryTime')-target)<.12))
    def seek(at):
        js('const s=document.getElementById("seek");s.value=arguments[0];s.dispatchEvent(new Event("input"));s.dispatchEvent(new Event("change"))', at)
        settle(at)
    try:
        driver.set_window_size(1700, 1250)
        driver.get(args.url)
        deadline=time.time()+900
        while not js('return !!window.ONLINE_MEMORY_TEST'):
            if time.time()>deadline: raise AssertionError('saved records not ready')
            if js('return !document.getElementById("playbackError").hidden'):
                raise AssertionError(js('return document.getElementById("playbackErrorText").textContent'))
            time.sleep(1)
        wait.until(lambda _:js('return document.getElementById("video").readyState>=2'))
        js('window.__writes=[];window.__errors=[];addEventListener("error",e=>__errors.push(e.message));const original=window.fetch;window.fetch=(url,opts={})=>{if(opts.method==="POST")__writes.push(url);return original(url,opts)}')
        check('saved result mode', js('return ONLINE_MEMORY_TEST.snapshot.replay.mode==="saved_readonly"'))
        check('processing policy is read only', js('return document.getElementById("missionSelect").disabled'))
        samples={}
        for at in (533, 25, 200, 0, 533):
            seek(at)
            check('video and slider match '+str(at), js('return Math.abs(document.getElementById("video").currentTime-arguments[0])<.12&&Math.abs(Number(document.getElementById("seek").value)-arguments[0])<.12',at))
            state=js('const r=ONLINE_MEMORY_TEST.snapshot.replay;return {camera:r.camera_position,frames:r.processed_frames,observations:ONLINE_MEMORY_TEST.snapshot.counts.observations}')
            if at in samples: check('revisiting time restores same map and counts',samples[at]==state)
            samples[at]=state
        check('camera changes with video time',samples[25]['camera']!=samples[200]['camera'])
        check('rewind restores baseline',samples[0]['frames']<=1 and samples[533]['frames']>0)
        # Input without releasing the slider also updates the map.
        js('const s=document.getElementById("seek");s.value=140;s.dispatchEvent(new Event("input"))')
        settle(140)
        check('map updates while dragging',abs(js('return ONLINE_MEMORY_TEST.memoryTime')-140)<.12)
        js('document.getElementById("seek").dispatchEvent(new Event("change"))')
        settle(140)
        seek(533)
        target=js('const r=ONLINE_MEMORY_TEST.snapshot.replay,ids=new Set([...r.reused_entity_ids,...r.created_entity_ids]);return ONLINE_MEMORY_TEST.mapHits.find(h=>ids.has(h.id))')
        check('current period entity visible on map',bool(target))
        js('const c=document.getElementById("map"),r=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent("click",{clientX:r.left+arguments[0],clientY:r.top+arguments[1],bubbles:true}))',target['x'],target['y'])
        if target.get('cluster'):
            js('document.querySelector("[data-map-entity]").click()')
        wait.until(lambda _:js('return !!ONLINE_MEMORY_TEST.history'))
        wait.until(lambda _:js('return !ONLINE_MEMORY_TEST.busy'))
        time.sleep(.5)
        check('map click selects a video observation',js('const h=ONLINE_MEMORY_TEST.history;return h.evidence_frames.some(f=>f.same_replay_session&&Math.abs(f.offset_s-document.getElementById("video").currentTime)<.15)'))
        settle()
        check('map click also moves timeline',js('return Math.abs(ONLINE_MEMORY_TEST.memoryTime-document.getElementById("video").currentTime)<.15&&Math.abs(Number(document.getElementById("seek").value)-document.getElementById("video").currentTime)<.15'))
        check('video stays visible after map click',js('return document.getElementById("video").style.visibility!=="hidden"&&!ONLINE_MEMORY_TEST.evidenceMode'))
        driver.save_screenshot(str(output/'map-video-timeline.png'))
        before=js('return document.getElementById("video").currentTime')
        js('document.querySelector(".evidence-photo button").click()')
        check('history photograph opens independently',js('return document.getElementById("imageDialog").open&&document.getElementById("video").style.visibility!=="hidden"'))
        check('photograph leaves video and timeline aligned',js('return Math.abs(document.getElementById("video").currentTime-arguments[0])<.01&&Math.abs(Number(document.getElementById("seek").value)-arguments[0])<.15',before))
        js('document.getElementById("closeImage").click()')
        js('document.getElementById("playButton").click()')
        time.sleep(1.5)
        js('document.getElementById("playButton").click()')
        settle()
        check('saved playback advances without ingestion',js('return document.getElementById("video").currentTime>arguments[0]+.5',before))
        js('document.getElementById("resetButton").click()');settle(0)
        check('return to start selects saved baseline',js('return ONLINE_MEMORY_TEST.snapshot.replay.processed_frames<=1'))
        check('all interactions issued zero writes',js('return __writes.length===0'))
        check('no browser errors',js('return __errors.length===0'))
        driver.set_window_size(390, 844)
        check('mobile has no horizontal overflow',js('return document.documentElement.scrollWidth<=innerWidth+1'))
        driver.save_screenshot(str(output/'mobile.png'))
        (output/'validation.json').write_text(json.dumps({'checks':checks,'samples':samples},ensure_ascii=False,indent=2))
        print(json.dumps({'passed':len(checks),'output':str(output)},ensure_ascii=False))
    finally: driver.quit()

if __name__=='__main__': main()
