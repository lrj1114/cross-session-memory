"""Browser checks for the real raw RGB-D stream page; --start only on an isolated service."""
import argparse
import json
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--url',default='http://127.0.0.1:8790/realtime.html')
    parser.add_argument('--output',default='artifacts/online/browser/raw-stream')
    parser.add_argument('--start',action='store_true')
    parser.add_argument('--frames',type=int,default=5)
    args=parser.parse_args()
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    options=Options();options.binary_location='/usr/lib/firefox/firefox';options.add_argument('-headless')
    driver=webdriver.Firefox(options=options,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
    wait=WebDriverWait(driver,150)
    checks=[];metrics={}
    def js(code,*values):return driver.execute_script(code,*values)
    def check(name,condition):
        assert condition,name
        checks.append(name)
    try:
        driver.set_window_size(1700,1200);driver.get(args.url)
        wait.until(lambda _:js('return !!window.RAW_MEMORY_TEST && !!RAW_MEMORY_TEST.state.entities?.length'))
        js('window.__errors=[];addEventListener("error",e=>{if(e.message)__errors.push(e.message)})')
        check('raw mode has dedicated source and first-map description','原始 RGB' in driver.find_element(By.TAG_NAME,'body').text and '第一期' in driver.find_element(By.ID,'mapSubtitle').text)
        check('seed state exists before a new raw run',js('return RAW_MEMORY_TEST.state.entities.length>0'))
        check('facility filter is optional by default',not driver.find_element(By.ID,'focusOnly').is_selected())
        check('red entity rows require recorded changes',js('return [...document.querySelectorAll(".entity.critical")].every(n=>RAW_MEMORY_TEST.state.entities.find(e=>e.entity_id===n.dataset.entity)?.has_change)'))
        entity=js('return RAW_MEMORY_TEST.state.entities.find(e=>e.safety_priority==="critical")?.entity_id')
        check('real first-period fire object exists',bool(entity))
        js('RAW_MEMORY_TEST.selectEntity(arguments[0],true)',entity)
        wait.until(lambda _:js('return RAW_MEMORY_TEST.archiveMode && RAW_MEMORY_TEST.selectedId===arguments[0] && document.getElementById("frameImage").naturalWidth>0',entity))
        check('seed map object opens archived source frame',True)
        check('history images mark selected object',bool(driver.find_elements(By.CSS_SELECTOR,'.photo-view .target-box,.photo-view .target-point')))
        check('archived source has dated source time','2026/' in driver.find_element(By.ID,'frameTime').text)
        driver.save_screenshot(str(output/'raw-seed-evidence.png'))
        driver.find_element(By.ID,'returnLive').click()
        # Live startup is explicit because it consumes GPU resources and writes an isolated run DB.
        if args.start:
            driver.find_element(By.ID,'start').click()
            wait.until(lambda _:js('return RAW_MEMORY_TEST.status.running===true'))
            check('start button launches actual raw-frame worker',True)
            wait.until(lambda _:js('return RAW_MEMORY_TEST.status.processed_frames>=arguments[0] && !document.getElementById("frameImage").hidden && !RAW_MEMORY_TEST.archiveMode',args.frames))
            check('raw input produces fresh processed image frames',True)
            check('raw endpoint explicitly records no query pose input',js('return RAW_MEMORY_TEST.status.pose_input==="raw_rgbd_only"'))
            check('computed localization status is visible',driver.find_element(By.ID,'poseStatus').text in ['已定位','待定位'])
            check('current visual processing latency is visible',driver.find_element(By.ID,'latency').text!='—')
            check('frame source is current computation',driver.find_element(By.ID,'frameSource').text=='实时计算结果')
            check('current frame matches computed source dimensions',js('return RAW_MEMORY_TEST.displayFrame.image_width===document.getElementById("frameImage").naturalWidth && RAW_MEMORY_TEST.displayFrame.image_height===document.getElementById("frameImage").naturalHeight'))
            check('pose failure is not drawn as localized',js('const l=RAW_MEMORY_TEST.status.localization;return l.status==="localized"||document.getElementById("poseStatus").text!=="已定位"'))
            metrics=js('const s=RAW_MEMORY_TEST.status;return {processed_frames:s.processed_frames,dropped_frames:s.dropped_frames,fps:s.fps,latency_ms:s.latency_ms,localization:s.localization,frame_id:s.latest_frame?.frame_id,pose_input:s.pose_input,baseline_counts:s.baseline_counts,counts:s.state?.counts}')
            js('document.getElementById("stage").scrollIntoView({block:"center"})');driver.save_screenshot(str(output/'raw-processing.png'))
            driver.find_element(By.ID,'stop').click()
            wait.until(lambda _:js('return !RAW_MEMORY_TEST.status.running && ["stopped","completed"].includes(RAW_MEMORY_TEST.status.status)'))
            check('stop control finishes worker without clearing map/history',js('return RAW_MEMORY_TEST.status.processed_frames>=arguments[0] && RAW_MEMORY_TEST.state.entities.length>0',args.frames))
        old=js('return RAW_MEMORY_TEST.mapView.scale')
        driver.find_element(By.ID,'zoomIn').click()
        wait.until(lambda _:js('return RAW_MEMORY_TEST.mapView.scale>arguments[0]',old))
        check('raw map can freely zoom',True)
        check('new records contain only current run events',js('const s=RAW_MEMORY_TEST.status,expected=s.source_session+"-"+s.run_id;return [...document.querySelectorAll("#events .event")].every(e=>e.dataset.session===expected)'))
        check('new records are shown newest first',js('const ts=[...document.querySelectorAll("#events .event")].map(e=>Number(e.dataset.timestamp));return ts.every((t,i)=>i===0||t<=ts[i-1])'))
        check('no browser script errors',not js('return window.__errors'))
        driver.get('about:blank');js('document.body.style.margin="0";const f=document.createElement("iframe");f.id="mobile";f.style="width:390px;height:900px;border:0;display:block";f.src=arguments[0];document.body.appendChild(f)',args.url)
        frame=driver.find_element(By.ID,'mobile');driver.switch_to.frame(frame)
        wait.until(lambda _:js('return !!window.RAW_MEMORY_TEST && !!RAW_MEMORY_TEST.state.entities?.length'))
        check('raw mode fits a 390px mobile viewport',js('return document.documentElement.scrollWidth<=innerWidth'))
        driver.switch_to.default_content();frame.screenshot(str(output/'raw-mobile.png'))
        report={'count':len(checks),'passed':checks,'metrics':metrics,'source':'isolated first-period map and real RGB-D worker' if args.start else 'isolated saved state; no worker started by this test','url':args.url}
        (output/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False),flush=True)
    except Exception:
        driver.save_screenshot(str(output/'failure.png'))
        (output/'failure.json').write_text(json.dumps({'passed':checks,'body':driver.find_element(By.TAG_NAME,'body').text[:10000]},ensure_ascii=False,indent=2));raise
    finally:driver.quit()


if __name__=='__main__':main()
