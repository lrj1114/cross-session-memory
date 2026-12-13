"""Read-only checks/screenshots of the completed raw RGB-D acceptance branch."""
import argparse,json,time
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--url',default='http://127.0.0.1:8790/realtime.html');parser.add_argument('--output',default='artifacts/online/browser/raw-stream-final');args=parser.parse_args()
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    options=Options();options.binary_location='/usr/lib/firefox/firefox';options.add_argument('-headless')
    driver=webdriver.Firefox(options=options,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')));wait=WebDriverWait(driver,90);checks=[]
    def js(code,*values):return driver.execute_script(code,*values)
    def check(name,ok):
        assert ok,name
        checks.append(name)
    def select(eid):
        js('RAW_MEMORY_TEST.selectEntity(arguments[0],true)',eid)
        wait.until(lambda _:js('return RAW_MEMORY_TEST.archiveMode && RAW_MEMORY_TEST.selectedId===arguments[0] && RAW_MEMORY_TEST.displayFrame?.entity_id===arguments[0] && document.getElementById("frameImage").naturalWidth>0',eid))
        wait.until(lambda _:len(driver.find_elements(By.CSS_SELECTOR,'#detail .history'))>0)
    try:
        driver.set_window_size(1760,1250);driver.get(args.url)
        wait.until(lambda _:js('return window.RAW_MEMORY_TEST?.status.processed_frames===5935'))
        js('window.__errors=[];addEventListener("error",e=>{if(e.message)__errors.push(e.message)});window.__mutations=[];const originalFetch=fetch;window.fetch=(url,opts)=>{if(opts?.method&&opts.method!=="GET")__mutations.push(url);return originalFetch(url,opts)}')
        check('completed run is clearly labelled and worker is stopped',js('return RAW_MEMORY_TEST.status.status==="completed"&&!RAW_MEMORY_TEST.status.running&&document.getElementById("runStatus").textContent==="本轮处理完成"'))
        check('all 5935 actual source frames retained with zero dropped',js('return RAW_MEMORY_TEST.status.input_frames===5935&&RAW_MEMORY_TEST.status.dropped_frames===0'))
        check('complete per-frame time is displayed instead of callback-only time',js('return Number(document.getElementById("latency").textContent)===Math.round(RAW_MEMORY_TEST.status.frame_total_ms)&&document.getElementById("latencyDetail").textContent.includes("结果发布")'))
        check('throughput is measured below 10fps',js('return RAW_MEMORY_TEST.status.fps>7&&RAW_MEMORY_TEST.status.fps<10'))
        fire='entity-0990fa43a20bb6eb36d784df';select(fire)
        check('real latest fire evidence has the same entity box',js('return RAW_MEMORY_TEST.displayFrame.frame_id===3686&&RAW_MEMORY_TEST.displayFrame.boxes.some(b=>b.entity_id===arguments[0])',fire))
        check('fire annotation red follows changes rather than category',js('return !!document.querySelector("#frameOverlay .target-box.critical")===!!RAW_MEMORY_TEST.state.entities.find(e=>e.entity_id===arguments[0])?.has_change',fire))
        check('historical photos mark the selected target',bool(driver.find_elements(By.CSS_SELECTOR,'#detail .photo-view .target-box,#detail .photo-view .target-point')))
        check('history preserves absolute capture timestamps','2026/09/14' in driver.find_element(By.ID,'detail').text)
        driver.get_full_page_screenshot_as_file(str(output/'completed-fire-map-history.png'))
        driver.find_element(By.CSS_SELECTOR,'#detail .photo:last-child').click();wait.until(lambda _:driver.find_element(By.ID,'photoDialog').is_displayed())
        check('expanded source preserves the selected fire box',bool(driver.find_elements(By.CSS_SELECTOR,'#dialogOverlay .target-box')))
        driver.save_screenshot(str(output/'completed-fire-detail.png'));driver.find_element(By.ID,'closePhoto').click()
        drain='entity-131081b8fbaa6bf4cfa1ac7a';select(drain)
        detail=driver.find_element(By.ID,'detail').text
        check('reused drain preserves first-period and current-period dates','2026/08/13' in detail and '2026/09/14' in detail)
        check('reused drain current image carries the historical ID',js('return RAW_MEMORY_TEST.displayFrame.boxes.some(b=>b.entity_id===arguments[0])',drain))
        driver.get_full_page_screenshot_as_file(str(output/'completed-drain-cross-period-history.png'))
        check('viewing evidence does not restart or mutate the completed run',js('return __mutations.length===0&&RAW_MEMORY_TEST.status.processed_frames===5935&&!RAW_MEMORY_TEST.status.running'))
        check('new-record list excludes baseline session and is time ordered',js('const rows=[...document.querySelectorAll("#events .event")],s=RAW_MEMORY_TEST.status,sid=s.source_session+"-"+s.run_id;return rows.every((e,i)=>e.dataset.session===sid&&(i===0||Number(e.dataset.timestamp)<=Number(rows[i-1].dataset.timestamp)))'))
        check('no browser script errors',not js('return __errors'))
        metrics=js('const s=RAW_MEMORY_TEST.status;return {status:s.status,processed_frames:s.processed_frames,dropped_frames:s.dropped_frames,fps:s.fps,startup_s:s.startup_s,frame_total_ms:s.frame_total_ms,frame_total_p95_ms:s.frame_total_p95_ms,localized_frames:s.localized_frames}')
        report={'count':len(checks),'passed':checks,'metrics':metrics,'url':args.url,'mode':'read-only completed actual full run; worker never started by this test'}
        (output/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False))
    except Exception:
        driver.save_screenshot(str(output/'failure.png'));raise
    finally:driver.quit()
if __name__=='__main__':main()
