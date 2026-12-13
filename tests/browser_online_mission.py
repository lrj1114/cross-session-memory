"""Browser acceptance for mission selection, evidence labels and timestamped history.

Run only against an isolated ReplayController; this test rewinds its replay branch.
"""
import argparse
import json
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import Select, WebDriverWait


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8790/')
    parser.add_argument('--output', default='/tmp/park-memory-mission-ui/browser')
    parser.add_argument('--require-boxes', action='store_true')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    options = Options()
    options.binary_location = '/usr/lib/firefox/firefox'
    options.add_argument('-headless')
    driver = webdriver.Firefox(options=options, service=Service(str(
        Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
    wait = WebDriverWait(driver, 120)
    checks, metrics = [], {}

    def check(name, condition):
        assert condition, name
        checks.append(name)

    def js(script, *values):
        return driver.execute_script(script, *values)

    def seek(at):
        js('const v=document.getElementById("video");if(ONLINE_MEMORY_TEST.playbackWanted)document.getElementById("playButton").click();v.currentTime=arguments[0];ONLINE_MEMORY_TEST.queueTime(arguments[0],true)', at)
        wait.until(lambda _: js('return !ONLINE_MEMORY_TEST.busy && Math.abs(ONLINE_MEMORY_TEST.memoryTime-arguments[0])<.25', at))

    try:
        driver.set_window_size(1600, 1200)
        driver.get(args.url)
        wait.until(lambda _: js('return !!window.ONLINE_MEMORY_TEST'))
        js('window.__errors=[];addEventListener("error",e=>{if(e.message)__errors.push(e.message)})')
        wait.until(lambda _: js('return document.getElementById("video").readyState>=2'))
        check('localization source disclosed', '预先对齐' in driver.find_element(By.ID, 'positionSource').text)
        check('mission selector available', set(x.get_attribute('value') for x in driver.find_elements(By.CSS_SELECTOR, '#missionSelect option')) == {'all', 'safety'})
        driver.find_element(By.ID, 'resetButton').click()
        wait.until(lambda _: js('return !ONLINE_MEMORY_TEST.busy && ONLINE_MEMORY_TEST.memoryTime===0'))
        Select(driver.find_element(By.ID, 'missionSelect')).select_by_value('all')
        wait.until(lambda _: js('return !document.getElementById("missionSelect").disabled && ONLINE_MEMORY_TEST.snapshot.replay.mission==="all"'))
        seek(60)
        before = js('return {time:ONLINE_MEMORY_TEST.memoryTime,count:ONLINE_MEMORY_TEST.snapshot.counts.observations,reused:ONLINE_MEMORY_TEST.snapshot.replay.reused_entity_ids}')
        check('real replay reuses historical IDs', bool(before['reused']))
        check('mission reason breakdown exists', js('return !!ONLINE_MEMORY_TEST.snapshot.replay.pending_reasons.length'))
        js('document.querySelector(".mission-diagnostics").open=true')
        check('pending reasons visible in Chinese', '身份依据不足' in driver.find_element(By.ID, 'pendingReasons').text)
        check('other category uses meaningful names', js('return [...document.querySelectorAll(".entity-title>span:first-child")].every(x=>x.textContent!=="其他对象")'))
        Select(driver.find_element(By.ID, 'missionSelect')).select_by_value('safety')
        wait.until(lambda _: js('return !document.getElementById("missionSelect").disabled && ONLINE_MEMORY_TEST.snapshot.replay.mission==="safety"'))
        check('mission switch preserves current cursor', abs(js('return ONLINE_MEMORY_TEST.memoryTime')-before['time']) < .1)
        check('mission switch preserves past observations', js('return ONLINE_MEMORY_TEST.snapshot.counts.observations') == before['count'])
        seek(120)
        check('safety mission defers non-priority inputs', js('return ONLINE_MEMORY_TEST.snapshot.replay.mission_stats.deferred>0'))
        eid = before['reused'][0]
        js('ONLINE_MEMORY_TEST.loadEntity(arguments[0])', eid)
        wait.until(lambda _: js('return !!ONLINE_MEMORY_TEST.history && ONLINE_MEMORY_TEST.selectedId===arguments[0]', eid))
        check('history timestamps contain full year and timezone', '2026/' in driver.find_element(By.ID, 'entityDetail').text and '北京时间' in driver.find_element(By.ID, 'entityDetail').text)
        check('history includes position estimate', '位置估计' in driver.find_element(By.ID, 'entityDetail').text)
        check('name provenance shown', '名称来源' in driver.find_element(By.ID, 'entityDetail').text)
        check('same ID highlighted on map', eid[-8:] in driver.find_element(By.ID, 'selectedMapNote').text)
        driver.save_screenshot(str(output/'mission-history-desktop.png'))
        seek(400)
        driver.find_element(By.ID, 'showBoxesButton').click()
        wait.until(lambda _: js('return ONLINE_MEMORY_TEST.evidenceMode && !document.getElementById("showBoxesButton").disabled'))
        overlay = js('return ONLINE_MEMORY_TEST.evidenceFrame')
        if overlay:
            wait.until(lambda _: js('return document.getElementById("evidenceStill").naturalWidth>0'))
            check('evidence frame opens without rewinding memory', js('return ONLINE_MEMORY_TEST.evidenceMode && Math.abs(ONLINE_MEMORY_TEST.memoryTime-400)<.25'))
            check('evidence annotation source disclosed', any(word in driver.find_element(By.ID, 'overlayStatus').text for word in ('对象候选框', '分割候选框', '原始观测点')))
            boxes = driver.find_elements(By.CSS_SELECTOR, '.evidence-box[data-entity],.evidence-point[data-entity]')
            check('evidence annotation has a linked entity ID', bool(boxes))
            if args.require_boxes:
                check('real endpoint segmentation boxes present', bool(driver.find_elements(By.CSS_SELECTOR, '.evidence-box')))
            target = boxes[0].get_attribute('data-entity')
            boxes[0].click()
            wait.until(lambda _: js('return ONLINE_MEMORY_TEST.selectedId===arguments[0] && !!ONLINE_MEMORY_TEST.history', target))
            check('clicking annotation opens matching history', js('return ONLINE_MEMORY_TEST.history.entity.entity_id===arguments[0]', target))
            check('selected annotation and map share ID', target[-8:] in driver.find_element(By.ID, 'selectedMapNote').text)
            driver.execute_script('window.scrollTo(0,0)')
            driver.save_screenshot(str(output/'mission-evidence-desktop.png'))
            driver.find_element(By.ID, 'evidenceFrameButton').click()
            check('return to video preserves playback time', js('return !ONLINE_MEMORY_TEST.evidenceMode && Math.abs(document.getElementById("video").currentTime-400)<.25'))
            check('stale annotation hidden outside evidence time', not driver.find_elements(By.CSS_SELECTOR, '#entityOverlay .evidence-box,#entityOverlay .evidence-point'))
            driver.find_element(By.ID, 'showBoxesButton').click()
            wait.until(lambda _: js('return ONLINE_MEMORY_TEST.evidenceMode && !ONLINE_MEMORY_TEST.busy && Math.abs(ONLINE_MEMORY_TEST.memoryTime-400)<.25 && !!ONLINE_MEMORY_TEST.history'))
            check('one-click safety example reads archived source evidence', js('return ONLINE_MEMORY_TEST.evidenceFrame.archive===true && document.getElementById("evidenceStill").naturalWidth>0'))
            check('one-click example prioritizes fire equipment', js('return ONLINE_MEMORY_TEST.history.entity.safety_priority==="critical"'))
            check('evidence clock is distinct from replay cursor', driver.find_element(By.ID, 'videoClock').text.startswith('证据 ') and driver.find_element(By.ID, 'currentTime').text == '06:40')
            check('machine identity association is explicitly provisional', '机器关联候选，身份尚未独立确认' in driver.find_element(By.ID, 'entityDetail').text)
            check('evidence source time is shown in history', '观测 ' in driver.find_element(By.ID, 'entityDetail').text)
            driver.find_element(By.ID, 'jumpHistory').click()
            wait.until(lambda _: js('const p=document.getElementById("entityDetail"),h=p.querySelector(".history-heading");return h.getBoundingClientRect().top>=p.getBoundingClientRect().top-1 && h.getBoundingClientRect().top<p.getBoundingClientRect().bottom-20'))
            check('timestamped state timeline is directly reachable', driver.find_element(By.CSS_SELECTOR, '.history-row .time').is_displayed())
            driver.execute_script('document.getElementById("videoStage").scrollIntoView({block:"center"})')
            driver.save_screenshot(str(output/'mission-priority-link.png'))
            driver.find_element(By.ID, 'evidenceFrameButton').click()
        elif args.require_boxes:
            check('overlay evidence returned', False)
        metrics.update(js('return {render:ONLINE_MEMORY_TEST.renderMetrics,mission:ONLINE_MEMORY_TEST.snapshot.replay.mission_stats,pending:ONLINE_MEMORY_TEST.snapshot.replay.pending_reasons}'))
        check('no browser script errors', not js('return window.__errors'))
        driver.get('about:blank')
        js('document.body.style.margin="0";const f=document.createElement("iframe");f.id="mobile";f.style="width:390px;height:900px;border:0;display:block";f.src=arguments[0];document.body.appendChild(f)', args.url)
        frame = driver.find_element(By.ID, 'mobile')
        driver.switch_to.frame(frame)
        wait.until(lambda _: js('return !!window.ONLINE_MEMORY_TEST'))
        check('mobile width is 390 CSS pixels', js('return innerWidth===390'))
        check('mobile has no horizontal overflow', js('return document.documentElement.scrollWidth<=innerWidth'))
        check('mission mode survives fresh browser load', Select(driver.find_element(By.ID, 'missionSelect')).first_selected_option.get_attribute('value') == 'safety')
        driver.switch_to.default_content()
        frame.screenshot(str(output/'mission-mobile.png'))
        report = {'passed': checks, 'count': len(checks), 'metrics': metrics, 'url': args.url, 'source': 'isolated local replay; Firefox headless'}
        (output/'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps(report, ensure_ascii=False))
    except Exception:
        driver.save_screenshot(str(output/'failure.png'))
        (output/'failure.json').write_text(json.dumps({'passed': checks, 'body': driver.find_element(By.TAG_NAME, 'body').text[:10000]}, ensure_ascii=False, indent=2))
        raise
    finally:
        driver.quit()


if __name__ == '__main__':
    main()
