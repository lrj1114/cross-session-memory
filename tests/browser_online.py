"""Exercise the real clock-driven replay service (run without other replay clients).

Uses only the isolated replay branch; reset never affects baseline/live databases.
PYTHONPATH=/tmp/park-memory-browser-deps .venv/bin/python tests/browser_online.py
"""
import argparse
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import Select, WebDriverWait


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8768/')
    parser.add_argument('--output', default='/tmp/park-memory-online-browser')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    options = Options()
    options.binary_location = '/usr/lib/firefox/firefox'
    options.add_argument('-headless')
    driver = webdriver.Firefox(options=options, service=Service(str(
        Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
    wait = WebDriverWait(driver, 120)
    checks, checkpoints = [], []

    def check(name, condition):
        assert condition, name
        checks.append(name)

    def state():
        return driver.execute_script('return ONLINE_MEMORY_TEST.snapshot')

    def idle_at(t):
        return driver.execute_script(
            'return !ONLINE_MEMORY_TEST.busy && Math.abs(ONLINE_MEMORY_TEST.snapshot.replay.time-arguments[0])<.25', t)

    def pause():
        # During a sync hold the video element is already paused. The control
        # also cancels its pending automatic resume, exactly as a user would.
        driver.execute_script('if(ONLINE_MEMORY_TEST.playbackWanted||!document.getElementById("video").paused)document.getElementById("playButton").click()')

    def seek(t):
        pause()
        driver.execute_script('const v=document.getElementById("video");v.currentTime=arguments[0];ONLINE_MEMORY_TEST.queueTime(arguments[0],true)', t)
        wait.until(lambda _: idle_at(t))

    try:
        driver.set_window_size(1600, 1200)
        driver.get(args.url)
        wait.until(lambda _: driver.execute_script('return !!window.ONLINE_MEMORY_TEST'))
        desktop_viewport = driver.execute_script('return [innerWidth,innerHeight]')
        manifest = driver.execute_script('return ONLINE_MEMORY_TEST.manifest')
        driver.execute_script('window.__onlineErrors=[];window.addEventListener("error",e=>{if(e.message)window.__onlineErrors.push(e.message)})')
        wait.until(lambda _: driver.execute_script('return document.getElementById("video").readyState>=2'))
        driver.find_element(By.ID, 'resetButton').click()
        wait.until(lambda _: idle_at(0))
        initial = state()
        base = manifest['baseline_counts']
        sid = manifest['last_session']
        check('zero cursor has historical baseline only', initial['counts']['observations'] == base['observations'])
        check('zero cursor has no latest entity state', not any(e.get('last_session_id') == sid for e in initial['entities']))
        check('initial current-period events empty', '尚未写入本期历史' in driver.find_element(By.ID, 'eventList').text)
        check('initial future identities hidden', not initial['replay']['created_entity_ids'] and not initial['replay']['reused_entity_ids'])
        check('video decoded a real frame', driver.execute_script('return document.getElementById("video").videoWidth>0'))
        root = args.url.rstrip('/')
        with urlopen(Request(root + '/video', headers={'Range': 'bytes=0-127'})) as response:
            check('video supports byte range seeking', response.status == 206 and len(response.read()) == 128)
        driver.save_screenshot(str(output/'online-start.png'))

        # Playback must call the actual ingest endpoint, not merely change a UI timer.
        Select(driver.find_element(By.ID, 'speed')).select_by_value('16')
        driver.find_element(By.ID, 'playButton').click()
        wait.until(lambda _: state()['counts']['observations'] > base['observations'])
        pause()
        wait.until(lambda _: not driver.execute_script('return ONLINE_MEMORY_TEST.busy'))
        check('playing video persists new observations', state()['counts']['observations'] > base['observations'])
        check('playing video advances processed packet count', state()['replay']['processed_frames'] > 0)

        for target in (1, 120, 300, min(593.9, manifest['duration'])):
            seek(target)
            snap = state()
            checkpoints.append({'time': target, 'counts': snap['counts'],
                                'processed_frames': snap['replay']['processed_frames'],
                                'reused': len(snap['replay']['reused_entity_ids'])})
            check(f'cursor {target:g}s follows service ingestion', abs(snap['replay']['time']-target)<.25)
            if target == 300:
                driver.execute_script('window.scrollTo(0,0)')
                driver.save_screenshot(str(output/'online-middle.png'))
        complete = state()
        check('last session reuses historical identities', bool(complete['replay']['reused_entity_ids']))
        check('entity delta merging retains history baseline', len(complete['entities']) >= base['canonical_entities'])
        eid = complete['replay']['reused_entity_ids'][0]
        driver.execute_script('ONLINE_MEMORY_TEST.loadEntity(arguments[0])', eid)
        wait.until(lambda _: driver.execute_script('return !!ONLINE_MEMORY_TEST.history'))
        history = driver.execute_script('return ONLINE_MEMORY_TEST.history')
        sessions = {o['session_id'] for o in history['observations']}
        check('reused identity has observations from both periods', sid in sessions and len(sessions) >= 2)
        check('entity history renders real observation revisions', len(driver.find_elements(By.CSS_SELECTOR, '.history-row')) >= 2)
        wait.until(lambda _: driver.execute_script('return [...document.querySelectorAll(".evidence-photo img")].every(i=>i.complete)'))
        check('before and current evidence images load', driver.execute_script('const a=[...document.querySelectorAll(".evidence-photo img")];return a.length===2&&a.every(i=>i.naturalWidth>0)'))
        driver.find_element(By.CSS_SELECTOR, '.evidence-photo button[data-image]').click()
        check('evidence opens image viewer', driver.find_element(By.ID, 'imageDialog').get_attribute('open') is not None)
        driver.find_element(By.ID, 'closeImage').click()
        driver.execute_script('window.scrollTo(0,0)')
        driver.save_screenshot(str(output/'online-final.png'))

        search = driver.find_element(By.ID, 'entitySearch')
        search.send_keys('nonexistent-entity-qa-query')
        check('empty search is explained', '没有匹配的实体' in driver.find_element(By.ID, 'entityList').text)
        search.clear()
        driver.execute_script('document.getElementById("entitySearch").dispatchEvent(new Event("input"))')
        driver.find_element(By.ID, 'followButton').click()
        check('map follows camera on request', driver.find_element(By.ID, 'followButton').get_attribute('aria-pressed') == 'true')
        seek(1)
        earlier = state()
        check('backwards seek removes future observations', earlier['counts']['observations'] < complete['counts']['observations'])
        check('backwards seek restores earlier packet count', earlier['replay']['processed_frames'] < complete['replay']['processed_frames'])
        driver.find_element(By.ID, 'resetButton').click()
        wait.until(lambda _: idle_at(0))
        check('reset restores unchanged baseline', state()['counts']['observations'] == base['observations'])
        check('no browser script errors', not driver.execute_script('return window.__onlineErrors'))
        # Firefox enforces a 450px outer-window minimum. A 390px iframe gives
        # the application a genuine mobile CSS viewport without mislabelling it.
        driver.set_window_size(800, 1100)
        driver.get('about:blank')
        driver.execute_script('document.body.style.margin="0";const f=document.createElement("iframe");f.id="mobile-viewport";f.style="width:390px;height:900px;border:0;display:block";f.src=arguments[0];document.body.appendChild(f)', args.url)
        mobile_frame = driver.find_element(By.ID, 'mobile-viewport')
        driver.switch_to.frame(mobile_frame)
        wait.until(lambda _: driver.execute_script('return !!window.ONLINE_MEMORY_TEST'))
        check('mobile viewport is exactly 390 CSS pixels', driver.execute_script('return innerWidth===390'))
        check('mobile page has no horizontal overflow', driver.execute_script('return document.documentElement.scrollWidth<=innerWidth'))
        mobile_viewport = driver.execute_script('return [innerWidth,innerHeight]')
        driver.switch_to.default_content()
        mobile_frame.screenshot(str(output/'online-mobile.png'))
        report = {'passed': checks, 'count': len(checks), 'checkpoints': checkpoints,
                  'url': args.url, 'browser': 'Firefox headless',
                  'sizes': [f'{desktop_viewport[0]}x{desktop_viewport[1]}', f'{mobile_viewport[0]}x{mobile_viewport[1]}']}
        (output/'browser-validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps(report, ensure_ascii=False))
    except Exception:
        driver.save_screenshot(str(output/'online-failure.png'))
        (output/'failure-state.json').write_text(json.dumps(driver.execute_script('return {body:document.body.innerText.slice(0,6000),readyState:document.getElementById("video")?.readyState,videoError:document.getElementById("video")?.error?.message,api:!!window.ONLINE_MEMORY_TEST}'),ensure_ascii=False,indent=2))
        raise
    finally:
        driver.quit()


if __name__ == '__main__':
    main()
