"""Targeted acceptance of the historical-ID walkthrough through the real portal."""
import json
from pathlib import Path
import time
from urllib.request import urlopen

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait


def main():
    output = Path('artifacts/online/browser')
    output.mkdir(parents=True, exist_ok=True)
    options = Options()
    options.binary_location = '/usr/lib/firefox/firefox'
    options.add_argument('-headless')
    driver = webdriver.Firefox(options=options, service=Service(str(
        Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
    wait = WebDriverWait(driver, 90)
    checks = []

    def check(name, condition):
        assert condition, name
        checks.append(name)

    def idle_zero():
        return driver.execute_script('return !ONLINE_MEMORY_TEST.busy&&ONLINE_MEMORY_TEST.snapshot.replay.time===0')

    try:
        driver.set_window_size(1600, 1450)
        driver.get('http://127.0.0.1:8766/#online')
        wait.until(lambda _: driver.find_element(By.CSS_SELECTOR, '[data-page="online"]').get_attribute('aria-selected') == 'true')
        driver.switch_to.frame(driver.find_element(By.NAME, 'results'))
        wait.until(lambda _: driver.execute_script('return !!window.ONLINE_MEMORY_TEST'))
        driver.execute_script('window.__portalErrors=[];window.addEventListener("error",e=>{if(e.message)window.__portalErrors.push(e.message)})')
        driver.find_element(By.ID, 'resetButton').click()
        wait.until(lambda _: idle_zero())
        base = driver.execute_script('return ONLINE_MEMORY_TEST.manifest.baseline_counts')
        check('portal starts with historical baseline only', driver.execute_script('return ONLINE_MEMORY_TEST.snapshot.counts.observations') == base['observations'])
        driver.find_element(By.ID, 'showReuseButton').click()
        wait.until(lambda _: driver.execute_script('return !ONLINE_MEMORY_TEST.busy&&Math.abs(ONLINE_MEMORY_TEST.snapshot.replay.time-27)<.25&&!!ONLINE_MEMORY_TEST.history'))
        history = driver.execute_script('return ONLINE_MEMORY_TEST.history')
        snapshot = driver.execute_script('return ONLINE_MEMORY_TEST.snapshot')
        manifest = driver.execute_script('return ONLINE_MEMORY_TEST.manifest')
        selected = driver.execute_script('return ONLINE_MEMORY_TEST.selectedId')
        check('walkthrough pauses at the actual 27-second cursor', driver.execute_script('return document.getElementById("video").paused&&Math.abs(document.getElementById("video").currentTime-27)<.25'))
        check('walkthrough ingests new observations through the server', snapshot['counts']['observations'] > base['observations'])
        check('selected entity is already reused at this time', selected in snapshot['replay']['reused_entity_ids'])
        sessions = {o['session_id'] for o in history['observations']}
        check('same identity joins historical and current observations', manifest['last_session'] in sessions and len(sessions) > 1)
        check('no future observation is preloaded', all(o['timestamp'] <= manifest['start_timestamp'] + 27 + .01 for o in history['observations']))
        wait.until(lambda _: driver.execute_script('const a=[...document.querySelectorAll(".evidence-photo img")];return a.length===2&&a.every(i=>i.complete&&i.naturalWidth>0)'))
        check('historical and current evidence photos both load', True)
        check('association evidence is explained in the detail panel', '跨期身份关联' in driver.find_element(By.ID, 'entityDetail').text)
        pipeline_url = driver.find_element(By.ID, 'pipelineLink').get_attribute('href')
        check('pipeline link follows the existing portal proxy', pipeline_url == 'http://127.0.0.1:8766/online/pipeline.svg')
        with urlopen(pipeline_url) as response:
            body = response.read().decode()
            check('technical pipeline SVG is served', response.status == 200 and '<svg' in body and 'DAAAM' in body)
        requests = driver.execute_script('return performance.getEntriesByType("resource").map(e=>e.name).filter(n=>n.includes("/api/"))')
        check('API requests stay behind the original portal', bool(requests) and all('/online/api/' in url for url in requests))
        check('portal iframe has no horizontal overflow', driver.execute_script('return document.documentElement.scrollWidth<=innerWidth'))
        check('walkthrough has no JavaScript errors', not driver.execute_script('return window.__portalErrors'))
        time.sleep(.4)
        driver.switch_to.default_content()
        driver.save_screenshot(str(output/'online-portal.png'))
        driver.switch_to.frame(driver.find_element(By.NAME, 'results'))
        driver.find_element(By.ID, 'resetButton').click()
        wait.until(lambda _: idle_zero())
        check('walkthrough resets to the unchanged historical baseline', driver.execute_script('return ONLINE_MEMORY_TEST.snapshot.counts.observations') == base['observations'])
        # Use a real 390px CSS viewport, avoiding Firefox's 450px window minimum.
        driver.switch_to.default_content()
        driver.set_window_size(800, 1100)
        driver.get('about:blank')
        driver.execute_script('document.body.style.margin="0";const f=document.createElement("iframe");f.id="mobile";f.style="width:390px;height:900px;border:0;display:block";f.src="http://127.0.0.1:8766/#online";document.body.appendChild(f)')
        mobile = driver.find_element(By.ID, 'mobile')
        driver.switch_to.frame(mobile)
        wait.until(lambda _: driver.find_elements(By.NAME, 'results'))
        check('390px portal has no horizontal overflow', driver.execute_script('return innerWidth===390&&document.documentElement.scrollWidth<=innerWidth'))
        driver.switch_to.frame(driver.find_element(By.NAME, 'results'))
        wait.until(lambda _: driver.execute_script('return !!window.ONLINE_MEMORY_TEST'))
        check('nested mobile replay iframe has no horizontal overflow', driver.execute_script('return document.documentElement.scrollWidth<=innerWidth'))
        check('historical-ID walkthrough button fits the mobile viewport', driver.execute_script('const r=document.getElementById("showReuseButton").getBoundingClientRect();return r.right<=innerWidth&&r.left>=0'))
        wait.until(lambda _: driver.execute_script('return document.getElementById("video").readyState>=2'))
        driver.switch_to.default_content()
        mobile.screenshot(str(output/'online-portal-mobile.png'))
        driver.get('http://127.0.0.1:8766/online/')
        wait.until(lambda _: driver.execute_script('return !!window.ONLINE_MEMORY_TEST'))
        requests = driver.execute_script('return performance.getEntriesByType("resource").map(e=>e.name).filter(n=>n.includes("/api/"))')
        check('direct /online/ infers its API proxy without query parameters', bool(requests) and all('/online/api/' in url for url in requests))
        report = {'count': len(checks), 'passed': checks,
                  'url': 'http://127.0.0.1:8766/#online',
                  'selected_entity_id': selected,
                  'reused_at_27_seconds': len(snapshot['replay']['reused_entity_ids']),
                  'observations_at_27_seconds': snapshot['counts']['observations'],
                  'history_sessions': sorted(sessions), 'final_cursor': 0,
                  'mobile_portal_viewport': [390, 900]}
        (output/'portal-validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps(report, ensure_ascii=False))
    except Exception:
        driver.save_screenshot(str(output/'online-portal-failure.png'))
        raise
    finally:
        driver.quit()


if __name__ == '__main__':
    main()
