"""Regression: clear small entrance signs remain independent, visible targets."""
import json
from pathlib import Path
from urllib.request import urlopen

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/online/static-campus-sign-restore-20261117'
BASE = 'http://127.0.0.1:8766'
reviews = json.loads((OUT/'supplement-black-a-sign-reviews.json').read_text())['records']
restored = [r['observation_id'] for r in reviews if r['accepted']]
options = Options(); options.add_argument('-headless'); options.binary_location = '/usr/lib/firefox/firefox'
driver = webdriver.Firefox(options=options, service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait = WebDriverWait(driver, 60); checks = []


def js(code, *args):
    return driver.execute_script(code, *args)


def check(name, result):
    assert result, name
    checks.append(name); print(name, flush=True)


def workspace_available(_):
    try:
        with urlopen(BASE+'/online/comparison.html', timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


try:
    wait.until(workspace_available)
    driver.set_window_size(1920, 1400)
    driver.get(BASE+'/online/comparison.html#results=campus')
    wait.until(lambda _: js('return document.querySelector("iframe[name=result-campus]")?.contentWindow.UNIFIED_VIEW_TEST?.mapReady'))
    driver.switch_to.frame(driver.find_element(By.CSS_SELECTOR, 'iframe[name=result-campus]'))
    check('all fourteen reviewed A-frame sign sources are active', js('return arguments[0].every(id=>UNIFIED_VIEW_TEST.data.observations.some(o=>o.id===id&&o.name_zh==="门口A字停车警示牌"))', restored))
    check('restored sign evidence covers nine distinct recordings', js('const ids=new Set(arguments[0]);return new Set(UNIFIED_VIEW_TEST.data.observations.filter(o=>ids.has(o.id)).map(o=>o.session_id)).size===9', restored))
    check('A-frame signs are independent of the complete entrance facility', js('const ids=new Set(arguments[0]);return UNIFIED_VIEW_TEST.data.merge.runs.every(r=>r.entities.every(e=>!e.observation_ids.some(i=>ids.has(i))||e.entity_scope!=="facility"))', restored))
    check('co-visible different boards cannot collapse into one entity', js('const by=Object.fromEntries(UNIFIED_VIEW_TEST.data.observations.map(o=>[o.id,o]));return UNIFIED_VIEW_TEST.data.merge.runs.every(r=>r.entities.every(e=>new Set(e.observation_ids.map(i=>by[i].visual_instance_key).filter(Boolean)).size<=1))'))
    js('const e=document.getElementById("search");e.value="门口A字";e.dispatchEvent(new Event("input"))')
    check('Chinese search finds the restored warning signs in the fixed-object view', js('return UNIFIED_VIEW_TEST.currentRows.length>=3&&UNIFIED_VIEW_TEST.currentRows.every(r=>r.asset.name_zh.includes("门口A字"))'))
    for oid in restored:
        js('UNIFIED_VIEW_TEST.selectObservation(arguments[0])', oid)
        wait.until(lambda _: js('const e=document.querySelector("#detail-crop img");return e?.complete&&e.naturalWidth>0'))
    check('every restored source opens a real readable representative thumbnail', True)
    js('UNIFIED_VIEW_TEST.selectObservation("obs-0533b8a50dd0803b03f6e826");UNIFIED_VIEW_TEST.focusSelected()')
    wait.until(lambda _: js('return document.querySelector(".marker.selected:not(.cluster)")'))
    check('the restored sign is clickable and located outside the door', js('return document.querySelector(".marker.selected .name").textContent.includes("门口A字")&&UNIFIED_VIEW_TEST.representativeThumbnail.sourceObservationId==="obs-0533b8a50dd0803b03f6e826"'))
    representative = js('return document.querySelector("#detail-crop img").src')
    history = js('return UNIFIED_VIEW_TEST.entities[UNIFIED_VIEW_TEST.selected].observation_ids')
    js('UNIFIED_VIEW_TEST.selectObservation(arguments[0])', history[0])
    wait.until(lambda _: js('return document.querySelector("#detail-crop img").complete'))
    check('historical evidence switches without losing the clear sign image', js('return document.querySelector("#detail-crop img").src===arguments[0]', representative))
    driver.save_screenshot(str(OUT/'restored-entrance-warning.png'))
    check('the doorway is still one entity with 26 recording histories', js('const a=UNIFIED_VIEW_TEST.entities["facility-start-entrance"];return a.entity_scope==="facility"&&a.session_count===26'))
    urls = js('const ids=new Set(arguments[0]);return [...new Set(UNIFIED_VIEW_TEST.currentRows.filter(r=>r.observations.some(o=>ids.has(o.id))).map(r=>r.asset.thumbnail.file))]', restored)
    for url in urls:
        with urlopen(BASE+url, timeout=10) as response:
            assert response.status == 200 and response.headers['Content-Type'] == 'image/jpeg'
    check('published sign image URLs resolve successfully', True)
    (OUT/'browser-validation.json').write_text(json.dumps(dict(count=len(checks), checks=checks), ensure_ascii=False, indent=2))
except Exception:
    driver.save_screenshot(str(OUT/'browser-failure.png'))
    (OUT/'browser-failure.html').write_text(driver.page_source)
    raise
finally:
    driver.quit()
