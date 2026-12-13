"""Acceptance of the cleaned thumbnail-backed static campus inventory."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/online/static-campus-cleanup-20261117'
BASE = 'http://127.0.0.1:8766'
GOOD = ['entity-8b3ee43817f7b1b4e3dbe2b5', 'entity-262f3d763895312c78507645']
BAD = ['entity-c46bfa80b694fda2efd19ce3', 'entity-bd3796a0fcea332b2136b63b', 'entity-87696764f78e8b75750fb6a6']
options = Options(); options.add_argument('-headless'); options.binary_location = '/usr/lib/firefox/firefox'
driver = webdriver.Firefox(options=options, service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait = WebDriverWait(driver, 90); checks = []


def js(code, *args):
    return driver.execute_script(code, *args)


def check(name, ok):
    assert ok, name
    checks.append(name); print(name, flush=True)


def change(id_, value):
    js('const e=document.getElementById(arguments[0]);e.value=arguments[1];e.dispatchEvent(new Event("change"))', id_, value)


def cropped_image_ready():
    return js('const e=document.querySelector("#detail-crop img");return e?.complete&&e.naturalWidth>0')


try:
    driver.set_window_size(1920, 1400)
    driver.get(BASE+'/online/comparison.html#results=campus')
    wait.until(lambda _: js('return document.querySelector("iframe[name=result-campus]")?.dataset.loaded==="true"'))
    driver.switch_to.frame(driver.find_element(By.CSS_SELECTOR, 'iframe[name=result-campus]'))
    wait.until(lambda _: js('return window.UNIFIED_VIEW_TEST?.mapReady') and cropped_image_ready())
    js('window.__errors=[];addEventListener("error",e=>__errors.push(e.message));addEventListener("unhandledrejection",e=>__errors.push(String(e.reason)))')
    check('clean inventory opens in the existing all-period merged campus tab', js('return UNIFIED_VIEW_TEST.scope==="all"&&UNIFIED_VIEW_TEST.mergeMode==="merged"&&UNIFIED_VIEW_TEST.mergeThreshold===.82&&!!UNIFIED_VIEW_TEST.quality'))
    check('quality exclusions are absent from active observations and every entity partition', js('const d=UNIFIED_VIEW_TEST.data,excluded=new Set(d.catalog.exclusions.map(e=>e.observation_id));return d.observations.every(o=>!excluded.has(o.id))&&d.merge.runs.every(r=>r.entities.every(e=>e.observation_ids.every(o=>!excluded.has(o))))'))
    check('specific fragment examples are removed rather than merely unmerged', js('const d=UNIFIED_VIEW_TEST.data;return arguments[0].every(id=>d.catalog.exclusions.some(e=>e.entity_id===id)&&d.merge.runs.every(r=>r.entities.every(e=>!e.source_entity_ids.includes(id))))', BAD))
    check('both user-approved clear cones remain in the cleaned data', js('return arguments[0].every(id=>UNIFIED_VIEW_TEST.data.observations.some(o=>o.source_entity_id===id)&&UNIFIED_VIEW_TEST.data.merge.runs.every(r=>r.entities.some(e=>e.source_entity_ids.includes(id))))', GOOD))
    check('the mislabeled clear cone is corrected using its target image', js('const o=UNIFIED_VIEW_TEST.data.observations.find(o=>o.source_entity_id===arguments[0]);return o.category==="隔离与施工"&&o.name_zh.includes("锥")&&o.original_category==="交通与警示标识"', GOOD[0]))
    check('every active entity including raw sources has a real representative thumbnail', js('const d=UNIFIED_VIEW_TEST.data;return d.entities.every(e=>!!e.thumbnail?.file)&&d.merge.runs.every(r=>r.entities.every(e=>!!e.thumbnail?.file))'))
    wait.until(lambda _: js('return [...document.querySelectorAll(".asset-thumbnail img")].filter(e=>e.getBoundingClientRect().top<innerHeight&&e.getBoundingClientRect().bottom>0).every(e=>e.complete&&e.naturalWidth>0)'))
    check('visible list rows have actual thumbnails and no placeholder substitutions', js('return document.querySelectorAll(".asset-thumbnail img").length>0&&!document.querySelector(".asset-thumbnail.thumbnail-missing")'))
    check('the start entrance remains exactly one whole facility at every threshold', js('return UNIFIED_VIEW_TEST.data.merge.runs.every(r=>r.entities.filter(e=>e.id==="facility-start-entrance"&&e.entity_scope==="facility").length===1)'))
    js('window.__entrance=UNIFIED_VIEW_TEST.entities["facility-start-entrance"];UNIFIED_VIEW_TEST.selectObservation(__entrance.observation_ids[0])')
    wait.until(lambda _: cropped_image_ready())
    check('one entrance contains 26 distinct recording histories rather than 160 doors', js('return __entrance.session_count===26&&document.querySelectorAll("#detail .recording").length===26&&document.querySelector("#detail .facility-note").textContent.includes("1 个实体")&&document.querySelector("#detail .frequency").textContent==="26期"'))
    original_thumbnail = js('return document.querySelector("#detail-crop img").src')
    original_background = js('return UNIFIED_VIEW_TEST.backgroundKey')
    js('UNIFIED_VIEW_TEST.selectObservation(__entrance.observation_ids[__entrance.observation_ids.length-1])')
    wait.until(lambda _: cropped_image_ready())
    check('historical component crops cannot replace the clear whole-entrance image', js('return document.querySelector("#detail-crop img").src===arguments[0]&&UNIFIED_VIEW_TEST.backgroundKey===arguments[1]&&!document.querySelector("#detail .source-frame").open', original_thumbnail, original_background))
    driver.save_screenshot(str(OUT/'campus-clean-entrance.png'))
    for source_id in GOOD:
        js('const o=UNIFIED_VIEW_TEST.data.observations.find(o=>o.source_entity_id===arguments[0]);UNIFIED_VIEW_TEST.selectObservation(o.id)', source_id)
        wait.until(lambda _: cropped_image_ready())
        check('clear source '+source_id[-8:]+' opens a quality-approved cone image', js('return document.querySelector("#detail-crop img").naturalWidth>=50&&!document.querySelector("#detail-crop").textContent.includes("需修复")'))
    change('scope', js('return UNIFIED_VIEW_TEST.data.meta.latest_session'))
    check('recording filter preserves the full valid-history frequency', js('return UNIFIED_VIEW_TEST.entities["facility-start-entrance"].session_count===26'))
    change('scope', 'all')
    change('merge-mode', 'raw')
    check('raw mode also excludes deleted fragments and keeps the entrance as one facility', js('return !!UNIFIED_VIEW_TEST.entities["facility-start-entrance"]&&arguments[0].every(id=>!UNIFIED_VIEW_TEST.entities[id])&&Object.values(UNIFIED_VIEW_TEST.entities).every(e=>e.thumbnail?.file)', BAD))
    change('merge-mode', 'merged')
    counts=[]
    for threshold in ('0.72', '0.82', '0.9'):
        change('merge-threshold', threshold); counts.append(js('return UNIFIED_VIEW_TEST.currentRows.length'))
    check('threshold partitions remain nested after quality removal', counts == sorted(counts))
    change('merge-threshold', '0.82')
    js('document.getElementById("search").value=arguments[0];document.getElementById("search").dispatchEvent(new Event("input"))', GOOD[0])
    check('original source ID search finds the cleaned merged object', js('return UNIFIED_VIEW_TEST.currentRows.length===1'))
    js('document.getElementById("search").value="";document.getElementById("search").dispatchEvent(new Event("input"));UNIFIED_VIEW_TEST.selectObservation(__entrance.observation_ids[0]);UNIFIED_VIEW_TEST.focusSelected()')
    wait.until(lambda _: js('return UNIFIED_VIEW_TEST.zoom>=3&&!document.querySelector(".marker.cluster")'))
    check('zoomed markers are individually clickable and frequency-colored', js('return [...document.querySelectorAll(".marker[data-asset]")].every(e=>e.style.getPropertyValue("--frequency")&&e.querySelector(".name"))'))
    change('min-sessions', '2')
    check('multi-recording filter operates on valid retained evidence', js('return UNIFIED_VIEW_TEST.currentRows.every(r=>UNIFIED_VIEW_TEST.sessionCount(r.asset)>=2)'))
    change('min-sessions', '1')
    js('document.getElementById("reset").click();window.scrollTo(0,0)')
    driver.save_screenshot(str(OUT/'campus-clean-overview.png'))
    check('quality removal and representative-image interaction have no JavaScript errors', js('return __errors.length===0'))
    urls = js('return [...new Set(UNIFIED_VIEW_TEST.data.merge.runs.flatMap(r=>r.entities.map(e=>e.thumbnail.file)))]')
    def image_status(url):
        with urlopen(BASE+url, timeout=15) as r:
            return r.status==200 and r.headers.get('Content-Type')=='image/jpeg' and len(r.read())>200
    with ThreadPoolExecutor(max_workers=4) as pool:
        check('all published entity thumbnails are actually retrievable', all(pool.map(image_status, urls)))
    driver.switch_to.default_content()
    driver.get('about:blank')
    js('document.body.style.margin="0";const f=document.createElement("iframe");f.id="mobile";f.style="width:390px;height:1200px;border:0";f.src=arguments[0];document.body.append(f)', BASE+'/online/comparison.html#results=campus')
    driver.switch_to.frame(driver.find_element(By.ID, 'mobile'))
    wait.until(lambda _: js('return document.querySelector("iframe[name=result-campus]")?.contentWindow.UNIFIED_VIEW_TEST?.mapReady'))
    check('390px cleaned map and thumbnail list fit inside the workspace', js('const w=document.querySelector("iframe[name=result-campus]").contentWindow;return document.documentElement.scrollWidth<=innerWidth+1&&w.document.documentElement.scrollWidth<=w.innerWidth+1'))
    driver.switch_to.default_content();driver.find_element(By.ID,'mobile').screenshot(str(OUT/'campus-clean-mobile.png'))
    hashes=json.loads((OUT/'source-hashes-before.json').read_text())
    check('source evidence archives and common mesh remain unchanged', all(hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()==v for p,v in hashes.items()))
    (OUT/'browser-validation.json').write_text(json.dumps(dict(count=len(checks),checks=checks,threshold_counts=counts),ensure_ascii=False,indent=2))
finally:
    driver.quit()
