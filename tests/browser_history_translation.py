"""Verify translated per-observation descriptions and exact historical images."""
import json
from pathlib import Path
import time
from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'artifacts/online/browser/history-translation';OUTPUT.mkdir(parents=True,exist_ok=True)
ENTITY='entity-29801f3d3b689e51aacb8ad7'
options=Options();options.add_argument('-headless');options.binary_location='/usr/lib/firefox/firefox'
driver=webdriver.Firefox(options=options,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait=WebDriverWait(driver,90);checks=[]
def js(code,*args):return driver.execute_script(code,*args)
def check(name,value):
    assert value,name
    checks.append(name)
try:
    driver.set_window_size(1800,1300);driver.get('http://127.0.0.1:8766/online/')
    check('page JavaScript parses',js('try{new Function(document.scripts[0].textContent);return true}catch(e){return e.message}') is True)
    wait.until(lambda _:js('return !!window.ONLINE_MEMORY_TEST'))
    js('window.__writes=[];window.__errors=[];const original=window.fetch;window.fetch=(url,opts={})=>{if(opts.method==="POST")__writes.push(url);return original(url,opts)};addEventListener("error",e=>{if(e.message)__errors.push(e.message)});ONLINE_MEMORY_TEST.loadEntity(arguments[0],true)',ENTITY)
    wait.until(lambda _:js('return ONLINE_MEMORY_TEST.history?.entity.entity_id===arguments[0]',ENTITY))
    wait.until(lambda _:js('return document.querySelectorAll(".history-row [data-description-key]").length===7'))
    check('seven observations each show Chinese',js('return [...document.querySelectorAll(".history-row [data-description-key]")].every(n=>/[\u3400-\u9fff]/.test(n.textContent)&&!n.textContent.includes("正在生成"))'))
    check('source English remains available',js('return [...document.querySelectorAll(".history-row .description-original p")].every(n=>n.textContent.includes("traffic cone"))'))
    check('seven observations each have a source image',js('return document.querySelectorAll(".history-row .history-evidence img").length===7'))
    check('each image matches its observation ID',js('return [...document.querySelectorAll(".history-row")].every(row=>{const o=ONLINE_MEMORY_TEST.history.observations.find(o=>o.observation_id===row.dataset.observationId);const f=ONLINE_MEMORY_TEST.history.evidence_frames.find(f=>f.observation_id===o.observation_id);return row.querySelector("img").getAttribute("src").endsWith(f.image_url.split("/").at(-1))})'))
    check('score is explicitly not a probability',js('return document.getElementById("entityDetail").textContent.includes("0.694（不是概率）")'))
    js('document.querySelector(".association-explanation").open=true')
    check('score explanation shows real candidate evidence',js('const text=document.querySelector(".association-explanation").textContent;return text.includes("0.35 m")&&text.includes("0.625")&&text.includes("0.480")&&text.includes("未提供尺寸")'))
    js('document.getElementById("entityDetail").scrollIntoView({block:"start"})');time.sleep(.3)
    driver.save_screenshot(str(OUTPUT/'score-explanation.png'))
    js('document.getElementById("jumpHistory").click()');time.sleep(.7)
    driver.save_screenshot(str(OUTPUT/'history-chinese-and-image.png'))
    before=js('return ONLINE_MEMORY_TEST.memoryTime')
    target=js('const rows=[...document.querySelectorAll(".history-row")];const row=rows.at(-1);row.querySelector(".evidence-photo button").click();return row.querySelector("img").src')
    wait.until(lambda _:js('return document.getElementById("imageDialog").open&&document.getElementById("dialogImage").complete&&document.getElementById("dialogImage").naturalWidth>0'))
    check('older observation opens its own image',js('return document.getElementById("dialogImage").src===arguments[0]',target))
    check('enlarged image preserves source annotations',js('return document.getElementById("dialogOverlay").children.length>0'))
    check('history inspection does not move memory time',abs(js('return ONLINE_MEMORY_TEST.memoryTime')-before)<.01)
    check('inspection issues zero writes',js('return __writes.length===0'))
    check('no browser errors',js('return __errors.length===0'))
    (OUTPUT/'validation.json').write_text(json.dumps(dict(checks=checks),ensure_ascii=False,indent=2));print('passed',len(checks))
finally:driver.quit()
