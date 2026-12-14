"""People remain discoverable without being mistaken for static identities."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/online/static-campus-people-20261118'
reviews=json.loads((OUT/'person-source-reviews.json').read_text())['records']
o=Options();o.add_argument('-headless');o.binary_location='/usr/lib/firefox/firefox'
d=webdriver.Firefox(options=o,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')));w=WebDriverWait(d,60);checks=[]
def js(code,*args):return d.execute_script(code,*args)
def check(name,value):
 assert value,name
 checks.append(name);print(name,flush=True)
try:
 d.set_window_size(1920,1400);d.get('http://127.0.0.1:8766/online/comparison.html#results=campus')
 w.until(lambda _:js('return document.querySelector("iframe[name=result-campus]")?.contentWindow.UNIFIED_VIEW_TEST?.mapReady'))
 d.switch_to.frame(d.find_element(By.CSS_SELECTOR,'iframe[name=result-campus]'))
 check('people are visible in the default map inventory',js('return !document.getElementById("static-only").checked&&UNIFIED_VIEW_TEST.currentRows.some(r=>r.observation.category==="人员")'))
 d.find_element(By.ID,'locate-people').click()
 check('people shortcut shows sixteen historical records',js('return UNIFIED_VIEW_TEST.currentRows.length===16&&UNIFIED_VIEW_TEST.currentRows.every(r=>r.observation.category==="人员")'))
 check('people detail distinguishes past observations from current position and identity',js('return document.getElementById("detail").textContent.includes("不是实时位置")&&document.getElementById("map-action").textContent.includes("不是实时在场人数")'))
 check('the location glyph identifies people as people',js('return [...document.querySelectorAll(".marker:not(.cluster)")].some(e=>e.textContent.includes("人"))'))
 for r in reviews:
  js('UNIFIED_VIEW_TEST.selectObservation(arguments[0])',r['observation_id'])
  w.until(lambda _:js('const i=document.querySelector("#detail-crop img");return i?.complete&&i.naturalWidth>0'))
 check('all fifteen restored observations have real readable person thumbnails',True)
 js('document.getElementById("static-only").checked=true;const c=document.getElementById("category");c.value="人员";c.dispatchEvent(new Event("change"))')
 check('choosing person category automatically clears fixed-facility hiding',js('return !document.getElementById("static-only").checked&&UNIFIED_VIEW_TEST.currentRows.length===16'))
 js('document.getElementById("category").value="";document.getElementById("static-only").checked=true;const q=document.getElementById("search");q.value="保安";q.dispatchEvent(new Event("input"))')
 check('security-role search automatically exposes the reviewed gate staff records',js('return !document.getElementById("static-only").checked&&UNIFIED_VIEW_TEST.currentRows.length>1&&UNIFIED_VIEW_TEST.currentRows.every(r=>r.asset.name_zh.includes("疑似保安"))'))
 target=js('return UNIFIED_VIEW_TEST.currentRows[0].observation.id');js('UNIFIED_VIEW_TEST.selectObservation(arguments[0]);UNIFIED_VIEW_TEST.focusSelected()',target)
 w.until(lambda _:js('const i=document.querySelector("#detail-crop img");return i?.complete&&i.naturalWidth>0'))
 check('role description explicitly leaves occupation unconfirmed',js('return document.getElementById("detail").textContent.includes("职业或个人身份")'))
 js('document.querySelector(".source-frame").open=true')
 w.until(lambda _:js('const i=document.querySelector("#detail-photo img");return i?.complete&&i.naturalWidth>0'))
 check('gate staff opens the actual full source photo',True)
 check('different-period personnel are not merged into one location identity',js('return UNIFIED_VIEW_TEST.data.merge.runs.every(r=>r.entities.filter(e=>e.category==="人员").every(e=>e.session_count===1&&e.source_entity_ids.length===1))'))
 check('fire group and its two quantity facts are intact',js('const e=UNIFIED_VIEW_TEST.entities["group-entrance-fire-extinguishers"];return e.session_count===2&&e.count_history.length===2&&e.member_count===10'))
 d.save_screenshot(str(OUT/'gate-staff-live.png'))
 (OUT/'browser-validation.json').write_text(json.dumps(dict(count=len(checks),checks=checks),ensure_ascii=False,indent=2))
except Exception:
 d.save_screenshot(str(OUT/'browser-failure.png'));(OUT/'browser-failure.html').write_text(d.page_source);raise
finally:d.quit()
