"""Live regression of entrance storage-group quantity and cross-recording evidence."""
import json
from pathlib import Path
from urllib.request import urlopen
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/online/static-campus-fire-group-20261117'
BASE='http://127.0.0.1:8766'
o=Options();o.add_argument('-headless');o.binary_location='/usr/lib/firefox/firefox'
d=webdriver.Firefox(options=o,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
w=WebDriverWait(d,60);checks=[]
def js(code,*args):return d.execute_script(code,*args)
def check(name,value):
 assert value,name
 checks.append(name);print(name,flush=True)
def ready(_):
 try:
  with urlopen(BASE+'/online/comparison.html',timeout=2) as r:return r.status==200
 except OSError:return False
try:
 w.until(ready);d.set_window_size(1920,1400)
 d.get(BASE+'/online/comparison.html#results=campus')
 w.until(lambda _:js('return document.querySelector("iframe[name=result-campus]")?.contentWindow.UNIFIED_VIEW_TEST?.mapReady'))
 d.switch_to.frame(d.find_element(By.CSS_SELECTOR,'iframe[name=result-campus]'))
 js('const s=document.getElementById("search");s.value="门口灭火器存放组";s.dispatchEvent(new Event("input"))')
 check('search exposes one entrance extinguisher storage group',js('return UNIFIED_VIEW_TEST.currentRows.length===1'))
 js('const t=UNIFIED_VIEW_TEST,g=t.entities["group-entrance-fire-extinguishers"];t.selectObservation(g.observation_ids.map(id=>t.data.observations.find(o=>o.id===id)).find(o=>o.session_id==="20260914_111154").id)')
 w.until(lambda _:js('return document.querySelector("#detail-crop img")?.complete&&document.querySelector("#detail-crop img").naturalWidth>0'))
 check('two recordings and twenty-seven observations belong to the same group',js('const g=UNIFIED_VIEW_TEST.entities[UNIFIED_VIEW_TEST.selected];return g.session_count===2&&g.observation_ids.length===27'))
 check('latest quantity displays a visible lower bound rather than an exact total',js('return document.querySelector(".quantity-value").textContent.includes("至少 10 只")'))
 check('both original-frame count facts are offered',js('return document.querySelectorAll("[data-count-proof]").length===2'))
 stable=js('return {src:document.querySelector("#detail-crop img").src,position:UNIFIED_VIEW_TEST.entities[UNIFIED_VIEW_TEST.selected].position}')
 js('document.querySelector("[data-count-proof]").click()')
 w.until(lambda _:js('return document.querySelector("#photo-dialog").open&&[...document.querySelectorAll("#photo-panels img")].length===2&&[...document.querySelectorAll("#photo-panels img")].every(i=>i.complete&&i.naturalWidth>0)'))
 check('count proof opens the real RGB frame beside numbered individual marks',js('return document.querySelector("#photo-title").textContent.includes("至少 28 只")'))
 js('document.getElementById("close-photo").click();const t=UNIFIED_VIEW_TEST;const g=t.entities[t.selected];t.selectObservation(g.count_history[0].source_observation_id)')
 check('switching period displays its own quantity',js('return document.querySelector(".quantity-value").textContent.includes("至少 28 只")'))
 check('history switching keeps the group thumbnail, position, and recording frequency',js('const t=UNIFIED_VIEW_TEST,g=t.entities[t.selected];return document.querySelector("#detail-crop img").src===arguments[0].src&&JSON.stringify(g.position)===JSON.stringify(arguments[0].position)&&g.session_count===2',stable))
 js('UNIFIED_VIEW_TEST.focusSelected()')
 w.until(lambda _:js('return document.querySelector(".marker.selected:not(.cluster)")'))
 check('map marker identifies the group and keeps the two-recording color',js('return document.querySelector(".marker.selected .name").textContent.includes("门口灭火器存放组")&&document.querySelector(".marker.selected").textContent.includes("2期")'))
 check('entrance facility still carries twenty-six recording histories',js('return UNIFIED_VIEW_TEST.entities["facility-start-entrance"].session_count===26'))
 check('all fourteen previously restored A-frame sign sources remain',js('return UNIFIED_VIEW_TEST.data.observations.filter(o=>o.name_zh==="门口A字停车警示牌").length===14'))
 js('const m=document.getElementById("merge-mode");m.value="raw";m.dispatchEvent(new Event("change"))')
 check('raw source mode also retains one storage group with quantity properties',js('const t=UNIFIED_VIEW_TEST;return t.currentRows.length===1&&t.entities["group-entrance-fire-extinguishers"].member_count===10'))
 js('const m=document.getElementById("merge-mode");m.value="merged";m.dispatchEvent(new Event("change"))')
 # Capture the primary quantity view with the newest period selected.
 js('const t=UNIFIED_VIEW_TEST,g=t.entities["group-entrance-fire-extinguishers"];t.selectObservation(g.count_history[1].source_observation_id);document.querySelector(".quantity-card").scrollIntoView({block:"center"})')
 d.save_screenshot(str(OUT/'entrance-fire-group-live.png'))
 (OUT/'browser-validation.json').write_text(json.dumps(dict(count=len(checks),checks=checks),ensure_ascii=False,indent=2))
except Exception:
 d.save_screenshot(str(OUT/'browser-failure.png'));(OUT/'browser-failure.html').write_text(d.page_source);raise
finally:d.quit()
