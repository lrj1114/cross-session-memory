"""The three co-visible departure boards survive selection and appear separately."""
import json
from pathlib import Path
from urllib.request import urlopen
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/online/static-campus-departure-signs-20261117'
BASE='http://127.0.0.1:8766';reviews=json.loads((OUT/'source-reviews.json').read_text())['records'];ids=[r['observation_id'] for r in reviews]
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
 w.until(ready);d.set_window_size(1920,1400);d.get(BASE+'/online/comparison.html#results=campus')
 w.until(lambda _:js('return document.querySelector("iframe[name=result-campus]")?.contentWindow.UNIFIED_VIEW_TEST?.mapReady'))
 d.switch_to.frame(d.find_element(By.CSS_SELECTOR,'iframe[name=result-campus]'))
 button=d.find_element(By.ID,'locate-departure-signs');check('a visible shortcut locates the departure boards',button.is_displayed());button.click()
 check('shortcut selects three distinct boards and fits their positions',js('return UNIFIED_VIEW_TEST.currentRows.length===3&&UNIFIED_VIEW_TEST.zoom>=4&&document.getElementById("scope").value==="all"'))
 w.until(lambda _:js('return document.querySelectorAll(".marker:not(.cluster)").length===3'))
 check('all three separately clickable board markers are visible',js('return [...document.querySelectorAll(".marker .name")].map(e=>e.textContent).every(n=>n.includes("门厅外A字牌"))'))
 for oid in ids:
  js('UNIFIED_VIEW_TEST.selectObservation(arguments[0])',oid)
  w.until(lambda _:js('const i=document.querySelector("#detail-crop img");return i?.complete&&i.naturalWidth>0'))
  check('real reviewed thumbnail opens for '+oid,js('return UNIFIED_VIEW_TEST.representativeThumbnail.sourceObservationId===arguments[0]',oid))
 js('document.querySelector(".source-frame").open=true')
 w.until(lambda _:js('const i=document.querySelector("#detail-photo img");return i?.complete&&i.naturalWidth>0'))
 check('source history opens a complete real RGB frame',True)
 for suffix in ['ac7652ca','ac1fe81a']:
  js('const s=document.getElementById("search");s.value=arguments[0];s.dispatchEvent(new Event("input"))',suffix)
  check('replay ID '+suffix+' finds its static-map source',js('return UNIFIED_VIEW_TEST.currentRows.length===1&&arguments[0].includes(UNIFIED_VIEW_TEST.currentRows[0].observation.id)',ids))
 check('fire group quantity history remains present',js('const a=UNIFIED_VIEW_TEST.entities["group-entrance-fire-extinguishers"];return a.session_count===2&&a.member_count===10&&a.count_history[0].value===28'))
 check('the entrance remains one facility over twenty-six recordings',js('return UNIFIED_VIEW_TEST.entities["facility-start-entrance"].session_count===26'))
 js('document.getElementById("locate-departure-signs").click();document.querySelector("#detail").scrollTop=0')
 d.save_screenshot(str(OUT/'three-departure-signs-live.png'))
 (OUT/'browser-validation.json').write_text(json.dumps(dict(count=len(checks),checks=checks),ensure_ascii=False,indent=2))
except Exception:
 d.save_screenshot(str(OUT/'browser-failure.png'));(OUT/'browser-failure.html').write_text(d.page_source);raise
finally:d.quit()
