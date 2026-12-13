"""Acceptance of the unified result workspace without starting model inference."""
import base64
import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/online/results-workspace-20261117';OUT.mkdir(parents=True,exist_ok=True)
BASE='http://127.0.0.1:8766';ENTITY='entity-77cb0fd19dd47927ac7652ca'
config=json.loads((ROOT/'artifacts/online/raw-stream/comparison.json').read_text())
database=ROOT/'artifacts/online/raw-stream'/config['native_run']/'live.sqlite3'
before=hashlib.sha256(database.read_bytes()).hexdigest()
runs_before={p.name for p in (ROOT/'artifacts/online/raw-stream').glob('run-*') if p.is_dir()}
for attempt in range(50):
    try:
        with urlopen(BASE+'/online/comparison.html',timeout=2) as r:
            if r.status==200:break
    except OSError:time.sleep(.2)
o=Options();o.add_argument('-headless');o.binary_location='/usr/lib/firefox/firefox'
d=webdriver.Firefox(options=o,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait=WebDriverWait(d,90);checks=[]
def js(s,*args):return d.execute_script(s,*args)
def check(name,result):
    assert result,name
    checks.append(name);print(name,flush=True)
def show(name):js('RESULTS_WORKSPACE.show(arguments[0])',name)
def loaded(name):
    wait.until(lambda _:js('return document.getElementsByName("result-"+arguments[0])[0]?.dataset.loaded==="true"',name))
try:
    d.set_window_size(1920,1400)
    d.get(BASE+'/online/comparison.html?entity='+ENTITY+'&time=25.025529#detail')
    wait.until(lambda _:js('return window.RESULTS_WORKSPACE?.active==="inspection"&&window.COMPARISON_TEST?.history?.requested_entity_id===arguments[0]&&!COMPARISON_TEST.busy',ENTITY))
    js('window.__errors=[];addEventListener("error",e=>__errors.push(e.message));addEventListener("unhandledrejection",e=>__errors.push(String(e.reason)))')
    check('default opens original video-map inspection without eagerly loading other result pages',js('return document.querySelectorAll("iframe").length===0&&!document.getElementById("inspection-workspace").hidden&&document.querySelectorAll(".workspace-tabs [role=tab]").length===11'))
    cursor=js('return COMPARISON_TEST.time');selected=js('return COMPARISON_TEST.selected.id')
    show('summary')
    wait.until(lambda _:js('return !!document.getElementById("results-summary")?._summary'))
    check('summary preserves separate DAM historical and map counts',js('const d=document.getElementById("results-summary")._summary;return d.native_dam.processed_frames===5935&&d.historical.observations===20865&&(d.total_map.quality?d.total_map.quality.source_observations===3389&&d.total_map.counts.observations+d.total_map.quality.excluded_observations===3389:d.total_map.counts.observations===3389)&&!d.total_map.native_dam_merged&&document.querySelectorAll(".result-card").length===6'))
    js('window.scrollTo(0,0)');d.save_screenshot(str(OUT/'results-summary.png'))
    show('episodes');loaded('episodes')
    wait.until(lambda _:js('return document.querySelector("iframe[name=result-episodes]").contentDocument.querySelectorAll("#episode option").length===26'))
    check('26 episode archive is embedded and clearly labelled as historical reconstruction',js('const d=document.querySelector("iframe[name=result-episodes]").contentDocument;return d.body.textContent.includes("归档重建")&&getComputedStyle(d.querySelector("header")).display==="none"'))
    show('campus');loaded('campus')
    wait.until(lambda _:js('return document.querySelector("iframe[name=result-campus]").contentWindow.UNIFIED_VIEW_TEST?.mapReady'))
    js('window.__campusFrame=document.querySelector("iframe[name=result-campus]");const d=__campusFrame.contentDocument;d.getElementById("merge-mode").value="raw";d.getElementById("merge-mode").dispatchEvent(new Event("change"));d.getElementById("static-only").checked=false;d.getElementById("scope").value=__campusFrame.contentWindow.UNIFIED_VIEW_TEST.data.meta.latest_session;d.getElementById("scope").dispatchEvent(new Event("change"))')
    check('campus view shows independently sourced safety records',js('return __campusFrame.contentWindow.UNIFIED_VIEW_TEST.currentRows.length===__campusFrame.contentWindow.UNIFIED_VIEW_TEST.data.meta.counts.latest_entities'))
    show('episodes');show('campus')
    check('visited map keeps iframe filters and view state when switching tabs',js('return __campusFrame===document.querySelector("iframe[name=result-campus]")&&__campusFrame.contentWindow.UNIFIED_VIEW_TEST.currentRows.length===__campusFrame.contentWindow.UNIFIED_VIEW_TEST.data.meta.counts.latest_entities'))
    for view in ['evolution','layers','fusion','mechanism']:
        show(view);loaded(view)
        check(view+' result loads within the same workspace',js('const d=document.getElementsByName("result-"+arguments[0])[0].contentDocument;return d.body.textContent.length>100&&!/404 Not Found|页面数据加载失败/.test(d.body.textContent)',view))
    show('pipeline');loaded('pipeline')
    wait.until(lambda _:js('return document.querySelector("iframe[name=result-pipeline]").contentDocument.querySelectorAll("#diagram svg [data-step]").length===8'))
    js('window.__pipeline=document.querySelector("iframe[name=result-pipeline]")')
    check('pipeline defaults to one sequence and marks the unconnected cumulative handoff',js('const d=__pipeline.contentDocument;return d.querySelectorAll("#step-select option").length===8&&!d.getElementById("advanced").open&&d.getElementById("diagram").textContent.includes("原始图像逐期接力尚未贯通")&&new Set([...d.querySelectorAll("#diagram [data-step]>rect")].map(r=>r.getAttribute("x"))).size===1'))
    js('__pipeline.contentDocument.querySelector("[data-step=repeat]").dispatchEvent(new MouseEvent("click",{bubbles:true}))')
    check('clicking final step explains current seed reset and planned cumulative input',js('const d=__pipeline.contentDocument,t=d.getElementById("step-detail").textContent;return d.getElementById("step-panel").open&&t.includes("第一期种子")&&t.includes("尚未完成")'))
    js('const d=__pipeline.contentDocument;d.getElementById("advanced").open=true;d.getElementById("technical-select").value="retrospective";d.getElementById("technical-select").dispatchEvent(new Event("change"))')
    check('advanced detail retains future-frame geometry explanation',js('const t=__pipeline.contentDocument.getElementById("technical-detail").textContent;return t.includes("后续帧")&&t.includes("trajectory_refinement.py")'))
    js('__pipeline.contentDocument.getElementById("advanced").open=false;__pipeline.contentDocument.getElementById("step-panel").open=false;__pipeline.contentWindow.scrollTo(0,0)')
    overflow=js('return [...__pipeline.contentDocument.querySelectorAll("#diagram [data-step]")].flatMap(g=>{const r=g.querySelector("rect").getBBox();return [...g.querySelectorAll("text")].filter(t=>{const b=t.getBBox();return b.x+b.width>r.x+r.width-7||b.y+b.height>r.y+r.height-5}).map(t=>({step:g.dataset.step,text:t.textContent}))})')
    check('SVG node text fits inside every card',not overflow)
    js('window.scrollTo(0,0)');d.save_screenshot(str(OUT/'interactive-pipeline.png'))
    png=d.execute_async_script('const svg=__pipeline.contentDocument.querySelector("svg");const xml=new XMLSerializer().serializeToString(svg),blob=new Blob([xml],{type:"image/svg+xml"}),url=URL.createObjectURL(blob),img=new Image(),done=arguments[arguments.length-1];img.onload=()=>{const c=document.createElement("canvas");c.width=svg.viewBox.baseVal.width;c.height=svg.viewBox.baseVal.height;c.getContext("2d").drawImage(img,0,0);URL.revokeObjectURL(url);done(c.toDataURL("image/png").split(",")[1])};img.onerror=()=>done(null);img.src=url;')
    check('standalone diagram exports to PNG',bool(png))
    (ROOT/'docs/CURRENT_PIPELINE.png').write_bytes(base64.b64decode(png));(OUT/'current-pipeline.png').write_bytes(base64.b64decode(png))
    show('realtime');loaded('realtime')
    check('real-time panel does not automatically start computation',js('const d=document.querySelector("iframe[name=result-realtime]").contentDocument;return d.body.textContent.includes("开始")'))
    show('summary');js('RESULTS_WORKSPACE.openMaterial(0)')
    wait.until(lambda _:js('return document.querySelector("iframe[name=result-material]")?.dataset.loaded==="true"'))
    check('older saved replay is available inside unified workspace too',js('return document.querySelector("iframe[name=result-material]").contentDocument.body.textContent.includes("回看")&&location.pathname.endsWith("comparison.html")'))
    show('inspection')
    check('returning to inspection preserves cursor selected entity and evidence',js('return Math.abs(COMPARISON_TEST.time-arguments[0])<.01&&COMPARISON_TEST.selected.id===arguments[1]&&COMPARISON_TEST.history.evidence_frames.length>0',cursor,selected))
    js('document.getElementById("play").click()')
    wait.until(lambda _:js('return COMPARISON_TEST.playing&&COMPARISON_TEST.time>arguments[0]+.25',cursor))
    check('inspection video still plays after workspace changes',True)
    show('summary')
    check('changing tabs pauses the inspection video',js('return !COMPARISON_TEST.playing&&document.getElementById("playback-video").paused'))
    paused=js('return COMPARISON_TEST.time')
    show('inspection')
    check('returning retains the paused video cursor',js('return !COMPARISON_TEST.playing&&Math.abs(COMPARISON_TEST.time-arguments[0])<.01',paused))
    check('workspace has no parent JavaScript errors',js('return __errors.length===0'))
    d.get(BASE+'/online/comparison.html#results=pipeline');loaded('pipeline')
    check('pipeline tab supports refresh and direct links',js('return RESULTS_WORKSPACE.active==="pipeline"&&document.getElementById("inspection-workspace").hidden'))
    d.get(BASE+'/')
    wait.until(lambda _:d.current_url.startswith(BASE+'/online/comparison.html'))
    check('root entry now opens preferred unified inspection workspace',True)
    d.get('about:blank');js('document.body.style.margin="0";const f=document.createElement("iframe");f.id="mobile";f.style="width:390px;height:1100px;border:0;display:block";f.src=arguments[0];document.body.append(f)',BASE+'/online/comparison.html')
    d.switch_to.frame(d.find_element(By.ID,'mobile'))
    wait.until(lambda _:js('return !!window.RESULTS_WORKSPACE'))
    check('390px workspace keeps navigation scrolling inside its row',js('return innerWidth===390&&document.documentElement.scrollWidth<=innerWidth+1&&document.querySelector(".workspace-tabs").scrollWidth>innerWidth'))
    show('pipeline');loaded('pipeline')
    check('mobile pipeline stays inside page bounds',js('return document.documentElement.scrollWidth<=innerWidth+1&&document.querySelector("iframe[name=result-pipeline]").getBoundingClientRect().right<=innerWidth+1'))
    d.switch_to.default_content();d.find_element(By.ID,'mobile').screenshot(str(OUT/'mobile-workspace.png'))
    check('existing DAM database bytes are unchanged',before==hashlib.sha256(database.read_bytes()).hexdigest())
    check('browsing results created no new model run',runs_before=={p.name for p in (ROOT/'artifacts/online/raw-stream').glob('run-*') if p.is_dir()})
    (OUT/'validation.json').write_text(json.dumps(dict(count=len(checks),checks=checks,source_sha256=before),ensure_ascii=False,indent=2))
finally:d.quit()
