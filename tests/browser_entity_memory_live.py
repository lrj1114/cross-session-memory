"""Real archived sign: cross-period candidates, scoped events and evidence links."""
import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen

from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/map-review/memory-history';OUT.mkdir(exist_ok=True)
BASE='http://127.0.0.1:8766'
ENTITY='entity-77cb0fd19dd47927ac7652ca'
ANCHOR='obs-acaacf8714e972794c7859eb'
DB=Path('/home/jialianzheng/daaam-runtime/memory-evolution-20261115-final/memory.sqlite3')
before=hashlib.sha256(DB.read_bytes()).hexdigest()
options=Options();options.add_argument('-headless');options.binary_location='/usr/lib/firefox/firefox'
driver=webdriver.Firefox(options=options,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait=WebDriverWait(driver,90);checks=[]
def js(s,*args):return driver.execute_script(s,*args)
def check(label,yes):
    assert yes,label
    checks.append(label);print(label,flush=True)
def memory():return js('return document.getElementById("cross-episode-memory")?._memoryData')
try:
    driver.set_window_size(1920,1400)
    driver.get(BASE+'/online/comparison.html?entity='+ENTITY+'&time=25.025529')
    wait.until(lambda _:memory())
    wait.until(lambda _:js('return !COMPARISON_TEST.busy&&COMPARISON_TEST.pixelsFrameId===250'))
    js('COMPARISON_TEST.stopPolling();window.__errors=[];window.__writes=[];addEventListener("error",e=>__errors.push(e.message));const f=fetch;window.fetch=(u,o={})=>{if(o.method&&o.method!=="GET")__writes.push(u);return f(u,o)}')
    data=memory()
    (OUT/'sign-source-audit.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    check('sign deep link selects original record and exact evidence frame',js('return COMPARISON_TEST.selected.id===arguments[0]&&COMPARISON_TEST.history.observations.length===40&&COMPARISON_TEST.state.frame_id===250',ENTITY))
    check('source bridge matches all forty source observations without asserting physical identity',data['source_bridge']['observation_id']==ANCHOR and data['source_bridge']['sample_count']==40 and not data['source_bridge']['physical_identity_confirmed'])
    check('three direct candidates remain separate from confirmed history',len(data['confirmed_history'])==1 and len(data['unverified_candidates'])==3 and data['counts']['confirmed_cross_episode_sessions']==0)
    check('real candidates cover episodes fourteen fifteen and sixteen',sorted(c['observation']['episode_number'] for c in data['unverified_candidates'])==[14,15,16])
    check('page explicitly states pending identity and zero confirmed earlier episodes',js('const t=document.getElementById("cross-episode-memory").textContent;return t.includes("已确认关联的其他期数 0")&&t.includes("待核验候选 3 条 / 3 期")&&t.includes("不能据此断定它只在本期出现")'))
    check('candidate photos retain original source images without invented boxes',js('return document.querySelectorAll("#cross-episode-memory .memory-card").length===4&&document.querySelectorAll("#cross-episode-memory .target").length===0'))
    js('document.getElementById("cross-episode-memory").scrollIntoView({block:"start"});document.querySelectorAll("#cross-episode-memory img").forEach(i=>i.loading="eager")')
    wait.until(lambda _:js('return [...document.querySelectorAll("#cross-episode-memory img")].every(i=>i.complete&&i.naturalWidth>0)'))
    driver.save_screenshot(str(OUT/'sign-cross-period-candidates.png'))
    check('candidate uncertainty discloses missing image comparisons and thirteen-metre coordinate discrepancy',js('const t=document.getElementById("cross-episode-memory").textContent;return t.includes("图像相似度 未计算")&&t.includes("13.39 m")'))
    for row in [data['anchor']]+[c['observation'] for c in data['unverified_candidates']]:
        with urlopen(BASE+'/online'+row['image_url'],timeout=30) as r:
            check('evidence image resolves for '+row['session_id'],r.status==200 and r.headers['Content-Type'].startswith('image/'))
    js('document.querySelector("[data-memory-tab=writes]").click()')
    check('memory write tab retains first archive track creation and description source steps',js('return document.querySelectorAll("#cross-episode-memory [data-memory-event]").length===3&&document.getElementById("cross-episode-memory").textContent.includes("DAM 描述写入")'))
    check('candidate events never enter selected entity timeline',all(e['kind']=='memory_operation' and not e['physical_change_confirmed'] for e in data['events']))
    check('event memory separates source availability from the actual rerun completion clock',js('const t=document.getElementById("cross-episode-memory").textContent;return t.includes("描述在回看轴上可用")&&t.includes("重跑实际模型完成")'))
    js('document.getElementById("cross-episode-memory").scrollIntoView({block:"start"})')
    driver.save_screenshot(str(OUT/'sign-event-memory.png'))
    all_events=BASE+'/online'+data['episode_events_url']
    candidate=data['unverified_candidates'][0]['observation']
    driver.get(BASE+'/online'+candidate['archive_url'])
    wait.until(lambda _:js('return document.getElementById("archive-entity-memory")?._memoryData'))
    check('candidate link opens its own episode and selects the exact archived observation',js('return EPISODE_TEST.state.session_id===arguments[0]&&document.getElementById("archive-entity-memory")._memoryData.anchor.id===arguments[1]',candidate['session_id'],candidate['id']))
    check('archive link advances far enough to reveal the original observation',js('return EPISODE_TEST.state.objects.some(o=>o.id===arguments[0])',candidate['id']))
    driver.save_screenshot(str(OUT/'historical-sign-selected.png'))
    driver.get(all_events)
    wait.until(lambda _:js('return window.EPISODE_TEST?.state?.session_id==="20260914_111154"&&!EPISODE_TEST.loading&&EPISODE_TEST.state.counts.events>0'))
    check('all episode events link opens full archive with observation and change event list',js('return EPISODE_TEST.state.counts.events===document.querySelectorAll("#events [data-event]").length&&document.getElementById("seek").value===document.getElementById("seek").max'))
    driver.save_screenshot(str(OUT/'episode-event-list.png'))
    event=js('return EPISODE_TEST.state.events[0].id')
    js('EPISODE_TEST.showEvent(arguments[0])',event)
    check('episode event selection shows original evidence and source fields',js('return document.getElementById("detail").textContent.includes(arguments[0])&&document.querySelectorAll("#detail .evidence img").length>0',event))
    driver.get(BASE+'/online/comparison.html?entity='+ENTITY+'&time=25.025529')
    wait.until(lambda _:memory())
    driver.set_window_size(390,844)
    js('document.getElementById("cross-episode-memory").scrollIntoView({block:"start"})')
    check('mobile memory cards remain within viewport',js('return document.documentElement.scrollWidth<=innerWidth+1&&getComputedStyle(document.querySelector(".memory-candidates")).gridTemplateColumns.split(" ").length===1'))
    driver.save_screenshot(str(OUT/'mobile-memory.png'))
    js('document.querySelector("[data-memory-tab=writes]").click();document.querySelector("[data-history-mode=observations]").click()')
    check('same-run evidence controls preserve the selected memory write tab',js('return document.querySelectorAll("#cross-episode-memory [data-memory-event]").length===3'))
    other='entity-c435a9bce55c408aac1fe81a'
    js('COMPARISON_TEST.selectEntity("new",arguments[0])',other)
    wait.until(lambda _:memory() and memory().get('requested_entity_id')==other)
    check('adjacent sign never inherits this sign source link or candidate history',memory()['source_bridge']['observation_id']!=ANCHOR and all(c['observation']['id']!=ANCHOR for c in memory()['unverified_candidates']))
    check('archived memory database remains byte-for-byte unchanged',before==hashlib.sha256(DB.read_bytes()).hexdigest())
    (OUT/'validation.json').write_text(json.dumps(dict(checks=checks,count=len(checks),database_sha256=before,read_only=True),ensure_ascii=False,indent=2))
finally:
    driver.quit()
