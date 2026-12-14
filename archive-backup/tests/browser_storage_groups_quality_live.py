"""Real local-page checks for raw storage, grouped entities and map clusters."""
import hashlib
import json
import time
from pathlib import Path
from urllib.request import urlopen

from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/online/memory-storage-quality-20261117'
BASE='http://127.0.0.1:8766'
BLACK='entity-259e5be0ab54725e52326956'
config=json.loads((ROOT/'artifacts/online/raw-stream/comparison.json').read_text())
database=ROOT/'artifacts/online/raw-stream'/config['native_run']/'live.sqlite3'
before=hashlib.sha256(database.read_bytes()).hexdigest()
checks=[]
for attempt in range(50):
    try:
        with urlopen(BASE+'/online/comparison.html',timeout=2) as ready:
            if ready.status==200:break
    except OSError:
        time.sleep(.2)
o=Options();o.add_argument('-headless');o.binary_location='/usr/lib/firefox/firefox'
d=webdriver.Firefox(options=o,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait=WebDriverWait(d,90)
def js(s,*a):return d.execute_script(s,*a)
def check(label,result):
    assert result,label
    checks.append(label);print(label,flush=True)
try:
    d.set_window_size(1920,1400)
    d.get(BASE+'/online/comparison.html?time=40&entity='+BLACK)
    wait.until(lambda _:js('return window.COMPARISON_TEST?.history?.entity?.entity_id===arguments[0]',BLACK))
    js('COMPARISON_TEST.stopPolling();window.__errors=[];addEventListener("error",e=>__errors.push(e.message))')
    check('black source remains directly auditable with a quality explanation',js('return COMPARISON_TEST.history.entity.evidence_quality.status==="rejected"&&document.getElementById("detail").textContent.includes("未通过证据质量检查")'))
    check('black entity is excluded from usable list and map records',js('return !COMPARISON_TEST.state.runs.new.entities.some(e=>e.entity_id===arguments[0])',BLACK))
    js('document.querySelector(".raw-storage").open=true')
    wait.until(lambda _:js('return document.getElementById("entity-storage-memory")._storageData?.raw_entity?.entity_id===arguments[0]',BLACK))
    check('raw panel reads exact SQLite entity and immutable unnamed source observations',js('const r=document.getElementById("entity-storage-memory")._storageData;return r.read_only&&r.raw_entity.entity_id===arguments[0]&&r.raw_observations.length===13&&r.raw_semantic_revisions.length>0&&r.source_database.endsWith("live.sqlite3")',BLACK))
    js('document.getElementById("detail").scrollTop=0;document.getElementById("detail").scrollIntoView({block:"start"})')
    d.save_screenshot(str(OUT/'raw-storage-and-quality.png'))
    js('COMPARISON_TEST.seek(594)')
    wait.until(lambda _:js('return !COMPARISON_TEST.busy&&COMPARISON_TEST.time>590&&COMPARISON_TEST.state.runs.new.entity_groups.length>0'))
    check('coframe groups appear before individual records',js('return document.querySelector("#entities [data-entity]").dataset.entity.startsWith("group-")'))
    group=js('return COMPARISON_TEST.state.runs.new.entity_groups[0]')
    js('COMPARISON_TEST.selectEntity("new",arguments[0])',group['group_id'])
    check('group detail has position count member records and raw group evidence',js('const t=document.getElementById("detail").textContent;return t.includes("位置")&&t.includes("重复轨迹不累计")&&t.includes("展开组内小实体")&&t.includes("entity-groups.sqlite3")'))
    check('group shows the exact common source image and member boxes',js('return document.querySelector("#detail img").src.includes(arguments[0])&&document.querySelectorAll("#detail .target").length===arguments[1]',group['representative_evidence']['image_sha256'],group['member_count']))
    js('document.getElementById("detail").scrollTop=0;document.getElementById("detail").scrollIntoView({block:"start"})')
    d.save_screenshot(str(OUT/'cone-group-members.png'))
    member=group['member_entity_ids'][0]
    js('document.querySelector("#detail details").open=true;document.querySelector("#detail [data-entity]").click()')
    wait.until(lambda _:js('return COMPARISON_TEST.history?.requested_entity_id===arguments[0]',member))
    check('child entity opens its own source evidence and group relationship',js('return COMPARISON_TEST.history.evidence_frames.length>0&&COMPARISON_TEST.history.entity_groups.some(g=>g.member_entity_ids.includes(arguments[0]))',member))
    js('document.querySelector(".raw-storage").open=true')
    wait.until(lambda _:js('return document.getElementById("entity-storage-memory")._storageData?.raw_entity'))
    check('raw observation pagination is available for long tracks',js('const r=document.getElementById("entity-storage-memory")._storageData;return r.observations_total<=20||r.next_offset===20'))
    check('comparison page has no JavaScript runtime errors',js('return __errors.length===0'))
    d.get(BASE+'/guide/园区总地图.html')
    wait.until(lambda _:js('return window.UNIFIED_VIEW_TEST?.mapReady&&document.querySelectorAll("#markers .cluster").length>0'))
    check('total map defaults to all 26 sessions and explains historical subset',js('return UNIFIED_VIEW_TEST.scope==="all"&&UNIFIED_VIEW_TEST.currentRows.length===3379&&document.getElementById("source-scope").textContent.includes("新版DAM第26期运行库尚未合入")'))
    js('document.querySelector("#markers .cluster").click()')
    check('cluster list opens inside map and every record is individually selectable',js('const p=document.getElementById("cluster-list"),r=p.getBoundingClientRect(),m=document.getElementById("map-wrap").getBoundingClientRect();return !p.hidden&&m.contains===undefined&&r.left>=m.left&&r.right<=m.right+1&&r.top>=m.top&&r.bottom<=m.bottom+1&&p.querySelectorAll("[data-cluster-obs]").length>1'))
    target=js('return document.querySelector("[data-cluster-obs]").dataset.clusterObs')
    js('document.getElementById("map-wrap").scrollIntoView({block:"center"})')
    d.save_screenshot(str(OUT/'map-cluster-list.png'))
    js('document.querySelector("[data-cluster-obs]").click()')
    wait.until(lambda _:js('return UNIFIED_VIEW_TEST.observation===arguments[0]',target))
    check('cluster child selects exact observation and closes popup',js('return document.getElementById("cluster-list").hidden'))
    js('document.querySelector("#markers .cluster").click();document.getElementById("scope").value=UNIFIED_VIEW_TEST.data.meta.latest_session;document.getElementById("scope").dispatchEvent(new Event("change"))')
    check('changing session clears popup and retains latest source subset',js('return document.getElementById("cluster-list").hidden&&UNIFIED_VIEW_TEST.currentRows.length===144'))
    check('source replay database bytes remain unchanged',hashlib.sha256(database.read_bytes()).hexdigest()==before)
    (OUT/'browser-validation.json').write_text(json.dumps(dict(checks=checks,count=len(checks),source_sha256=before),ensure_ascii=False,indent=2))
finally:d.quit()
