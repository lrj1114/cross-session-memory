"""Verify the actual 25-session baseline + saved native DAM update in its workspace."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/online/cumulative25-20261117';BASE='http://127.0.0.1:8766/online';checks=[]
def get(path):
    with urlopen(BASE+path,timeout=60) as r:return json.load(r)
r=get('/api/cumulative25/report')
assert r['status']=='completed'
assert r['baseline']['counts']['sessions']==25 and r['after_counts']['sessions']==26
assert r['processed_frames']==5935 and len(r['visible_records'])==386
assert len({x['source_entity_id'] for x in r['visible_records']})==386
assert sum(r['visible_outcomes'].values())==386
assert r['source_observations']==r['after_counts']['observations']-r['baseline']['counts']['observations']+r['after_counts']['deferred_observations']
o=Options();o.add_argument('-headless');o.binary_location='/usr/lib/firefox/firefox'
d=webdriver.Firefox(options=o,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')));wait=WebDriverWait(d,90)
def js(s,*a):return d.execute_script(s,*a)
def check(label,result):
    assert result,label
    checks.append(label);print(label,flush=True)
try:
    d.set_window_size(1920,1400);d.get(BASE+'/comparison.html#results=cumulative')
    wait.until(lambda _:js('return document.querySelector("iframe[name=result-cumulative]")?.contentWindow.CUMULATIVE_TEST?.report?.status==="completed"'))
    check('25 to 26 actual experiment is available inside preferred workspace',js('return RESULTS_WORKSPACE.active==="cumulative"'))
    frame=d.find_element('css selector','iframe[name=result-cumulative]');d.switch_to.frame(frame)
    js('window.__errors=[];window.__writes=[];addEventListener("error",e=>__errors.push(e.message));const saved=fetch;window.fetch=(u,o={})=>{if(o.method&&o.method!=="GET")__writes.push(u);return saved(u,o)}')
    check('report exposes all 5935 committed frames and 386 unique source records',js('const r=CUMULATIVE_TEST.report;return r.processed_frames===5935&&r.visible_records.length===386&&new Set(r.visible_records.map(e=>e.source_entity_id)).size===386'))
    check('baseline excludes query observations and after state has 26 sessions',js('const r=CUMULATIVE_TEST.report;return r.query_observations_in_baseline===0&&r.baseline.sessions.length===25&&r.after_counts.sessions===26'))
    check('before and after database counts are rendered',js('return document.querySelectorAll("#counts tbody tr").length>=4'))
    check('offline coordinate limitation and reused model input are visible',js('return document.body.textContent.includes("冻结离线坐标")&&document.body.textContent.includes("复用已完成的模型输出")'))
    check('old and added map surface samples are displayed',js('return CUMULATIVE_TEST.report.map.old.length>0&&CUMULATIVE_TEST.report.map.added.length>0&&CUMULATIVE_TEST.report.map_cells_added===99030&&CUMULATIVE_TEST.hits.length>0'))
    old=js('return document.getElementById("map").toDataURL()');js('document.getElementById("zoom-in").click()')
    check('map zoom changes the actual rendered view',old!=js('return document.getElementById("map").toDataURL()'))
    js('document.getElementById("outcome").value="reused_historical";document.getElementById("outcome").dispatchEvent(new Event("change"))')
    check('historical reuse filter shows 10 source records',js('return document.querySelectorAll("#rows .row").length===10'))
    eid=js('return CUMULATIVE_TEST.report.visible_records.find(r=>r.outcome==="reused_historical").source_entity_id')
    js('CUMULATIVE_TEST.choose(arguments[0])',eid)
    wait.until(lambda _:js('return document.querySelectorAll("#detail .photo img").length===2&&[...document.querySelectorAll("#detail .photo img")].every(i=>i.complete&&i.naturalWidth>0)'))
    check('reused entity shows original historical and current RGB evidence',True)
    detail=get('/api/cumulative25/entity/'+eid)
    check('reuse retains baseline entity ID and increases its observation count',detail['entity_id']==detail['before']['entity_id'] and detail['after']['observation_count']>detail['before']['observation_count'])
    check('raw details expose actual committed SQLite row and exact source observations',detail['read_only'] and detail['raw_entity']['entity_id']==detail['entity_id'] and bool(detail['recent_source_observations']))
    js('document.getElementById("detail").scrollIntoView({block:"start"})');d.save_screenshot(str(OUT/'browser-reused-entity.png'))
    ac=next(x for x in r['visible_records'] if x['source_entity_id'].endswith('ac7652ca'))
    js('CUMULATIVE_TEST.choose(arguments[0])',ac['source_entity_id'])
    wait.until(lambda _:js('return document.getElementById("detail").textContent.includes("ac7652ca")'))
    check('user sign record is directly inspectable and stays unverified',ac['outcome']=='unresolved' and js('return document.getElementById("detail").textContent.includes("身份待核验")'))
    check('viewing results performs no processing writes',js('return __writes.length===0'))
    check('experiment page has no JavaScript errors',js('return __errors.length===0'))
    d.switch_to.default_content();js('window.scrollTo(0,0)');d.save_screenshot(str(OUT/'browser-workspace.png'))
    d.get('about:blank');js('document.body.style.margin="0";const f=document.createElement("iframe");f.id="mobile";f.style="width:390px;height:1100px;border:0;display:block";f.src=arguments[0];document.body.append(f)',BASE+'/cumulative-update.html')
    d.switch_to.frame(d.find_element('id','mobile'));wait.until(lambda _:js('return window.CUMULATIVE_TEST?.report?.status==="completed"'))
    check('390px experiment has no horizontal page overflow',js('return innerWidth===390&&document.documentElement.scrollWidth<=innerWidth+1'))
    for path,sha in r['source_hashes'].items():
        check('source database remains byte-identical: '+Path(path).parent.name,hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha)
    (OUT/'browser-validation.json').write_text(json.dumps(dict(count=len(checks),checks=checks),ensure_ascii=False,indent=2))
finally:d.quit()
