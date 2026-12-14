"""Real entity crops, grouped frame evidence, and understandable memory records."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/map-review/memory-clarity';OUT.mkdir(exist_ok=True)
BASE='http://127.0.0.1:8766';ENTITY='entity-77cb0fd19dd47927ac7652ca';DB=Path('/home/jialianzheng/daaam-runtime/memory-evolution-20261115-final/memory.sqlite3')
before=hashlib.sha256(DB.read_bytes()).hexdigest();checks=[]
o=Options();o.add_argument('-headless');o.binary_location='/usr/lib/firefox/firefox';d=webdriver.Firefox(options=o,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')));wait=WebDriverWait(d,90)
def js(s,*a):return d.execute_script(s,*a)
def check(label,yes):
 assert yes,label
 checks.append(label);print(label,flush=True)
try:
 d.set_window_size(1920,1400);d.get(BASE+'/online/comparison.html?entity='+ENTITY+'&time=25.025529#detail')
 wait.until(lambda _:js('return window.COMPARISON_TEST?.history?.observation_segments&&document.getElementById("cross-episode-memory")?._memoryData&&!COMPARISON_TEST.busy'))
 js('COMPARISON_TEST.stopPolling();window.__errors=[];addEventListener("error",e=>__errors.push(e.message))')
 check('forty sign frames are summarized as one four-second encounter',js('const s=COMPARISON_TEST.history.observation_segments;return s.length===1&&s[0].frame_count===40&&Math.abs(s[0].duration_s-4.0049264)<.001&&document.querySelectorAll(".history-grid .history-row").length===1'))
 check('summary uses the genuine description source frame and target box',js('return document.querySelector(".history-row").textContent.includes("FRAME 250")&&document.querySelector(".history-row .target").dataset.entity===arguments[0]',ENTITY))
 check('all visible inspection records have their own source thumbnail',js('return [...document.querySelectorAll("#entities button[data-entity]")].every(b=>b.querySelector("img.entity-thumb")?.src.includes("/raw-thumbnail/"))'))
 js('document.querySelectorAll("#entities img").forEach(i=>i.loading="eager")')
 wait.until(lambda _:js('return [...document.querySelectorAll("#entities img")].every(i=>i.complete&&i.naturalWidth>0)'))
 check('thumbnail images are encoded at bounded display resolution',js('return [...document.querySelectorAll("#entities img")].every(i=>i.naturalWidth<=144&&i.naturalHeight<=108)'))
 js('document.getElementById("entities-panel").scrollIntoView({block:"start"})');d.save_screenshot(str(OUT/'thumbnail-list-summary.png'))
 thumbs=js('return [...document.querySelectorAll("#entities button[data-entity]")].filter(b=>/ac7652ca|ac1fe81a/.test(b.dataset.entity)).map(b=>b.querySelector("img").src)')
 check('adjacent signs use different source-box crops',len(thumbs)==2 and thumbs[0]!=thumbs[1] and urlopen(thumbs[0]).read()!=urlopen(thumbs[1]).read())
 js('document.querySelector("[data-history-mode=observations]").click()')
 check('raw forty-frame evidence remains available without repeating forty descriptions',js('return document.querySelectorAll(".history-grid .history-row").length===40&&document.querySelectorAll(".history-grid .description-zh").length===0'))
 js('document.querySelector("[data-history-mode=summary]").click();document.querySelector("[data-memory-tab=events]").click()')
 check('ordinary observation and write operations do not become change events',js('return document.querySelectorAll("#cross-episode-memory [data-memory-event]").length===0&&document.getElementById("cross-episode-memory").textContent.includes("尚无已保存的变化线索")'))
 js('document.querySelector("[data-memory-tab=writes]").click()')
 check('three same-encounter processing steps are folded under one write group',js('return document.querySelectorAll(".memory-write-group").length===1&&!document.querySelector(".memory-write-steps").open&&document.querySelectorAll(".memory-write-steps [data-memory-event]").length===3'))
 js('document.querySelector(".memory-write-steps").open=true;document.getElementById("cross-episode-memory").scrollIntoView({block:"start"})');d.save_screenshot(str(OUT/'one-write-three-steps.png'))
 d.set_window_size(390,844)
 check('thumbnail rows fit mobile viewport',js('return document.documentElement.scrollWidth<=innerWidth+1&&[...document.querySelectorAll("#entities .entity-thumb")].every(i=>i.getBoundingClientRect().width<=106)'))
 d.set_window_size(1920,1400);d.get(BASE+'/online/episode-history.html?session=20260914_111154&time=end&focus=events')
 wait.until(lambda _:js('return window.EPISODE_TEST?.state?.time>590&&!EPISODE_TEST.loading'))
 check('episode page defaults to three pending change clues instead of seventy-five events',js('return document.getElementById("event-filter").value==="change_candidate"&&document.querySelectorAll("#events [data-event]").length===3'))
 js('document.getElementById("event-filter").value="observation_episode";document.getElementById("event-filter").dispatchEvent(new Event("change"))')
 check('seventy-two ordinary sightings are available under observation summaries',js('return document.querySelectorAll("#events [data-event]").length===72'))
 event=js('return EPISODE_TEST.state.events.find(e=>e.id==="episode-e43c080c5de0f7bddc02a74d")?.id||EPISODE_TEST.state.events.find(e=>e.type==="barrier_observation").id')
 js('EPISODE_TEST.showEvent(arguments[0]);document.getElementById("detail").scrollIntoView({block:"center"})',event)
 check('traffic cone evidence says what was seen without implying an incident',js('const t=document.getElementById("detail").textContent;return t.includes("看到路锥")&&t.includes("普通观测摘要")&&t.includes("没有识别出具体动作")'))
 check('technical JSON is removed from ordinary record detail',js('return document.querySelectorAll("#detail pre").length===0&&![...document.querySelectorAll("#detail details")].some(e=>e.open)&&!document.getElementById("detail").textContent.includes("状态：candidate")'))
 check('ordinary record still shows its exact original evidence image',js('return document.querySelectorAll("#detail .evidence img").length>0&&document.querySelector("#detail .evidence a").href.includes("/api/episodes/evidence/")'))
 wait.until(lambda _:js('return [...document.querySelectorAll("#detail .evidence img")].every(i=>i.complete&&i.naturalWidth>0)'))
 d.save_screenshot(str(OUT/'plain-cone-observation.png'))
 person=js('return EPISODE_TEST.state.events.find(e=>e.type==="person_observation").id');js('EPISODE_TEST.showEvent(arguments[0])',person)
 check('person sighting does not infer activity from a single caption',js('const t=document.getElementById("detail").textContent;return t.includes("看到行人")&&!t.includes("人员活动线索")'))
 d.get(BASE+'/guide/园区总地图.html#entity=entity-d65a8ff1e29ab148a86292c4')
 wait.until(lambda _:js('return window.UNIFIED_VIEW_TEST?.selected==="entity-d65a8ff1e29ab148a86292c4"&&document.querySelector(".encounter")'))
 check('three overlapping extinguisher tracks display as one encounter',js('return document.querySelectorAll("#detail .encounter").length===1&&document.querySelector(".encounter").textContent.includes("3 条原始轨迹来源")'))
 check('original three tracks remain available with second-level timestamps',js('const e=document.querySelector(".encounter details");return !e.open&&e.querySelectorAll("[data-history]").length===3&&e.textContent.includes("11:18:16")&&e.textContent.includes("11:18:20")&&e.textContent.includes("11:18:24")'))
 js('document.querySelector(".encounter").scrollIntoView({block:"center"})');d.save_screenshot(str(OUT/'extinguishers-one-encounter.png'))
 source=js('return document.querySelectorAll(".encounter details [data-history]")[0].dataset.history');js('document.querySelectorAll(".encounter details [data-history]")[0].click()')
 wait.until(lambda _:js('return UNIFIED_VIEW_TEST.observation===arguments[0]',source))
 check('expanding a track still selects its original source rather than another entity',js('return UNIFIED_VIEW_TEST.selected==="entity-d65a8ff1e29ab148a86292c4"'))
 check('memory database is unchanged by all display operations',before==hashlib.sha256(DB.read_bytes()).hexdigest())
 (OUT/'validation.json').write_text(json.dumps(dict(checks=checks,count=len(checks),database_sha256=before),ensure_ascii=False,indent=2))
finally:d.quit()
