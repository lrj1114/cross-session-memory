"""Browser contract checks for asynchronous DAM rendering, without a GPU run."""
import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/online/browser/realtime-semantics'
OUT.mkdir(parents=True, exist_ok=True)
STAMP = 1789355560
DESCRIBED = 'entity-dam-described'
AWAITING = 'entity-dam-awaiting'
CHANGED = 'entity-physically-changed'


def frame(path, eid, frame_id, observed_at, box):
    return dict(image_url=path, image_width=640, image_height=360,
                frame_id=frame_id, observed_at=observed_at,
                boxes=[dict(entity_id=eid, bbox_xyxy=box)], points=[])


SOURCE = frame('/fixture-source.svg', DESCRIBED, 12, STAMP, [64, 36, 192, 216])
LATEST = frame('/fixture-latest.svg', DESCRIBED, 40, STAMP + 3, [300, 80, 350, 210])
entities = [
    dict(entity_id=AWAITING, category='unknown', description='', position=[0, 0, 0],
         observed_this_run=True, has_change=False,
         attributes={'semantic_status': 'awaiting_dam_description'}),
    dict(entity_id=DESCRIBED, display_name='灭火器', category='fire_extinguisher',
         description='A red fire extinguisher.', description_zh='一个红色灭火器。',
         position=[2, 1, 0], observed_this_run=True, has_change=False,
         attributes={'semantic_status': 'dam_description_unverified'}),
    dict(entity_id=CHANGED, category='barrier', description='A moved barrier.',
         position=[3, 3, 0], observed_this_run=True, has_change=True,
         attributes={'semantic_status': 'dam_description_unverified'}),
]
STATUS = dict(
    status='completed', running=False, run_id='fixture', source_session='demo',
    processed_frames=40, input_frames=50, dropped_frames=10, fps=8.0,
    sensor_elapsed_s=4, perception_backend='process',
    semantics=dict(backend='daaam_native_dam', enabled=True, submitted=3,
                   selected=3, completed=2, pending=1, dropped=0,
                   failed=0, errors=0, unfinished=0, cancelled=0),
    localization=dict(status='localized', accepted=True), latest_frame=LATEST,
    state=dict(entities=entities, camera_position=[0, 0, 0], map_cells=[],
               recent_events=[dict(type='semantic_updated', entity_id=DESCRIBED,
                                   session_id='demo-fixture', timestamp=STAMP + 4)],
               counts=dict(observations_this_run=40)),
)
HISTORY = dict(
    entity=entities[1], latest_evidence_frame=LATEST, evidence_frames=[LATEST],
    observations=[dict(observation_id='observation-latest', timestamp=STAMP + 3,
                       description='A red fire extinguisher.',
                       description_zh='一个红色灭火器。', overlay_frame=LATEST)],
    semantic_revisions=[
        dict(revision_id='revision-source', observed_at=STAMP, available_at=STAMP + 4,
             description='A red fire extinguisher.', description_zh='一个红色灭火器。',
             current_applied=True, overlay_frame=SOURCE),
        dict(revision_id='revision-no-image', observed_at=STAMP - 10,
             available_at=STAMP + 5, description='An older description.',
             description_zh='较早的描述。', current_applied=False, evidence={}),
    ],
)
WRITES = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        WRITES.append(self.path)
        self.send_error(405)

    def do_GET(self):
        path = self.path.removeprefix('/online')
        if path == '/realtime.html':
            content = (ROOT / 'src/park_memory/realtime.html').read_bytes()
            kind = 'text/html; charset=utf-8'
        elif path == '/api/raw-stream/status':
            content, kind = json.dumps(STATUS).encode(), 'application/json'
        elif path == '/api/raw-stream/map-context':
            content, kind = b'{"available":false}', 'application/json'
        elif path.startswith('/api/raw-stream/entities/'):
            content, kind = json.dumps(HISTORY).encode(), 'application/json'
        elif path.startswith('/fixture-'):
            color = '#eef8bb' if path == '/fixture-source.svg' else '#bfdfef'
            content = f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360"><rect width="640" height="360" fill="{color}"/></svg>'.encode()
            kind = 'image/svg+xml'
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)


server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
options = Options()
options.binary_location = '/usr/lib/firefox/firefox'
options.add_argument('-headless')
driver = webdriver.Firefox(options=options, service=Service(str(
    Path.home() / '.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait = WebDriverWait(driver, 30)
checks = []


def js(code, *args):
    return driver.execute_script(code, *args)


def check(label, condition):
    assert condition, label
    checks.append(label)
    print(label, flush=True)


try:
    driver.set_window_size(1800, 1400)
    driver.get(f'http://127.0.0.1:{server.server_port}/online/realtime.html')
    wait.until(lambda _: js('return window.RAW_MEMORY_TEST?.status.semantics?.completed===2'))
    js('RAW_MEMORY_TEST.stopPolling();window.__errors=[];addEventListener("error",e=>__errors.push(e.message))')
    check('page script parses', js('try{new Function(document.scripts[0].textContent);return true}catch(e){return e.message}') is True)
    check('native DAM pipeline is named accurately', js('return document.getElementById("recognitionDescription").textContent.includes("原生逻辑")&&!document.getElementById("recognitionDescription").textContent.includes("8 类")'))
    check('async queue progress is visible', js('return !document.getElementById("semanticProgress").hidden&&document.getElementById("semanticCounts").textContent.includes("已返回 2 个 · 待返回 1 个")'))
    check('unclassified tracks are explicitly awaiting descriptions', js('return document.querySelector("[data-entity=entity-dam-awaiting]").textContent.includes("等待 DAM 描述")'))
    check('DAM labels remain unverified', js('return document.querySelector("[data-entity=entity-dam-described]").textContent.includes("DAM 描述 · 待核对")'))
    check('semantic completion does not make an entity red', js('return !document.querySelector(".entity[data-entity=entity-dam-described]").classList.contains("critical")&&document.querySelectorAll(".entity.critical").length===1'))
    check('semantic event is distinguished from physical change', js('return document.getElementById("events").textContent.includes("DAM 描述返回 · 非物理变化")'))
    js('RAW_MEMORY_TEST.selectEntity(arguments[0],false)', DESCRIBED)
    wait.until(lambda _: js('return document.querySelectorAll(".semantic-revision").length===2'))
    check('source and completion times are displayed separately', js('return document.querySelector(".semantic-revision .source-time").textContent.includes("源画面")&&document.querySelector(".semantic-revision .arrival-time").textContent.includes("描述返回")'))
    check('DAM description uses its own exact source image', js('return document.querySelector("[data-revision-id=revision-source] img").src.endsWith("/fixture-source.svg")'))
    check('missing semantic evidence never borrows latest image', js('return document.querySelector("[data-revision-id=revision-no-image] img")===null&&document.querySelector("[data-revision-id=revision-no-image] .photo").disabled'))
    js('document.querySelector("[data-revision-id=revision-source] .photo").click()')
    wait.until(lambda _: js('return document.getElementById("photoDialog").open'))
    check('enlarged semantic image keeps source-frame box', js('return document.getElementById("dialogImage").src.endsWith("/fixture-source.svg")&&document.querySelector("#dialogOverlay .target-box").style.left==="10%"'))
    driver.find_element('id', 'closePhoto').click()
    driver.save_screenshot(str(OUT / 'native-dam-overview.png'))
    js('document.querySelector(".semantic-history").scrollIntoView({block:"center"})')
    driver.save_screenshot(str(OUT / 'native-dam-history.png'))
    HISTORY['semantic_revisions'].append(dict(
        revision_id='revision-after-last-frame', observed_at=STAMP + 2,
        available_at=STAMP + 8, description='Description after the final frame.',
        description_zh='最后一帧处理结束后返回的描述。', overlay_frame=SOURCE))
    final = copy.deepcopy(STATUS)
    final['semantics'].update(completed=3, pending=0)
    js('RAW_MEMORY_TEST.applyStatus(arguments[0])', final)
    wait.until(lambda _: js('return document.querySelectorAll(".semantic-revision").length===3'))
    check('late completion refreshes history even after frame processing stops', True)
    incomplete = copy.deepcopy(final)
    incomplete['semantics'].update(submitted=80, dropped=4, selected=43,
                                    completed=37, pending=0, unfinished=6, cancelled=6)
    js('RAW_MEMORY_TEST.applyStatus(arguments[0])', incomplete)
    check('final status distinguishes frame counts and unfinished object descriptions', js('const text=document.getElementById("semanticCounts").textContent;return ["已提交 80 帧","未入队 4 帧","已选 43 个","已返回 37 个","待返回 0 个","收尾未完成 6 个","已取消 6 个"].every(t=>text.includes(t))&&document.getElementById("runStatus").textContent.includes("有描述未完成")&&document.getElementById("semanticQueueNote").textContent.includes("不代表所有对象均已成功描述")'))
    failed = copy.deepcopy(STATUS)
    failed.update(status='draining', running=True)
    failed['semantics'].update(failed=1, errors=1, last_error='DAM worker unavailable', draining=True)
    js('RAW_MEMORY_TEST.applyStatus(arguments[0])', failed)
    check('queue drain and model failure are explicit', js('return document.getElementById("runStatus").textContent.includes("收尾")&&document.getElementById("semanticHeading").textContent.includes("收尾")&&!document.getElementById("semanticError").hidden&&document.getElementById("semanticError").textContent.includes("DAM worker unavailable")'))
    legacy = copy.deepcopy(STATUS)
    legacy['semantics'] = dict(backend='grounding_dino', enabled=False)
    js('RAW_MEMORY_TEST.applyStatus(arguments[0])', legacy)
    check('optional old detector mode retains its own explanation', js('return document.getElementById("semanticProgress").hidden&&document.getElementById("recognitionDescription").textContent.includes("Grounding DINO Tiny")'))
    legacy.pop('semantics')
    legacy['configured_semantic_model'] = 'daaam_native_dam'
    js('RAW_MEMORY_TEST.applyStatus(arguments[0])', legacy)
    check('next-run DAM configuration never relabels retained detector results', js('return !document.getElementById("configuredModeNote").hidden&&document.getElementById("configuredModeNote").textContent.includes("下一轮已配置原生 DAAAM + DAM")&&document.getElementById("configuredModeNote").textContent.includes("重新运行原始画面")&&document.getElementById("recognitionDescription").textContent.includes("Grounding DINO Tiny")&&document.getElementById("semanticProgress").hidden'))
    js('RAW_MEMORY_TEST.applyStatus(arguments[0])', STATUS)
    driver.set_window_size(390, 1000)
    check('mobile has no horizontal overflow', js('return document.documentElement.scrollWidth<=innerWidth'))
    check('viewing semantic history never sends processing commands', not WRITES)
    check('no browser errors', js('return __errors.length===0'))
    (OUT / 'validation.json').write_text(json.dumps(dict(
        checks=checks, note='Browser-only API fixture; verifies rendering and source association, not actual model quality.'), ensure_ascii=False, indent=2))
    print('passed', len(checks))
except Exception:
    driver.save_screenshot(str(OUT / 'failure.png'))
    print(driver.find_element('tag name', 'body').text[:6000])
    raise
finally:
    driver.quit()
    server.shutdown()
