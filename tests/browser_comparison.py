"""Browser contract fixture for exact-source-frame, read-only method comparison.

This does not measure detector quality or substitute for the full RGB-D run.
"""
import json
from bisect import bisect_right
import math
import threading
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/online/browser/comparison-fixture'
OUT.mkdir(parents=True, exist_ok=True)
STAMP = 1789355560
WRITES = []
READS = []
FRAME_READS = []
FULL_READS = []
ENTITY = 'entity-example-fire-extinguisher'
OTHER = 'entity-tracked-awaiting-description'
FRAME_COUNT = 31
SOURCE_TIMES = [i / 10 for i in range(FRAME_COUNT)]
SOURCE_TIMES[3] = (STAMP + .300004) - STAMP
NATIVE_ENABLED = False
VIDEO_FILE = OUT / 'native-fixture.mp4'


def source_frame(frame_id):
    return dict(frame_id=frame_id, image_url=f'/comparison-source/{frame_id}',
                width=640, height=360, timestamp=STAMP + SOURCE_TIMES[frame_id],
                frame_time_s=SOURCE_TIMES[frame_id], frame_end_time_s=SOURCE_TIMES[frame_id+1] if frame_id+1<FRAME_COUNT else 3.1)


def entity(run, unknown=False):
    return dict(entity_id=OTHER if unknown else ENTITY,
                display_name='已跟踪区域' if unknown else '灭火器' if run == 'new' else '电气柜',
                category='unknown' if unknown else 'fire_extinguisher' if run == 'new' else 'electrical_box',
                description='' if unknown else 'A red fire extinguisher.' if run == 'new' else '',
                description_zh='' if unknown else '一个红色灭火器。' if run == 'new' else '',
                position=[2, 1, 0] if unknown else [0, 0, 0],
                last_seen=STAMP+SOURCE_TIMES[3], first_seen=STAMP+SOURCE_TIMES[3],
                inspection_visible=not unknown,
                inspection_category='unknown' if unknown else 'fire_extinguisher' if run=='new' else 'electrical_box',
                inspection_name='未命名区域' if unknown else '灭火器' if run=='new' else '电气柜',
                observed_this_run=True, has_change=False)


STATUS = dict(duration=3.1, video=dict(src='/video', duration=3, width=640, height=360,
                                      session_id='20260914_111154'), runs={
    'old': dict(run_id='old-fixture', status='completed', processed_frames=30,
                input_frames=31, dropped_frames=1, sensor_elapsed_s=3.0, fps=7.95),
    'new': dict(run_id='new-fixture', status='running', running=True, processed_frames=21,
                input_frames=31, dropped_frames=0, available_until=2, fps=6.3,
                semantics=dict(selected=4, completed=2, pending=2, unfinished=0)),
})


def state(at):
    frame_id = min(FRAME_COUNT - 1, max(0, bisect_right(SOURCE_TIMES,at)-1))
    result = dict(time=at, frame_id=frame_id, coordinate_frame='fixture-first-native',
                  map_axes=[0, 1], source_frame=source_frame(frame_id), runs={})
    for key in ['old', 'new']:
        exact = frame_id != 10 if key == 'old' else NATIVE_ENABLED or frame_id <= 20
        frame = dict(source_frame(frame_id), annotations=[dict(
            entity_id=ENTITY, bbox_xyxy=[320, 100, 380, 260], category=entity(key)['category'],
            description='A red fire extinguisher.' if key == 'new' else '',
            semantic_mode='final_saved_description' if key == 'new' else 'detection',
            semantic_observed_at=STAMP + .3, semantic_available_at=STAMP + 6,
        )]) if exact else None
        result['runs'][key] = dict(
            exact_frame=exact, requested_frame_id=frame_id, frame=frame,
            entities=[entity(key)] if frame_id >= 3 else [],
            counts=dict(entities=1 if frame_id >= 3 else 0, change_entities=0),
            focus_policy=dict(name='inspection_objects',description='保留本视频巡检对象',excluded_reasons=['background','unknown'],counts=dict(annotations=dict(raw=6 if exact else 0,visible=1 if exact else 0,hidden=5 if exact else 0),entities=dict(raw=6 if frame_id>=3 else 0,visible=1 if frame_id>=3 else 0,hidden=5 if frame_id>=3 else 0))),
            camera=dict(position=[frame_id / 20, 0, 0], forward=[0, 1], hfov_deg=89.6,
                        source='current_raw_rgbd_pose') if key == 'new' and exact else None,
            trajectory=[[0, 0, 0], [frame_id / 20, 0, 0]] if key == 'new' and exact else [],
            coordinate_frame='fixture-first-native', map_axes=[0, 1])
    return result


REVISION = dict(revision_id='revision-source', observed_at=STAMP + .3,
                available_at=STAMP + 6, source_time_s=SOURCE_TIMES[3],
                description='A red fire extinguisher.', description_zh='一个红色灭火器。',
                overlay_frame=dict(source_frame(3), annotations=[dict(
                    entity_id=ENTITY, bbox_xyxy=[64, 36, 160, 240])]))
HISTORY = dict(identity_info=dict(record_short_id='example',track_ids=['17'],physical_identity_verified=False,explanation='系统记录 ID，并非已核验身份。'),entity=entity('new'), observations=[dict(
    observation_id='source-observation', observed_at=STAMP + SOURCE_TIMES[3], source_time_s=SOURCE_TIMES[3],
    description='A red fire extinguisher.', description_zh='一个红色灭火器。',
    overlay_frame=REVISION['overlay_frame'])], semantic_revisions=[REVISION, dict(
        revision_id='revision-no-source', observed_at=STAMP - 2,
        available_at=STAMP + 7, description='A red object.',
        description_zh='一个红色物体。')])


OLD_HISTORY = dict(entity=entity('old'), semantic_revisions=[], observations=[dict(
    observation_id='old-tracked-observation', timestamp=STAMP + 1.2,
    semantic_observed_at=STAMP + .3, semantic_available_at=STAMP + 1.2,
    description_source_frame_id=3, source_time_s=1.2,
    overlay_frame=dict(source_frame(12), annotations=[dict(
        entity_id=ENTITY, bbox_xyxy=[64, 36, 160, 240])]))])


def native_manifest():
    timeline = [dict(frame_id=i, time=SOURCE_TIMES[i], end=SOURCE_TIMES[i+1] if i+1<FRAME_COUNT else SOURCE_TIMES[i]+.1) for i in range(FRAME_COUNT)]
    trajectory = [dict(frame_id=i, time=SOURCE_TIMES[i], position=None if i in [6, 7] else [i/20, 0, 0]) for i in range(FRAME_COUNT)]
    return dict(timeline=timeline, start_timestamp=STAMP,
                chunks=[dict(start_frame=i,count=min(100,FRAME_COUNT-i)) for i in range(0,FRAME_COUNT,100)],
                runs={key:dict(trajectory=trajectory if key=='new' else []) for key in ['old','new']},
                video=dict(src='/comparison-video',available=True,duration=FRAME_COUNT/10,
                           width=640,height=360,exact_source_alignment=True,
                           frames=[dict(frame_id=i,source_time_s=SOURCE_TIMES[i],video_time_s=i/10,video_end_time_s=(i+1)/10) for i in range(FRAME_COUNT)]))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        WRITES.append(self.path)
        self.send_error(405)

    def do_HEAD(self):
        if self.path.removeprefix('/online').split('?')[0]=='/comparison-video':
            self.send_response(200);self.send_header('Content-Type','video/mp4');self.send_header('Content-Length',str(VIDEO_FILE.stat().st_size));self.send_header('Accept-Ranges','bytes');self.end_headers()
        else:self.send_error(404)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.removeprefix('/online')
        READS.append(path)
        kind = 'application/json'
        if path == '/comparison-video' and NATIVE_ENABLED:
            data=VIDEO_FILE.read_bytes();start,end=0,len(data)-1;requested=self.headers.get('Range')
            if requested:
                value=requested.removeprefix('bytes=');a,_,b=value.partition('-');start=int(a or 0);end=min(int(b) if b else end,end)
            body=data[start:end+1];self.send_response(206 if requested else 200);self.send_header('Content-Type','video/mp4');self.send_header('Content-Length',str(len(body)));self.send_header('Accept-Ranges','bytes')
            if requested:self.send_header('Content-Range',f'bytes {start}-{end}/{len(data)}')
            self.end_headers();self.wfile.write(body);return
        elif path in ['/api/comparison/playback-manifest','/api/comparison/playback']:
            body=json.dumps(native_manifest() if NATIVE_ENABLED else dict(timeline=[],chunks=[],video=dict(available=False))).encode()
        elif path == '/api/comparison/playback-chunk':
            time.sleep(3)
            query=parse_qs(parsed.query);start=int(query.get('start_frame',['0'])[0]);count_frames=int(query.get('count',['100'])[0]);frames=[]
            for i in range(start,min(FRAME_COUNT,start+count_frames)):
                item=state(SOURCE_TIMES[i]+.000001);item['entity_scope']='frame_only'
                for run in item['runs'].values():
                    for key in ['entities','events','trajectory']:run.pop(key,None)
                    run['focus_policy']['counts'].pop('entities',None)
                frames.append(item)
            body=json.dumps(dict(frames=frames)).encode()
        elif path == '/comparison.html':
            body = (ROOT / 'src/park_memory/comparison.html').read_bytes()
            kind = 'text/html; charset=utf-8'
        elif path == '/api/comparison/status':
            body = json.dumps(STATUS).encode()
        elif path == '/api/comparison/state':
            query = parse_qs(parsed.query)
            at = float(query.get('time', ['0'])[0])
            data = state(at)
            if query.get('scope') == ['frame']:
                FRAME_READS.append(at)
                data['entity_scope'] = 'frame_only'
                for run in data['runs'].values():
                    for field in ['entities', 'events', 'trajectory']:
                        run.pop(field, None)
                    run['counts'] = dict(annotations=len(run['frame']['annotations']) if run['frame'] else 0)
                    run['focus_policy']['counts'].pop('entities',None)
            else:
                FULL_READS.append(at)
            body = json.dumps(data).encode()
        elif path.startswith('/api/comparison/entities/'):
            body = json.dumps(OLD_HISTORY if '/entities/old/' in path else HISTORY).encode()
        elif path == '/api/raw-stream/map-context':
            body = json.dumps(dict(available=True, bounds=[-5, -5, 5, 5],
                coordinate_frame='fixture-first-native', image_url='/fixture-map.svg',
                map_axes=[0, 1])).encode()
        elif path == '/fixture-map.svg':
            kind = 'image/svg+xml'
            body = b'<svg xmlns="http://www.w3.org/2000/svg" width="500" height="500"><rect width="500" height="500" fill="#dfebe0"/><path d="M45 45H450V450H45Z" stroke="#b3b6a7" stroke-width="70" fill="none"/><path d="M110 110H385V385H110Z" stroke="#82a582" stroke-width="35" fill="#ebf2e6"/></svg>'
        elif path.startswith('/comparison-source/'):
            frame_id = int(path.rsplit('/', 1)[-1])
            if frame_id == 14:
                time.sleep(.5)
            kind = 'image/svg+xml'
            color = '#bdd8c4' if frame_id % 2 else '#c7ddd0'
            body = f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360"><rect width="640" height="360" fill="{color}"/><rect width="640" height="120" fill="#9abfd2"/><path d="M0 360L230 150H490L640 360" fill="#c2c7bc"/><path d="M0 110H220V220H0M490 90H640V220H490" fill="#547b5d"/><rect x="335" y="130" width="32" height="100" rx="8" fill="#b93631"/><text x="20" y="50" font-size="25" fill="#224f48">EXACT SOURCE FRAME {frame_id}</text></svg>'.encode()
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
options = Options()
options.add_argument('-headless')
options.binary_location = '/usr/lib/firefox/firefox'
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


def seek(at, frame_id):
    js('COMPARISON_TEST.seek(arguments[0])', at)
    wait.until(lambda _: js('return !COMPARISON_TEST.busy&&COMPARISON_TEST.pixelsFrameId===arguments[0]', frame_id))


try:
    driver.set_window_size(1800, 1450)
    driver.get(f'http://127.0.0.1:{server.server_port}/online/comparison.html')
    wait.until(lambda _: js('return window.COMPARISON_TEST?.videoDrawn&&!COMPARISON_TEST.busy'))
    js('COMPARISON_TEST.stopPolling();window.__errors=[];addEventListener("error",e=>__errors.push(e.message))')
    check('default primary view is DAM left and map right', js('const n=document.getElementById("new-panel").getBoundingClientRect(),m=document.getElementById("map-panel").getBoundingClientRect();return COMPARISON_TEST.viewMode==="inspection"&&document.getElementById("old-panel").hidden&&n.left<m.left&&Math.abs(n.top-m.top)<2'))
    check('basemap purpose is distinguished from current entities', js('return document.getElementById("map-panel").textContent.includes("园区定位底图")&&document.getElementById("map-panel").textContent.includes("点只表示本次视频保留实体")'))
    check('page JavaScript parses', js('try{new Function(document.scripts[0].textContent);return true}catch(e){return e.message}') is True)
    check('source timeline covers more than MP4 duration', js('return Number(document.getElementById("seek").max)===3.1'))
    check('full-run progress is honest while new run is partial', js('return document.getElementById("new-status").textContent.includes("后台处理")&&document.getElementById("new-run-note").textContent.includes("21 / 31")&&document.getElementById("new-run-note").textContent.includes("待返回 2")'))
    check('scope and no-accuracy evaluation are visible', js('return document.body.textContent.includes("识别范围不同")&&document.body.textContent.includes("数量不能当作准确率")&&document.body.textContent.includes("640×360")'))
    check('no historical entities appear before first current sighting', js('return COMPARISON_TEST.state.runs.new.entities.length===0&&COMPARISON_TEST.mapHits.length===0'))
    seek(.5, 5)
    check('both displays use exactly the same source pixels', js('return document.getElementById("old-video").toDataURL()===document.getElementById("new-video").toDataURL()'))
    check('both methods overlay only matching source frame', js('return document.querySelectorAll("#old-overlay .target").length===1&&document.querySelectorAll("#new-overlay .target").length===1'))
    check('asynchronous DAM retrospective labels are explicit', js('return document.getElementById("new-note").textContent.includes("处理后保存")&&document.querySelector("#new-overlay .target").title.includes("非当帧实时已知")'))
    check('backend inspection counts distinguish retained and hidden objects', js('return document.getElementById("focus-summary").textContent.includes("保留 1 条")&&document.getElementById("focus-summary").textContent.includes("隐藏 5 条")&&document.getElementById("new-note").textContent.includes("保留 1 个")'))
    check('background and unknown candidates are absent from overlays lists and map', js('return COMPARISON_TEST.state.runs.new.entities.length===1&&document.querySelectorAll("#new-overlay .target").length===1&&document.querySelectorAll(".entity[data-entity]").length===1&&COMPARISON_TEST.mapHits.every(h=>h.id!==arguments[0])',OTHER))
    check('primary object labels exclude background and unlabelled text', js('return [document.getElementById("new-overlay").textContent,document.getElementById("entities").textContent].every(t=>!["天空","植物","路面","标线","未命名","等待 DAM"].some(word=>t.includes(word)))'))
    check('camera view fan and travel direction use distinct vectors', js('const c=COMPARISON_TEST.cameraDisplay;return c?.hasFan&&c.movement&&Math.abs(c.forward[0]*c.movement[0]+c.forward[1]*c.movement[1])<.1'))
    driver.save_screenshot(str(OUT / 'inspection-primary-layout.png'))
    js('document.getElementById("view-comparison").click()')
    check('old detector comparison is an explicit secondary view', js('return COMPARISON_TEST.viewMode==="comparison"&&!document.getElementById("old-panel").hidden&&document.getElementById("map-panel").getBoundingClientRect().top>document.getElementById("new-panel").getBoundingClientRect().top'))
    js('document.getElementById("view-inspection").click()')
    check('returning to primary view restores DAM and map without changing time', js('return COMPARISON_TEST.viewMode==="inspection"&&COMPARISON_TEST.time===.5&&document.getElementById("map-method").value==="new"'))
    js('document.querySelector("#entities .entity[data-entity]").click()')
    wait.until(lambda _:js('return !COMPARISON_TEST.busy&&COMPARISON_TEST.pixelsFrameId===3&&Math.abs(COMPARISON_TEST.time-.3)<.001'))
    check('entity list click synchronizes source frame and progress to saved last observation', js('return Math.abs(Number(document.getElementById("seek").value)-.3)<.001&&COMPARISON_TEST.time<.5'))
    seek(.5,5)
    wait.until(lambda _:js('return COMPARISON_TEST.mapHits.length>0'))
    js('const hit=COMPARISON_TEST.mapHits.find(h=>h.id===arguments[0]),r=document.getElementById("map").getBoundingClientRect();document.getElementById("map").dispatchEvent(new MouseEvent("click",{clientX:r.left+hit.x,clientY:r.top+hit.y,bubbles:true}))',ENTITY)
    wait.until(lambda _:js('return !COMPARISON_TEST.busy&&COMPARISON_TEST.pixelsFrameId===3&&Math.abs(COMPARISON_TEST.time-.3)<.001'))
    check('map click uses uneven source-time boundary without jumping to previous or future frame', js('return Math.abs(Number(document.getElementById("seek").value)-.3)<.001&&COMPARISON_TEST.history.semantic_revisions.some(r=>r.available_at>arguments[0])',STAMP+.5))
    seek(.5,5)
    check('semantic descriptions alone never color entities red', js('return document.querySelectorAll(".entity.change").length===0&&COMPARISON_TEST.mapHits.every(h=>h.color!=="#cb4545")'))
    js('const data=structuredClone(COMPARISON_TEST.state);data.runs.new.entities=Array.from({length:305},(_,i)=>({...data.runs.new.entities[0],entity_id:"entity-page-"+i}));data.runs.new.counts.entities=305;data.runs.new.focus_policy.counts.entities={raw:310,visible:305,hidden:5};COMPARISON_TEST.applyState(data)')
    check('large entity lists disclose visible and total counts', js('return document.getElementById("entity-count").textContent.includes("300 / 305")&&document.querySelector("[data-entity-more]")!==null'))
    js('document.querySelector("[data-entity-more]").click()')
    check('all entities can be browsed beyond initial page', js('return document.querySelectorAll(".entity[data-entity]").length===305'))
    seek(1, 10)
    check('missing old frame never borrows neighboring boxes', js('return document.querySelectorAll("#old-overlay .target").length===0&&document.getElementById("old-frame-state").textContent.includes("未保存")&&document.querySelectorAll("#new-overlay .target").length===1'))
    js('COMPARISON_TEST.seek(1.4)')
    wait.until(lambda _: js('return COMPARISON_TEST.state.frame_id===14&&COMPARISON_TEST.pixelsFrameId!==14'))
    check('slow source image never overlays new boxes on old pixels', js('return document.querySelectorAll("#old-overlay .target,#new-overlay .target").length===0'))
    wait.until(lambda _: js('return COMPARISON_TEST.pixelsFrameId===14&&!COMPARISON_TEST.busy'))
    seek(2.8, 28)
    check('unprocessed new segment keeps source image and hides results', js('return COMPARISON_TEST.pixelsFrameId===28&&document.querySelectorAll("#new-overlay .target").length===0&&document.querySelectorAll("#old-overlay .target").length===1'))
    seek(3, 30)
    check('source tail beyond MP4 is visible in both displays', js('return COMPARISON_TEST.pixelsFrameId===30&&document.getElementById("old-video").toDataURL()===document.getElementById("new-video").toDataURL()'))
    seek(.5, 5)
    js('COMPARISON_TEST.selectEntity("new",arguments[0])', ENTITY)
    wait.until(lambda _: js('return document.querySelectorAll(".history-row").length===2'))
    check('history shows separate source and return times', js('return document.querySelector("[data-revision-id=revision-source] .source-time").textContent.includes("FRAME 3")&&document.querySelector("[data-revision-id=revision-source] .arrival-time").textContent.includes("描述返回")'))
    check('Chinese and original English descriptions are retained', js('return document.getElementById("detail").textContent.includes("一个红色灭火器")&&document.getElementById("detail").textContent.includes("A red fire extinguisher.")'))
    check('each revision uses its own image and missing evidence stays missing', js('return document.querySelector("[data-revision-id=revision-source] img").src.endsWith("/comparison-source/3")&&document.querySelector("[data-revision-id=revision-no-source] img")===null&&document.querySelector("[data-revision-id=revision-no-source] .photo").disabled'))
    js('document.querySelector("[data-revision-id=revision-source] .photo").click()')
    wait.until(lambda _: js('return document.getElementById("photo-dialog").open'))
    check('photo evidence contains no nested interactive boxes', js('return document.querySelectorAll(".photo button").length===0'))
    check('source enlargement preserves source frame box', js('return document.getElementById("dialog-image").src.endsWith("/comparison-source/3")&&document.querySelector("#dialog-overlay .target").style.left==="10%"'))
    js('document.getElementById("close-photo").click();document.querySelector("[data-revision-id=revision-source] .jump").click()')
    wait.until(lambda _: js('return COMPARISON_TEST.pixelsFrameId===3&&!COMPARISON_TEST.busy'))
    check('history jump synchronizes both methods to exact source time', js('return Math.abs(COMPARISON_TEST.time-.3)<.0001&&document.getElementById("old-video").toDataURL()===document.getElementById("new-video").toDataURL()'))
    HISTORY['observations'] += [{**HISTORY['observations'][0], 'observation_id':'observation-page-'+str(i)} for i in range(90)]
    js('COMPARISON_TEST.selectEntity("new",arguments[0])', ENTITY)
    wait.until(lambda _:js('return COMPARISON_TEST.history.observations.length===91'))
    js('document.querySelector("[data-history-mode=observations]").click()')
    check('observation history remains accessible beside DAM revisions', js('return document.querySelectorAll(".history-row").length===90&&document.querySelector("[data-history-more]")!==null'))
    js('document.querySelector("[data-history-more]").click()')
    check('all saved observation rows can be expanded', js('return document.querySelectorAll(".history-row").length===91'))
    js('COMPARISON_TEST.selectEntity("old",arguments[0])', ENTITY)
    wait.until(lambda _:js('return COMPARISON_TEST.history.observations[0].observation_id==="old-tracked-observation"'))
    check('tracked DINO original image time stays distinct from detector source', js('return document.querySelector(".source-time").dataset.sourceTimestamp===String(arguments[0])&&document.querySelector(".source-time").textContent.includes("FRAME 12")&&document.querySelector(".semantic-source-time").textContent.includes("FRAME 3")', STAMP+1.2))
    check('old DINO detection updates are never labeled as DAM returns', js('return document.querySelector(".arrival-time")===null&&!document.querySelector(".history-row").textContent.includes("异步描述")'))
    js('COMPARISON_TEST.selectEntity("new",arguments[0])', ENTITY)
    wait.until(lambda _:js('return COMPARISON_TEST.history.entity.display_name==="灭火器"'))
    state_reads_before=len(FULL_READS)
    STATUS['runs']['new'].update(status='completed',running=False,processed_frames=31)
    STATUS['runs']['new']['semantics'].update(completed=3,pending=0)
    HISTORY['semantic_revisions'].append({**REVISION,'revision_id':'revision-completed-late','available_at':STAMP+9})
    js('document.getElementById("detail").style.maxHeight="200px";document.getElementById("detail").scrollTop=100;COMPARISON_TEST.poll()')
    wait.until(lambda _:js('return COMPARISON_TEST.history.semantic_revisions.length===3&&document.querySelectorAll(".history-row").length===3'))
    js('COMPARISON_TEST.stopPolling()')
    check('terminal completion refreshes paused frame and late semantic revisions', len(FULL_READS)>state_reads_before)
    check('late history refresh preserves scroll position', js('return document.getElementById("detail").scrollTop>0'))
    js('document.getElementById("map-method").value="old";document.getElementById("map-method").dispatchEvent(new Event("change"))')
    wait.until(lambda _: js('return document.getElementById("map-camera-note").textContent.includes("无可靠相机位置")'))
    check('old run without camera orientation never fabricates fan', js('return document.getElementById("map-camera-note").textContent.includes("不补画定位")'))
    js('document.getElementById("map-method").value="new";document.getElementById("map-method").dispatchEvent(new Event("change"))')
    wait.until(lambda _: js('return document.getElementById("map-camera-note").textContent.includes("当前保存源帧")'))
    check('new pose fan uses recorded current source pose', True)
    js('document.getElementById("view-inspection").click()')
    driver.save_screenshot(str(OUT / 'comparison-overview.png'))
    js('document.getElementById("detail").scrollIntoView({block:"center"})')
    driver.save_screenshot(str(OUT / 'comparison-source-history.png'))
    js('COMPARISON_TEST.seek(0)')
    check('rewind clears future map entities before fetch completes', js('return document.querySelectorAll(".entity").length===0&&COMPARISON_TEST.mapRecordedTime<0'))
    wait.until(lambda _: js('return COMPARISON_TEST.pixelsFrameId===0&&!COMPARISON_TEST.busy'))
    check('rewinding removes later entities from map', js('return COMPARISON_TEST.mapHits.length===0&&document.querySelectorAll(".entity").length===0'))
    js('document.getElementById("play").click()')
    wait.until(lambda _: js('return COMPARISON_TEST.pixelsFrameId>=12'))
    js('document.getElementById("play").click()')
    check('playback uses compact frames and refreshes full maps each source second', len(FRAME_READS)>=5 and any(1<=at<1.11 for at in FULL_READS))
    check('compact frame packets preserve the last complete entity map', js('return COMPARISON_TEST.state.runs.new.entities.length===1&&COMPARISON_TEST.mapRecordedTime>=1&&COMPARISON_TEST.mapRecordedTime<=COMPARISON_TEST.time'))
    check('source playback advances saved frames and stops without processing', js('return !COMPARISON_TEST.playing&&COMPARISON_TEST.time>.2'))
    driver.set_window_size(390, 1000)
    time.sleep(.2)
    check('mobile has no horizontal overflow', js('return document.documentElement.scrollWidth<=innerWidth+1'))
    check('all comparison interactions remain read only', not WRITES)
    check('no MP4 with ambiguous CFR mapping is loaded', '/video' not in READS)
    # A real local H.264 file makes speed assertions independent of synthetic state API timing.
    subprocess.run(['/usr/bin/ffmpeg','-hide_banner','-loglevel','error','-y','-f','lavfi','-i','testsrc2=size=640x360:rate=10','-t','20.1','-c:v','libx264','-preset','ultrafast','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(VIDEO_FILE)],check=True)
    FRAME_COUNT=201
    SOURCE_TIMES=[i/10 for i in range(FRAME_COUNT)]
    SOURCE_TIMES[3]=(STAMP+.300004)-STAMP
    NATIVE_ENABLED=True
    STATUS['duration']=20.0
    STATUS['video']['duration']=20.1
    for row in STATUS['runs'].values():row.update(processed_frames=201,input_frames=201,total_frames=201,available_until=20)
    js('COMPARISON_TEST.applyStatus(arguments[0]);COMPARISON_TEST.loadPlaybackManifest()',STATUS)
    wait.until(lambda _:js('return COMPARISON_TEST.nativeVideoAvailable&&document.getElementById("playback-video").readyState>=2'))
    check('native video uses the exact encoded-frame receipt',js('return COMPARISON_TEST.playbackManifest.video.exact_source_alignment&&COMPARISON_TEST.playbackManifest.video.frames.length===201'))
    seek(0,0)
    js('document.getElementById("speed").value="2";document.getElementById("speed").dispatchEvent(new Event("change"));document.getElementById("play").click()')
    wait.until(lambda _:js('return !document.getElementById("playback-video").paused&&COMPARISON_TEST.nativeFrameId!==null'))
    time.sleep(.6)
    check('native video clock advances while delayed annotation chunks are pending',js('return document.getElementById("playback-video").currentTime>.8&&COMPARISON_TEST.cachedFrameCount===0&&document.querySelectorAll("#new-overlay .target").length===0'))
    wait.until(lambda _:js('return COMPARISON_TEST.cachedFrameCount>=100'))
    js('document.getElementById("play").click()')
    wait.until(lambda _:js('return !COMPARISON_TEST.playing&&!COMPARISON_TEST.busy'))
    ratios={}
    for rate in [2,4,8]:
        seek(2.05,20)
        js('document.getElementById("speed").value=String(arguments[0]);document.getElementById("speed").dispatchEvent(new Event("change"));document.getElementById("play").click()',rate)
        wait.until(lambda _:js('return !document.getElementById("playback-video").paused&&document.getElementById("playback-video").currentTime>2.08'))
        before=js('return {wall:performance.now(),media:document.getElementById("playback-video").currentTime,source:COMPARISON_TEST.time}')
        time.sleep(.7)
        after=js('return {wall:performance.now(),media:document.getElementById("playback-video").currentTime,source:COMPARISON_TEST.time}')
        ratio=(after['media']-before['media'])/((after['wall']-before['wall'])/1000)
        source_ratio=(after['source']-before['source'])/((after['wall']-before['wall'])/1000)
        ratios[rate]=dict(video_ratio=ratio,source_ratio=source_ratio)
        check(str(rate)+'x uses real video-clock speed',rate*.72<ratio<rate*1.28 and source_ratio>rate*.65)
        js('document.getElementById("play").click()')
        wait.until(lambda _:js('return !COMPARISON_TEST.playing&&!COMPARISON_TEST.busy'))
        check(str(rate)+'x pause returns to exact shared source evidence',js('return document.getElementById("playback-video").paused&&document.body.dataset.playback==="source"&&document.getElementById("old-video").toDataURL()===document.getElementById("new-video").toDataURL()'))
    check('manifest trajectory retains lost-position gaps',js('return COMPARISON_TEST.playbackManifest.runs.new.trajectory.some(p=>p.position===null)&&document.getElementById("show-trajectory").checked'))
    (OUT/'native-speed-ratios.json').write_text(json.dumps(ratios,indent=2))
    check('no browser errors', js('return __errors.length===0'))
    (OUT / 'validation.json').write_text(json.dumps(dict(
        checks=checks, note='Read-only browser API fixture; source-frame integrity and UI checks, not model accuracy.'), ensure_ascii=False, indent=2))
    print('passed', len(checks))
except Exception:
    driver.save_screenshot(str(OUT / 'failure.png'))
    print(driver.find_element('tag name', 'body').text[:6500])
    raise
finally:
    driver.quit()
    server.shutdown()
