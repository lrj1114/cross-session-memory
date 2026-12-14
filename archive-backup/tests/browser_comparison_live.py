"""Read-only acceptance checks against the actual saved RGB-D comparison service.

Can be rerun after the full native run completes; it never starts/stops processing.
"""
import json
import os
from pathlib import Path
import time

from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/online/browser/comparison-live'
OUT.mkdir(parents=True, exist_ok=True)
URL = os.environ.get('PARK_COMPARISON_URL', 'http://127.0.0.1:8766/online/comparison.html')
options = Options()
options.add_argument('-headless')
options.binary_location = '/usr/lib/firefox/firefox'
driver = webdriver.Firefox(options=options, service=Service(str(
    Path.home() / '.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait = WebDriverWait(driver, 90)
checks, samples = [], {}


def js(code, *args):
    return driver.execute_script(code, *args)


def check(label, value):
    assert value, label
    checks.append(label)
    print(label, flush=True)


def seek(at):
    js('COMPARISON_TEST.seek(arguments[0])', at)
    wait.until(lambda _: js('return !COMPARISON_TEST.busy&&Math.abs(COMPARISON_TEST.time-arguments[0])<.001&&Math.abs(COMPARISON_TEST.state.time-arguments[0])<.001&&COMPARISON_TEST.pixelsFrameId===COMPARISON_TEST.state.frame_id', at))


try:
    driver.set_window_size(1800, 1400)
    driver.get(URL)
    wait.until(lambda _: js('return window.COMPARISON_TEST?.videoDrawn&&!COMPARISON_TEST.busy'))
    js('COMPARISON_TEST.stopPolling();window.__errors=[];window.__writes=[];addEventListener("error",e=>__errors.push(e.message));const fetchSaved=window.fetch;window.fetch=(url,opts={})=>{if(opts.method&&opts.method!=="GET")__writes.push(url);return fetchSaved(url,opts)}')
    # Keep these regression checks on the original archive branch; the new
    # reconstruction branch has its own geometry-repair acceptance suite.
    js('document.getElementById("geometry-mode").value="original";document.getElementById("geometry-mode").dispatchEvent(new Event("change"))')
    check('production JavaScript parses', js('try{new Function(document.scripts[0].textContent);return true}catch(e){return e.message}') is True)
    check('both methods target all 5935 source frames', js('return COMPARISON_TEST.status.total_frames===5935&&COMPARISON_TEST.status.runs.old.total_frames===5935&&COMPARISON_TEST.status.runs.new.total_frames===5935'))
    check('processing progress is read from actual run archives', js('return COMPARISON_TEST.status.runs.old.processed_frames===5935&&COMPARISON_TEST.status.runs.new.processed_frames>80'))
    if os.environ.get('PARK_COMPARISON_REQUIRE_COMPLETE') == '1':
        check('both full runs completed with 5935 frames and no raw skips', js('return ["old","new"].every(key=>{const r=COMPARISON_TEST.status.runs[key];return r.status==="completed"&&!r.running&&r.processed_frames===5935&&r.dropped_frames===0})'))
    check('comparison opens paused without starting a run', js('return !COMPARISON_TEST.playing'))
    check('DAM video and robot map are the default view', js('return COMPARISON_TEST.viewMode==="inspection"&&document.getElementById("old-panel").hidden&&document.getElementById("map-panel").getBoundingClientRect().width>0'))
    check('timeline includes original source tail beyond MP4', js('return Number(document.getElementById("seek").max)>COMPARISON_TEST.status.video.duration'))
    for at in [33, 100, 66.77577, 363.86725]:
        seek(at)
        check('both canvases share source pixels at '+str(at)+'s', js('return document.getElementById("old-video").toDataURL()===document.getElementById("new-video").toDataURL()'))
        check('annotations match the exact requested frame at '+str(at)+'s', js('return ["old","new"].every(key=>{const r=COMPARISON_TEST.state.runs[key];return !r.frame||r.frame.frame_id===COMPARISON_TEST.pixelsFrameId})'))
        check('displayed annotation counts match saved data at '+str(at)+'s', js('return ["old","new"].every(key=>{const r=COMPARISON_TEST.state.runs[key];const expected=r.exact_frame?r.frame.annotations.filter(a=>a.bbox_xyxy||a.bbox||a.pixel).length:0;return document.getElementById(key+"-overlay").children.length===expected})'))
        check('DAM retains only named patrol objects at '+str(at)+'s', js('return COMPARISON_TEST.state.runs.new.frame.annotations.every(a=>a.inspection_visible===true&&!(["unclassified","unknown","plant","tree","sky","road","line_marking","floor","grass","window","tire","wheel"].includes(a.inspection_category)))&&COMPARISON_TEST.state.runs.new.entities.every(e=>e.inspection_visible===true)'))
        check('retained and hidden frame counts are explicit at '+str(at)+'s', js('const r=COMPARISON_TEST.state.runs.new,c=r.focus_policy.counts.annotations;return c.raw===c.visible+c.hidden&&c.visible===r.frame.annotations.length&&c.hidden>0'))
        check('measurement jitter and text changes do not create red markers at '+str(at)+'s', js('return COMPARISON_TEST.state.runs.new.counts.change_entities===0&&document.querySelectorAll("#new-overlay .change").length===0'))
        samples[str(at)] = js('return {frame_id:COMPARISON_TEST.state.frame_id,source:COMPARISON_TEST.state.source_frame,runs:Object.fromEntries(["old","new"].map(key=>{const r=COMPARISON_TEST.state.runs[key];return [key,{exact:r.exact_frame,annotations:r.frame?.annotations.length||0,entities:r.entities.length,camera:r.camera}]}))}')
        if at == 66.77577:
            driver.save_screenshot(str(OUT / 'dam-inspection-map-traffic-cone.png'))
        elif at == 363.86725:
            driver.save_screenshot(str(OUT / 'dam-inspection-map-fire-extinguisher.png'))
    check('new DAM captions are present in actual annotations', js('return COMPARISON_TEST.state.runs.new.frame.annotations.some(a=>a.semantic_mode==="final_saved_description"&&a.description.length>0)'))
    check('native camera fan uses persisted current RGB-D orientation', samples['33']['runs']['new']['camera']['source']=='current_raw_rgbd_pose' and samples['33']['runs']['new']['camera']['hfov_deg']>80)
    check('old camera history remains absent instead of inferred', js('return COMPARISON_TEST.state.runs.old.camera===null'))
    wait.until(lambda _: js('return COMPARISON_TEST.mapContext?.available&&COMPARISON_TEST.mapHits.length>0'))
    check('colored first-session map context is loaded', js('return COMPARISON_TEST.mapContext.source_scope==="historical_first_session_only"&&performance.getEntriesByType("resource").some(r=>r.name.includes("raw-reference-top.png"))'))
    seek(33)
    wait.until(lambda _: js('return COMPARISON_TEST.cameraDisplay?.hasFan'))
    check('robot and true camera fan appear beside the video', js('const v=document.getElementById("new-stage").getBoundingClientRect(),m=document.getElementById("map-wrap").getBoundingClientRect();return m.left>v.left+v.width&&Math.abs(m.top-v.top)<180&&COMPARISON_TEST.cameraDisplay.source==="current_raw_rgbd_pose"&&COMPARISON_TEST.cameraDisplay.hfov_deg>80'))
    check('ordinary patrol map points are green', js('return COMPARISON_TEST.mapHits.length>0&&COMPARISON_TEST.mapHits.every(h=>h.color==="#247553")'))
    check('unnamed and background labels are absent from video and list', js('return !/(待补充名称|等待描述|天空|植物|线条|草地)/.test(document.getElementById("new-overlay").textContent+document.getElementById("entities").textContent)'))
    driver.save_screenshot(str(OUT / 'dam-inspection-map-plaza.png'))
    js('COMPARISON_TEST.setView("comparison")')
    check('DINO comparison remains available as an optional view', js('return COMPARISON_TEST.viewMode==="comparison"&&!document.getElementById("old-panel").hidden'))
    driver.save_screenshot(str(OUT / 'dino-vs-native-dam-33s.png'))
    js('COMPARISON_TEST.setView("inspection")')
    target = js('return COMPARISON_TEST.state.runs.new.frame.annotations.find(a=>a.semantic_mode==="final_saved_description"&&a.description&&a.bbox_xyxy)?.entity_id')
    check('actual source frame contains a selectable described object', bool(target))
    js('COMPARISON_TEST.selectEntity("new",arguments[0])', target)
    wait.until(lambda _: js('return COMPARISON_TEST.history?.requested_entity_id===arguments[0]&&document.querySelectorAll(".history-row").length>0', target))
    check('entity history comes from selected native run', js('return COMPARISON_TEST.history.run_id===COMPARISON_TEST.status.runs.new.run_id'))
    check('DAM history retains source and return timestamps', js('return COMPARISON_TEST.history.semantic_revisions.some(r=>Number.isFinite(r.observed_at)&&Number.isFinite(r.available_at)&&Number.isFinite(r.source_time_s))&&document.querySelector(".history-row .arrival-time")!==null'))
    check('history preserves original English descriptions', js('return document.querySelectorAll("#detail details").length>0'))
    check('Chinese translation or explicit pending status is visible', js('return [...document.querySelectorAll("#detail .description-zh")].every(n=>/[\u3400-\u9fff]/.test(n.textContent))'))
    check('each historical image uses its own saved evidence', js('return [...document.querySelectorAll(".history-row img")].every(img=>img.src.includes("/raw-evidence/"))'))
    js('document.getElementById("detail").scrollIntoView({block:"start"})')
    time.sleep(.2)
    driver.save_screenshot(str(OUT / 'native-dam-source-history.png'))
    js('document.querySelector(".history-row .photo:not([disabled])").click()')
    wait.until(lambda _: js('return document.getElementById("photo-dialog").open&&document.getElementById("dialog-image").complete&&document.getElementById("dialog-image").naturalWidth>0'))
    check('enlarged original evidence retains actual target annotation', js('return document.querySelectorAll("#dialog-overlay .target").length>0&&document.getElementById("dialog-image").src.includes("/raw-evidence/")'))
    driver.save_screenshot(str(OUT / 'native-dam-enlarged-source.png'))
    js('document.getElementById("close-photo").click()')
    # Inspect the final RGB-D frame even if the native branch is still processing.
    tail = js('return COMPARISON_TEST.status.duration')
    seek(tail)
    check('last original source frame 5934 is viewable', js('return COMPARISON_TEST.pixelsFrameId===5934&&COMPARISON_TEST.state.runs.old.exact_frame'))
    check('unprocessed native tail never displays borrowed boxes', js('return COMPARISON_TEST.state.runs.new.exact_frame||document.querySelectorAll("#new-overlay .target").length===0'))
    check('last source frame is identical on both sides', js('return document.getElementById("old-video").toDataURL()===document.getElementById("new-video").toDataURL()'))
    samples['tail'] = js('return {frame_id:COMPARISON_TEST.state.frame_id,native_exact:COMPARISON_TEST.state.runs.new.exact_frame,source:COMPARISON_TEST.state.source_frame}')
    if os.environ.get('PARK_COMPARISON_REQUIRE_COMPLETE') == '1':
        check('completed native run has exact saved results on frame 5934', samples['tail']['native_exact'])
    driver.execute_script('scrollTo(0,0)')
    driver.save_screenshot(str(OUT / 'last-original-frame-5934.png'))
    check('rewind removes future entities and groups immediately', js('COMPARISON_TEST.seek(0);return COMPARISON_TEST.mapRecordedTime<0&&document.querySelectorAll(".entity").length===0&&COMPARISON_TEST.state.runs.new.entity_groups.length===0'))
    wait.until(lambda _: js('return !COMPARISON_TEST.busy&&COMPARISON_TEST.pixelsFrameId===0'))
    check('rewind reaches source frame zero', js('return COMPARISON_TEST.state.frame_id===0'))
    seek(33)
    driver.set_window_size(390, 1000)
    time.sleep(.2)
    check('mobile has no horizontal overflow', js('return document.documentElement.scrollWidth<=innerWidth+1'))
    check('viewing and seeking make no processing writes', js('return __writes.length===0'))
    check('no ambiguous-CFR MP4 was downloaded', js(r'return !performance.getEntriesByType("resource").some(r=>/\/video(?:\?|$)/.test(r.name))'))
    check('no browser errors', js('return __errors.length===0'))
    (OUT / 'validation.json').write_text(json.dumps(dict(
        url=URL, checks=checks, samples=samples,
        run_status=js('return COMPARISON_TEST.status.runs'),
        note='Actual saved result inspection only. Does not measure recognition accuracy or launch processing.'), ensure_ascii=False, indent=2))
    print('passed', len(checks), str(OUT))
except Exception:
    driver.save_screenshot(str(OUT / 'failure.png'))
    print(driver.find_element('tag name', 'body').text[:6500])
    raise
finally:
    driver.quit()
