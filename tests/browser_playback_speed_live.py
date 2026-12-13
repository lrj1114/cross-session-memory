"""Measure actual saved-video playback speed, independent of annotation latency."""
import json
from pathlib import Path
import time

from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/online/browser/native-playback-live'
OUT.mkdir(parents=True, exist_ok=True)
options = Options()
options.add_argument('-headless')
options.binary_location = '/usr/lib/firefox/firefox'
driver = webdriver.Firefox(options=options, service=Service(str(
    Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait = WebDriverWait(driver, 90)
checks, ratios = [], []


def js(code, *args):
    return driver.execute_script(code, *args)


def check(label, passed):
    assert passed, label
    checks.append(label)
    print(label, flush=True)


def seek(at):
    js('COMPARISON_TEST.seek(arguments[0])', at)
    wait.until(lambda _: js('return !COMPARISON_TEST.busy&&Math.abs(COMPARISON_TEST.state.time-arguments[0])<.001&&COMPARISON_TEST.pixelsFrameId===COMPARISON_TEST.state.frame_id', at))


def play(rate):
    js('const s=document.getElementById("speed");s.value=String(arguments[0]);s.dispatchEvent(new Event("change"));document.getElementById("play").click()', rate)
    wait.until(lambda _: js('const v=document.getElementById("playback-video");return COMPARISON_TEST.playing&&!v.paused&&v.readyState>=3'))


def pause():
    js('document.getElementById("play").click()')
    wait.until(lambda _: js('return !COMPARISON_TEST.playing&&!COMPARISON_TEST.busy&&COMPARISON_TEST.pixelsFrameId===COMPARISON_TEST.state.frame_id'))


try:
    driver.set_window_size(1800, 1400)
    driver.get('http://127.0.0.1:8766/online/comparison.html')
    wait.until(lambda _: js('return window.COMPARISON_TEST?.nativeVideoAvailable&&COMPARISON_TEST.videoDrawn&&!COMPARISON_TEST.busy'))
    js('COMPARISON_TEST.stopPolling();window.__writes=[];window.__errors=[];addEventListener("error",e=>__errors.push(e.message));const f=fetch;window.fetch=(u,o={})=>{if(o.method&&o.method!=="GET")__writes.push(u);return f(u,o)}')
    check('dedicated playback video maps every original source frame', js('const p=COMPARISON_TEST.playbackManifest;return p.total_frames===5935&&p.video.frames.length===5935&&p.video.exact_source_alignment&&p.video.src.startsWith("/comparison-video")'))
    for rate, at in [(1,33),(2,100),(4,200),(8,300)]:
        seek(at)
        play(rate)
        # Omit the initial decoder seek from the measured steady interval.
        start = js('return {wall:performance.now(),video:document.getElementById("playback-video").currentTime,source:COMPARISON_TEST.time}')
        time.sleep(2)
        end = js('return {wall:performance.now(),video:document.getElementById("playback-video").currentTime,source:COMPARISON_TEST.time,frame:COMPARISON_TEST.nativeFrameId}')
        seconds=(end['wall']-start['wall'])/1000
        result=dict(requested=rate,wall_s=seconds,video_ratio=(end['video']-start['video'])/seconds,
                    source_ratio=(end['source']-start['source'])/seconds,frame_id=end['frame'])
        ratios.append(result)
        print(json.dumps(result),flush=True)
        check(str(rate)+'x advances the actual video clock at the requested rate', rate*.8 < result['video_ratio'] < rate*1.25)
        check(str(rate)+'x keeps decoded pixels and saved overlay frames aligned', js('const t=COMPARISON_TEST;return t.pixelsFrameId===t.nativeFrameId&&["old","new"].every(k=>!t.state.runs[k].frame||t.state.runs[k].frame.frame_id===t.pixelsFrameId)'))
        pause()
        check(str(rate)+'x pause restores exact shared source pixels', js('return document.getElementById("old-video").toDataURL()===document.getElementById("new-video").toDataURL()'))

    # Every uncached annotation response is held back; the video must continue.
    js('const f=fetch;window.fetch=(u,o)=>String(u).includes("/playback-chunk")?new Promise(resolve=>setTimeout(()=>resolve(f(u,o)),3500)):f(u,o)')
    seek(500)
    play(2)
    start = js('return {wall:performance.now(),video:document.getElementById("playback-video").currentTime}')
    time.sleep(1.5)
    delayed = js('return {wall:performance.now(),video:document.getElementById("playback-video").currentTime,source:COMPARISON_TEST.time,pending:COMPARISON_TEST.state.runs.new.frame_pending,boxes:document.querySelectorAll("#new-overlay .target").length}')
    check('slow annotation requests do not throttle the video clock', (delayed['video']-start['video'])/((delayed['wall']-start['wall'])/1000)>1.6)
    check('late annotations are hidden instead of borrowed from another frame', delayed['pending'] and delayed['boxes']==0)
    pause()

    seek(272)
    js('document.getElementById("fit").click()')
    time.sleep(.2)
    check('complete trajectory and localization gaps are available', js('const rows=COMPARISON_TEST.playbackManifest.runs.new.trajectory;return rows.length===5935&&rows.some(r=>r.position===null)&&document.getElementById("show-trajectory").checked'))
    driver.save_screenshot(str(OUT/'bold-route-and-fov.png'))
    seek(11)
    js('COMPARISON_TEST.selectEntity("new","entity-ccb31725448c4e4a5a0f203b")')
    wait.until(lambda _: js('return COMPARISON_TEST.history?.identity_info?.record_short_id==="5a0f203b"'))
    check('person ID is explained as a record with its track number', js('const h=COMPARISON_TEST.history;return h.identity_info.physical_identity_verified===false&&h.identity_info.track_ids.includes("daaam-171")&&document.querySelector(".identity-note").textContent.includes("记录")&&h.observations.length===9'))
    driver.save_screenshot(str(OUT/'person-record-id-explanation.png'))
    check('viewing performs no processing writes', js('return __writes.length===0'))
    check('no browser script errors', js('return __errors.length===0'))
    (OUT/'validation.json').write_text(json.dumps(dict(checks=checks,speed_ratios=ratios,
        delayed_annotations=delayed,note='Actual complete source video and saved annotations; no models were run.'),ensure_ascii=False,indent=2)+'\n')
    print('passed',len(checks),str(OUT))
except Exception:
    driver.save_screenshot(str(OUT/'failure.png'))
    print(driver.find_element('tag name','body').text[:2500])
    raise
finally:
    driver.quit()
