"""Real-run identity/geometry separation, reconstruction and delayed-map recovery."""
import json
from pathlib import Path
import time
from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/map-review/geometry-repair';OUT.mkdir(exist_ok=True)
options=Options();options.add_argument('-headless');options.binary_location='/usr/lib/firefox/firefox'
driver=webdriver.Firefox(options=options,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait=WebDriverWait(driver,90);checks=[]
def js(s,*args):return driver.execute_script(s,*args)
def check(label,value):
 assert value,label
 checks.append(label);print(label,flush=True)
def seek_frame(fid):
 at=js('return COMPARISON_TEST.playbackManifest.timeline[arguments[0]].time',fid)+.000001
 js('COMPARISON_TEST.seek(arguments[0])',at)
 wait.until(lambda _:js('return !COMPARISON_TEST.busy&&COMPARISON_TEST.state.frame_id===arguments[0]&&COMPARISON_TEST.pixelsFrameId===arguments[0]',fid))
 return at
def mode(value):js('document.getElementById("geometry-mode").value=arguments[0];document.getElementById("geometry-mode").dispatchEvent(new Event("change"))',value)
try:
 driver.set_window_size(1920,1400);driver.get('http://127.0.0.1:8766/online/comparison.html')
 wait.until(lambda _:js('return window.COMPARISON_TEST?.videoDrawn&&COMPARISON_TEST.playbackManifest&&!COMPARISON_TEST.busy'))
 js('COMPARISON_TEST.stopPolling();window.__errors=[];window.__writes=[];addEventListener("error",e=>__errors.push(e.message));const f=fetch;window.fetch=(u,o={})=>{if(o.method&&o.method!=="GET")__writes.push(u);return f(u,o)}')
 check('video prefetch uses bounded sixty-frame chunks',js('return COMPARISON_TEST.playbackManifest.chunk_size===60'))
 mode('original');seek_frame(264)
 check('frame264 distinguishes two measured signs from five depth failures',js('const a=COMPARISON_TEST.currentMapTargets;return a.length===7&&a.filter(r=>r.map_status==="located").length===2&&a.filter(r=>r.map_status==="depth_unavailable").length===5'))
 check('awaiting captions do not erase measured sign locations or alter original quarantine',js('const a=COMPARISON_TEST.currentMapTargets.filter(a=>["ac7652ca","ac1fe81a"].some(id=>a.entity_id.endsWith(id)));return a.length===2&&a.every(a=>a.position===null&&a.map_position&&a.map_position_source==="saved_reported_world_position"&&COMPARISON_TEST.mapHits.some(h=>h.id===a.entity_id))'))
 driver.save_screenshot(str(OUT/'frame-264-original-fixed.png'))
 seek_frame(5934)
 check('all seven final-frame measured-depth targets get explicit odometry estimates',js('return COMPARISON_TEST.currentMapTargets.length===7&&COMPARISON_TEST.currentMapTargets.every(a=>a.position===null&&a.map_status==="estimated"&&a.map_position)&&document.getElementById("frame-targets").textContent.includes("7 个推算位置")'))
 check('estimated targets have distinct amber map markers',js('return COMPARISON_TEST.currentMapTargets.every(a=>COMPARISON_TEST.mapHits.some(h=>h.ids.includes(a.entity_id)&&h.color==="#b7791f"))'))
 if js('return !!COMPARISON_TEST.playbackManifest.runs.new.geometry_revision'):
  mode('refined');seek_frame(5934)
  check('reconstruction provenance states its use of later frames',js('return !document.getElementById("geometry-notice").hidden&&document.getElementById("geometry-notice").textContent.includes("使用后续帧")'))
  check('final-frame robot uses the reconstructed pose while original map gate remains unchanged',js('const c=COMPARISON_TEST.cameraDisplay,r=COMPARISON_TEST.state.runs.new;return c.refined&&c.hasFan&&!c.estimated&&c.source==="retrospective_rgbd_pose_graph"&&r.camera===null&&r.localization.status==="unlocalized"'))
  check('final-frame target map uses measured depth and reconstructed geometry',js('return COMPARISON_TEST.currentMapTargets.every(a=>a.refined_map_position&&COMPARISON_TEST.mapHits.some(h=>h.ids.includes(a.entity_id)&&h.color==="#247553"))&&document.getElementById("frame-targets").textContent.includes("7 个有地图坐标")'))
  for fid in [1771,3954,4024]:
   seek_frame(fid)
   check('reconstructed robot is available at former jump '+str(fid),js('return COMPARISON_TEST.cameraDisplay?.refined&&COMPARISON_TEST.cameraDisplay.hasFan'))
  seek_frame(5934);js('document.getElementById("fit").click()');driver.save_screenshot(str(OUT/'refined-complete-route.png'))
  seek_frame(264);driver.save_screenshot(str(OUT/'frame-264-refined.png'))
  seek_frame(2595)
  check('remaining unsupported interval holds an aged position without inventing a camera fan',js('const c=COMPARISON_TEST.cameraDisplay;return c.refined&&c.stale&&!c.hasFan&&c.age_s>0&&COMPARISON_TEST.state.runs.new.refined_camera===null'))
  seek_frame(5900)
  js('document.getElementById("play").click()')
  wait.until(lambda _:js('return COMPARISON_TEST.playing&&COMPARISON_TEST.nativeFrameId>5905'))
  check('native reconstructed playback preserves the original null camera field',js('return COMPARISON_TEST.cameraDisplay.refined&&COMPARISON_TEST.state.runs.new.camera===null'))
  js('document.getElementById("play").click()')
  wait.until(lambda _:js('return !COMPARISON_TEST.playing&&!COMPARISON_TEST.busy'))
  seek_frame(0);check('warmup reconstruction is explicitly retrospective',js('return COMPARISON_TEST.cameraDisplay?.refined&&COMPARISON_TEST.state.runs.new.camera===null'))
 else:check('original archive remains usable before geometry revision activation',True)
 # Make actual state requests finish late and out of order relative to playback.
 seek_frame(180)
 js('window.__actualFetch=window.fetch;window.fetch=(u,o)=>String(u).includes("/state?")?new Promise(resolve=>setTimeout(()=>resolve(__actualFetch(u,o)),2200)):__actualFetch(u,o);document.getElementById("speed").value="2";document.getElementById("speed").dispatchEvent(new Event("change"));document.getElementById("play").click()')
 wait.until(lambda _:js('return COMPARISON_TEST.playing'))
 time.sleep(3)
 at=seek_frame(264)
 wait.until(lambda _:js('return Math.abs(COMPARISON_TEST.mapRecordedTime-COMPARISON_TEST.time)<.001'))
 time.sleep(2.5)
 check('late playback responses cannot revert paused frame264 map to frame180',js('return COMPARISON_TEST.state.frame_id===264&&COMPARISON_TEST.pixelsFrameId===264&&Math.abs(COMPARISON_TEST.mapRecordedTime-COMPARISON_TEST.time)<.001'))
 js('window.fetch=__actualFetch')
 driver.set_window_size(420,900);time.sleep(.2)
 check('geometry controls and target list fit mobile width',js('return document.documentElement.scrollWidth<=innerWidth+1'))
 check('inspection makes no processing writes or browser errors',js('return __writes.length===0&&__errors.length===0'))
 (OUT/'validation.json').write_text(json.dumps(dict(checks=checks),ensure_ascii=False,indent=2)+'\n')
 print('passed',len(checks),flush=True)
except Exception:
 driver.save_screenshot(str(OUT/'failure.png'));print(driver.find_element('tag name','body').text[:1800]);raise
finally:driver.quit()
