"""Actual saved-run robot display and episode map navigation acceptance."""
import json
from pathlib import Path
import time
import urllib.request
from selenium import webdriver
from selenium.webdriver import ActionChains
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/map-review/robot-zoom';OUT.mkdir(exist_ok=True)
# systemd can report active before Python has opened its listener.
with urllib.request.urlopen('http://127.0.0.1:8768/api/health',timeout=30) as response:
    assert json.load(response)['status']=='ready'
options=Options();options.add_argument('-headless');options.binary_location='/usr/lib/firefox/firefox'
driver=webdriver.Firefox(options=options,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait=WebDriverWait(driver,90);checks=[];samples={}
def js(s,*a):return driver.execute_script(s,*a)
def check(label,value):
    assert value,label
    checks.append(label);print(label,flush=True)
def watch():js('window.__errors=[];window.__writes=[];addEventListener("error",e=>__errors.push(e.message));const oldFetch=fetch;window.fetch=(u,o={})=>{if(o.method&&o.method!=="GET")__writes.push(u);return oldFetch(u,o)}')
def seek(t):
    js('COMPARISON_TEST.seek(arguments[0])',t)
    wait.until(lambda _:js('return !COMPARISON_TEST.busy&&Math.abs(COMPARISON_TEST.state.time-arguments[0])<.001&&COMPARISON_TEST.pixelsFrameId===COMPARISON_TEST.state.frame_id',t))
    time.sleep(.1)
try:
    driver.set_window_size(1800,1400);driver.get('http://127.0.0.1:8766/online/comparison.html')
    wait.until(lambda _:js('return window.COMPARISON_TEST?.videoDrawn&&COMPARISON_TEST.playbackManifest&&!COMPARISON_TEST.busy'))
    watch();js('COMPARISON_TEST.stopPolling()')
    # Keep these regression checks on the original archive branch; the new
    # reconstruction branch has its own geometry-repair acceptance suite.
    js('document.getElementById("geometry-mode").value="original";document.getElementById("geometry-mode").dispatchEvent(new Event("change"))')
    for fid in [626,717,1725]:
        t=js('return COMPARISON_TEST.playbackManifest.timeline.find(r=>r.frame_id===arguments[0]).time',fid)+.00001
        seek(t)
        check('robot at source frame '+str(fid)+' displays measured odometry estimate',js('const c=COMPARISON_TEST.cameraDisplay;return c?.estimated&&!c.stale&&c.hasFan&&c.source==="saved_causal_odometry_estimate"'))
        check('source frame '+str(fid)+' keeps original failed map gate unchanged',js('return COMPARISON_TEST.state.runs.new.camera===null&&COMPARISON_TEST.state.runs.new.localization.status==="unlocalized"'))
        samples[str(fid)]=js('return COMPARISON_TEST.cameraDisplay')
        driver.save_screenshot(str(OUT/('robot-'+str(fid)+'.png')))
    check('estimates move with observed local motion instead of holding old location',sum((samples['626']['position'][i]-samples['717']['position'][i])**2 for i in range(2))>1.)
    check('archived verified count is distinct from display-only estimates',js('const s=COMPARISON_TEST.playbackManifest.runs.new.motion_summary;return s.verified_frames===4309&&s.estimated_frames===1551&&s.without_current_pose_frames===75'))
    js('document.getElementById("show-estimates").click()');wait.until(lambda _:js('return COMPARISON_TEST.cameraDisplay?.stale'))
    check('estimates can be disabled to inspect original localization gap',js('return !COMPARISON_TEST.cameraDisplay.estimated&&!COMPARISON_TEST.cameraDisplay.hasFan'))
    js('document.getElementById("show-estimates").click()');seek(33)
    check('verified pose restores distinct robot display',js('return !COMPARISON_TEST.cameraDisplay.estimated&&!COMPARISON_TEST.cameraDisplay.stale'))
    # Drag the viewed map far enough to move the robot offscreen.
    canvas=driver.find_element('id','map')
    ActionChains(driver).move_to_element(canvas).click_and_hold().move_by_offset(-550,0).release().perform()
    wait.until(lambda _:js('return !document.getElementById("robot-offscreen").hidden'))
    check('offscreen robot has a visible return control',js('return !document.getElementById("robot-offscreen").hidden'))
    driver.find_element('id','robot-offscreen').click();wait.until(lambda _:js('return document.getElementById("robot-offscreen").hidden'))
    check('follow restores the robot to view',js('const t=COMPARISON_TEST.mapView,c=COMPARISON_TEST.cameraDisplay;return Math.abs(c.screen[0]-t.w/2)<1&&Math.abs(c.screen[1]-t.h/2)<1'))
    seek(0);check('initialization never borrows a future map anchor',js('return COMPARISON_TEST.cameraDisplay===null'))
    check('robot viewing performs no memory writes or script errors',js('return __writes.length===0&&__errors.length===0'))
    driver.get('http://127.0.0.1:8766/online/episode-history.html')
    wait.until(lambda _:js('return window.EPISODE_TEST?.mapTransform&&EPISODE_TEST.geometry'))
    watch();js('document.getElementById("end").click()')
    wait.until(lambda _:js('return !EPISODE_TEST.loading&&EPISODE_TEST.geometry?.stage===20'))
    initial=js('return EPISODE_TEST.mapTransform.scale')
    driver.find_element('id','map-zoom-in').click()
    check('episode map plus button increases scale',js('return EPISODE_TEST.mapTransform.scale')>initial*1.3)
    driver.find_element('id','map-zoom-out').click()
    check('episode map minus button restores scale',abs(js('return EPISODE_TEST.mapTransform.scale')-initial)<1e-6)
    result=js('const c=document.getElementById("map"),r=c.getBoundingClientRect(),event=new WheelEvent("wheel",{clientX:r.left+r.width*.7,clientY:r.top+r.height*.4,deltaY:-100,bubbles:true,cancelable:true}),x=event.clientX-r.left,y=event.clientY-r.top,b=EPISODE_TEST.mapTransform.inverse(x,y);c.dispatchEvent(event);const a=EPISODE_TEST.mapTransform.inverse(x,y);return {difference:Math.hypot(a[0]-b[0],a[1]-b[1]),scale:EPISODE_TEST.mapTransform.scale}')
    check('wheel zoom preserves the world point beneath the cursor',result['difference']<1e-8 and result['scale']>initial)
    old=js('return EPISODE_TEST.mapView');canvas=driver.find_element('id','map')
    ActionChains(driver).move_to_element(canvas).click_and_hold().move_by_offset(80,45).release().perform()
    new=js('return EPISODE_TEST.mapView')
    check('drag pans the map without resetting zoom',abs(old['scale']-new['scale'])<1e-8 and abs(old['cx']-new['cx'])>.1)
    js('EPISODE_TEST.load(400)');wait.until(lambda _:js('return !EPISODE_TEST.loading&&EPISODE_TEST.state.time===400&&EPISODE_TEST.geometry?.stage===8'))
    check('manual map view survives timeline and background updates',js('return EPISODE_TEST.mapView')==new)
    js('document.getElementById("left").click()')
    check('rotation keeps a valid inverse projection after zoom and pan',js('const t=EPISODE_TEST.mapTransform,p=[12,-3],q=t.project(p),r=t.inverse(...q);return Math.hypot(r[0]-p[0],r[1]-p[1])<1e-8'))
    driver.find_element('id','map-fit').click()
    check('complete map clears the manual view',js('return EPISODE_TEST.mapView===null'))
    js('EPISODE_TEST.zoomMap(1.5)')
    clicked=js('const t=EPISODE_TEST.mapTransform,h=EPISODE_TEST.hits.find(h=>h.x>30&&h.x<t.w-30&&h.y>70&&h.y<t.h-30);if(!h)return false;const c=document.getElementById("map"),r=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent("click",{clientX:r.left+h.x,clientY:r.top+h.y,bubbles:true}));return document.getElementById("detail").textContent.includes("附近")||document.getElementById("detail").textContent.includes("记录")')
    check('map entities remain clickable after zoom and rotation',clicked)
    old_scale=js('return EPISODE_TEST.mapTransform.scale')
    driver.find_element('id','map-expand').click();time.sleep(.2)
    check('map can expand beyond the video panel',js('return EPISODE_TEST.mapExpanded&&document.getElementById("map-panel").getBoundingClientRect().width>innerWidth*.9'))
    check('expanded map increases content size with the larger viewport',js('return EPISODE_TEST.mapTransform.scale')>old_scale*1.5)
    driver.save_screenshot(str(OUT/'episode-map-expanded.png'))
    ActionChains(driver).send_keys(Keys.ESCAPE).perform()
    check('Escape returns from expanded map',js('return !EPISODE_TEST.mapExpanded&&document.body.style.overflow===""'))
    js('EPISODE_TEST.selectSession(EPISODE_TEST.catalog[1].id)');wait.until(lambda _:js('return !EPISODE_TEST.loading&&EPISODE_TEST.state?.session_id===EPISODE_TEST.catalog[1].id'))
    check('switching recordings resets an incompatible manual view',js('return EPISODE_TEST.mapView===null'))
    driver.set_window_size(390,1000);time.sleep(.3)
    check('new map controls fit a narrow screen',js('return document.documentElement.scrollWidth<=innerWidth+1'))
    check('episode navigation performs no writes or script errors',js('return __writes.length===0&&__errors.length===0'))
    (OUT/'validation.json').write_text(json.dumps(dict(checks=checks,samples=samples),ensure_ascii=False,indent=2))
    print('passed',len(checks),flush=True)
except Exception:
    driver.save_screenshot(str(OUT/'failure.png'));print(driver.find_element('tag name','body').text[:2000],flush=True);raise
finally:driver.quit()
