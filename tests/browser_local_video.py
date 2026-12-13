import json,time,urllib.request
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait
root=Path(__file__).resolve().parents[1];out=root/'artifacts/online/browser/local-video';out.mkdir(parents=True,exist_ok=True)
options=Options();options.add_argument('-headless');options.binary_location='/usr/lib/firefox/firefox'
driver=webdriver.Firefox(options=options,service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
checks=[]
def js(s,*a):return driver.execute_script(s,*a)
def check(name,value):
 assert value,name
 checks.append(name)
try:
 driver.set_window_size(1700,1250);driver.get('http://127.0.0.1:8766/online/')
 wait=WebDriverWait(driver,90);wait.until(lambda _:js('return !!window.ONLINE_MEMORY_TEST'))
 check('download uses original forwarded entry',js('return document.getElementById("downloadVideo").getAttribute("href")==="/online/video-download"'))
 req=urllib.request.Request('http://127.0.0.1:8766/online/video-download',headers={'Range':'bytes=0-31'})
 with urllib.request.urlopen(req) as res:
  check('download endpoint returns mp4 attachment',res.status==206 and len(res.read())==32 and js('return document.getElementById("downloadVideo").download==="20260914_111154.mp4"'))
 video=json.loads((root/'artifacts/online/manifest.json').read_text())['video']['path']
 driver.find_element('id','localVideoFile').send_keys(video)
 wait.until(lambda _:js('return document.getElementById("video").currentSrc.startsWith("blob:")&&document.getElementById("video").readyState>=2'))
 check('local video uses browser blob',js('return document.getElementById("video").currentSrc.startsWith("blob:")'))
 js('const s=document.getElementById("seek");s.value=140;s.dispatchEvent(new Event("input"));s.dispatchEvent(new Event("change"))')
 wait.until(lambda _:js('return !ONLINE_MEMORY_TEST.busy&&Math.abs(ONLINE_MEMORY_TEST.memoryTime-140)<.12&&!document.getElementById("video").seeking'))
 check('local video retains map and timeline synchronization',js('return Math.abs(document.getElementById("video").currentTime-140)<.12&&!!ONLINE_MEMORY_TEST.snapshot.replay.camera_position'))
 js('document.getElementById("playButton").click()');time.sleep(1.2);js('document.getElementById("playButton").click()')
 check('local file plays',js('return document.getElementById("video").currentTime>140.5'))
 driver.save_screenshot(str(out/'local-video.png'))
 js('document.getElementById("useServerVideo").click()')
 wait.until(lambda _:js('return !document.getElementById("video").currentSrc.startsWith("blob:")&&document.getElementById("video").readyState>=2'))
 check('can return to server video',js('return document.getElementById("useServerVideo").hidden'))
 (out/'validation.json').write_text(json.dumps({'checks':checks},ensure_ascii=False,indent=2));print('passed',len(checks))
finally:driver.quit()
