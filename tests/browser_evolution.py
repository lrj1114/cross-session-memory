"""Explicit Selenium QA of the existing local 8766 dashboard, desktop and mobile."""
from pathlib import Path
import json
from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait, Select
from selenium.webdriver.common.by import By

root = Path(__file__).resolve().parents[2]
out = root / 'daaam-runtime/memory-evolution-20261115-final'
options = Options(); options.add_argument('-headless'); options.binary_location = '/usr/lib/firefox/firefox'
driver = webdriver.Firefox(options=options, service=Service(str(Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait = WebDriverWait(driver, 45)
checks=[]
def js(s): return driver.execute_script(s)
def check(name,value):
    assert value,name
    checks.append(name)
def tab(name):
    driver.find_element(By.CSS_SELECTOR, '.side [data-tab="'+name+'"]').click()
def ready_images():
    wait.until(lambda _: js('return [...document.querySelectorAll("#candidateDetail .photo img")].every(i=>i.complete&&i.naturalWidth>0)'))
try:
    driver.set_window_size(1600,1100)
    driver.get('http://127.0.0.1:8766/guide/实体变化记忆.html')
    wait.until(lambda _: js('return !!window.EVOLUTION_TEST && !document.getElementById("app").hidden'))
    js('window.qaErrors=[];addEventListener("error",e=>{if(e.message)qaErrors.push(e.message)});addEventListener("unhandledrejection",e=>qaErrors.push(String(e.reason)))')
    check('actual snapshot statistics loaded',js('return EVOLUTION_TEST.data.summary.source_recovered===362 && EVOLUTION_TEST.data.summary.source_unresolved===0 && EVOLUTION_TEST.data.summary.states===20865'))
    check('first load explicitly scopes candidate queue',js('return EVOLUTION_TEST.data.candidates.length===EVOLUTION_TEST.data.meta.candidate_display_count && EVOLUTION_TEST.data.meta.candidate_total_count===102234'))
    check('desktop no horizontal overflow',js('return document.documentElement.scrollWidth<=innerWidth'))
    driver.save_screenshot(str(out/'dashboard-overview.png'))
    tab('identity');ready_images()
    check('two real original images shown',len(driver.find_elements(By.CSS_SELECTOR,'#candidateDetail .photo img'))==2)
    check('all priority pairs available',js('return EVOLUTION_TEST.data.candidates.filter(c=>c.status==="review_priority").length===568'))
    driver.save_screenshot(str(out/'dashboard-identity.png'))
    driver.find_element(By.CSS_SELECTOR,'#candidateDetail .photo').click()
    wait.until(lambda _: js('return document.getElementById("imageDialog").open && document.getElementById("zoomImage").naturalWidth>0'))
    check('original image enlargement works',True)
    driver.find_element(By.ID,'closeImage').click()
    Select(driver.find_element(By.ID,'candidateStatus')).select_by_value('ambiguous')
    check('ambiguity filter changes queue',js('return EVOLUTION_TEST.candidates().length>0 && EVOLUTION_TEST.candidates().every(c=>c.status==="ambiguous")'))
    driver.find_element(By.ID,'candidateSearch').send_keys('NO_MATCH_SENTINEL')
    check('search empty state works',js('return document.getElementById("candidateList").textContent.includes("没有匹配")'))
    driver.find_element(By.ID,'candidateSearch').clear();js('document.getElementById("candidateSearch").dispatchEvent(new Event("input"))')
    tab('events')
    Select(driver.find_element(By.ID,'eventType')).select_by_value('native_motion')
    driver.find_element(By.CSS_SELECTOR,'#eventList summary').click()
    wait.until(lambda _: js('return [...document.querySelectorAll("#eventList details[open] .photo img")].length===2 && [...document.querySelectorAll("#eventList details[open] .photo img")].every(i=>i.complete&&i.naturalWidth>0)'))
    check('native motion uses distinct actual endpoint images',js('const imgs=[...document.querySelectorAll("#eventList details[open] .photo img")];return imgs[0].src!==imgs[1].src'))
    driver.save_screenshot(str(out/'dashboard-events.png'))
    driver.find_element(By.CSS_SELECTOR,'[data-mode="demo"]').click()
    check('demo separation and 7 rule examples',js('return EVOLUTION_TEST.state.mode==="demo" && EVOLUTION_TEST.data.demos.length===7 && document.getElementById("eventBanner").textContent.includes("合成")'))
    Select(driver.find_element(By.ID,'eventType')).select_by_value('not_observed')
    check('occlusion remains unknown in fixture',js('return document.getElementById("eventList").textContent.includes("状态未知")'))
    driver.find_element(By.CSS_SELECTOR,'[data-mode="real"]').click()
    check('returns to real data without demo labels',js('return EVOLUTION_TEST.state.mode==="real" && !document.getElementById("eventList").textContent.includes("合成规则验证样例")'))
    histories=driver.find_elements(By.CSS_SELECTOR,'#historySelect option')
    check('entity histories available',len(histories)>25)
    tab('source')
    driver.find_elements(By.CSS_SELECTOR,'#pipeline .node')[2].click()
    check('interactive pipeline explains retrieval',js('return document.getElementById("pipelineDetail").textContent.includes("TF-IDF")'))
    driver.find_element(By.CSS_SELECTOR,'#provenanceRows .btn').click()
    wait.until(lambda _: js('return document.getElementById("imageDialog").open && document.getElementById("zoomImage").naturalWidth>0'))
    driver.find_element(By.ID,'closeImage').click()
    check('recovered source image available',True)
    driver.save_screenshot(str(out/'dashboard-pipeline.png'))
    driver.set_window_size(390,900)
    for section in ['overview','identity','events','source']:
        tab(section)
        check('mobile no horizontal overflow: '+section,js('return document.documentElement.scrollWidth<=innerWidth'))
    tab('overview');driver.save_screenshot(str(out/'dashboard-mobile.png'))
    check('no JS runtime errors',not js('return qaErrors'))
    driver.get('http://127.0.0.1:8766/')
    wait.until(lambda _: js('return document.querySelector("iframe").src.includes(encodeURIComponent("实体变化记忆.html"))'))
    check('main portal defaults to new dashboard',True)
    report=dict(passed=checks,count=len(checks),browser='Firefox headless',sizes=['1600x1100','390x900'],url='http://localhost:8766/#evolution')
    (out/'browser-validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2))
finally:
    driver.quit()
