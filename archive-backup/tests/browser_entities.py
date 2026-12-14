"""Verify full inventory, unknown-time records and one identity in real pages."""
import json
from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.support.ui import WebDriverWait, Select
from selenium.webdriver.common.by import By

options=Options();options.add_argument('-headless');options.binary_location='/usr/lib/firefox/firefox'
driver=webdriver.Firefox(options=options)
try:
    driver.set_window_size(1600,1100)
    driver.get('http://127.0.0.1:8766/guide/园区实体与事件记忆.html')
    wait=WebDriverWait(driver,60)
    wait.until(lambda d:d.execute_script('return !!window.PARK_MEMORY_TEST'))
    js=driver.execute_script
    js("window.browserData=PARK_MEMORY_TEST.data;PARK_MEMORY_TEST.tab('entities')")
    assert js('return browserData.observations.length')==20865
    assert js('return browserData.entities.length')==20830
    assert js("return document.querySelector('#entity-count').textContent.startsWith('20830个实体')")
    Select(driver.find_element(By.ID,'category')).select_by_value('unclassified')
    js("document.querySelector('#category').dispatchEvent(new Event('input'))")
    assert js("return !document.querySelector('#entity-count').textContent.startsWith('0个')")
    js("document.querySelector('#category').value='';window.missing=browserData.observations.find(o=>o.first===null);PARK_MEMORY_TEST.showEntity(missing.entity_id)")
    text=driver.find_element(By.ID,'entity-detail').text
    assert '未记录' in text and '缺少观测帧与时间' in text
    assert '1970' not in text and '第null帧' not in text
    assert js("return !document.querySelector('#entity-detail .media-button')")
    js("document.querySelector('#search').value=missing.entity_id;PARK_MEMORY_TEST.entityList()")
    assert js("return document.querySelector('#entity-count').textContent.startsWith('1个')")
    js("document.querySelector('#cutoff').value=browserData.sessions[0].id;PARK_MEMORY_TEST.entityList()")
    assert js("return document.querySelector('#entity-count').textContent.startsWith('0个')")
    print(json.dumps({'all_records':20865,'entities':20830,'unclassified_query':True,
                      'missing_time_not_fabricated':True,'entity_id_search':True,
                      'unknown_time_excluded_from_cutoff':True}))
finally:
    driver.quit()
