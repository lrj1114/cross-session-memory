"""Exercise the shared-map UI against the current cleaned inventory on 8766.

Expected rows are derived from the active data. Quality exclusions are deliberate
and must not be restored merely to satisfy a historical detection count.
"""
from pathlib import Path
import json

from selenium import webdriver
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait, Select


BASE = 'http://127.0.0.1:8766/guide/园区总地图.html'
opts = Options()
opts.add_argument('-headless')
opts.binary_location = '/usr/lib/firefox/firefox'
opts.set_preference('webgl.disabled', True)
d = webdriver.Firefox(options=opts, service=Service(str(
    Path.home()/'.cache/selenium/geckodriver/linux64/0.37.1/geckodriver')))
wait = WebDriverWait(d, 60)
results = []


def js(script, *args):
    return d.execute_script(script, *args)


def check(name, condition):
    assert condition, name
    results.append(name)
    print(name, flush=True)


def photo_ready():
    return js('const crop=document.querySelector("#detail-crop img"),photo=document.querySelector("#detail-photo img");return crop?.complete&&crop.naturalWidth>0&&photo?.complete&&photo.naturalWidth>0')


def ready():
    wait.until(lambda _: js('return !!window.UNIFIED_VIEW_TEST && UNIFIED_VIEW_TEST.mapReady'))
    wait.until(lambda _: photo_ready())
    js('window.qaErrors=[];window.addEventListener("error",e=>qaErrors.push(e.message));window.addEventListener("unhandledrejection",e=>qaErrors.push(String(e.reason)))')


def change(id_, value):
    Select(d.find_element(By.ID, id_)).select_by_value(value)


def raw_latest():
    """Inspect cleaned source IDs in the latest recording, with all categories."""
    change('merge-mode', 'raw')
    if d.find_element(By.ID, 'static-only').is_selected():
        d.find_element(By.ID, 'static-only').click()
    change('scope', js('return UNIFIED_VIEW_TEST.data.meta.latest_session'))
    wait.until(lambda _: js('const v=UNIFIED_VIEW_TEST,expected=new Set(v.data.observations.filter(o=>o.session_id===v.data.meta.latest_session).map(o=>o.entity_id)).size;return v.mergeMode==="raw"&&!document.querySelector("#static-only").checked&&v.currentRows.length===expected'))


try:
    d.set_window_size(1820, 1250)
    d.get(BASE)
    ready()
    check('default displays the cleaned merged fixed inventory across all recordings', js('const v=UNIFIED_VIEW_TEST;return v.scope==="all"&&v.mergeMode==="merged"&&document.querySelector("#static-only").checked&&v.currentRows.length===new Set(v.data.observations.filter(o=>!["人员","车辆"].includes(o.category)).map(o=>v.assetFor(o).id)).size'))
    check('9 labeled reference regions remain available', js('return UNIFIED_VIEW_TEST.data.regions.length===9&&document.querySelectorAll(".region-label").length===9&&document.querySelectorAll(".region-chip").length===9'))
    check('quality exclusions do not reappear in the map inventory', js('const d=UNIFIED_VIEW_TEST.data,removed=new Set((d.catalog?.exclusions||[]).map(o=>o.observation_id));return d.observations.every(o=>!removed.has(o.id))&&Object.values(UNIFIED_VIEW_TEST.entities).every(e=>e.thumbnail?.file)'))

    # Use a retained clear object instead of aliases for intentionally removed
    # old detections. A facility normally supplies history across all recordings.
    history_observation = js('const v=UNIFIED_VIEW_TEST,row=v.currentRows.find(r=>r.asset.entity_scope==="facility"&&r.asset.observation_ids.length>1&&r.asset.thumbnail?.file)||v.currentRows.find(r=>r.asset.observation_ids.length>1&&r.asset.thumbnail?.file);return row?.observation.id')
    check('a clear retained object has inspectable historical sources', bool(history_observation))
    js('UNIFIED_VIEW_TEST.selectObservation(arguments[0])', history_observation)
    wait.until(lambda _: photo_ready())
    js('UNIFIED_VIEW_TEST.focusSelected();document.querySelector("#map-wrap").scrollIntoView({block:"center"})')
    wait.until(lambda _: js('return !!document.querySelector(".marker.selected:not(.cluster)")'))
    ActionChains(d).move_to_element(d.find_element(By.CSS_SELECTOR, '.marker.selected:not(.cluster)')).perform()
    wait.until(lambda _: js('return !document.querySelector("#tooltip").hidden&&document.querySelector("#tooltip img")?.naturalWidth>0'))
    check('hover displays the clear object representative rather than a source fragment', js('return document.querySelector("#tooltip img").getAttribute("src")===UNIFIED_VIEW_TEST.representativeThumbnail.src'))

    js('document.querySelector("#reset").click()')
    wait.until(lambda _: js('return UNIFIED_VIEW_TEST.zoom===1&&JSON.parse(UNIFIED_VIEW_TEST.backgroundKey)[1]===1'))
    clusters = d.find_elements(By.CSS_SELECTOR, '.marker.cluster')
    if clusters:
        clusters[0].click()
        wait.until(lambda _: js('return !document.querySelector("#cluster-list").hidden'))
        check('cluster popup lists separate objects without changing identity', js('return document.querySelectorAll("[data-cluster-obs]").length>1&&UNIFIED_VIEW_TEST.zoom===1'))
        d.find_element(By.ID, 'expand-cluster').click()
        wait.until(lambda _: js('return UNIFIED_VIEW_TEST.zoom>=3&&document.querySelector("#cluster-list").hidden&&!document.querySelector(".marker.cluster")'))
        check('cluster expansion exposes individually clickable named markers', js('return [...document.querySelectorAll(".marker[data-asset]")].every(b=>b.querySelector(".name"))'))
    else:
        check('unclustered overview exposes each visible object directly', js('return document.querySelectorAll(".marker[data-asset]").length>0'))

    js('UNIFIED_VIEW_TEST.selectObservation(arguments[0]);window.oldMesh=UNIFIED_VIEW_TEST.mesh;window.oldScope=UNIFIED_VIEW_TEST.scope;window.oldBackground=UNIFIED_VIEW_TEST.backgroundKey;window.oldObs=UNIFIED_VIEW_TEST.observation;window.oldThumbnail=UNIFIED_VIEW_TEST.representativeThumbnail.src', history_observation)
    js('document.querySelector("[data-history]:not(.active)").click()')
    wait.until(lambda _: js('return UNIFIED_VIEW_TEST.observation!==window.oldObs'))
    wait.until(lambda _: photo_ready())
    check('history changes preserve the exact shared geometry and recording scope', js('return UNIFIED_VIEW_TEST.mesh===oldMesh&&UNIFIED_VIEW_TEST.scope===oldScope&&UNIFIED_VIEW_TEST.backgroundKey===oldBackground'))
    check('history changes preserve the clear whole-object representative', js('return UNIFIED_VIEW_TEST.representativeThumbnail.src===oldThumbnail&&document.querySelector("#detail-crop img").getAttribute("src")===oldThumbnail&&!document.querySelector("#detail .source-frame").open'))

    raw_latest()
    check('latest cleaned source scope uses its actual retained IDs', js('const v=UNIFIED_VIEW_TEST;return v.currentRows.length>0&&v.currentRows.every(r=>r.observations.some(o=>o.session_id===v.data.meta.latest_session))'))
    change('scope', 'all')
    d.find_element(By.ID, 'reviewed-only').click()
    check('reviewed filter follows the retained reviewed observations', js('const v=UNIFIED_VIEW_TEST,expected=v.data.observations.filter(o=>o.reviewed);return v.matchingObservations().length===expected.length&&v.currentRows.length===new Set(expected.map(o=>o.entity_id)).size'))
    d.find_element(By.ID, 'reviewed-only').click()
    search = js('return UNIFIED_VIEW_TEST.currentRows[0].asset.name_zh')
    d.find_element(By.ID, 'search').send_keys(search)
    check('Chinese object-name search still finds retained objects', js('const q=arguments[0].toLowerCase();return UNIFIED_VIEW_TEST.currentRows.length>0&&UNIFIED_VIEW_TEST.currentRows.every(r=>[r.asset.name_zh,...r.observations.flatMap(o=>[o.name_zh,o.description_zh,o.description,o.category,o.region_name,o.entity_id])].join(" ").toLowerCase().includes(q))', search))
    d.find_element(By.ID, 'search').clear()
    js('document.querySelector("#search").dispatchEvent(new Event("input"))')
    region = js('return UNIFIED_VIEW_TEST.data.observations.find(o=>o.region_id)?.region_id')
    check('retained objects retain their reference-region links', bool(region))
    change('region-filter', region)
    check('reference-region filter uses the current retained inventory', js('return UNIFIED_VIEW_TEST.matchingObservations().length>0&&UNIFIED_VIEW_TEST.matchingObservations().every(o=>o.region_id===arguments[0])', region))
    change('region-filter', '')
    unlocated = js('return UNIFIED_VIEW_TEST.data.observations.find(o=>!o.shared_position)?.id')
    if unlocated:
        js('UNIFIED_VIEW_TEST.selectObservation(arguments[0])', unlocated)
        wait.until(lambda _: photo_ready())
        check('unlocated retained sources do not acquire invented coordinates', js('return document.querySelector("#focus").disabled&&!document.querySelector(".marker.selected")'))
    else:
        check('retained map coordinates are finite after quality removal', js('return UNIFIED_VIEW_TEST.data.observations.every(o=>Array.isArray(o.shared_position)&&o.shared_position.slice(0,3).every(Number.isFinite))'))

    check('current object and history interactions have no JavaScript errors', js('return qaErrors.length===0'))

    # Deep-link only a source that the cleaning pass actually retained.
    d.get(BASE+'#observation='+history_observation)
    d.refresh()
    ready()
    check('retained observation deep link resolves in the default merged all-date view', js('return UNIFIED_VIEW_TEST.observation===arguments[0]&&UNIFIED_VIEW_TEST.scope==="all"&&UNIFIED_VIEW_TEST.mergeMode==="merged"', history_observation))
    linked_entity = js('return UNIFIED_VIEW_TEST.selected')
    d.get(BASE+'#entity='+linked_entity)
    d.refresh()
    ready()
    check('retained entity deep link resolves to a clear representative', js('return UNIFIED_VIEW_TEST.selected===arguments[0]&&!!UNIFIED_VIEW_TEST.representativeThumbnail?.src', linked_entity))
    js('window.linkedMesh=UNIFIED_VIEW_TEST.mesh;window.linkedThumbnail=UNIFIED_VIEW_TEST.representativeThumbnail.src')
    change('scope', js('return UNIFIED_VIEW_TEST.data.meta.latest_session'))
    old = js('return UNIFIED_VIEW_TEST.observation')
    js('const b=document.querySelector("[data-history]:not(.active)");if(b)b.click()')
    wait.until(lambda _: js('return UNIFIED_VIEW_TEST.observation') != old)
    wait.until(lambda _: photo_ready())
    check('cross-date history keeps the selected scope and other current objects', js('return UNIFIED_VIEW_TEST.scope===UNIFIED_VIEW_TEST.data.meta.latest_session&&UNIFIED_VIEW_TEST.mesh===linkedMesh&&UNIFIED_VIEW_TEST.currentRows.length===UNIFIED_VIEW_TEST.filteredRows().length&&UNIFIED_VIEW_TEST.representativeThumbnail.src===linkedThumbnail'))
    d.find_element(By.ID, 'oblique').click()
    wait.until(lambda _: js('return UNIFIED_VIEW_TEST.mode==="oblique"'))
    check('oblique shared geometry remains available', js('return UNIFIED_VIEW_TEST.mapReady&&UNIFIED_VIEW_TEST.mesh.v.length>0&&UNIFIED_VIEW_TEST.mesh.f.length>0'))
    d.find_element(By.ID, 'top').click()
    d.find_element(By.ID, 'reset').click()
    check('desktop layout has no horizontal overflow', js('return document.documentElement.scrollWidth<=innerWidth+1'))
    d.set_window_size(430, 950)
    wait.until(lambda _: js('return document.documentElement.scrollWidth<=innerWidth+1'))
    check('mobile layout fits its viewport', js('return document.documentElement.scrollWidth<=innerWidth+1'))
    check('geometry and mobile interactions have no JavaScript errors', js('return qaErrors.length===0&&UNIFIED_VIEW_TEST.mapReady&&!document.getElementById("app").hidden'))
    print(json.dumps({'passed': results, 'count': len(results)}, ensure_ascii=False, indent=2))
finally:
    d.quit()
