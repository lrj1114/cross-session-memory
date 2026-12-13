#!/usr/bin/env python3
"""Check the restored patrol viewer and its v2 additions in Firefox."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlencode

from verify_viewer import Browser, GECKODRIVER, json_request, wait_for

FIRST_PERIOD = '20260813_152548'
SECOND_PERIOD = '20260827_151638'
BUS_QUESTION = '第 1 期和第 2 期大巴有什么变化？'
EVIDENCE_QUESTION = BUS_QUESTION + '原图里的大巴是什么颜色？'
REVIEW_NOTE = 'Firefox 验收样例'


def click(browser, selector):
    browser.execute('document.querySelector(arguments[0]).click();', selector)


def set_value(browser, selector, value, event):
    browser.execute('''
        const element = document.querySelector(arguments[0]);
        element.value = arguments[1];
        element.dispatchEvent(new Event(arguments[2], {bubbles: true}));
    ''', selector, value, event)


def select_period(browser, period):
    set_value(browser, '#period-select', period, 'change')
    assert browser.in_page('activePeriod') == period


def wait_for_original(browser, selector, description):
    return wait_for(lambda: browser.execute('''
        const img = document.querySelector(arguments[0]);
        return img?.naturalWidth === 1280 && img.naturalHeight === 720
            ? [img.naturalWidth, img.naturalHeight] : null;
    ''', selector), description)


def verify_map(browser, base):
    browser.open(base)
    wait_for(lambda: browser.execute('''
        return document.querySelector('#period-select')?.options.length === 3
            && document.querySelector('#objects .audit-card') !== null;
    '''), 'three legacy period slices')
    periods = browser.execute("return Array.from(document.querySelector('#period-select').options, x => x.value)")
    assert periods == ['all', FIRST_PERIOD, SECOND_PERIOD], periods
    assert browser.execute('''
        return ['flat', 'plot', 'region-select', 'hierarchy', 'focus', 'clear', 'jump-audit',
            'toggle-card-size', 'export-audit', 'object-scope', 'event-search',
            'layer-mesh', 'layer-camera', 'layer-objects', 'layer-events',
            'layer-unmerged', 'layer-places', 'layer-regions', 'pan-3d', 'rotate-3d', 'solo-3d']
            .every(id => Boolean(document.getElementById(id)));
    ''')
    click(browser, '#rot-0')
    click(browser, '#rot-ccw')
    assert browser.in_page('flatAngleDeg') == 15
    assert browser.execute("return document.querySelector('#rot-slider').value") == '15'
    click(browser, '#rot-cw')
    assert browser.in_page('flatAngleDeg') == 0
    click(browser, '#rot-30')
    assert browser.in_page('flatAngleDeg') == 30
    click(browser, '#overview')
    assert browser.in_page('flatView.x === fullView.x && flatView.y === fullView.y && flatView.scale === fullView.scale')
    assert browser.execute("return document.querySelector('#region-select').options.length > 1")
    before = browser.execute("return document.querySelector('#layer-camera').checked")
    click(browser, '#layer-camera')
    assert browser.execute("return document.querySelector('#layer-camera').checked") != before
    click(browser, '#layer-camera')
    return browser.in_page('Object.fromEntries(Object.entries(MAP.session_views).map(([id,p]) => [id, [p.object_ids.length, p.event_ids.length]]))')


def verify_regions(browser):
    region = browser.in_page('MAP.regions.find(r => r.naming?.samples?.length)?.id')
    assert region
    click(browser, '[data-tab=regions]')
    set_value(browser, '#region-select', region, 'change')
    assert browser.in_page('currentRegion') == region
    assert browser.execute("return document.querySelector('#region-stats').textContent.includes('小地点')")
    assert browser.execute("return document.querySelector('#hierarchy circle') !== null")
    click(browser, '#region-views button')
    wait_for_original(browser, '#region-views img[alt="未经裁剪的原始RGB"]', 'legacy region original')
    click(browser, '[data-tab=quality]')
    assert browser.execute("return document.querySelector('#quality-table').textContent.includes('输入帧数')")
    click(browser, '#object-tab')


def verify_objects(browser):
    select_period(browser, SECOND_PERIOD)
    click(browser, '#object-tab')
    click(browser, '[data-diag=immovable]')
    fixed_count = browser.execute("return document.querySelectorAll('#objects > .audit-card').length")
    assert 0 < fixed_count == browser.in_page("periodObjects().filter(o => o.mobility === 'immovable').length")
    click(browser, '[data-diag=near12]')
    near_count = browser.execute("return document.querySelectorAll('#objects > .audit-card').length")
    assert near_count == browser.in_page('activePool().filter(o => (o.dist_to_path_m ?? Infinity) <= 12).length')
    click(browser, '[data-diag=all]')
    click(browser, '#toggle-card-size')
    assert browser.execute("return document.querySelector('#objects').classList.contains('large')")
    click(browser, '#toggle-card-size')
    set_value(browser, '#search', '大巴', 'input')
    card_id = browser.execute('''
        const card = [...document.querySelectorAll('#objects .audit-card')]
            .find(node => node.querySelector('.audit-card-title')?.textContent.includes('大巴'));
        card?.querySelector('.audit-card-actions button')?.click();
        return card?.dataset.objectId;
    ''')
    assert card_id, 'Legacy bus object card is missing'
    assert browser.in_page('String(currentObject?.id)') == card_id
    dimensions = wait_for_original(browser, '#source-image', 'legacy selected bus original')
    assert browser.execute("return new URL(document.querySelector('#source-image').src).origin === location.origin")
    wait_for(lambda: browser.execute("return !!document.querySelector('#native-summary .native-table')"),
             'the legacy native node details table')
    assert browser.execute("return document.querySelector('#native-summary').textContent.includes('三维框')")
    card = f'#objects [data-object-id="{card_id}"]'
    click(browser, card + ' .audit-card-top img')
    wait_for_original(browser, '#ev-modal.open #ev-modal-img', 'legacy bus object zoom')
    click(browser, '#ev-modal .ev-modal-box button')
    set_value(browser, card + ' input', REVIEW_NOTE, 'change')
    assert browser.execute('''
        const button = [...document.querySelectorAll(arguments[0] + ' .audit-card-actions button')]
            .find(node => node.textContent.includes('正确'));
        button?.click();
        return Boolean(button);
    ''', card)
    assert browser.in_page("JSON.parse(localStorage.getItem(AUDIT_KEY) || '{}')")['marks'][card_id] == 'ok'
    browser.execute('''
        const create = URL.createObjectURL;
        const anchorClick = HTMLAnchorElement.prototype.click;
        URL.createObjectURL = (blob) => {
            blob.text().then(text => { document.documentElement.dataset.auditTestExport = text; });
            return create.call(URL, blob);
        };
        HTMLAnchorElement.prototype.click = function () {};
        try { document.querySelector('#export-audit').click(); }
        finally { URL.createObjectURL = create; HTMLAnchorElement.prototype.click = anchorClick; }
    ''')
    exported = json.loads(wait_for(lambda: browser.execute(
        'return document.documentElement.dataset.auditTestExport'), 'the legacy JSON audit export'))
    assert any(str(item['id']) == card_id and item['mark'] == 'ok' for item in exported['items'])
    return {'immovable': fixed_count, 'near_route': near_count, 'object_original': dimensions,
            'object_audit_export': exported['total_marked']}, card_id


def verify_events(browser, base, counts, reviewed_object):
    click(browser, '#event-tab')
    selector = '#events-grid > [data-ev-id]'
    wait_for(lambda: browser.execute('return document.querySelectorAll(arguments[0]).length', selector)
             == counts[SECOND_PERIOD][1], 'all period 2 events')
    click(browser, '[data-evf=xchg]')
    count = browser.execute('return document.querySelectorAll(arguments[0]).length', selector)
    assert count == 4, count
    set_value(browser, '#event-search', '大巴', 'input')
    bus = browser.execute('''
        const events = [...document.querySelectorAll(arguments[0])];
        const card = events.find(node => node.textContent.includes('大巴'));
        card?.querySelector('img').click();
        return card?.dataset.evId;
    ''', selector)
    assert bus, 'Legacy bus change event is missing'
    images = wait_for(lambda: browser.execute('''
        const images = [...document.querySelectorAll('#ev-modal.open #ev-modal-pair img')];
        return images.length === 4 && images.every(img => img.naturalWidth === 1280 && img.naturalHeight === 720);
    '''), 'four paired legacy event originals')
    assert images
    marks = browser.execute('''
        return ['.period-evidence-anchor', '.period-evidence-box']
            .map(selector => document.querySelectorAll('#ev-modal-pair ' + selector).length);
    ''')
    assert marks == [2, 2], marks
    click(browser, '#ev-modal .ev-modal-box button')
    assert browser.execute('''
        const card = [...document.querySelectorAll(arguments[0])].find(node => node.dataset.evId === arguments[1]);
        const button = [...card.querySelectorAll('button')].find(node => node.textContent.includes('变化属实'));
        button?.click();
        return Boolean(button);
    ''', selector, bus)
    select_period(browser, FIRST_PERIOD)
    wait_for(lambda: browser.execute('return document.querySelectorAll(arguments[0]).length', selector)
             == counts[FIRST_PERIOD][1], 'period 1 legacy events')
    browser.open(base + '?' + urlencode({'session_id': SECOND_PERIOD}))
    wait_for(lambda: browser.in_page('activePeriod') == SECOND_PERIOD, 'period deep link on reload')
    object_review = browser.in_page("JSON.parse(localStorage.getItem(AUDIT_KEY) || '{}')")
    assert object_review['notes'][reviewed_object] == REVIEW_NOTE
    assert object_review['marks'][reviewed_object] == 'ok'
    assert browser.in_page("JSON.parse(localStorage.getItem(EV_KEY) || '{}')")['marks'][bus] == 'ok'
    return {'period_2_changes': count, 'event_originals': 4, 'event_anchors_and_boxes': marks,
            'object_and_event_reviews_persist': True}


def verify_history(browser, base):
    facility = browser.in_page('''
        periodObjects().find(o => o.mobility === 'immovable' && o.history?.length === 2)?.id
    ''')
    assert facility
    browser.open(base + '?' + urlencode({'session_id': SECOND_PERIOD, 'object_id': facility}))
    wait_for(lambda: browser.execute("return document.querySelectorAll('#entity-history button').length === 2"),
             'two history links for the same physical object')
    wait_for_original(browser, '#source-image', 'period 2 fixed-object evidence')
    click(browser, '#entity-history button')
    wait_for(lambda: browser.in_page('activePeriod') == FIRST_PERIOD, 'history link switches period')
    wait_for_original(browser, '#source-image', 'period 1 fixed-object evidence')


def verify_3d(browser):
    select_period(browser, SECOND_PERIOD)
    click(browser, '#three')
    wait_for(lambda: browser.in_page('plotReady && plot.data?.[1]?.x?.length === activeCamera().length')
             and browser.execute("return !!document.querySelector('#plot .gl-container canvas')"),
             'legacy WebGL and the period 2 route')
    click(browser, '#rotate-3d')
    assert browser.in_page('drag3D') == 'orbit'
    click(browser, '#pan-3d')
    assert browser.in_page('drag3D') == 'pan'
    click(browser, '#solo-3d')
    wait_for(lambda: browser.in_page('solo3D && plot.data[0].opacity === 0.14'), 'legacy 3D shape emphasis')
    click(browser, '#solo-3d')
    assert browser.in_page('!solo3D')
    if not browser.execute("return document.querySelector('#layer-camera').checked"):
        click(browser, '#layer-camera')
    wait_for(lambda: browser.in_page('plot.data[1].visible === true'), 'legacy 3D route layer enabled')
    click(browser, '#layer-camera')
    wait_for(lambda: browser.in_page('plot.data[1].visible === false'), 'legacy 3D route layer hidden')
    click(browser, '#layer-camera')
    second = browser.in_page('plot.data[1].x.length')
    select_period(browser, FIRST_PERIOD)
    first = wait_for(lambda: browser.in_page('plot.data[1].x.length === activeCamera().length && activeCamera().length'),
                     'period 1 3D route')
    assert first != second
    click(browser, '#top')
    return {FIRST_PERIOD: first, SECOND_PERIOD: second}


def verify_v2(browser, args):
    select_period(browser, FIRST_PERIOD)
    click(browser, '#open-memory-qa')
    assert browser.execute("return document.querySelector('#open-memory-qa').getAttribute('aria-expanded') === 'true'")
    set_value(browser, '#qa-question', EVIDENCE_QUESTION if args.inspect_evidence else BUS_QUESTION, 'input')
    click(browser, '#qa-submit')
    answer = wait_for(lambda: browser.execute("return document.querySelector('#qa-answer .qa-response')?.textContent"),
                      'v2 bus answer', timeout=55)
    assert '大巴' in answer and '新增' in answer, answer
    images = wait_for(lambda: browser.execute('''
        const images = [...document.querySelectorAll('#qa-answer .evidence-grid img')];
        for (const image of images) image.loading = 'eager';
        return images.length === 4 && images.every(img => img.naturalWidth === 1280 && img.naturalHeight === 720)
            && images.length;
    '''), 'v2 answer original images')
    if args.inspect_evidence:
        wait_for(lambda: browser.execute("return /[蓝白]/.test(document.querySelector('#qa-evidence-inspection .qa-response')?.textContent || '')"),
                 'the real Qwen description of the bus evidence', timeout=55)
    click(browser, '#qa-focus-results')
    visible_markers = wait_for(lambda: browser.execute('''
        const overlay = document.querySelector('#qa-map-overlay');
        return overlay && !overlay.hidden && Number(overlay.dataset.markerCount);
    '''), 'visible v2 answer markers on the legacy 2D map')
    assert browser.execute("return document.querySelectorAll('#qa-map-points button').length >= 1")
    if args.with_3d:
        click(browser, '#three')
        wait_for(lambda: browser.execute("return document.querySelector('#plot').data?.some(t => t.meta === 'park-v2-answers' && t.x.length)"),
                 'v2 answer markers in legacy WebGL')
        click(browser, '#top')
    if args.qa_screenshot:
        browser.screenshot(args.qa_screenshot)
    click(browser, '#qa-map-points button')
    wait_for(lambda: browser.in_page("activePeriod === '20260827_151638' && currentEvent?.label.includes('大巴')"),
             'Q&A marker opens the old bus event inspector for the right period')
    assert browser.execute("return document.querySelector('#qa-answer .qa-response').textContent.includes('大巴')")
    click(browser, '#open-recording-audit')
    rows = wait_for(lambda: browser.execute('''
        const rows = [...document.querySelectorAll('#recording-audit-table tbody tr')];
        return rows.length === 26 && rows.some(row => row.textContent.includes('4308')
            && row.textContent.includes('5240') && row.textContent.includes('待入库')) && rows.length;
    '''), 'recording audit with the full B trial and its admission status')
    if args.audit_screenshot:
        browser.screenshot(args.audit_screenshot)
    browser.execute("document.querySelector('#recording-audit').close()")
    assert browser.execute("return document.querySelector('#qa-answer .qa-response').textContent.includes('大巴')")
    return {'answer_originals': images, 'recording_rows': rows, 'qa_2d_markers': visible_markers,
            'qa_webgl_markers': args.with_3d, 'qa_legacy_event_details': True,
            'qwen_image_inspection': args.inspect_evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', '--base', default='http://127.0.0.1:8783/')
    parser.add_argument('--driver', type=Path, default=GECKODRIVER)
    parser.add_argument('--legacy-only', action='store_true')
    parser.add_argument('--with-3d', action='store_true', help='Use Firefox with a display (or Xvfb) and WebGL.')
    parser.add_argument('--inspect-evidence', action='store_true', help='Also test the real Qwen image response.')
    parser.add_argument('--legacy-screenshot', type=Path)
    parser.add_argument('--qa-screenshot', type=Path)
    parser.add_argument('--audit-screenshot', type=Path)
    args = parser.parse_args()
    base = args.base_url.rstrip('/') + '/'
    if not args.legacy_only:
        api_audit = json_request(base.rstrip('/'), '/api/recording-audit')
        assert api_audit['recording_count'] == len(api_audit['rows']) == 26
        assert api_audit['groups'] == {'A': 15, 'B': 11} and api_audit['admitted_count'] == 2
    with Browser(args.driver, headless=not args.with_3d) as browser:
        browser.send(browser.session + '/window/rect', {'width': 1500, 'height': 1050})
        counts = verify_map(browser, base)
        if args.legacy_screenshot:
            browser.screenshot(args.legacy_screenshot)
        verify_regions(browser)
        old_stats, reviewed_object = verify_objects(browser)
        old_stats.update(verify_events(browser, base, counts, reviewed_object))
        old_stats['region_original_and_quality_panel'] = True
        verify_history(browser, base)
        if args.with_3d:
            old_stats['legacy_3d_route_samples'] = verify_3d(browser)
        result = {'browser': 'Firefox', 'period_counts': counts, 'legacy': old_stats, 'cross_period_history': True}
        if not args.legacy_only:
            result['v2'] = verify_v2(browser, args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
