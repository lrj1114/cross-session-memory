#!/usr/bin/env python3
"""Verify the local viewer against the migrated two-period ledger and Firefox."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from subprocess import PIPE, Popen
import sys
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from recording_audit import preferred_lidar_report, preferred_visual_report

HERE = Path(__file__).resolve().parent
LEGACY_DRIVER = HERE.parents[1] / '261208-cross-session-memory/legacy-layout-viewer'
sys.path.insert(0, str(LEGACY_DRIVER))
from verify_published import Browser, GECKODRIVER, wait_for

FULL_B_RECORDING = '20260814_094002'
PILOT_A_RECORDING = '20260821_093123'
INSPECTION_QUESTION = '第 1 期和第 2 期大巴有什么变化？原图里的大巴是什么颜色？'


def verify_visual_precedence():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        sample = {'session_id': FULL_B_RECORDING, 'frame_count': 60, 'covers_source': False}
        (root / f'visual-{FULL_B_RECORDING}.json').write_text(json.dumps(sample))
        full = root / f'visual-full-{FULL_B_RECORDING}.json'
        assert preferred_visual_report(root, FULL_B_RECORDING)['frame_count'] == 60
        for invalid in ({**sample, 'frame_count': 100}, {**sample, 'session_id': '20260814_152853', 'covers_source': True}):
            full.write_text(json.dumps(invalid))
            assert preferred_visual_report(root, FULL_B_RECORDING)['frame_count'] == 60
        full.write_text(json.dumps({**sample, 'frame_count': 100, 'covers_source': True}))
        assert preferred_visual_report(root, FULL_B_RECORDING)['frame_count'] == 100
    print(json.dumps({'visual_precedence': 'validated', 'wrong_session_or_incomplete_report': 'short_window_fallback'}))


def verify_lidar_precedence():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        short = {'session_id': PILOT_A_RECORDING, 'windows': [{}], 'covers_source': False}
        assert preferred_lidar_report(root, PILOT_A_RECORDING, short)['windows'] == 1
        full = root / f'lidar-full-{PILOT_A_RECORDING}.json'
        candidate = {**short, 'method': 'scan_context_gicp', 'body_pose_only': True, 'windows': [{}, {}]}
        full.write_text(json.dumps(candidate))
        assert preferred_lidar_report(root, PILOT_A_RECORDING, short)['windows'] == 1
        full.write_text(json.dumps({**candidate, 'covers_source': True}))
        assert preferred_lidar_report(root, PILOT_A_RECORDING, short)['windows'] == 2
    print(json.dumps({'lidar_precedence': 'validated', 'incomplete_report': 'short_window_fallback'}))


def json_request(base, path, data=None, headers=None, timeout=30):
    headers = headers or {}
    body = json.dumps(data).encode() if data is not None else None
    if body is not None:
        headers = {**headers, 'Content-Type': 'application/json'}
    with urlopen(Request(base + path, data=body, headers=headers), timeout=timeout) as response:
        return json.load(response)


def expect_http(base, path, status, **kwargs):
    try:
        json_request(base, path, **kwargs)
    except HTTPError as error:
        assert error.code == status, (path, error.code)
    else:
        raise AssertionError(f'{path} should return HTTP {status}')


def verify_http(base, inspect_evidence):
    config = json_request(base, '/api/config')
    assert config == {'allow_person_search': False}
    expect_http(base, '/api/ask', 400, data={'question': ' '})
    expect_http(base, '/api/ask', 403, data={'question': '大巴有什么变化？'},
                headers={'Origin': 'http://example.invalid'})
    expect_http(base, '/face_emb.npy', 404)
    periods = json_request(base, '/api/sessions')
    known_periods = {period['seq_no']: period['session_id'] for period in periods}
    assert known_periods[1] == '20260813_152548' and known_periods[2] == '20260827_151638'
    audit = json_request(base, '/api/recording-audit')
    assert audit['recording_count'] == len(audit['rows']) == 26 and audit['groups'] == {'A': 15, 'B': 11}
    assert audit['admitted_count'] == len(periods) and '/home/' not in json.dumps(audit)
    assert any(row['group'] == 'B' and row['visual'] and row['route'] == 'visual_relocalization' for row in audit['rows'])
    full = next(row for row in audit['rows'] if row['session_id'] == FULL_B_RECORDING)
    assert full['group'] == 'B' and full['visual']['covers_source'] and full['visual']['frame_count'] == 5240
    assert not full['visual']['independent_accuracy_accepted'] and not full['admitted']
    radar = next(row for row in audit['rows'] if row['session_id'] == PILOT_A_RECORDING)
    if (HERE.parent / 'audit' / f'lidar-full-{PILOT_A_RECORDING}.json').exists():
        assert radar['lidar']['covers_source'] and radar['lidar']['window_seconds'] == 3
        assert radar['lidar']['windows'] > 2 and not radar['lidar']['metric_accuracy_accepted']
    answer = json_request(base, '/api/ask', data={
        'question': '大巴有什么变化？', 'session_id': known_periods[2],
    })
    assert '大巴' in answer['answer'] and answer['status'] == 'ok', answer
    assert answer['matched_count'] >= 1 and answer['map_points'] and len(answer['evidence']) >= 4, answer
    for item in answer['evidence']:
        assert item['url'].startswith('/api/evidence?') and 'path' not in item
        with urlopen(base + item['url'], timeout=30) as response:
            assert response.headers.get_content_type().startswith('image/')
            assert response.read()
    comparison = json_request(base, '/api/ask', data={'question': '第 1 期和第 2 期有什么变化？'})
    assert comparison['status'] == 'ok' and comparison['matched_count'] >= answer['matched_count']
    assert all(known_periods[sequence] in comparison['answer'] for sequence in (1, 2))
    privacy = json_request(base, '/api/ask', data={'question': '同一个人跨期出现在哪里？'})
    assert privacy['status'] == 'unavailable' and not privacy['map_points'] and not privacy['evidence']
    if inspect_evidence:
        response = json_request(base, '/api/ask', data={'question': INSPECTION_QUESTION}, timeout=55)
        inspection = response['evidence_inspection']
        assert inspection['status'] == 'ok' and inspection['answer'] and len(response['evidence']) >= 4
        assert set(inspection) <= {'status', 'answer', 'message'} and '/home/' not in json.dumps(inspection)
        assert '图 4' in inspection['message'] and '帧 3600' in inspection['message']
        print(json.dumps({'http_evidence_inspection': inspection}, ensure_ascii=False))
    print(json.dumps({
        'http_answer': answer['answer'], 'matched_count': answer['matched_count'],
        'points': len(answer['map_points']), 'source_images': len(answer['evidence']),
        'comparison_matches': comparison['matched_count'], 'comparison_points': len(comparison['map_points']),
        'comparison_images': len(comparison['evidence']), 'person_search': privacy['status'],
        'recordings_checked': audit['recording_count'], 'recording_groups': audit['groups'],
        'ledger_sessions': audit['admitted_count'], 'lidar_reports': sum(bool(row['lidar']) for row in audit['rows']),
        'full_lidar_reports': sum(bool(row['lidar'] and row['lidar']['covers_source']) for row in audit['rows']),
        'visual_reports': sum(bool(row['visual']) for row in audit['rows']),
        'full_B_session': full['session_id'], 'full_B_visual': full['visual'], 'full_B_admitted': full['admitted'],
        'invalid_request': 400, 'cross_origin_request': 403, 'vector_url': 404,
    }, ensure_ascii=False))
    return radar['lidar']['covers_source']


def verify_browser(base, args, full_lidar):
    driver, screenshot, with_3d, audit_screenshot = args.driver, args.screenshot, args.with_3d, args.audit_screenshot
    with Browser(driver, headless=not with_3d) as browser:
        browser.send(browser.session + '/window/rect', {'width': 1500, 'height': 1150})
        browser.open(base)
        wait_for(lambda: browser.execute("return !document.getElementById('qa-submit').disabled"), 'ledger')
        browser.execute('''
            const period = [...document.querySelectorAll('#period option')].find(x => x.textContent.includes('20260827_151638'));
            document.querySelector('#period').value = period.value;
            document.querySelector('#period').dispatchEvent(new Event('change'));
        ''')
        wait_for(lambda: browser.execute("return document.querySelector('#qa-scope').textContent === '当前第 2 期'"), 'period 2')
        browser.execute("document.querySelector('#qa-examples button:nth-child(2)').click(); document.querySelector('#qa-submit').click()")
        wait_for(lambda: browser.execute("return document.querySelector('#qa-answer .qa-response')?.textContent.includes('大巴')"), 'park answer')
        browser.execute("for (const image of document.querySelectorAll('#qa-answer img')) image.loading = 'eager'")
        images = wait_for(lambda: browser.execute('''
            const images = [...document.querySelectorAll('#qa-answer img')];
            return images.length >= 4 && images.every(x => x.complete && x.naturalWidth > 0) && images.map(x => x.naturalWidth);
        '''), 'original images')
        points = browser.in_page('map.answerPoints.length')
        assert points > 0
        if screenshot:
            browser.screenshot(screenshot)
        if with_3d:
            browser.execute("document.querySelector('#map-3d').click()")
            wait_for(lambda: browser.execute('''
                return document.querySelector('#plot').data?.some(trace => trace.marker?.symbol === 'diamond' && trace.x.length)
                    && document.querySelector('#plot .gl-container canvas') !== null;
            '''), 'WebGL answer trace')
        browser.execute("document.querySelector('.qa-point-list button').click()")
        wait_for(lambda: browser.execute('''
            return document.querySelector('#detail-tab').getAttribute('aria-pressed') === 'true'
                && document.querySelector('#memory-detail h3')?.textContent.includes('新增');
        '''), 'point details')
        browser.execute("document.querySelector('#qa-tab').click()")
        assert browser.execute("return document.querySelector('#qa-answer .qa-response').textContent.includes('大巴')")
        browser.execute("document.querySelector('#open-recording-audit').click()")
        wait_for(lambda: browser.execute('''
            const rows = [...document.querySelectorAll('#recording-audit-table tbody tr')];
            const full = rows.find(row => row.cells[0].textContent === arguments[0]);
            return rows.length === 26 && full?.cells[1].textContent.includes('B 组')
                && full.cells[4].textContent.includes('/ 5240 帧') && full.cells[4].textContent.includes('全程回放')
                && full.cells[4].textContent.includes('待独立验收') && full.cells[5].textContent === '待入库';
        ''', FULL_B_RECORDING), '26 recording rows including the full B visual replay')
        if full_lidar:
            assert browser.execute('''
                const rows = [...document.querySelectorAll('#recording-audit-table tbody tr')];
                const row = rows.find(row => row.cells[0].textContent === arguments[0]);
                return row.cells[3].textContent.includes('全程 GICP · 3 秒窗')
                    && row.cells[3].textContent.includes('待独立验收') && row.cells[5].textContent === '待入库';
            ''', PILOT_A_RECORDING)
        if audit_screenshot:
            browser.screenshot(audit_screenshot)
        browser.execute("document.querySelector('#recording-audit').close()")
        assert browser.execute("return document.querySelector('#qa-answer .qa-response').textContent.includes('大巴')")
        if args.inspect_evidence:
            browser.execute("document.querySelector('#qa-question').value = arguments[0]; document.querySelector('#qa-submit').click()", INSPECTION_QUESTION)
            visual_text = wait_for(lambda: browser.execute('''
                const section = document.querySelector('#qa-evidence-inspection');
                return section?.querySelector('h4')?.textContent === '原图细查'
                    && section.querySelector('.qa-response')?.textContent;
            '''), 'Qwen image-inspection answer', timeout=55)
            if args.inspection_screenshot:
                browser.screenshot(args.inspection_screenshot)
            print(json.dumps({'browser_evidence_inspection': visual_text}, ensure_ascii=False))
        browser.send(browser.session + '/window/rect', {'width': 390, 'height': 850})
        assert browser.execute("return document.documentElement.scrollWidth <= innerWidth + 1")
        print(json.dumps({'browser': 'Firefox', 'images_width_px': images, 'answer_markers': points,
                          'point_details': True, 'narrow_layout': True, 'webgl': with_3d,
                          'recording_audit_rows': 26, 'visual_group_b_full_replay_visible': True,
                          'lidar_group_a_full_replay_visible': full_lidar}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--driver', type=Path, default=GECKODRIVER)
    parser.add_argument('--screenshot', type=Path)
    parser.add_argument('--audit-screenshot', type=Path)
    parser.add_argument('--inspection-screenshot', type=Path)
    parser.add_argument('--with-3d', action='store_true')
    parser.add_argument('--inspect-evidence', action='store_true')
    parser.add_argument('--base-url', help='Verify an already running local viewer.')
    args = parser.parse_args()
    verify_visual_precedence()
    verify_lidar_precedence()
    if args.base_url:
        base = args.base_url.rstrip('/')
        verify_browser(base, args, verify_http(base, args.inspect_evidence))
        return
    with Popen([sys.executable, '-B', str(HERE / 'serve_viewer.py'), '--port', '0'], stdout=PIPE,
               stderr=PIPE, text=True) as server:
        try:
            base = server.stdout.readline().split()[-1].rstrip('/')
            verify_browser(base, args, verify_http(base, args.inspect_evidence))
        finally:
            server.terminate()
            _, diagnostics = server.communicate(timeout=10)
            if sys.exc_info()[0] is not None:
                print(diagnostics, file=sys.stderr)


if __name__ == '__main__':
    main()
