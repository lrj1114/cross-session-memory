"""Verify the two rebuilt maps through the real local v2 HTTP server and Firefox."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / '261208-cross-session-memory/legacy-layout-viewer'))
from verify_published import Browser, GECKODRIVER, wait_for


def json_response(base, path):
    with urlopen(base + path, timeout=40) as response:
        return json.load(response)


def verify_data(base, weighted):
    prefix = 'weighted-' if weighted else ''
    manifest = json_response(base, f'{prefix}manifest.json')
    entries = manifest['sessions']
    assert len(entries) == 2 and all(entry['ready'] for entry in entries)
    checked = []
    for entry in entries:
        session = entry['session_id']
        data = json_response(base, f'{prefix}{session}.json')
        source = (HERE.parent / 'quality-restored' / session / 'weighted' if weighted
                  else HERE.parent / 'results' / session)
        report = json.loads((source / 'mesh.metrics.json').read_text(encoding='utf-8'))
        with (source / 'mesh.ply').open('rb') as mesh:
            digest = hashlib.file_digest(mesh, 'sha256').hexdigest()
        assert data['coordinates'] == 'map_v1' and data['mesh_info']['source_sha256'] == digest
        assert data['mesh_info']['source_faces'] == report['triangles'] and data['geometry']['voxel_m'] == .075
        assert len(data['mesh']['f']) == entry['display_faces'] > 0
        assert data['geometry']['integrated_frames'] == report['integrated_frames']
        assert data['route'] and len(data['route']) == data['geometry']['display_route_points']
        if weighted:
            assert not data['candidate_points'] and data['semantic'] is None
            assert data['geometry']['integrated_frames'] == data['geometry']['source_frames']
            assert data['geometry']['resolution'] == [1280, 720] and data['depth_check']['frames'] == 120
            assert data['full_mesh_download'] == f'/fast-remap/{prefix}{session}.ply'
            with urlopen(base + f'{prefix}{session}.ply', timeout=60) as download:
                assert int(download.headers['Content-Length']) == (source / 'mesh.ply').stat().st_size
                h = hashlib.sha256()
                for part in iter(lambda: download.read(1 << 20), b''):
                    h.update(part)
                assert h.hexdigest() == digest
        else:
            assert len(data['candidate_points']) == data['semantic']['candidate_count'] > 0
        checked.append(data)
    return checked


def verify_browser(base, args, recordings):
    with Browser(args.driver, headless=not args.with_3d) as browser:
        browser.send(browser.session + '/window/rect', {'width': 1480, 'height': 1075})
        browser.open(base.rstrip('/') + ('?geometry=weighted' if args.weighted else ''))
        results = []
        for index, data in enumerate(recordings):
            session = data['session_id']
            if index:
                browser.execute('''
                    const selector = document.querySelector('#remap-period');
                    selector.value = arguments[0]; selector.dispatchEvent(new Event('change'));
                ''', session)
            wait_for(lambda: browser.execute('''
                return (!arguments[1] || new URLSearchParams(location.search).get('session_id') === arguments[0])
                    && document.querySelector('#remap-period')?.value === arguments[0]
                    && document.querySelector('#map-viewport')?.hidden === false
                    && document.querySelector('#map-scale')?.textContent.includes('30°');
            ''', session, bool(index)), f'{session} map load', timeout=55)
            assert browser.execute('''
                const history = new URL(document.querySelector('#remap-history-link').href);
                return history.pathname === '/' && history.searchParams.get('session_id') === arguments[0]
                    && document.querySelector('#layer-route').checked && !document.querySelector('#layer-catalog').checked;
            ''', session)
            assert browser.execute('''
                const version = new URL(document.querySelector('#remap-version-link').href);
                return version.searchParams.get('session_id') === arguments[0]
                    && (version.searchParams.get('geometry') === 'weighted') === !arguments[1]
                    && document.querySelector('#layer-catalog').closest('label').hidden === arguments[1]
                    && document.querySelector('#remap-depth-panel').hidden === !arguments[1]
                    && document.querySelector('#remap-download-panel').hidden === !arguments[1];
            ''', session, args.weighted)
            assert browser.execute('''
                const canvas = document.querySelector('#flat');
                const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
                const rgb = new Set();
                for (let i = 0; i < pixels.length; i += 32) rgb.add(`${pixels[i]},${pixels[i+1]},${pixels[i+2]}`);
                return rgb.size > 120;
            ''')
            browser.execute("document.querySelector('#rot-cw').click()")
            wait_for(lambda: browser.execute("return document.querySelector('#map-scale').textContent.includes('15°')"), '2D rotation')
            browser.execute("document.querySelector('#rot-reset').click()")
            wait_for(lambda: browser.execute("return document.querySelector('#map-scale').textContent.includes('30°')"), '2D reset')
            if args.screenshots:
                browser.screenshot(args.screenshots / f'remap-{session}-2d.png')

            if args.with_3d:
                browser.execute("document.querySelector('#map-3d').click()")
                wait_for(lambda: browser.execute('''
                    const graph = document.querySelector('#plot');
                    return graph.data?.[0].i.length === arguments[0] && graph.data[1].x.length === arguments[1]
                        && graph.data[1].visible && graph.querySelector('.gl-container canvas');
                ''', data['mesh_info']['display_faces'], len(data['route'])), 'live Plotly surface and same-run trajectory', timeout=55)
                browser.execute("document.querySelector('#layer-route').click()")
                wait_for(lambda: browser.execute("return document.querySelector('#plot').data?.[1].visible === false"), 'trajectory hidden')
                browser.execute("document.querySelector('#layer-route').click()")
                if not args.weighted:
                    browser.execute("document.querySelector('#layer-catalog').click()")
                wait_for(lambda: browser.execute('''
                    const data = document.querySelector('#plot').data;
                    return data?.[1].visible && data[2].x.length === arguments[0];
                ''', len(data['candidate_points'])), 'trajectory restored and candidate layer scoped to the selected mode')
                if args.screenshots:
                    browser.screenshot(args.screenshots / f'remap-{session}-3d.png')
                browser.execute("document.querySelector('#map-top').click()")
            results.append({'session_id': session, 'mode': 'weighted' if args.weighted else 'trial',
                            'storage_faces': data['mesh_info']['source_faces'],
                            'browser_faces': data['mesh_info']['display_faces'], 'coordinates': data['coordinates'],
                            'same_run_route_points': len(data['route']), 'new_candidates': len(data['candidate_points']),
                            'rotated_and_reset': True, 'webgl_and_route_toggle': args.with_3d,
                            'return_keeps_period': True, 'verified_original_download': args.weighted})
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:8783/fast-remap/')
    parser.add_argument('--driver', type=Path, default=GECKODRIVER)
    parser.add_argument('--with-3d', action='store_true')
    parser.add_argument('--weighted', action='store_true')
    parser.add_argument('--screenshots', type=Path)
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    base = args.base.rstrip('/') + '/'
    print(json.dumps(verify_browser(base, args, verify_data(base, args.weighted)), ensure_ascii=False, indent=2))
