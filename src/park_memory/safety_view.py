"""Publish a bounded, evidence-reviewed asset view without rewriting raw identities.

Reviewed classes and pair decisions are explicitly model-assisted, not human labels.
Per-session geometry is version-matched; no rigid transform is guessed for old objects.
"""
import argparse
import hashlib
import json
import sqlite3
from pathlib import Path
from PIL import Image


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_pair(pair):
    anchors = [a for a in pair.get('anchors', []) if a.get('accepted')]
    if not pair.get('geometry_verified') or len(anchors) < 2:
        raise ValueError('Reviewed match needs two accepted background anchors')
    if pair.get('anchor_disagreement_m') is None or pair['anchor_disagreement_m'] > .06:
        raise ValueError('Background anchors disagree')
    for a in anchors:
        if (not a.get('object_crop_excluded_from_fit') or a['heldout_count'] < 10
                or a['heldout_median_m'] > .08 or a['heldout_fraction_15cm'] < .75
                or a['object_center_distance_m'] > .30):
            raise ValueError('Insufficient held-out geometric support')
    return anchors


def build(runtime, selection, output, guide=None):
    runtime, selection, output = map(Path, (runtime, selection, output))
    output.mkdir(parents=True, exist_ok=True)
    config = read(selection)
    from .registry import memory_database
    source_db = memory_database(runtime)
    db = sqlite3.connect(source_db.as_uri()+'?mode=ro', uri=True)
    observations = {r[0]: json.loads(r[1]) for r in db.execute('SELECT id,payload FROM observations')}
    sessions = {r[0]: json.loads(r[1]) for r in db.execute('SELECT id,payload FROM sessions')}
    db.close()
    pairs_path = runtime/'entity-memory-20261112/verified-pairs.json'
    pairs = read(pairs_path)
    by_pair = {frozenset([p['source_id'], p['target_id']]): p for p in pairs}
    assets, used, map_data, seen = [], {}, {}, set()
    for specification in config['assets']:
        asset = dict(specification)
        asset['observations'], asset['association_evidence'] = [], []
        for reference in specification['observations']:
            oid = reference['id']
            if oid in seen:
                raise ValueError('One source observation assigned to multiple curated assets')
            seen.add(oid)
            r = dict(observations[oid])
            sid = r['session_id']
            if r['coordinate_frame'] != sessions[sid]['coordinate_frame']:
                raise ValueError('Object/session coordinate mismatch')
            if sid not in map_data:
                path = runtime/'visual-review-20261111'/sid/'map-evidence.json'
                m = read(path)
                if (Path(m['meta']['map_root']).resolve() != Path(r['map_version']).resolve()
                        or Path(m['meta']['dataset']).resolve() != Path(sessions[sid]['dataset']).resolve()):
                    raise ValueError('Displayed geometry does not match object map version')
                map_data[sid] = m
                used[sid] = {
                    'id': sid, 'coordinate_frame': r['coordinate_frame'],
                    'map_version': r['map_version'], 'map_source_sha256': digest(path),
                    'map_file': 'safety-map-'+sid+'.json',
                    'first': sessions[sid]['first'], 'last': sessions[sid]['last'],
                    'full_map_url': '全期地图-'+sid+'.html',
                }
            r['translation_zh'] = reference['translation_zh']
            r['source_image_sha256'] = digest(r['rgb_path'])
            r['thumbnail'] = 'safety-thumb-'+oid+'.png'
            r['image'] = 'safety-image-'+oid+'.png'
            with Image.open(r['rgb_path']) as original:
                for field, size in [('thumbnail', (480, 270)), ('image', (1280, 720))]:
                    im = original.convert('RGB'); im.thumbnail(size)
                    im.save(output/r[field], optimize=True)
            r['crop'] = None
            if r.get('crop_path') and Path(r['crop_path']).is_file():
                r['crop'] = 'safety-crop-'+oid+'.png'
                with Image.open(r['crop_path']) as im:
                    im.convert('RGB').save(output/r['crop'], optimize=True)
            r['sample_count'] = len(r.get('samples', []))
            r['semantic_review_status'] = 'image_reviewed'
            r['state_zh'] = '本次画面中可见；功能状态未检测'
            asset['observations'].append(r)
        asset['observations'].sort(key=lambda r: r['first'])
        if asset['association_status'] == 'reviewed_local_match':
            for a, b in zip(asset['observations'], asset['observations'][1:]):
                pair = by_pair[frozenset([a['source_id'], b['source_id']])]
                check_pair(pair)
                asset['association_evidence'].append(pair)
            asset['identity_label_zh'] = '跨期关联：本轮图像＋局部几何复核通过'
            asset['identity_review_scope'] = 'model_assisted_selected_pair_review; not independent human ground truth'
        elif asset['association_status'] == 'reviewed_group_same_session':
            if len({r['session_id'] for r in asset['observations']}) != 1:
                raise ValueError('Within-session group cannot span independent maps')
            if asset['entity_scope'] != 'equipment_group':
                raise ValueError('Grouping must not masquerade as individual-object deduplication')
            asset['identity_label_zh'] = '同一器材组：图像复核通过；组内个体未逐只接续'
        else:
            asset['identity_label_zh'] = '本期已识别；尚未建立跨期关联'
        asset['human_verified'] = False
        assets.append(asset)
    # Keep full triangle topology for a real geometric surface, loaded only per session.
    for sid, m in map_data.items():
        regions = [{k: v for k, v in r.items() if k in ('id', 'name', 'center', 'places', 'naming')}
                   for r in m['regions']]
        payload = {'meta': m['meta'], 'mesh': m['mesh'], 'camera': m['camera'],
                   'places': m['places'], 'regions': regions}
        (output/used[sid]['map_file']).write_text(json.dumps(payload, ensure_ascii=False, separators=(',', ':')))
    revision = hashlib.sha256(json.dumps({'selection_sha256': digest(selection),
        'assets': assets, 'maps': used, 'pair_sha256': digest(pairs_path)},
        ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    data = {'revision': revision, 'review_date': config['review_date'], 'assets': assets,
            'sessions': list(used.values()), 'rejected_examples': config['rejected_examples'],
            'default_session': '20260827_093335', 'default_asset': 'safe-chevron-front',
            'source': {'database': str(source_db), 'pair_file': str(pairs_path),
                       'pair_sha256': digest(pairs_path), 'selection': str(selection)}}
    (output/'safety-assets.json').write_text(json.dumps(data, ensure_ascii=False, indent=2))
    review_index = {o['id']: {'asset_id': a['id'], 'name_zh': a['name_zh'],
        'description_zh': a['description_zh'], 'identity_label_zh': a['identity_label_zh'],
        'semantic_review_status': 'image_reviewed', 'reviewer': a['semantic_review']['reviewer'],
        'human_verified': False, 'revision': revision}
        for a in assets for o in a['observations']}
    (output/'safety-review-index.json').write_text(json.dumps(review_index, ensure_ascii=False, indent=2))
    # Separate, append-only review snapshot; original machine outputs remain traceable.
    ledger = sqlite3.connect(output/'reviewed-assets.sqlite3')
    ledger.executescript('''
      CREATE TABLE IF NOT EXISTS snapshots(revision TEXT PRIMARY KEY, payload TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS asset_reviews(revision TEXT NOT NULL, asset_id TEXT NOT NULL,
        payload TEXT NOT NULL, PRIMARY KEY(revision,asset_id));
      CREATE TRIGGER IF NOT EXISTS review_no_update BEFORE UPDATE ON asset_reviews
        BEGIN SELECT RAISE(ABORT,'reviews are append-only'); END;
      CREATE TRIGGER IF NOT EXISTS review_no_delete BEFORE DELETE ON asset_reviews
        BEGIN SELECT RAISE(ABORT,'reviews are append-only'); END;
    ''')
    ledger.execute('INSERT OR IGNORE INTO snapshots VALUES (?,?)', (revision, json.dumps(data['source'])))
    for a in assets:
        ledger.execute('INSERT OR IGNORE INTO asset_reviews VALUES (?,?,?)',
                       (revision, a['id'], json.dumps(a, ensure_ascii=False)))
    ledger.commit(); assert ledger.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'; ledger.close()
    template = Path(__file__).with_name('safety_view.html').read_text()
    compact = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    (output/'园区安全对象地图.html').write_text(template.replace('__SAFETY_DATA__', compact))
    report = {'assets': len(assets), 'source_observations': len(seen), 'sessions': len(used),
              'reviewed_cross_session_pairs': sum(len(a['association_evidence']) for a in assets),
              'equipment_groups': sum(a['entity_scope'] == 'equipment_group' for a in assets),
              'human_verified': 0, 'semantic_review': 'model-assisted original-image inspection',
              'source_geometry_versions_matched': True, 'revision': revision}
    (output/'safety-validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    if guide:
        guide = Path(guide)
        for f in output.iterdir():
            if f.suffix not in ('.json', '.png', '.html'): continue
            target = guide/('安全对象复核样例.html' if f.name == '园区安全对象地图.html' else f.name)
            if target.is_symlink() and target.resolve() == f.resolve(): continue
            if target.exists() or target.is_symlink():
                raise FileExistsError('Refusing unrelated publication target: '+str(target))
            target.symlink_to(f.resolve())
        index = guide/'index.html'; page = index.read_text()
        if '["safety",' not in page and 'const primary=' not in page:
            if 'const pages=[' not in page: raise ValueError('Unknown navigation structure')
            page = page.replace('const pages=[', 'const pages=[["safety", "安全对象复核样例", "安全对象复核样例.html"],', 1)
        page = page.replace("location.hash.slice(1)||'fusion'", "location.hash.slice(1)||'safety'")
        page = page.replace('入口更新：2026-11-13', '入口更新：2026-11-14')
        page = page.replace('26期已重新融合为共同三维网格；新增共识参考路线与分组表面核验。仍有超差与证据不足区域，可靠性验收未完成。',
                            '新增安全对象地图：中文名称、原图、悬停预览与时间历史；26期共同几何仍在核验。')
        index.write_text(page)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for arg in ('runtime', 'selection', 'output'): p.add_argument('--'+arg, required=True)
    p.add_argument('--guide')
    print(json.dumps(build(**vars(p.parse_args())), ensure_ascii=False, indent=2))
