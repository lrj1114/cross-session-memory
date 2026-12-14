"""Build a versioned shared-map view of safety observations and reviewed identities.

Selection is exhaustive within documented categories, not a claim of detection recall.
All positions pass through the published fusion pose version; unlocated evidence stays
queryable. Reviewed identities are kept separate from appearance-only historical links.
"""
import argparse
import base64
import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .safety_view import check_pair
from .shared_coordinates import SharedCoordinates
from .registry import memory_database
from .static_entity_merge import annotate_merges, attach_feature_evidence, load_features, save_index


DIRECT = {
    'fire_equipment': ('消防设施', '消防器材线索'),
    'security_camera': ('安防监控', '监控摄像头线索'),
    'barrier': ('隔离与施工', '隔离设施'),
    'person': ('人员', '人员'),
    'vehicle': ('车辆', '车辆'),
    'lighting': ('照明设施', '照明设施'),
}
SIGN = re.compile(r'\b(parking|traffic|warning|caution|danger|exit|entrance|construction|chevron|speed limit|no entry|fire|emergency|stop sign|pedestrian|directional|arrow)\b', re.I)
DOOR = re.compile(r'\b(door|gate|entrance|exit)\b', re.I)
VEHICLE_PART = re.compile(r'\b(car|vehicle|truck|van|bus|automotive|sedan|SUV|hatchback)\b', re.I)
DETAILS = [
    (r'fire extinguisher', '灭火器'), (r'fire hydrant', '消火栓'),
    (r'traffic cone', '交通锥'), (r'bollard', '隔离柱'),
    (r'chevron', '导向标牌'), (r'parking', '停车标识'),
    (r'construction.*fenc|construction.*barrier', '施工围挡'),
    (r'\bfenc', '围栏'), (r'\bbarricade|\bbarrier', '隔离设施'),
    (r'\bmotorcycle', '摩托车'), (r'\bscooter', '踏板车'),
    (r'\bbicycle|\bbike', '自行车'), (r'\bvan\b', '厢式车'),
    (r'\btruck\b', '货车'), (r'\bbus\b', '客车'),
    (r'\bsuv\b', 'SUV'), (r'\bcar\b|\bsedan\b', '汽车'),
    (r'\bgate\b', '门禁／大门'), (r'\bdoor\b', '门／出入口'),
]
COLORS = [('red','红色'),('orange','橙色'),('yellow','黄色'),('green','绿色'),
          ('blue','蓝色'),('black','黑色'),('white','白色'),('gray','灰色'),
          ('grey','灰色'),('silver','银色')]


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_atomic(path, text):
    path=Path(path)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def classify(obs):
    """Safety inventory scope. Exclude incidental signs and vehicle doors as entrances."""
    cat, desc = obs['category'], obs.get('description', '')
    if cat in DIRECT:
        category, title = DIRECT[cat]
    elif cat == 'sign' and SIGN.search(desc):
        category, title = '交通与警示标识', '安全标识'
    elif cat == 'door' and DOOR.search(desc) and not VEHICLE_PART.search(desc):
        category, title = '门与出入口', '门／出入口'
    else:
        return None
    allowed = {'fire_equipment':DETAILS[:2], 'barrier':DETAILS[2:4]+DETAILS[6:9],
               'sign':DETAILS[4:6], 'vehicle':DETAILS[9:17], 'door':DETAILS[17:]}
    for pattern, name in allowed.get(cat, []):
        if re.search(pattern, desc, re.I):
            title = name
            break
    colors = list(dict.fromkeys(zh for en, zh in COLORS if re.search(r'\b'+en+r'\b', desc, re.I)))
    summary = '原模型将此观测归入“'+title+'”。'
    if colors:
        summary += '描述涉及颜色：'+'、'.join(colors)+'。'
    summary += '类别与外观尚未逐条图像复核，点击原图核对。'
    return category, title, summary


def decode_array(value):
    if isinstance(value, dict) and 'bdata' in value:
        a = np.frombuffer(base64.b64decode(value['bdata']), dtype=value['dtype'])
        if value.get('shape'):
            a = a.reshape(tuple(map(int, value['shape'].split(','))))
        return a
    return np.asarray(value)


def extract_mesh(guide, output):
    page = guide/'26期共同三维地图.html'
    figure, _ = json.JSONDecoder().raw_decode(page.read_text().split('const figure=', 1)[1])
    trace = figure['data'][0]
    v = np.column_stack([decode_array(trace[k]) for k in ('x','y','z')])
    f = np.column_stack([decode_array(trace[k]) for k in ('i','j','k')])
    rgb = decode_array(trace['vertexcolor']).reshape(-1,3)
    payload = {'v': v.round(4).tolist(), 'f': f.tolist(), 'rgb': rgb.tolist(),
               'source': str(page), 'source_sha256': sha(page),
               'scope': 'existing published common mesh display; no new fusion'}
    write_atomic(output/'unified-safety-mesh.json',json.dumps(payload, separators=(',',':')))
    return v, {'display_vertices': len(v), 'display_faces': len(f), 'source_sha256': sha(page)}


def reference_regions(runtime, coord, sid, reviews_path=None):
    """Observed-place coverage cells, not a convex hull or an invented site boundary."""
    m = load(runtime/'visual-review-20261111'/sid/'map-evidence.json')
    names = {r['region_id']: r['candidate_name'] for r in
             load(runtime/'entity-memory-20261112/region-names/region-names.json')['regions']
             if r['session_id'] == sid}
    reviews = load(reviews_path) if reviews_path and Path(reviews_path).exists() else {}
    palette = ['#008f9c','#d59635','#8266b0','#568e55','#c26d57','#4382b1','#9d698c','#7d8e45','#656e8e']
    regions, points, labels = [], [], []
    source_ids = sorted(r for r in set(m['places']['region']) if r)
    for i, rid in enumerate(source_ids):
        positions = []
        for point, region in zip(m['places']['xyz'], m['places']['region']):
            if region != rid:
                continue
            r = coord.map_point(sid, point)
            if r['shared_position'] is not None:
                positions.append(r['shared_position'])
        if not positions:
            continue
        aid = 'R'+str(i+1).zfill(2)
        a = np.asarray(positions)
        review = reviews.get(str(rid), {})
        if review and review.get('session_id') != sid:
            raise ValueError('Region review does not match the reference recording: '+str(rid))
        points.extend(positions); labels.extend([aid]*len(positions))
        regions.append({'id': aid, 'name': review.get('name_zh', names.get(rid, '未命名区域')).replace('（候选）',''),
                        'source_region_id': rid, 'source_session': sid,
                        'center': np.median(a,axis=0).round(3).tolist(),
                        'color': palette[i%len(palette)],
                        'name_status': '原图辅助命名，候选参考区，非官方命名' if review else '自动场景名称，非官方命名',
                        'description_zh': review.get('description_zh', ''),
                        'review': review,
                        'boundary_status': '最新期观测地点的参考覆盖，非验收边界', 'cells': []})
    pts = np.asarray(points)
    if not len(pts):
        return [], None, []
    tree = cKDTree(pts[:,:2])
    # Assign each grid cell once, constrained to 3m of an observed place.
    grid = np.array([[x,y] for x in np.arange(pts[:,0].min()-2,pts[:,0].max()+3,3)
                     for y in np.arange(pts[:,1].min()-2,pts[:,1].max()+3,3)])
    distances, nearest = tree.query(grid)
    byid = {r['id']:r for r in regions}
    for q, distance, n in zip(grid, distances, nearest):
        if distance <= 3:
            byid[labels[n]]['cells'].append([round(float(q[0]),3),round(float(q[1]),3),round(float(pts[n,2]),3)])
    return regions, tree, labels


def publish_entry(guide, output, data):
    """Expose the integrated map at the fixed entrance and retain evidence links."""
    guide, output=Path(guide),Path(output)
    new_page=output/'园区总地图.html'
    if not new_page.exists():raise FileNotFoundError(new_page)
    sample=guide/'安全对象复核样例.html'
    sample_source=output.parent/'safety-entities-20261114/园区安全对象地图.html'
    if not sample.exists():sample.symlink_to(sample_source.resolve())
    previous=guide/'园区安全对象地图.html'
    if previous.is_symlink() and previous.resolve() in (sample_source.resolve(),new_page.resolve()):
        previous.unlink()
    elif previous.exists():
        raise FileExistsError('Unknown existing safety page: '+str(previous))
    previous.symlink_to(new_page.resolve())
    write_atomic(guide/'index.html',Path(__file__).with_name('portal.html').read_text())
    c=data['meta']['counts']
    progress=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>当前实现与进展</title>
    <style>body{{font:16px/1.7 system-ui;color:#193e46;background:#f2f6f5;margin:0}}main{{max-width:1100px;margin:25px auto;background:white;padding:28px;border-radius:12px}}h1{{margin-top:0}}table{{border-collapse:collapse;width:100%}}td,th{{padding:12px;border:1px solid #d4e3e1;text-align:left}}a{{color:#087f82}}code{{background:#edf3f2;padding:2px 5px}}.note{{background:#fff4e2;padding:12px}}@media(max-width:700px){{main{{padding:15px;margin:10px}}}}</style><main>
    <h1>当前实现与进展</h1><p>更新：2026-11-14。观测覆盖26期录制，最新录制为2026-09-14。<a href="园区总地图.html">打开园区总地图 →</a></p>
    <table><thead><tr><th>结果</th><th>现在可以看到什么</th><th>仍需核验</th></tr></thead><tbody>
    <tr><td>共同几何</td><td>26期33,805帧融合的实际彩色表面，完整网格121万顶点、197万三角面。</td><td>整图可靠性未通过；仍有局部错位和表面分歧。</td></tr>
    <tr><td>安全对象</td><td>{c['observations']:,}条来源观测，{c['entities']:,}个候选对象或组；默认最新一期{c['latest_observations']}条观测。</td><td>自动类别筛选不等于逐条识别验收，数量不等于独立实物数。</td></tr>
    <tr><td>总地图位置</td><td>{c['located_observations']:,}条观测有同一坐标系的局部近似位置；{c['regions']}个最新期参考区域可筛选。</td><td>{c['unlocated_observations']}条保留为未定位；区域名称与范围未现场验收。</td></tr>
    <tr><td>对象复核与历史</td><td>10项对象/器材组、19条原图经过本轮图像复核，4组跨期关联有局部几何支持；其它相似记录单列为历史线索。</td><td>完整跨期去重未完成；不同历史位置不能直接解释成物体移动。</td></tr>
    <tr><td>L0–L3</td><td>地图版本、来源、状态历史和观测事件已持久化，可追溯原图。</td><td>实时输入、动作闭环和安全事故识别仍未完成。</td></tr>
    <tr><td>模型</td><td>现成视觉/语言模型推理；最新一期描述有中文翻译。</td><td>没有训练BetaMem的记忆模型，没有完成SFT/GRPO。</td></tr></tbody></table>
    <h2>这次解决的问题</h2><p>固定共同地图承载实体与区域；历史切换保留底图；最新期优先、聚集标记和类别筛选减少拥挤；原图及中文实体详情可悬停和点击查看。坐标迁移检查网格/位姿版本、时间戳和原图来源，修正删帧导致的索引错位风险。定位不足的记录仍可查证据。</p>
    <h2>最核心的实现</h2><p><code>unified_map.py</code>生成总地图数据；<code>shared_coordinates.py</code>校验版本并迁移位置；<code>unified_map.html</code>显示地图、区域和历史；<code>layers.py / store.py</code>保存带来源的版本化记忆。上游DAAAM负责感知和单期场景图；实际融合仍由<code>daaam-tools/fuse_shared_rgbd_map.py</code>执行。</p>
    <p>完整目录说明、运行命令和边界见当前主目录 <code>park-memory/README.md</code>；BetaMem方法、显存估算和本机可行性见 <code>docs/BetaMem训练说明.md</code>。</p>
    <p class="note">本页展示已有成果与尚未完成项。共享地图迁移成功不代表整图精度、设备功能或跨期身份已全部验收。</p>
    <p><a href="unified-safety-validation.json">查看当前数据核验记录</a> · <a href="26期共同三维地图.html">查看几何质量证据</a> · <a href="前四层记忆.html">查看记忆与事件</a></p></main></html>'''
    write_atomic(guide/'当前实现说明.html',progress)


def reviewed_selection(observation, review=None):
    """A source-image review may admit a real object missed by caption keywords."""
    selected = classify(observation)
    if selected or not review or not review.get('accepted') or not review.get('inventory_admission'):
        return selected
    admission = review['inventory_admission']
    if (review.get('observation_id') != observation['id'] or
            review.get('source_id') != observation['source_id'] or
            admission.get('source_id') != observation['source_id']):
        raise ValueError('Reviewed inventory admission belongs to a different source')
    frame = admission['source_frame']
    if frame not in {int(sample['frame']) for sample in observation.get('samples', [])}:
        raise ValueError('Reviewed inventory frame is outside its source observation')
    if sha(admission['source_rgb']) != admission['source_rgb_sha256']:
        raise ValueError('Reviewed inventory source RGB hash differs')
    from PIL import Image
    with Image.open(admission['source_rgb']) as image:
        width, height = image.size
    x0, y0, x1, y1 = admission['thumbnail_bbox']
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError('Reviewed inventory crop is outside the source frame')
    category = review['derived_category']
    if category not in {value[0] for value in DIRECT.values()} | {'交通与警示标识', '门与出入口'}:
        raise ValueError('Reviewed inventory category is outside the campus scope')
    return category, review['name_zh'], review['description_zh']


def curation_inputs(output, quality_decisions=None, facility_definition=None, merge_features=None):
    """Never downgrade an existing clean inventory when its inputs are missing."""
    output = Path(output)
    quality = Path(quality_decisions) if quality_decisions else output/'unified-quality-decisions.json'
    facility = Path(facility_definition) if facility_definition else output/'unified-facility-definition.json'
    features = Path(merge_features) if merge_features else output/'unified-safety-appearance.npz'
    previous = output/'unified-safety-data.json'
    prior = load(previous) if previous.is_file() else {}
    already_curated = bool(prior.get('merge', {}).get('quality'))
    if (quality_decisions or quality.is_symlink() or already_curated) and not quality.is_file():
        raise FileNotFoundError('Quality decisions are required to rebuild this inventory: '+str(quality))
    if facility_definition and not facility.is_file():
        raise FileNotFoundError('Facility definition not found: '+str(facility))
    if prior.get('catalog', {}).get('facility_definitions') and not facility.is_file():
        raise FileNotFoundError('Existing facility identities require their definition: '+str(facility))
    expected_groups = {g['id'] for g in prior.get('catalog', {}).get('equipment_group_definitions', [])}
    if expected_groups:
        if not facility.is_file():
            raise FileNotFoundError('Existing equipment groups require their definition: '+str(facility))
        supplied_groups = {g['id'] for g in load(facility).get('equipment_groups', [])}
        if not expected_groups <= supplied_groups:
            raise ValueError('Rebuild cannot discard existing equipment group definitions')
    if quality.is_file() and not features.is_file():
        raise FileNotFoundError('Curated target-image features not found: '+str(features))
    expected_features = load(quality).get('accepted_features_sha256') if quality.is_file() else None
    if expected_features and sha(features) != expected_features:
        raise ValueError('Features do not match the final quality-approved target images')
    return quality, facility, features


def build(runtime, guide, output, memory_db=None, merge_features=None, quality_decisions=None, facility_definition=None):
    runtime, guide, output = map(Path, (runtime, guide, output))
    output.mkdir(parents=True,exist_ok=True)
    quality_path, facility_path, features_path = curation_inputs(output, quality_decisions, facility_definition, merge_features)
    source_db = memory_database(runtime, memory_db)
    db = sqlite3.connect(source_db.as_uri()+'?mode=ro',uri=True)
    raw = [json.loads(r[0]) for r in db.execute('select payload from observations')]
    sessions = [json.loads(r[0]) for r in db.execute('select payload from sessions')]; db.close()
    latest = max(sessions,key=lambda r:r['first'])['id']
    reviewed = load(runtime/'safety-entities-20261114/safety-assets.json')
    byreview = {r['id']:a for a in reviewed['assets'] for r in a['observations']}
    entity_aliases = {byreview[r['id']]['id']:r['entity_id'] for r in raw if r['id'] in byreview}
    coord = SharedCoordinates(runtime, memory_db=source_db)
    print('Mapping shared reference regions', flush=True)
    region_reviews_path = output/'unified-region-reviews.json'
    regions, region_tree, region_labels = reference_regions(runtime,coord,latest,region_reviews_path)
    region_names = {r['id']:r['name'] for r in regions}
    observations, entities, session_provenance = [], {}, {}
    rejected = Counter()
    translations_path=output/'unified-translations.json'
    translations=load(translations_path) if translations_path.exists() else {}
    inventory_reviews = {r['observation_id']: r for r in load(quality_path).get('records', [])
                         if r.get('inventory_admission')} if quality_path.is_file() else {}
    for index, r in enumerate(raw):
        review = byreview.get(r['id'])
        selected = reviewed_selection(r, inventory_reviews.get(r['id']))
        if not review and not selected:
            rejected[r['category']] += 1
            continue
        category, name, summary = selected or ('其他安全设施',r['category'],r['description'])
        if review:
            name,summary = review['name_zh'],review['description_zh']
            category = {'消防相关':'消防设施','消防器材':'消防设施','施工隔离':'隔离与施工',
                        '交通标识':'交通与警示标识'}.get(review['category_zh'],category)
        translation=translations.get(hashlib.sha256(r['description'].encode()).hexdigest())
        if translation and not review:
            summary=translation['chinese']+'（原模型描述的中文翻译；尚未逐条图像复核）'
        location = coord.map_observation(r)
        if location.get('provenance'):
            session_provenance[r['session_id']]=location['provenance']
        shared = location['shared_position']
        rid = None
        if shared is not None and region_tree is not None:
            distance, nearest = region_tree.query(shared[:2])
            if distance <= 8:
                rid = region_labels[nearest]
        # Registry owns identity. Reviews add attributes, never another object ID.
        aid = r['entity_id']
        entities.setdefault(aid, {'id':aid,'name_zh':name,'category':category,'reviewed':bool(review),
            'entity_scope':r.get('entity_scope', 'individual'),
            'identity_status': r.get('identity_status', 'candidate'),
            'identity_label': review['identity_label_zh'] if review else '原生观测关联；跨期身份未经复核',
            'observation_ids':[]})['observation_ids'].append(r['id'])
        observations.append({'id':r['id'],'source_id':r['source_id'],'entity_id':aid,
            'session_id':r['session_id'],'category':category,'name_zh':name,
            'description_zh':summary,'description':r['description'],'reviewed':bool(review),
            'first':r['first'],'last':r['last'],'representative_frame':r['representative_frame'],
            'representative_time':r.get('representative_time'),
            'shared_position':shared,'location':{k:v for k,v in location.items() if k not in ('provenance','shared_position')},
            'region_id':rid,'region_name':(rid+' · '+region_names[rid]) if rid else '最新期参考分区覆盖外',
            'source_region_name':r.get('region_name'),'source_position':r['position'],
            'evidence_file':'park-memory-'+r['id']+'.json',
            'source_map':r['map_version'],'source_coordinate_frame':r['coordinate_frame'],
            'state_zh':'本次画面有该对象线索；未观测时段状态未知'})
        if len(observations)%500==0:
            print('Mapped',len(observations),flush=True)
    byid = {r['id']:r for r in observations}
    bysource = {r['source_id']:r for r in observations}
    links = defaultdict(list)
    for p in load(runtime/'entity-memory-20261112/verified-pairs.json'):
        a,b = bysource.get(p['source_id']),bysource.get(p['target_id'])
        if not a or not b or a['entity_id']==b['entity_id']:
            continue
        # A strict local geometric gate supports review, never silently unions identity.
        try:
            check_pair(p); supported=True
        except (ValueError,KeyError,TypeError):
            supported=False
        for x,y in [(a,b),(b,a)]:
            links[x['id']].append({'observation_id':y['id'],'geometry_supported':supported,
                'image_cosine':p.get('image_cosine'),'score':p.get('score',0),
                'identity_confirmed':False,'pair_id':p.get('id')})
    for oid in links:
        links[oid].sort(key=lambda r:(r['geometry_supported'],r['score']),reverse=True)
        links[oid]=links[oid][:6]
    link_reviews_path=output/'candidate-link-reviews.json'
    link_reviews=load(link_reviews_path) if link_reviews_path.exists() else {}
    for candidates in links.values():
        for link in candidates:
            if link.get('pair_id') in link_reviews:
                link['review']=link_reviews[link['pair_id']]
    for a in entities.values():
        a['observation_ids'].sort(key=lambda oid:byid[oid]['first'])
    vertices, mesh_meta = extract_mesh(guide,output)
    # Distance to displayed surface is a diagnostic, not proof of an object's identity.
    surface = cKDTree(vertices)
    for o in observations:
        if o['shared_position'] is not None:
            distance=float(surface.query(o['shared_position'])[0])
            o['location'].setdefault('metrics',{})['nearest_display_vertex_m']=round(distance,3)
            if distance>5:
                o['location']['quality']='uncertain_local'
                o['location']['reasons'].append('距离已显示表面超过5米；可能为表面缺失或定位偏差')
    counts = {'observations':len(observations),'entities':len(entities),
        'latest_observations':sum(r['session_id']==latest for r in observations),
        'latest_entities':len({r['entity_id'] for r in observations if r['session_id']==latest}),
        'located_observations':sum(r['shared_position'] is not None for r in observations),
        'unlocated_observations':sum(r['shared_position'] is None for r in observations),
        'reviewed_entities':sum(a['reviewed'] for a in entities.values()),
        'reviewed_observations':sum(o['reviewed'] for o in observations),
        'reviewed_cross_session_entities':sum(a['identity_status']=='reviewed_local_match' for a in entities.values()),
        'regions':len(regions),'sessions':len(sessions),
        'by_category':dict(Counter(o['category'] for o in observations)),
        'location_quality':dict(Counter(o['location']['quality'] for o in observations))}
    data = {'meta':{'latest_session':latest,'counts':counts,'coordinate_frame':coord.coordinate_frame,'region_cell_size_m':3,
            'quality_note':'共同表面仍有配准误差；实体使用版本匹配的局部位姿迁移，未通过整图精度验收。',
            'selection_scope':'现有观测中的消防、监控、人员、车辆、隔离施工、照明、交通警示标识和非车辆门／出入口；不代表所有现实物体都被检测到。',
            'source_registry':str(source_db),'source_records':len(raw),'identity_key':'entity_id',
            'legacy_entity_aliases':entity_aliases,
            'excluded_categories':dict(rejected),'mesh':mesh_meta,'coordinate_provenance':coord.provenance,
            'session_coordinate_provenance':session_provenance,
            'region_review_provenance':{'file':str(region_reviews_path),
                'sha256':sha(region_reviews_path) if region_reviews_path.exists() else None,
                'scope':'image-assisted candidate labels; no official boundary verification'},
            'translation_provenance':{'unique_descriptions':len(translations),'file':str(translations_path),
                'scope':'translation only, not semantic confirmation',
                'sha256':sha(translations_path) if translations_path.exists() else None}},
        'sessions':[{k:s[k] for k in ('id','first','last')} for s in sorted(sessions,key=lambda r:r['first'])],
        'regions':regions,'observations':observations,'entities':list(entities.values()),'candidate_links':dict(links)}
    if quality_path.exists():
        from .static_campus_catalog import build_catalog
        data = build_catalog(data, load(quality_path), load(facility_path) if facility_path.exists() else None,
            features=load_features(features_path), output_directory=output)
        counts = data['meta']['counts']
        write_atomic(output/'unified-safety-exclusions.json', json.dumps(data['catalog'], ensure_ascii=False))
    else:
        annotate_merges(data, features=load_features(features_path))
        attach_feature_evidence(data, features_path, output)
    data['merge']['feature_file'] = str(features_path) if features_path.exists() else None
    data['merge']['feature_sha256'] = sha(features_path) if features_path.exists() else None
    save_index(output/'unified-safety-merge.sqlite3', data)
    data['meta']['revision']=hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    write_atomic(output/'unified-safety-data.json',json.dumps(data,ensure_ascii=False,separators=(',',':')))
    write_atomic(output/'unified-safety-validation.json',json.dumps({'counts':counts,'revision':data['meta']['revision'],
        'quality':data['merge'].get('quality'),
        'shared_mesh_fixed_across_history':True,'human_verified':False,'accuracy_accepted':False},ensure_ascii=False,indent=2))
    template=Path(__file__).with_name('unified_map.html')
    if template.exists():
        write_atomic(output/'园区总地图.html',template.read_text())
    for name in ['unified-safety-data.json','unified-safety-mesh.json','unified-safety-validation.json','unified-safety-exclusions.json','园区总地图.html','unified-appearance-crops']:
        source=output/name; target=guide/name
        if not source.exists():continue
        if target.is_symlink() and target.resolve()==source.resolve():continue
        if target.exists() or target.is_symlink():raise FileExistsError(str(target))
        target.symlink_to(source.resolve())
    print(json.dumps(counts,ensure_ascii=False,indent=2),flush=True)
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['runtime','guide','output']:p.add_argument('--'+name,required=True)
    p.add_argument('--memory-db',help='Source registry; defaults to park-memory-current.json or the historical snapshot')
    p.add_argument('--merge-features',help='Object-crop appearance cache for the derived static identity index')
    p.add_argument('--quality-decisions',help='Required per-observation visual quality decisions for a curated map')
    p.add_argument('--facility-definition',help='Reviewed whole-facility membership definitions')
    p.add_argument('--publish-entry',action='store_true',help='Update the fixed portal and the existing safety-map URL')
    args=vars(p.parse_args())
    publish=args.pop('publish_entry')
    result=build(**args)
    if publish:publish_entry(args['guide'],args['output'],result)
