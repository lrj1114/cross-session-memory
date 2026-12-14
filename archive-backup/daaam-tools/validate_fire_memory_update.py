"""End-to-end evidence/association regression checks for the fire-category repair."""
from pathlib import Path
import json,sys,urllib.request,urllib.parse,sqlite3,collections
import numpy as np
from PIL import Image
B=Path('/home/jialianzheng');R=B/'daaam-runtime';G=R/'multi-session-20261031/technical-guide';O=R/'ltmem-integration-20261105/build-v4-fire-20261106';url='http://127.0.0.1:8766'
def get(path,params=None):
 path=urllib.parse.quote(path,safe='/?=&%')
 if params:path+='?'+urllib.parse.urlencode(params)
 with urllib.request.urlopen(url+path,timeout=40) as r:return json.load(r)
status=get('/api/lifelong/status');assert status['eligible_static_fragments']==443 and status['multi_session_identity_candidates']==23 and status['human_verified_identities']==0
counts={}
for word,n in [('消防栓',4),('灭火器',57),('消防器材',61)]:
 data=get('/api/lifelong/entities',{'q':word,'linked_only':0,'limit':200});assert data['total_matching']==len(data['entities'])==n;counts[word]=n
 assert all(not r['identity_verified'] for r in data['entities'])
 assert get('/api/lifelong/entities',{'q':word,'linked_only':1})['total_matching']==0
 for r in data['entities']:
  assert r['category_zh'] in ['消防栓','灭火器']
for r in get('/api/lifelong/entities',{'q':'消防栓','linked_only':0})['entities']:
 h=get('/api/lifelong/history',{'entity_id':r['entity_id']});assert len(h['observations'])==1 and not h['absence_confirmed'];src=h['observations'][0];assert src['context_available'];key=src['id']
 with urllib.request.urlopen(url+'/api/lifelong/evidence?'+urllib.parse.urlencode({'observation_id':key,'kind':'context'})) as image:assert image.status==200 and image.headers['Content-Type'].startswith('image/jpeg')
 with urllib.request.urlopen(url+'/frame?'+urllib.parse.urlencode({'session':src['session_id'],'index':src['frame_index']})) as image:assert image.status==200
api=get('/api/patrol/vision');visits=[v for c in api['checkpoint-history'] for v in c['visits']];assert len(visits)==7
v=next(v for v in visits if v['session_id']=='20260911_151539' and v['reference_frame']==257);assert v['count']==3 and v['max_seen_count']==16 and not v['qualified'];assert sum(f['qualified'] and f['count']==3 for f in v['frame_summaries'])==1
p=next(v for v in visits if v['reference_frame']==3686);assert p['count']==2 and p['qualified']
for v in visits:
 maximum=next(f['frame_index'] for f in v['frame_summaries'] if f['count']==v['max_seen_count'])
 # Rendering chooses the first maximum from the unchanged stored frame order.
 assert (G/f"fire-real-{v['session_id']}-{maximum}.png").exists()
for name in ['跨期实体记忆.html','消防器材单期证据.html','真实视频自动器材计数.html','消防器材单期证据.json']:
 with urllib.request.urlopen(url+'/guide/'+urllib.parse.quote(name)) as response:assert response.status==200
 if name.endswith('.html'):
  text=(G/name).read_text();js=text.split('<script>')[1].split('</script>')[0];Path('/tmp/'+name+'.js').write_text(js)
report=get('/guide/消防器材单期证据.json');assert len(report['records'])==72 and report['eligible_fire_observations']==61
assert report['previous_cross_date_groups_preserved']
with sqlite3.connect('file:'+str(O/'memory.sqlite3')+'?mode=ro',uri=True) as db:assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok';assert db.execute('select count(*) from observations').fetchone()[0]==5552
# Validate that the new local pictures really are crops of the saved RGB frames.
views=json.loads((R/'view-quality-20261105/views.json').read_text())['records'];errors=[]
for key in report['new_rgb_contexts']:
 v=views[key];source=Image.open(v['source_rgb']).convert('RGB');expected=np.asarray(source.crop(v['context_bbox']),float);actual=np.asarray(Image.open(v['context_path']).convert('RGB'),float);assert expected.shape==actual.shape;error=float(np.abs(expected-actual).mean());assert error<8;errors.append(error)
assert get('/api/status')['records']==5552
result={'chinese_query_counts':counts,'all_source_fire_description_records':72,'eligible_static_fragments':443,'cross_date_groups':23,'new_fire_cross_date_links':0,'confirmed_identities':0,'all_previous_cross_date_groups_preserved':True,'new_fire_contexts':4,'new_crop_pixel_mean_error_max':max(errors),'source_observations_preserved':5552,'single_frame_3_vs_max16_not_qualified':True,'parking_repeated_count_2_preserved':True,'specialist_visits_unchanged':7,'db_integrity':'ok','http_evidence_routes':'passed','visual_features_recomputed':False,'real_change_accuracy_verified':False,'browser_ui_test':'not yet run'}
(O/'delivery-validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))
