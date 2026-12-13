"""Validate actual delivery artifacts, not scene truth."""
from pathlib import Path
import json,sqlite3,hashlib,urllib.request,urllib.parse
from park_memory.query import history
from park_memory.registry import memory_database

root=Path(__file__).resolve().parents[2];db=memory_database(root/'daaam-runtime');out=db.parent;m=json.loads((out/'manifest.json').read_text());con=sqlite3.connect(db)
assert con.execute('PRAGMA integrity_check').fetchone()[0]=='ok';assert not con.execute('PRAGMA foreign_key_check').fetchall()
counts={table:con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0] for table in ['sessions','entities','observations','changes','events','registration','retention']}
assert counts['sessions']==26 and counts['entities']==20830 and counts['observations']==20865 and counts['registration']==325 and counts['events']==1561+m.get('evolution',{}).get('change_events',0)
obs=[json.loads(r[0]) for r in con.execute('SELECT payload FROM observations')]
for r in obs:
 if not r['samples']:
  assert all(r[k] is None for k in ['first','last','representative_frame','representative_time','rgb_path']);continue
 assert r['coordinate_frame']=='map:'+r['session_id'];assert r['samples'];assert r['first']==r['samples'][0]['time'];assert r['last']==r['samples'][-1]['time'];assert Path(r['rgb_path']).is_file()
 assert all(a['time']<=b['time'] for a,b in zip(r['samples'],r['samples'][1:]));assert any(x['frame']==r['representative_frame'] for x in r['samples'])
for row in con.execute('SELECT payload FROM events'):
 e=json.loads(row[0]);assert e['start']<=e['end'];assert e['safety_claim']=='none';assert e['status'] in {'candidate','observed','unresolved','supported'}
for row in con.execute('SELECT payload FROM registration'):assert not json.loads(row[0])['accepted']
assert con.execute("SELECT count(*) FROM retention WHERE tier='hot'").fetchone()[0]==1000
hot_events=sum(json.loads(r[0])['retention_tier']=='hot' for r in con.execute('SELECT payload FROM events'));assert hot_events==400
before=hashlib.sha256(db.read_bytes()).hexdigest();probe=next(r for r in obs if r['samples']);h=history(db,probe['entity_id'],probe['first']-1);assert not h['observations'] and not h['events'] and not h['changes'];assert before==hashlib.sha256(db.read_bytes()).hexdigest()
probe=max(obs,key=lambda r:len(r['samples']));cutoff=probe['samples'][len(probe['samples'])//2]['time'];h=history(db,probe['entity_id'],cutoff)
assert all(s['time']<=cutoff for r in h['observations'] for s in r['samples']);assert all(r['representative_time']<=cutoff for r in h['observations'])
name='园区实体与事件记忆.html';http=[]
for resource in [name,'park-memory-'+probe['id']+'.json','park-memory-'+probe['entity_id']+'.json']:
 with urllib.request.urlopen('http://127.0.0.1:8766/guide/'+urllib.parse.quote(resource),timeout=15) as response:
  assert response.status==200;response.read();http.append(resource)
assert m['source']['excluded']==[]
assert sum(not r['samples'] for r in obs)==m['source']['missing_frames_and_time']
safety=json.loads((root/'daaam-runtime/unified-safety-20261114/unified-safety-data.json').read_text())
registry={r['id']:r['entity_id'] for r in obs}
assert all(registry[r['id']]==r['entity_id'] for r in safety['observations'])
assert all('asset_id' not in r for r in safety['observations'])
assert len(safety['entities'])==3379
assert (out/'publication.json').exists();assert not json.loads((out/'publication.json').read_text())['media_failures']
result={'counts':counts,'sqlite_integrity':'ok','foreign_keys':'ok','all_selected_rgb_sources_exist':True,'all_selected_time_sequences_checked':True,'cutoff_does_not_expose_future_frames':True,'read_only_query_hash_unchanged':True,'hot_observations':1000,'hot_events':hot_events,'http_200':http,'scene_truth_validated':False,'global_mesh_fused':False,'html_sha256':hashlib.sha256((out/name).read_bytes()).hexdigest()}
(out/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))
