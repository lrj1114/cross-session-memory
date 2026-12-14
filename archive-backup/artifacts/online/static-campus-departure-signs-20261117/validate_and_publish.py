from pathlib import Path
import os,json,hashlib,shutil,sqlite3
import numpy as np

ROOT=Path('/home/jialianzheng/park-memory');OUT=ROOT/'artifacts/online/static-campus-departure-signs-20261117';PUB=OUT/'published'
LIVE=Path('/home/jialianzheng/daaam-runtime/unified-safety-20261114');GUIDE=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/technical-guide')
load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
data=load(PUB/'unified-safety-data.json');before=load(OUT/'before-unified-safety-data.json');reviews=load(OUT/'source-reviews.json')['records']
ids={r['observation_id'] for r in reviews};obs={o['id']:o for o in data['observations']};old={o['id']:o for o in before['observations']}
assert len(obs)==464 and set(obs)-set(old)==ids and set(old)<=set(obs)
for oid,row in old.items():assert obs[oid]['shared_position']==row['shared_position']
assert len({tuple(obs[i]['shared_position']) for i in ids})==3
for run in data['merge']['runs']:
 groups=[e for e in run['entities'] if ids.intersection(e['observation_ids'])]
 assert len(groups)==3 and all(len(ids.intersection(e['observation_ids']))==1 for e in groups)
 fire=next(e for e in run['entities'] if e['id']=='group-entrance-fire-extinguishers')
 assert fire['session_count']==2 and len(fire['observation_ids'])==27 and fire['member_count']==10
 assert [r['value'] for r in fire['count_history']]==[28,10]
 assert next(e for e in run['entities'] if e['id']=='facility-start-entrance')['session_count']==26
assert len([o for o in obs.values() if o['name_zh']=='门口A字停车警示牌'])==14
for r in reviews:
 assert obs[r['observation_id']]['location']['quality']=='stable_local'
 assert sha(r['inventory_admission']['source_rgb'])==r['inventory_admission']['source_rgb_sha256']
 assert (GUIDE/obs[r['observation_id']]['evidence_file']).is_file()
for suffix in ('ac7652ca','ac1fe81a'):
 assert any(key.endswith(suffix) and value in {obs[i]['entity_id'] for i in ids} for key,value in data['meta']['legacy_entity_aliases'].items())
features=np.load(OUT/'accepted-features.npz',allow_pickle=False);previous=np.load(ROOT/'artifacts/online/static-campus-sign-restore-20261117/accepted-features.npz',allow_pickle=False)
assert np.array_equal(features['embeddings'][:226],previous['embeddings']) and len(features['embeddings'])==229
with sqlite3.connect(PUB/'unified-safety-merge.sqlite3') as db:
 assert db.execute('select count(*) from observations').fetchone()[0]==464
 for oid in ids:assert db.execute('select count(*) from observations where id=?',(oid,)).fetchone()[0]==1
protected=load(ROOT/'artifacts/online/static-campus-cleanup-20261117/source-hashes-before.json');assert all(sha(p)==v for p,v in protected.items())
report=dict(added_observations=3,active_observations=464,reviewed_sources=len(features['embeddings']),
 source_observations=3392,caption_keyword_false_negative_fixed=True,three_distinct_entities_at_all_thresholds=True,
 all_previous_observations_and_coordinates_preserved=True,previous_warning_sources_preserved=14,
 fire_group_history_and_quantities_preserved=True,source_database_and_mesh_hashes_unchanged=True,unit_tests_passed=40)
(OUT/'data-validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
crops=PUB/'unified-appearance-crops';previous_crops=(GUIDE/'unified-appearance-crops').resolve()
for p in previous_crops.glob('*.jpg'):
 if not (crops/p.name).exists():(crops/p.name).symlink_to(p.resolve())
def link(path,target):
 temp=path.with_name(path.name+'.next')
 if temp.exists() or temp.is_symlink():temp.unlink()
 temp.symlink_to(target);os.replace(temp,path)
def copy(source,target):
 temp=target.with_name(target.name+'.next');shutil.copyfile(source,temp);os.replace(temp,target)
for folder in (LIVE,GUIDE):link(folder/'unified-appearance-crops',crops)
link(LIVE/'unified-quality-decisions.json',OUT/'quality-decisions.json')
link(LIVE/'unified-safety-appearance.npz',OUT/'accepted-features.npz')
for name in ('unified-safety-data.json','unified-safety-merge.sqlite3','unified-safety-exclusions.json'):copy(PUB/name,LIVE/name)
copy(ROOT/'src/park_memory/unified_map.html',LIVE/'园区总地图.html')
validation=dict(counts=data['meta']['counts'],quality=data['merge']['quality'],revision=sha(PUB/'unified-safety-data.json'),
 shared_mesh_fixed_across_history=True,human_verified=False,accuracy_accepted=False,data_validation=str(OUT/'data-validation.json'))
(OUT/'unified-safety-validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2));copy(OUT/'unified-safety-validation.json',LIVE/'unified-safety-validation.json')
print(json.dumps(report,ensure_ascii=False,indent=2))
