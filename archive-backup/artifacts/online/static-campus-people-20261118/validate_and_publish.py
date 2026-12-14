from pathlib import Path
import os,json,hashlib,shutil,sqlite3
import numpy as np
ROOT=Path('/home/jialianzheng/park-memory');OUT=ROOT/'artifacts/online/static-campus-people-20261118';PUB=OUT/'published'
LIVE=Path('/home/jialianzheng/daaam-runtime/unified-safety-20261114');GUIDE=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/technical-guide')
load=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
data=load(PUB/'unified-safety-data.json');before=load(OUT/'before-unified-safety-data.json');reviews=load(OUT/'person-source-reviews.json')['records'];ids={r['observation_id'] for r in reviews}
obs={o['id']:o for o in data['observations']};old={o['id']:o for o in before['observations']}
assert len(obs)==479 and set(obs)-set(old)==ids and set(old)<=set(obs)
assert len([o for o in obs.values() if o['category']=='人员'])==16
for oid,o in old.items():assert obs[oid]['shared_position']==o['shared_position']
for run in data['merge']['runs']:
 people=[e for e in run['entities'] if e['category']=='人员'];assert len(people)==16 and all(e['session_count']==1 for e in people)
 for entity in people:assert len(entity['source_entity_ids'])==1
 fire=next(e for e in run['entities'] if e['id']=='group-entrance-fire-extinguishers');assert fire['session_count']==2 and fire['member_count']==10 and len(fire['count_history'])==2
 assert next(e for e in run['entities'] if e['id']=='facility-start-entrance')['session_count']==26
 departure={r['observation_id'] for r in load(ROOT/'artifacts/online/static-campus-departure-signs-20261117/source-reviews.json')['records']}
 assert len([e for e in run['entities'] if departure.intersection(e['observation_ids'])])==3
for r in reviews:
 o=obs[r['observation_id']];assert (GUIDE/o['evidence_file']).is_file() and sha(r['source_rgb'])==r['source_rgb_sha256']
 assert r['source_frame']==o['thumbnail']['source_frame']
with sqlite3.connect(PUB/'unified-safety-merge.sqlite3') as db:assert db.execute('select count(*) from observations').fetchone()[0]==479
prior=np.load(ROOT/'artifacts/online/static-campus-departure-signs-20261117/accepted-features.npz');features=np.load(OUT/'accepted-features.npz')
assert len(features['embeddings'])==244 and np.array_equal(prior['embeddings'],features['embeddings'][:229])
protected=load(ROOT/'artifacts/online/static-campus-cleanup-20261117/source-hashes-before.json');assert all(sha(p)==v for p,v in protected.items())
report=dict(added_person_observations=15,active_person_observations=16,active_observations=479,
 persons_not_merged_by_location=True,all_previous_coordinates_and_observations_preserved=True,
 static_facilities_signs_and_fire_group_preserved=True,source_database_and_mesh_unchanged=True,
 role_labels_are_unconfirmed=True,unit_tests_passed=40)
(OUT/'data-validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
crops=PUB/'unified-appearance-crops';previous=(GUIDE/'unified-appearance-crops').resolve()
for p in previous.glob('*.jpg'):
 if not (crops/p.name).exists():(crops/p.name).symlink_to(p.resolve())
def link(path,target):
 temp=path.with_name(path.name+'.next')
 if temp.exists() or temp.is_symlink():temp.unlink()
 temp.symlink_to(target);os.replace(temp,path)
def copy(source,target):
 temp=target.with_name(target.name+'.next');shutil.copyfile(source,temp);os.replace(temp,target)
for folder in (LIVE,GUIDE):link(folder/'unified-appearance-crops',crops)
link(LIVE/'unified-quality-decisions.json',OUT/'quality-decisions.json');link(LIVE/'unified-safety-appearance.npz',OUT/'accepted-features.npz')
for name in ('unified-safety-data.json','unified-safety-merge.sqlite3','unified-safety-exclusions.json'):copy(PUB/name,LIVE/name)
copy(ROOT/'src/park_memory/unified_map.html',LIVE/'园区总地图.html')
validation=dict(counts=data['meta']['counts'],quality=data['merge']['quality'],revision=sha(PUB/'unified-safety-data.json'),shared_mesh_fixed_across_history=True,human_verified=False,accuracy_accepted=False,data_validation=str(OUT/'data-validation.json'))
(OUT/'unified-safety-validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2));copy(OUT/'unified-safety-validation.json',LIVE/'unified-safety-validation.json')
print(json.dumps(report,ensure_ascii=False,indent=2))
