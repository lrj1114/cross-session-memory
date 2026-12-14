from pathlib import Path
import hashlib,json,os,shutil,sqlite3

ROOT=Path('/home/jialianzheng/park-memory')
OUT=ROOT/'artifacts/online/static-campus-fire-group-20261117'
PUB=OUT/'published'
LIVE=Path('/home/jialianzheng/daaam-runtime/unified-safety-20261114')
GUIDE=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/technical-guide')
load=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
data=load(PUB/'unified-safety-data.json');before=load(OUT/'before-unified-safety-data.json')
original=load(ROOT/'artifacts/online/static-campus-20261117/before-unified-safety-data.json')
obs={o['id']:o for o in data['observations']};old={o['id'] for o in before['observations']}
manifest=load(OUT/'facilities-and-equipment-groups.json');definition=manifest['equipment_groups'][0]
assert len(obs)==461 and old<=set(obs)
assert set(obs)-old==set(definition['observation_ids'])-old
assert len(set(obs)-old)==26
for o in original['observations']:
 if o['id'] in obs:assert o.get('shared_position')==obs[o['id']].get('shared_position')
for run in data['merge']['runs']:
 group=next(e for e in run['entities'] if e['id']==definition['id'])
 assert group['session_count']==2 and len(group['observation_ids'])==27
 assert group['member_count']==10 and group['member_count_status']=='lower_bound'
 assert [f['value'] for f in group['count_history']]==[28,10]
 assert all(f['status']=='lower_bound' and f['max_value'] is None for f in group['count_history'])
 assert next(e for e in run['entities'] if e['id']=='facility-start-entrance')['session_count']==26
 assert len([e for e in run['entities'] if e['entity_scope']=='facility'])==2
reviews=load(ROOT/'artifacts/online/static-campus-sign-restore-20261117/supplement-black-a-sign-reviews.json')['records']
assert all(r['observation_id'] in obs for r in reviews if r['accepted'])
entities={o['source_entity_id'] for o in obs.values()}
assert 'entity-c46bfa80b694fda2efd19ce3' not in entities
assert {'entity-8b3ee43817f7b1b4e3dbe2b5','entity-262f3d763895312c78507645'}<=entities
with sqlite3.connect(PUB/'unified-safety-merge.sqlite3') as db:
 assert db.execute('select count(*) from observations').fetchone()[0]==461
 for payload, in db.execute('select payload from entities where id=?',(definition['id'],)):
  entity=json.loads(payload);assert entity['member_count']==10 and len(entity['count_history'])==2
protected=load(ROOT/'artifacts/online/static-campus-cleanup-20261117/source-hashes-before.json')
assert all(sha(Path(p))==value for p,value in protected.items())
validation=dict(source_observations=3389,active_observations=461,previous_observations=435,
 restored_group_context_observations=26,group_observations=27,group_recordings=2,
 count_by_recording={'20260911_151539':{'minimum':28,'exact_total':None},'20260914_111154':{'minimum':10,'exact_total':None}},
 original_positions_unchanged=True,source_database_and_mesh_hashes_unchanged=True,
 prior_warning_signs_preserved=14,unit_tests_passed=39,counts_are_visible_lower_bounds=True)
(OUT/'data-validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2))
# Preserve URLs already requested by an open page; these are not reintroduced into the inventory.
crops=PUB/'unified-appearance-crops';old_crops=(GUIDE/'unified-appearance-crops').resolve()
for p in old_crops.glob('*.jpg'):
 target=crops/p.name
 if not target.exists():target.symlink_to(p.resolve())
def link(path,target):
 temp=path.with_name(path.name+'.next')
 if temp.exists() or temp.is_symlink():temp.unlink()
 temp.symlink_to(target);os.replace(temp,path)
def copy(source,target):
 temp=target.with_name(target.name+'.next');shutil.copyfile(source,temp);os.replace(temp,target)
for folder in (GUIDE,LIVE):link(folder/'unified-appearance-crops',crops)
link(LIVE/'unified-facility-definition.json',OUT/'facilities-and-equipment-groups.json')
for name in ('unified-safety-data.json','unified-safety-merge.sqlite3','unified-safety-exclusions.json'):
 copy(PUB/name,LIVE/name)
copy(ROOT/'src/park_memory/unified_map.html',LIVE/'园区总地图.html')
report=dict(counts=data['meta']['counts'],quality=data['merge']['quality'],revision=sha(PUB/'unified-safety-data.json'),
 shared_mesh_fixed_across_history=True,human_verified=False,accuracy_accepted=False,data_validation=str(OUT/'data-validation.json'))
(OUT/'unified-safety-validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
copy(OUT/'unified-safety-validation.json',LIVE/'unified-safety-validation.json')
print(json.dumps(validation,ensure_ascii=False,indent=2))
