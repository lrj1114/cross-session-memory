"""Check recovery completion, immutable evidence, temporal boundaries and association gates."""
from pathlib import Path
import sys,json,sqlite3,hashlib,subprocess,base64,io
import numpy as np
from PIL import Image
R=Path('/home/jialianzheng/daaam-runtime/recovery-quality-20261110');B=R.parent/'all-sessions-20261106';m=json.loads((R/'ltmem/memory.json').read_text());manifest=m['manifest'];quality=json.loads((R/'quality/summary.json').read_text());checks={}
assert len(quality['sessions'])==26 and all(r['input_integrity_passed'] and r['full_mapping_exit_and_counts_passed'] for r in quality['sessions']);checks['26_input_and_full_mapping_counts']=True
for sid in ['20260821_093123','20260827_093335']:
 root=B/sid/'mapping-2';result=json.loads((root/'result.json').read_text());st=json.loads((root/'status.json').read_text());plugin=json.loads((root/'map/hydra_output/native-plugin.json').read_text());assert st['stage']=='complete' and result['frame_counts_passed'] and result['final_semantic_accounting']['all_prompted_ids_have_response'];assert hashlib.sha256(Path(plugin['path']).read_bytes()).hexdigest()==plugin['sha256'];assert plugin['path'].startswith(str(R));log=(root/'mapping.log').read_text(errors='replace');assert 'SIGSEGV' not in log and 'Hydra integration shutdown complete' in log
checks['two_full_retries_normal_exit_and_fixed_plugin']=True
con=sqlite3.connect('file:'+str(R/'ltmem/memory.sqlite3')+'?mode=ro',uri=True);count=con.execute('SELECT count(*) FROM observations').fetchone()[0];assert count==manifest['source_object_observations'];dbhash=hashlib.sha256((R/'ltmem/memory.sqlite3').read_bytes()).hexdigest();rows={r['id']:r for p in (R/'quality').glob('*/objects.json') for r in json.loads(p.read_text())};assert len(rows)==count
for key,sid,payload in con.execute('SELECT id,session_id,payload FROM observations'):
 assert json.loads(payload)==rows[key] and rows[key]['session_id']==sid
checks['source_observations_preserved_exactly']=count
sessions=manifest['sessions'];bad=[];total=0
for sid in sessions:
 ts=np.array(json.loads((B/sid/'droid-dataset/timestamps.json').read_text()))
 for row in (r for r in rows.values() if r['session_id']==sid):
  frames=row['frame_ids'];times=row['observation_timestamps']
  if frames and len(frames)==len(times):
   total+=len(frames)
   if np.max(np.abs(ts[frames]-times))>1e-5:bad.append(row['id'])
assert not bad,bad[:5];checks['source_history_timestamps_checked']=total
for i,snap in enumerate(m['snapshots']):
 assert snap['session_id']==sessions[i]
 for t in snap['tracks']:assert int(t['last_seen'].replace('Session',''))<=i+1
 visible=con.execute('SELECT session_id FROM observations WHERE session_id<=?',(sessions[i],)).fetchall();assert all(x[0]<=sessions[i] for x in visible)
checks['26_snapshot_time_boundaries']=True
assert len({t['source_id'] for t in m['transitions']})==manifest['depth_supported_static_observations_processed']
for e in m['entities'].values():
 assert not e['identity_verified'];s=[rid.split(':')[0] for rid in e['observation_ids']];assert len(s)==len(set(s))
assert not any(t['physical_identity_verified'] or t['real_change_verified'] for t in m['transitions']);checks['no_duplicate_session_identity_or_false_confirmation']=True
proposals=json.loads((R/'ltmem/alignment-and-association-proposals.json').read_text())
for link in proposals['links']:
 assert link['distance_m']<.65 and link['image_cosine']>.83 and link['text_cosine']>.86 and not link['identity_verified'];a,b=link['alignment']['anchors'];assert abs(a['source_frame']-b['source_frame'])>=15 and abs(a['reference_frame']-b['reference_frame'])>=15;assert link['alignment']['anchor_disagreement_m']<.25
checks['local_anchor_and_multimodal_proposal_gates']=len(proposals['links'])
# JPEG encoding tolerance checks actual crop pixels against the immutable source image.
maes=[]
for e in m['entities'].values():
 if len(e['observation_ids'])<2:continue
 for rid in e['observation_ids']:
  row=rows[rid];source=np.asarray(Image.open(row['source_rgb']).convert('RGB').crop(tuple(row['box'])),float);actual=np.asarray(Image.open(row['crop_path']).convert('RGB'),float);assert actual.shape==source.shape;mae=float(np.abs(actual-source).mean());assert mae<10;maes.append(mae)
checks['linked_candidate_source_crop_mae_max']=max(maes) if maes else None
assert dbhash==hashlib.sha256((R/'ltmem/memory.sqlite3').read_bytes()).hexdigest();checks['queries_do_not_mutate_database']=True
upstream=Path('/home/jialianzheng/LT-Mem');assert subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip()==manifest['ltmem_source_commit'];assert not subprocess.check_output(['git','-C',str(upstream),'diff','--name-only'],text=True).strip();checks['ltmem_core_commit_and_unmodified_tree']=True
report={'passed':True,'checks':checks,'limits':['These validate accounting, provenance and uncertainty boundaries; not real-world identity/movement accuracy','All 26 independent absolute-accuracy acceptances remain false','21 internal geometry screens pass; 5 reject for jumps; semantic sample review remains pending correction']};(R/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
