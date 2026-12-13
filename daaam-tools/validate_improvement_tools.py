"""Functional invariants over actual versioned indices; not a quality benchmark."""
import json,sys
from pathlib import Path
import numpy as np
from temporal_scene_query import TemporalSceneQuery
from temporal_tool_agent import TemporalToolAgent
R=Path('/home/jialianzheng/daaam-runtime/improvements-20261102');q=TemporalSceneQuery(R/'multimodal-index');agent=TemporalToolAgent(q);allowed=[s['session_id'] for s in q.sessions];checks={}
f=np.load(R/'multimodal-index/features.npz');checks['index_id_alignment']=f['ids'].tolist()==[r['id'] for r in q.rows];checks['combined_vectors_finite_unit_norm']=bool(np.isfinite(f['combined']).all() and np.allclose(np.linalg.norm(f['combined'],axis=1),1,atol=1e-4));checks['encoder_on_requested_gpu']=str(q.sentence_handler.sentence_embedding_model.device)=='cuda:2'
for name,args in [('get_camera_trajectory',dict(session_id=allowed[-1],start_relative_s=1789355537,end_relative_s=1789355540,max_samples=10)),('objects_in_radius',dict(session_id=allowed[-1],position_m=[0,0,0],radius_m=-1)),('get_object',dict(object_id='20260101:O(1)')),('get_camera_trajectory',dict(session_id=allowed[-1],start_relative_s=0,end_relative_s=1,max_samples=10000))]:
 rejected=False
 try:agent.execute(name,args,allowed)
 except Exception:rejected=True
 checks[name+'_'+str(len(checks))+'_invalid_args_rejected']=rejected
p=agent.execute('get_camera_trajectory',dict(session_id=allowed[-1],start_relative_s=10,end_relative_s=12,max_samples=10),allowed);checks['relative_absolute_time_adapter']=bool(p['samples']) and all(abs(x['unix_s']-q.sessions[-1]['start_unix_s']-x['relative_s'])<1e-5 for x in p['samples'])
checks['unknown_subject_not_supported']=not agent.subject_supported('purple unicorn','A white line on the road.');checks['synonym_supported']=agent.subject_supported('pillar','A gray cylindrical column.');checks['required_glass_attribute_checked']=not agent.subject_supported('glass door','A dark wooden door.')
e=json.loads((R/'identity/entity-index.json').read_text());checks['entity_unique_sessions']=all(len({i.split(':')[0] for i in v['observation_ids']})==len(v['observation_ids']) for v in e['entities'].values());checks['entity_proposals_not_marked_verified']=all(not l['human_verified'] for v in e['entities'].values() for l in v['links']);key=next(iter(e['observation_to_entity']));history=agent.execute('get_entity_history',dict(object_id=key),allowed);checks['history_returns_separate_dated_observations']=len(history['observations'])>=2 and 'provisional' in history['status']
http=json.loads((R/'http-agent-validation.json').read_text());checks['four_http_control_cases']=all(x['passed'] for x in http)
report=dict(passed=all(checks.values()),checks=checks,limits=['Functional validation, not ground-truth QA/identity/retrieval accuracy']);(R/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));assert report['passed']
