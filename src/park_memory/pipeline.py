from pathlib import Path
from collections import defaultdict,Counter
import json, numpy as np
from .adapters import load_daaam
from .core import uid,ChangeEvidence,classify_change,rank_memory
from .store import Store,dump
from .registration import audit_registration
from .association import duplicate_proposals
from .events import build_episodes,recurring_observations


def build(root,output,policy,input_path=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if input_path:
        bundle=json.loads(Path(input_path).read_text());sessions=bundle["sessions"];observations=bundle["observations"];pairs=bundle.get("pairs",[]);raw=bundle.get("raw",[]);provenance=bundle.get("provenance",{"adapter":"canonical_json"})
    else:
        sessions,observations,pairs,raw,provenance=load_daaam(root,policy)
    previous_manifest=output/'manifest.json'
    if previous_manifest.exists():
        previous=json.loads(previous_manifest.read_text())
        if previous['policy']!=policy or any(previous['source'].get(k)!=provenance.get(k) for k in ('source_snapshot_sha256','import_scope','review_snapshot_sha256')):
            raise ValueError('Source/policy differs from this snapshot; use a new output directory to preserve identity history')
    db=Store(output/'memory.sqlite3');existing={x[0]:x[1] for x in db.db.execute('SELECT source_id,entity_id FROM aliases')}
    for r in observations:
        if r['source_id'] in existing:r['entity_id']=existing[r['source_id']]
    print('Imported',len(observations),'from',len(raw),flush=True)
    entities=defaultdict(list)
    for r in observations:entities[r['entity_id']].append(r)
    for s in sessions:db.upsert('sessions','id,payload',(s['id'],dump(s)))
    entity_rows=[]
    for eid,rows in entities.items():
        rows.sort(key=lambda r:(r['first'] is None,r['first'] or 0,r['id']));category=Counter(r['category'] for r in rows).most_common(1)[0][0]
        e={'id':eid,'category':category,'status':'candidate','identity_confirmed':False,'first':rows[0]['first'],'last':max((r['last'] for r in rows if r['last'] is not None),default=None),
           'entity_scope':rows[0].get('entity_scope','individual'),'identity_status':rows[0].get('identity_status','candidate'),
           'observation_ids':[r['id'] for r in rows],'sessions':sorted({r['session_id'] for r in rows}),'latest_observation_id':max(rows,key=lambda r:r['last'] if r['last'] is not None else float('-inf'))['id'],
           'category_consistent':len({r['category'] for r in rows})==1,'within_session_dedup':'native_tracks_only; duplicate proposals separately reviewed',
           'legacy_ids':sorted({r['legacy_entity_id'] for r in rows if r['legacy_entity_id']})}
        entity_rows.append(e);db.upsert('entities','id,category,status,payload',(eid,category,e['status'],dump(e)))
    for r in observations:
        db.upsert('observations','id,entity_id,session_id,first,last,payload',(r['id'],r['entity_id'],r['session_id'],r['first'],r['last'],dump(r)))
        db.upsert('aliases','source_id,entity_id,basis',(r['source_id'],r['entity_id'],'native source anchor; candidate cross-session alias'))
    duplicates=duplicate_proposals(observations)
    for p in duplicates:db.upsert('associations','id,source_id,target_id,status,payload',(p['id'],p['source_id'],p['target_id'],p['status'],dump(p)))
    source_to_obs={r['source_id']:r for r in observations};edges={frozenset((p.get('source_id'),p.get('target_id'))):p for p in pairs if p.get('geometry_verified')}
    for p in pairs:
        if p.get('source_id') in source_to_obs and p.get('target_id') in source_to_obs:
            db.upsert('associations','id,source_id,target_id,status,payload',(p['id'],source_to_obs[p['source_id']]['id'],source_to_obs[p['target_id']]['id'],p['status'],dump(p)))
    changes=[]
    for eid,rows in entities.items():
        rows=sorted((r for r in rows if r['first'] is not None),key=lambda r:(r['first'],r['id']))
        for i,r in enumerate(rows):
            prev=rows[i-1] if i else None;status='first_observed';reason='first archived observation, not physical appearance';detail={}
            if prev:
                edge=edges.get(frozenset((prev['source_id'],r['source_id'])));evidence=ChangeEvidence()
                if edge:
                    anchors=[a for a in edge['anchors'] if a.get('accepted')]
                    T=np.array(anchors[0]['T_target_source_local'])
                    if edge['source_id']!=prev['source_id']:T=np.linalg.inv(T)
                    predicted=T[:3,:3]@np.array(prev['position'])+T[:3,3];distance=float(np.linalg.norm(predicted-r['position']))
                    uncertainty=max(a['heldout_median_m'] for a in anchors)+float(edge.get('anchor_disagreement_m') or 0)
                    detail={'association_id':edge['id'],'distance_m':distance,'uncertainty_proxy_m':uncertainty,'uncertainty_calibrated':False,
                            'previous_position_in_current_local_frame':predicted.tolist(),'coordinate_scope':'object-nearby local background only'}
                    evidence=ChangeEvidence(False,True,True,False,False,distance,uncertainty)
                status,reason=classify_change(evidence,policy['changes'])
            c={'id':uid('change',(prev['id'] if prev else '')+'>'+r['id']),'entity_id':eid,'start':prev['last'] if prev else r['first'],'end':r['first'],'status':status,'reason':reason,
                'source_observation_id':prev['id'] if prev else None,'target_observation_id':r['id'],'evidence':detail,'exact_change_time_known':False,'attribute_scope':'position only; appearance/function unverified'}
            # Overlapping observation windows do not establish temporal ordering.
            if c['start']>c['end']:c['start']=min(prev['first'],r['first']);c['status']='overlapping_observations_unresolved'
            changes.append(c);db.upsert('changes','id,entity_id,start,end,status,payload',(c['id'],eid,c['start'],c['end'],c['status'],dump(c)))
    registration=audit_registration([s['id'] for s in sessions],pairs,{r['id']:r for r in raw},policy['registration'])
    for r in registration:db.upsert('registration','id,payload',(r['id'],dump(r)))
    events=build_episodes(observations,policy['episodes'])
    # Curated reviewed visual segment remains an explicit example, not 26-session detector coverage.
    dynamics=(Path(root)/'dynamic-continuity-20261112/continuity.json') if root else output/'no_dynamic_import.json'
    if dynamics.exists():
        d=json.loads(dynamics.read_text());sid=d['recording'];s=next(s for s in sessions if s['id']==sid)
        times=json.loads((Path(s['dataset'])/'timestamps.json').read_text());selected=sorted(int(i) for i in d['selected'])
        ev={'id':uid('episode','reviewed-local-person-20260814'),'session_id':sid,'region_id':None,'type':'pedestrian_tracking','label':'入口行人二维接续片段',
            'start':times[selected[0]],'end':times[selected[-1]],'status':'candidate','severity':'not_assessed','entity_ids':[],
            'observation_ids':[],'atomic_observations':[{'frame':i,'time':times[i]} for i in selected],
            'coordinate_frame':'image:'+sid,'position':None,'description':f'逐帧检测接续{len(selected)}帧；身份与三维位置完整性仍待验收。',
            'evidence_kind':'person_detector_and_optical_flow','safety_claim':'none','rule':'imported_2d_person_experiment',
            'source':str(dynamics),'evidence_url':'动态跟踪直观演示.html','limitations':'known-seed 81-frame experiment, not full recording event recognition'}
        events.append(ev)
    ranked_events=sorted(events,key=lambda e:(e['type']=='pedestrian_tracking',e['type']=='fire_equipment_observation',e['end']),reverse=True)
    for i,e in enumerate(ranked_events):e['retention_tier']='hot' if i<policy['retention']['event_budget'] else 'cold'
    for e in events:
        db.upsert('events','id,session_id,start,end,type,status,payload',(e['id'],e['session_id'],e['start'],e['end'],e['type'],e['status'],dump(e)))
        for eid in e['entity_ids']:db.upsert('event_entities','event_id,entity_id,role',(e['id'],eid,'observed_subject_candidate'))
    retention=rank_memory(observations,policy['retention']['hot_observation_budget'])
    for oid,value in retention.items():db.upsert('retention','observation_id,tier,score,payload',(oid,value['tier'],value['score'],dump(value)))
    patterns=recurring_observations(events,sessions)
    manifest={'version':'2026-11-14','schema_version':2,'sessions':len(sessions),'selected_observations':len(observations),'entities':len(entity_rows),
        'cross_session_candidate_entities':sum(len(e['sessions'])>1 for e in entity_rows),'confirmed_entities':0,'within_session_duplicate_proposals':len(duplicates),
        'position_changes':dict(Counter(c['status'] for c in changes)),'episodes':len(events),'confirmed_safety_incidents':0,'event_types':dict(Counter(e['type'] for e in events)),
        'global_map_pairs_tested':len(registration),'global_map_pairs_accepted':sum(r['accepted'] for r in registration),'global_mesh_fused':False,
        'hot_events':sum(e['retention_tier']=='hot' for e in events),'cold_events':sum(e['retention_tier']=='cold' for e in events),
        'hot_observations':sum(r['tier']=='hot' for r in retention.values()),'cold_observations':sum(r['tier']=='cold' for r in retention.values()),
        'memory_selection':'all source records retained; category labels do not filter admission; application views select categories; hot references have a separate budget',
        'event_semantics':'caption-grounded observation episodes and one tracking example; risk rules need verified evidence inputs',
        'research_scope':'inspired by event hierarchy, selective memory and evidence contracts; not a reproduction of GESTO/V-JEPA/BetaMem training',
        'physical_scope':'unified multi-map atlas + object-local candidate links, not a geometrically aligned park mesh',
        'source':provenance,'policy':policy}
    for k,v in [('manifest',manifest),('patterns',patterns)]:db.upsert('metadata','key,payload',(k,dump(v)))
    db.close()
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2));(output/'registration.json').write_text(json.dumps(registration,indent=2));(output/'patterns.json').write_text(json.dumps(patterns,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in manifest.items() if k not in ['source','policy']},ensure_ascii=False,indent=2),flush=True)
    return manifest
