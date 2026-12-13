"""Read current DAAAM/LT-Mem artifacts into a dataset-neutral observation schema.
Native IDs are observation-track IDs; source version and coordinate frame are explicit.
"""
from pathlib import Path
import json, hashlib
import numpy as np
from .core import uid, categorize


def read(path):
    return json.loads(Path(path).read_text())


def entity_registry(raw, previous, reviews):
    """One identity namespace, using existing links and explicit review groups only."""
    parent = {r['id']: r['id'] for r in raw}
    byobs = {uid('obs', r['id']): r['id'] for r in raw}

    def find(key):
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = find(parent[key])
        return parent[key]

    def join(keys):
        if keys:
            anchor = min(find(k) for k in keys)
            for key in keys:
                parent[find(key)] = anchor

    for entity in previous:
        join(entity['observation_ids'])
    seen = set()
    for review in reviews:
        keys = []
        for observation in review['observations']:
            oid = observation['id']
            if oid in seen:
                raise ValueError('Observation belongs to multiple review entities: '+oid)
            seen.add(oid)
            if oid not in byobs:
                raise ValueError('Review references unknown source observation: '+oid)
            keys.append(byobs[oid])
        join(keys)
    result = {r['id']: uid('entity', find(r['id'])) for r in raw}
    metadata = {}
    for review in reviews:
        eid = result[byobs[review['observations'][0]['id']]]
        if eid in metadata:
            raise ValueError('Existing candidate links conflict with distinct reviewed entities')
        metadata[eid] = {'entity_scope': review.get('entity_scope', 'individual'),
                         'identity_status': review['association_status'],
                         'review_reference': review['id']}
    return result, metadata


def load_daaam(root, policy):
    root=Path(root); memory=root/'entity-memory-20261112'
    versions=read(root/'pose-repair-20261111/current-versions.json')
    raw=read(memory/'all-source-observations.json'); quality={x['id']:x for x in read(memory/'observations.json')}
    previous=read(memory/'entities.json')['entities']; grouping={oid:e for e in previous for oid in e['observation_ids']}
    review_path=root/'safety-entities-20261114/safety-assets.json'
    reviews=read(review_path)['assets'] if review_path.exists() else []
    registry,entity_metadata=entity_registry(raw,previous,reviews)
    pairs=read(memory/'verified-pairs.json'); sessions=[]; object_regions={}; region_names={}
    for sid,v in sorted(versions.items()):
        timestamps=read(Path(v['dataset'])/'timestamps.json')
        view=read(root/'visual-review-20261111'/sid/'map-evidence.json')
        # Reject stale display data if versions changed.
        if str(Path(view['meta']['dataset']))!=str(Path(v['dataset'])):raise ValueError(f'stale map view: {sid}')
        object_regions.update({sid+':'+str(x['id']):x.get('region') for x in view['objects']})
        regions=[]
        for r in view['regions']:
            name=r.get('naming',{});regions.append({'id':r['id'],'name':name.get('candidate_name',r['name']),'center':r['center'],'description':name.get('overview',''),'status':'candidate'})
            region_names[sid+':'+r['id']]=regions[-1]
        stride=max(1,len(view['camera'])//300)
        sessions.append({'id':sid,**v,'coordinate_frame':'map:'+sid,'first':float(timestamps[0]),'last':float(timestamps[-1]),'frames':len(timestamps),'camera':view['camera'][::stride],'regions':regions,'global_alignment':'unresolved'})
    bysid={s['id']:s for s in sessions};observations=[];excluded=[]
    for source in raw:
        cat,why=categorize(source['description'],policy)
        # Category is a label, never an admission gate. Applications select later.
        if cat == 'unselected':cat='unclassified'
        q=quality.get(source['id'],{});sid=source['session_id'];samples=[{'frame':int(f),'time':float(t)} for f,t in zip(source['frame_ids'],source['observation_timestamps'])]
        if len(source['frame_ids'])!=len(source['observation_timestamps']):raise ValueError('unaligned frame/time sequence')
        old=grouping.get(source['id'])
        # Source anchors and reviewed links define the sole entity namespace.
        entity_id=registry[source['id']]
        representative=q.get('frame_index',samples[len(samples)//2]['frame'] if samples else None);sample_lookup={s['frame']:s['time'] for s in samples}
        if representative not in sample_lookup:representative=samples[len(samples)//2]['frame'] if samples else None
        position=source['position_m'] if source['position_supported'] and np.isfinite(source['position_m']).all() else None
        r={'id':uid('obs',source['id']),'source_id':source['id'],'native_object_id':source['node_id'],'entity_id':entity_id,'session_id':sid,
           'category':cat,'classification_reason':why,'selection_reason':'all_source_records','description':source['description'],'position':position,'dimensions':source['dimensions_m'],
           'coordinate_frame':'map:'+sid,'position_scope':'whole_session_fused_object_centroid; not per-frame trajectory','first':samples[0]['time'] if samples else None,'last':samples[-1]['time'] if samples else None,'samples':samples,
           'representative_frame':representative,'representative_time':sample_lookup.get(representative),
           'rgb_path':str(Path(bysid[sid]['dataset'])/'rgb'/f'{representative:06d}.png') if representative is not None else None,'crop_path':q.get('crop_path') if samples else None,
           'evidence_status':'recorded_frames' if samples else 'missing_frames_and_time',
           **entity_metadata.get(entity_id,{'entity_scope':'individual','identity_status':'candidate'}),
           'region_id':object_regions.get(source['id']),'region_name':region_names.get(sid+':'+str(object_regions.get(source['id'])),{}).get('name','未归属区域'),'quality':.8 if q else .3,'depth_evidence':bool(q) and position is not None,'identity_confirmed':False,'semantic_confirmed':False,
           'safety_relevant':cat in policy['safety_observation_categories'],'legacy_entity_id':old['entity_id'] if old else None,'legacy_native_ltmem_track':old.get('native_track_id') if old else None,
           'source_graph':source['source_graph'],'map_version':bysid[sid]['map_root']}
        observations.append(r)
    provenance={'raw_observation_fragments':len(raw),'selected_fragments':len(observations),'excluded':excluded,
                'source_memory':str(memory/'memory.sqlite3'),'source_snapshot_sha256':hashlib.sha256((memory/'all-source-observations.json').read_bytes()).hexdigest(),
                'import_scope':'all_source_records_v2','missing_frames_and_time':sum(not r['samples'] for r in observations),
                'review_snapshot_sha256':hashlib.sha256(review_path.read_bytes()).hexdigest() if review_path.exists() else None,
                'ltmem':'Existing official-core replay imported with native track IDs; no new inference claimed',
                'identity_scope':'source native IDs + previously geometry-supported candidate associations, physical identities unconfirmed'}
    return sessions,observations,pairs,raw,provenance
