"""Conservative bridge from the existing offline archive into versioned L0–L3.

Copy first: the original experiment snapshot and all candidate identities survive.
"""
import hashlib
import json
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from .layers import MemoryLayers


def map_id(frame, version):
    return 'map-version:'+hashlib.sha256((frame+'\0'+version).encode()).hexdigest()[:24]


def import_layers(source, output, shared_mesh=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output:
        raise ValueError('use a new snapshot, not the historical database')
    if output.exists():
        raise ValueError('output exists; choose a fresh snapshot')
    output.parent.mkdir(parents=True, exist_ok=True)
    old = sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)
    new = sqlite3.connect(output)
    old.backup(new)
    new.close()
    memory = MemoryLayers(output)
    try:
        observations = [json.loads(r[0]) for r in old.execute('SELECT payload FROM observations ORDER BY last,id')]
        sessions = {json.loads(r[0])['id']:json.loads(r[0]) for r in old.execute('SELECT payload FROM sessions')}
        maps = {}
        for obs in observations:
            frame, version = obs['coordinate_frame'],obs['map_version']
            mid = map_id(frame, version)
            maps[mid] = {'id':mid,'kind':'map','subject':obs['session_id'],
                         'available':sessions[obs['session_id']]['last'],
                         'coordinate_frame':frame,'version':version,
                         'artifact':version,'status':'source_reconstruction_unvalidated',
                         'metric_accuracy_verified':False,'scope':'whole_session_offline'}
        for m in maps.values():
            memory.append(m)
        missing_images = 0
        for obs in observations:
            sid = 'source:'+obs['id']
            available = sessions[obs['session_id']]['last']
            # Fused position and caption are outputs of the whole recording.
            # Do not make this evidence appear online at its representative frame.
            exists = bool(obs.get('rgb_path') and Path(obs['rgb_path']).is_file())
            missing_images += not exists
            memory.append({'id':sid,'kind':'source','subject':obs['session_id'],
                           'capture_start':obs['first'],'capture_end':obs['last'],
                           'available':available,'locator':str(source)+'#observations/'+obs['id'],
                           'rgb_path':obs.get('rgb_path'),'rgb_available':exists,
                           'representative_time':obs.get('representative_time'),
                           'provenance':'offline_caption_and_whole_session_fused_object',
                           'observation_id':obs['id']})
            entity = obs['entity_id']
            prior = memory.records('state',entity)
            memory.append({'id':'state:'+obs['id'],'kind':'state','subject':entity,
                           'field':'object_observation','value':{
                               'category':obs['category'],'description':obs['description'],
                               'position':obs['position'],
                               'position_scope':obs.get('position_scope','whole_session_fused_centroid')},
                           'valid_interval':[obs['first'],obs['last']],
                           'available':available,'observation_time':obs.get('representative_time'),
                           'source_ids':[sid],'previous_id':prior[-1]['id'] if prior else None,
                           'status':'candidate','identity_confirmed':False,
                           'confidence':None,'confidence_calibrated':False,
                           'spatial':{'map_id':map_id(obs['coordinate_frame'],obs['map_version']),
                                      'coordinate_frame':obs['coordinate_frame'],
                                      'uncertainty':None,'uncertainty_calibrated':False},
                           'validity_scope':'observed samples only; gaps are unknown'})
        for row in old.execute('SELECT payload FROM events ORDER BY end,id'):
            event = json.loads(row[0])
            sources = ['source:'+i for i in event.get('observation_ids',[])]
            if not sources:
                if not event.get('source'):
                    raise ValueError('event without evidence locator: '+event['id'])
                sid = 'source:'+event['id']
                memory.append({'id':sid,'kind':'source','subject':event['session_id'],
                               'capture_start':event['start'],'capture_end':event['end'],
                               'available':sessions[event['session_id']]['last'],
                               'locator':event['source'],'provenance':event['evidence_kind']})
                sources = [sid]
            is_change = event.get('rule') == 'multi_attribute_evidence_v1'
            memory.append({'id':'episode:'+event['id'],'kind':'episode','subject':event['session_id'],
                           'available':sessions[event['session_id']]['last'],
                           'valid_interval':[event['start'],event['end']],
                           'episode_kind':'change' if is_change else 'presence','label':event['label'],
                           'participants':event.get('entity_ids',[]),'source_ids':sources,
                           'status':'candidate','actions':[],'outcome':None,
                           'safety_confirmed':False,'legacy_event_id':event['id'],
                           'transition':{k:event.get(k) for k in ('type','status','before','after','reason','evidence')} if is_change else None})
        if shared_mesh:
            mesh = Path(shared_mesh).resolve()
            if not mesh.is_file():
                raise FileNotFoundError(mesh)
            memory.append({'id':'shared-tsdf:20261113:road-core','kind':'map','subject':'park:shared',
                           'available':mesh.stat().st_mtime,'coordinate_frame':'shared-road-core-20261113',
                           'version':'road-core-joint-20261113','artifact':str(mesh),
                           'status':'fused_candidate_validation_failed','sessions':list(sessions),
                           'metric_accuracy_verified':False,
                           'entity_coordinates_migrated':False})
        report = {'database':str(output),'source_database':str(source),
                  'imported_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  'observation_episodes':sum(json.loads(p)['episode_kind']=='presence' for p, in memory.db.execute("SELECT payload FROM memory_records WHERE kind='episode'")),
                  'change_episodes':sum(json.loads(p)['episode_kind']=='change' for p, in memory.db.execute("SELECT payload FROM memory_records WHERE kind='episode'")),
                  'counts':{k:len(memory.records(k)) for k in ('map','source','state','episode')},
                  'missing_representative_images':missing_images,
                  'foreign_key_errors':memory.db.execute('PRAGMA foreign_key_check').fetchall(),
                  'mode':'offline_import; no new perception or identity confirmation',
                  'limitations':['No causal online working memory yet',
                                 'Whole-session entity coordinates remain in original map versions',
                                 'No verified action/outcome or safety incident from this import',
                                 'No automatic identity merge, movement or disappearance confirmation']}
        # A reproducible L0 replay example from the final session completion.
        last = max(sessions.values(),key=lambda s:s['last'])
        report['working_example'] = memory.working_window(last['id'],last['last'],seconds=30,limit=16)
        output.with_suffix('.layers.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        return report
    finally:
        memory.close()
        old.close()
