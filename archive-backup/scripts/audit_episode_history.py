"""Validate all archived episode sources and read-only history without running models."""
import hashlib
import json
from pathlib import Path
from park_memory.episode_history import EpisodeHistory

ROOT=Path(__file__).resolve().parents[1]
history=EpisodeHistory(ROOT/'artifacts/online')
catalog=history.catalog()
database=Path(catalog['database'])
before=hashlib.sha256(database.read_bytes()).hexdigest()
rows=[];prior=0
for row in catalog['sessions']:
    state=history.state(row['id'],row['duration_s'])
    assert state['counts']['observations']==row['observations']
    assert state['counts']['events']==row['events']
    assert state['prior_memory']['observations']==prior
    assert state['prior_memory']['sessions']==row['number']-1
    assert history.frame_resource(row['id'],state['frame_id']).is_file()
    ids={v['id'] for v in state['objects']}
    assert all(o['session_id']==row['id'] for oid,o in history.observations.items() if oid in ids)
    assert all(e['session_id']==row['id'] for e in state['events'])
    assert history.state(row['id'],row['duration_s']/2,mode='available')['objects']==[]
    metadata,path=history.geometry(row['id'],0.)
    assert metadata['last_source_frame']==0
    assert path.is_file()
    rows.append(dict(session_id=row['id'],number=row['number'],counts=state['counts'],prior_observations=prior,
        native_first_map=str(path.relative_to(ROOT)),shared_camera_available=state['shared_camera'] is not None))
    prior+=row['observations']
    print('checked',row['number'],row['id'],flush=True)
first=catalog['sessions'][0]
for fraction in [.5,1.]:
    meta,path=history.geometry(first['id'],first['duration_s']*fraction)
    assert meta['through_time_s']<=first['duration_s']*fraction+1e-6
assert hashlib.sha256(database.read_bytes()).hexdigest()==before
out=ROOT/'artifacts/map-review/episode-source-audit.json'
out.write_text(json.dumps(dict(sessions=rows,total_observations=prior,total_events=sum(r['events'] for r in catalog['sessions']),
    database_sha256=before,database_unchanged=True,models_run=False,
    geometry_note='RGB-D cumulative display reconstruction with frozen native poses; no original SLAM intermediate snapshots.'),ensure_ascii=False,indent=2))
print('passed',len(rows),'recordings',out,flush=True)
