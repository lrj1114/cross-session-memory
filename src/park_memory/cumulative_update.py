"""Replay saved native observations into the existing 25-session memory.

This tests memory updates using frozen offline geometry. It does not measure
causal localization, invoke perception, or overwrite either source database.
"""
from collections import Counter, defaultdict
from contextlib import closing
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import numpy as np

from .live_bridge import intrinsics_matrix, unproject, transform_points
from .online import OnlineMemory
from .raw_stream import atomic_json
from .shared_coordinates import match_frames


def ro(path):
    return sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro', uri=True)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()


def audit_baseline(database, sessions, query_session, query_start):
    """Reject a baseline already containing held-out observations or sessions."""
    with closing(ro(database)) as db:
        actual={r[0] for r in db.execute('SELECT session_id FROM online_sessions')}
        if actual!=set(sessions) or query_session in actual:
            raise ValueError('baseline must contain exactly the requested historical sessions')
        if db.execute('SELECT COUNT(*) FROM online_observations WHERE session_id NOT IN ('+','.join('?' for _ in sessions)+')',list(sessions)).fetchone()[0]:
            raise ValueError('held-out/unknown observation in baseline')
        latest=db.execute('SELECT MAX(timestamp) FROM online_observations').fetchone()[0]
        if latest is not None and latest>=query_start:
            raise ValueError('baseline observations extend into held-out time')
        frame=dict(db.execute('SELECT key,value FROM online_meta'))['coordinate_frame']
        counts={name:db.execute('SELECT COUNT(*) FROM '+table).fetchone()[0]
            for name,table in [('sessions','online_sessions'),('entities','online_entities'),('observations','online_observations'),('map_cells','online_map_cells')]}
    return dict(sessions=sorted(actual),counts=counts,coordinate_frame=frame,last_observed_at=latest,held_out_observations=0)


def build(folder, native_run, runtime, output):
    folder,native_run,runtime,output=map(lambda p:Path(p).resolve(),[folder,native_run,runtime,output])
    if (output/'after.sqlite3').exists():raise ValueError('use a new output folder; existing experiment is retained')
    output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((folder/'manifest.json').read_text());config=json.loads((folder/'raw-stream/config.json').read_text())
    query=manifest['session_id'];dataset=Path(config['query_dataset'])
    stamps=np.asarray(json.loads((dataset/'timestamps.json').read_text()),float)
    k=intrinsics_matrix(json.loads((dataset/'camera_info.json').read_text())['intrinsics'])
    baseline=folder/'baseline.sqlite3';source=native_run/'live.sqlite3';target=output/'after.sqlite3'
    before=audit_baseline(baseline,manifest['seed_sessions'],query,float(stamps[0]))
    source_session=query+'-'+native_run.name
    root=runtime/'unified-registration-road-core-20261113'
    pose_manifest=json.loads((root/'input-manifest.json').read_text())
    geometry_dataset=Path(pose_manifest['sessions'][query]['dataset'])
    geometry_times=np.asarray(json.loads((geometry_dataset/'timestamps.json').read_text()),float)
    pose_path=root/'joint'/(query+'-poses.txt');poses=np.loadtxt(pose_path).reshape(-1,4,4)
    frame_map=match_frames(stamps,geometry_times)
    if len(poses)!=len(geometry_times):raise ValueError('pose/timestamp mismatch')
    # Exact fingerprint used when the historical baseline was built.
    h=hashlib.sha256()
    for sid in sorted(manifest['seed_sessions']+[query]):h.update((sid+digest(root/'joint'/(sid+'-poses.txt'))).encode())
    if before['coordinate_frame']!='offline_pose_replay:'+h.hexdigest()[:16]:raise ValueError('baseline/pose coordinate version mismatch')
    source_hashes={str(p):digest(p) for p in [baseline,source]}
    notes=['复用第26期已保存的逐帧分割跟踪与DAM描述，按原观测和描述可用时间更新记忆；本次未重跑模型。',
        '前25期底库不含第26期观测；其冻结坐标来自原26期离线联合优化，几何曾使用第26期信息。本实验测试记忆增量，不能当作无未来信息的在线定位评测。',
        '自动复用与别名合并为规则结果，尚未逐实物独立确认；新增记录不代表首次出现。地图新增量为表面采样格子，不是完整TSDF扩张。']
    receipt=dict(status='running',baseline=before,source_run=str(native_run),source_session=source_session,
        query_session=query,output_database=str(target),processed_frames=0,total_frames=len(stamps),notes=notes)
    atomic_json(output/'report.json',receipt)
    with closing(ro(baseline)) as b,closing(sqlite3.connect(target)) as dest:b.backup(dest)
    with closing(ro(source)) as src,OnlineMemory(target,coordinate_frame=before['coordinate_frame']) as memory:
        revisions=[json.loads(r[0]) for r in src.execute('SELECT data FROM online_semantic_revisions ORDER BY available_at,revision_id')]
        revisions=[r for r in revisions if r['session_id']==source_session]
        frames=list(src.execute('SELECT frame_id,timestamp FROM online_frames WHERE session_id=? ORDER BY timestamp',(source_session,)))
        if len(frames)!=len(stamps):raise ValueError('native run is not a complete source recording')
        cursor=iter(src.execute('SELECT observation_id,frame_id,data FROM online_observations WHERE session_id=? ORDER BY timestamp,rowid',(source_session,)))
        pending=next(cursor,None);revision_index=0;source_to_replayed={};track_sources={};revision_outcomes=Counter();action_counts=Counter()
        started=time.perf_counter();seen=0;geometry_valid=0
        def apply_revision(r):
            ev=dict(r['evidence']);original=ev.get('source_observation_id');mapped=source_to_replayed.get(original)
            if not mapped:
                revision_outcomes['source_not_admitted']+=1;return
            ev.update(source_observation_id=mapped,original_run_observation_id=original,
                geometry_method='frozen_offline_pose_replay_25_to_26',geometry_future_information_used=True)
            result=memory.revise_semantics(source_session,r['track_id'],r['description'],r['category'],
                observed_at=r['observed_at'],available_at=r['available_at'],evidence=ev)
            revision_outcomes[result['status']]+=1
        with (output/'updates.ndjson').open('w') as log:
            for fid,timestamp in frames:
                fid=int(fid);t=float(timestamp)
                while revision_index<len(revisions) and revisions[revision_index]['available_at']<t-1e-6:
                    apply_revision(revisions[revision_index]);revision_index+=1
                # A pose for this exact sensor frame is required; no nearest-frame substitution.
                mapped=int(frame_map[fid]);pose=poses[mapped] if mapped>=0 else None
                geometry_valid+=pose is not None
                observations=[];originals=[]
                while pending is not None and int(pending[1])==fid:
                    oid,_,raw=pending;o=json.loads(raw);ev=dict(o.get('evidence',{}));camera=ev.get('camera_position')
                    position=transform_points([camera],pose)[0].tolist() if pose is not None and camera is not None else None
                    ev.update(original_run_observation_id=oid,original_run_entity_id=o['entity_id'],
                        geometry_method='frozen_offline_pose_replay_25_to_26',geometry_future_information_used=True)
                    observations.append({key:o.get(key) for key in ['track_id','category','description','dimensions','embedding','embedding_kind','attributes','entity_scope']})
                    observations[-1].update(position=position,evidence=ev)
                    originals.append((oid,str(o.get('track_id')),o['entity_id']))
                    track_sources[str(o.get('track_id'))]=o['entity_id'];seen+=1;pending=next(cursor,None)
                points=[]
                if pose is not None and fid%5==0:
                    depth=np.load(dataset/'depth'/f'{fid:06d}.npy',allow_pickle=False)
                    yy,xx=np.mgrid[12:depth.shape[0]:24,12:depth.shape[1]:24];z=depth[yy,xx];good=np.isfinite(z)&(z>.3)&(z<12)
                    points=transform_points(unproject(np.c_[xx[good],yy[good]],z[good],k),pose).tolist()
                packet=dict(session_id=source_session,frame_id=fid,timestamp=t,coordinate_frame=before['coordinate_frame'],
                    localization=dict(status='localized' if pose is not None else 'unlocalized',version=before['coordinate_frame'],method='frozen_offline_pose_replay',accuracy_accepted=False),
                    observations=observations,map_points=points)
                delta=memory.ingest(packet,mission='all')
                links={a['track_id']:a for a in delta['associations']}
                for oid,track,_ in originals:
                    if track in links:source_to_replayed[oid]=links[track]['observation_id']
                for key in ['created_entity_ids','reused_entity_ids','quarantined_entity_ids']:
                    action_counts[key]+=len(delta[key])
                while revision_index<len(revisions) and revisions[revision_index]['available_at']<=t+1e-6:
                    apply_revision(revisions[revision_index]);revision_index+=1
                log.write(json.dumps(dict(frame_id=fid,timestamp=t,associations=delta['associations'],map_cells_updated=delta['map_cells_updated']),ensure_ascii=False)+'\n')
                if fid%200==0:
                    receipt.update(processed_frames=fid+1,source_observations=seen,elapsed_s=round(time.perf_counter()-started,3))
                    atomic_json(output/'report.json',receipt);print('updated',fid+1,'/',len(frames),'observations',seen,flush=True)
        if pending is not None:raise ValueError('observations outside native frame sequence')
        while revision_index<len(revisions):apply_revision(revisions[revision_index]);revision_index+=1
        receipt.update(processed_frames=len(frames), source_observations=seen,
            semantic_revision_outcomes=dict(revision_outcomes), action_counts=dict(action_counts),
            elapsed_s=round(time.perf_counter()-started,3), geometry_frames=geometry_valid,
            source_hashes=source_hashes)
        atomic_json(output/'report.json',receipt)
    return finalize(folder,native_run,runtime,output)


def finalize(folder,native_run,runtime,output):
    """Regenerate a report from committed writes; never replay accepted frames twice."""
    folder,native_run,runtime,output=map(lambda p:Path(p).resolve(),[folder,native_run,runtime,output])
    receipt=json.loads((output/'report.json').read_text())
    before=receipt['baseline'];source_session=receipt['source_session']
    source=native_run/'live.sqlite3';target=output/'after.sqlite3'
    baseline=folder/'baseline.sqlite3';query=receipt['query_session']
    pose_path=runtime/'unified-registration-road-core-20261113/joint'/(query+'-poses.txt')
    source_hashes=receipt.get('source_hashes') or {str(p):digest(p) for p in [baseline,source]}
    with closing(ro(baseline)) as b:
        baseline_entities={r[0]:json.loads(r[1]) for r in b.execute('SELECT entity_id,data FROM online_entities')}
        baseline_surface=[(r[0],json.loads(r[1])['position']) for r in b.execute('SELECT cell_key,data FROM online_map_cells')]
        baseline_cells={key for key,_ in baseline_surface}
    with closing(ro(source)) as src,OnlineMemory(target,coordinate_frame=before['coordinate_frame']) as memory:
        frames=list(src.execute('SELECT frame_id,timestamp FROM online_frames WHERE session_id=? ORDER BY timestamp',(source_session,)))
        committed=memory.db.execute('SELECT COUNT(*) FROM online_frames WHERE session_id=?',(source_session,)).fetchone()[0]
        if committed!=len(frames):raise ValueError('source frames are not fully committed; report cannot claim completion')
        revisions=[json.loads(r[0]) for r in src.execute('SELECT data FROM online_semantic_revisions')]
        revisions=[r for r in revisions if r['session_id']==source_session]
        source_rows=src.execute('SELECT data FROM online_observations WHERE session_id=? ORDER BY timestamp,rowid',(source_session,))
        track_sources={};seen=0
        for (raw,) in source_rows:
            row=json.loads(raw);track_sources[str(row.get('track_id'))]=row['entity_id'];seen+=1
        actual_revisions=[json.loads(r[0]) for r in memory.db.execute('SELECT data FROM online_semantic_revisions')]
        actual_revisions=[r for r in actual_revisions if r['session_id']==source_session]
        revision_outcomes=Counter(r['status'] for r in actual_revisions)
        revision_outcomes['source_not_admitted']=len(revisions)-len(actual_revisions)
        action_counts=receipt.get('action_counts',{})
        geometry_valid=receipt.get('geometry_frames',None)
        started=time.perf_counter()-receipt.get('elapsed_s',0)
        aliases=dict(memory.db.execute('SELECT alias_id,entity_id FROM online_aliases'))
        def canonical(eid):
            visited=set()
            while eid in aliases:
                if eid in visited:raise ValueError('alias cycle')
                visited.add(eid);eid=aliases[eid]
            return eid
        source_entities={r[0]:json.loads(r[1]) for r in src.execute("SELECT entity_id,data FROM online_entities WHERE json_extract(data,'$.last_session_id')=?",(source_session,))}
        tracks={r[0]:r[1] or r[2] for r in memory.db.execute('SELECT track_id,entity_id,quarantined_entity_id FROM online_tracks WHERE session_id=?',(source_session,))}
        records=[];raw_counts=Counter()
        # The visible list is captured from the unchanged source viewer before replay.
        visible_path=output/'source-visible.json'
        visible=json.loads(visible_path.read_text()) if visible_path.is_file() else []
        visible_ids={e['entity_id'] for e in visible};visible_byid={e['entity_id']:e for e in visible}
        source_aliases=dict(src.execute('SELECT alias_id,entity_id FROM online_aliases'))
        def source_canonical(eid):
            seen_aliases=set()
            while eid in source_aliases:
                if eid in seen_aliases:raise ValueError('source alias cycle')
                seen_aliases.add(eid);eid=source_aliases[eid]
            return eid
        mappings=defaultdict(Counter)
        for eid,raw in memory.db.execute('SELECT entity_id,data FROM online_observations WHERE session_id=?',(source_session,)):
            row=json.loads(raw);origin=row.get('evidence',{}).get('original_run_entity_id')
            if origin:mappings[source_canonical(origin)][canonical(eid)]+=1
        for track,source_eid in sorted(track_sources.items()):
            eid=canonical(tracks[track]) if tracks.get(track) else None
            current=memory._entities.get(eid);prior=baseline_entities.get(eid)
            outcome='reused_historical' if prior else 'unresolved' if current and current['identity_status']=='quarantined' else 'new_record' if current else 'rejected'
            raw_counts[outcome]+=1
        for source_eid,label in visible_byid.items():
            candidates=mappings.get(source_eid,Counter())
            eid=candidates.most_common(1)[0][0] if candidates else None
            current=memory._entities.get(eid);prior=baseline_entities.get(eid)
            outcome='unresolved' if len(candidates)>1 else 'reused_historical' if prior else 'unresolved' if current and current['identity_status']=='quarantined' else 'new_record' if current else 'rejected'
            source_entity=source_entities[source_eid]
            def brief(e):
                if not e:return None
                ev=e.get('semantic_evidence') or e.get('evidence') or {}
                return {**{key:e.get(key) for key in ['entity_id','category','description','position','reported_position','first_seen','last_seen','first_session_id','last_session_id','observation_count','identity_status']},'evidence':ev}
            record=dict(source_entity_id=source_eid,track_id=source_entity.get('track_id'),entity_id=eid,name=label.get('inspection_name') or label.get('display_name'),outcome=outcome,
                before=brief(prior),after=brief(current),source=brief(source_entity),identity_confirmed=False,
                association_alternatives=[dict(entity_id=k,observations=v) for k,v in candidates.most_common()],
                mapping_note='源记录在新基线上形成多个实体对应，按待核验保留，详情展示观测最多的记录。' if len(candidates)>1 else None,
                thumbnail_url=label.get('thumbnail_url'),source_time=label.get('thumbnail_time_s'),
                original_view_url='/online/comparison.html?entity='+source_eid+'&time='+str(max(0,float(source_entity.get('semantic_observed_at') or source_entity['first_seen'])-float(frames[0][1]))))
            records.append(record)
        after=memory.snapshot(entity_ids=[],map_limit=0,event_limit=0)['counts']
        cells=[(r[0],json.loads(r[1])['position']) for r in memory.db.execute('SELECT cell_key,data FROM online_map_cells')]
        old_surface=[p for _,p in baseline_surface];new_surface=[p for key,p in cells if key not in baseline_cells]
        def sample(rows,limit=16000):return rows[::max(1,len(rows)//limit)][:limit]
        examples=Counter(r['outcome'] for r in records)
        receipt.update(status='completed',processed_frames=len(frames),source_observations=seen,
            semantic_revisions_input=len(revisions),semantic_revision_outcomes=dict(revision_outcomes),
            elapsed_s=round(time.perf_counter()-started,3),after_counts=after,action_counts=dict(action_counts),
            visible_records=records,visible_outcomes=dict(examples),all_track_outcomes=dict(raw_counts),
            baseline_entities_reused=len({r['entity_id'] for r in records if r['outcome']=='reused_historical'}),
            geometry_frames=geometry_valid,map_cells_added=len(new_surface),map=dict(old=sample(old_surface),added=sample(new_surface)),
            source_hashes=source_hashes,pose_path=str(pose_path),pose_sha256=digest(pose_path),
            query_observations_in_baseline=0,models_rerun=False,identity_accuracy_verified=False)
    after_hashes={p:digest(p) for p in source_hashes}
    if after_hashes!=source_hashes:raise ValueError('source database bytes changed during test')
    receipt['sources_unchanged']=True
    atomic_json(output/'report.json',receipt)
    print('completed',receipt['visible_outcomes'],'map added',receipt['map_cells_added'],flush=True)
    return receipt



class CumulativeResult:
    """Read-only web projection of the actual completed experiment."""
    def __init__(self, folder):
        self.folder=Path(folder).resolve();self.root=self.folder/'cumulative25-20261117'

    def report(self):
        path=self.root/'report.json'
        return json.loads(path.read_text()) if path.is_file() else dict(status='not_started',visible_records=[])

    def entity(self, source_id):
        report=self.report()
        row=next((r for r in report.get('visible_records',[]) if r['source_entity_id']==source_id),None)
        if row is None:raise KeyError(source_id)
        result=dict(row)
        if row['entity_id']:
            with closing(ro(report['output_database'])) as db:
                raw=db.execute('SELECT data FROM online_entities WHERE entity_id=?',(row['entity_id'],)).fetchone()
                result['raw_entity']=json.loads(raw[0]) if raw else None
                aliases={r[0] for r in db.execute('SELECT alias_id FROM online_aliases WHERE entity_id=?',(row['entity_id'],))}
                ids=[row['entity_id'],*sorted(aliases)];placeholders=','.join('?' for _ in ids)
                result['recent_source_observations']=[json.loads(r[0]) for r in db.execute('SELECT data FROM online_observations WHERE entity_id IN ('+placeholders+') AND session_id=? ORDER BY timestamp DESC LIMIT 8',ids+[report['source_session']])]
                result['aliases']=sorted(aliases)
        result['read_only']=True;result['database']=report.get('output_database')
        return result

    def evidence(self, source_id, stage):
        row=self.entity(source_id)
        if stage not in {'before','after'}:raise KeyError(stage)
        value=row.get('before') if stage=='before' else row.get('source')
        if not value:raise KeyError(stage)
        p=Path(value.get('evidence',{}).get('rgb_path',''))
        if not p.is_absolute():p=Path(__file__).resolve().parents[2]/p
        p=p.resolve()
        allowed=[self.folder,Path('/home/jialianzheng/daaam-runtime')]
        if not any(p.is_relative_to(root) for root in allowed) or p.suffix.lower() not in {'.png','.jpg','.jpeg'} or not p.is_file():raise KeyError('evidence unavailable')
        return p


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True);p.add_argument('--native-run',type=Path,required=True)
    p.add_argument('--runtime',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--report-only',action='store_true');a=p.parse_args()
    (finalize if a.report_only else build)(a.folder,a.native_run,a.runtime,a.output)
