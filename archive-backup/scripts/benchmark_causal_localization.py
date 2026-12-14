#!/usr/bin/env python3
"""Run chronological raw RGB-D localization; never opens a query pose file."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from park_memory.online_localization import LearnedLandmarkLocalizer, StreamingRGBDTracker


def read(path): return json.loads(Path(path).read_text())
def rgb(root, frame):
    result = cv2.imread(str(root/'rgb'/f'{frame:06d}.png'))
    if result is None: raise FileNotFoundError(root/'rgb'/f'{frame:06d}.png')
    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
def depth(root, frame): return np.load(root/'depth'/f'{frame:06d}.npy', allow_pickle=False)
def summary(rows, duration):
    latency = [r['processing_ms'] for r in rows]
    return {'frames': len(rows), 'sensor_duration_s': duration,
        'localized_frames': sum(r['localization']['status']=='localized' for r in rows),
        'odometry_tracked_frames': sum(r['odometry']['status']=='tracked' for r in rows),
        'odometry_lost_frames': sum(r['odometry']['status']=='lost' for r in rows),
        'landmark_queries': sum(r['relocalization_attempt'] is not None for r in rows),
        'accepted_landmark_queries': sum(r['relocalization_attempt'] is not None and r['relocalization_attempt']['status']=='localized' for r in rows),
        'processing_total_s': sum(latency)/1000,
        'processing_fps': len(rows)/(sum(latency)/1000) if sum(latency) else 0,
        'processing_ms_p50': float(np.percentile(latency,50)) if latency else None,
        'processing_ms_p95': float(np.percentile(latency,95)) if latency else None,
        'processing_ms_p99': float(np.percentile(latency,99)) if latency else None,
        'unlocalized_reasons': dict(Counter(r['localization'].get('reason') for r in rows if r['localization']['status']!='localized'))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=Path('/home/jialianzheng/daaam-runtime/all-sessions-20261106/20260813_152548/droid-dataset'))
    p.add_argument('--query',type=Path,default=Path('/home/jialianzheng/daaam-runtime/all-sessions-20261106/20260914_111154/rgbd'))
    p.add_argument('--output',type=Path,default=Path('artifacts/online/causal-localization'))
    p.add_argument('--reference-step',type=int,default=30)
    p.add_argument('--limit',type=int)
    p.add_argument('--query-step',type=int,default=1)
    p.add_argument('--probe-count',type=int,default=0)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--landmarks',type=Path)
    p.add_argument('--retrieval-count',type=int,default=5)
    p.add_argument('--max-features',type=int,default=1024)
    p.add_argument('--match-score',type=float,default=.3)
    p.add_argument('--landmark-depth',type=float,default=12.)
    p.add_argument('--guided-count',type=int,default=0)
    p.add_argument('--relocalize-interval',type=float,default=1.)
    p.add_argument('--bootstrap-reference',action='store_true')
    p.add_argument('--reference-limit',type=int)
    p.add_argument('--build-only',action='store_true')
    p.add_argument('--odometry',choices=['lk','droid'],default='lk')
    p.add_argument('--droid-width',type=int,default=384)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2);cv2.setRNGSeed(1729)
    import torch
    torch.set_num_threads(2)
    loc=LearnedLandmarkLocalizer(a.landmarks or a.output/'landmarks.sqlite3',device=a.device,
        weights_dir='/home/jialianzheng/daaam-runtime/models/lightglue',retrieval_count=a.retrieval_count,max_features=a.max_features,match_score_threshold=a.match_score,max_depth=a.landmark_depth,guided_retrieval_count=a.guided_count)
    def odometry():
        if a.odometry == 'droid':
            from park_memory.online_droid_odometry import CausalDroidOdometry
            return CausalDroidOdometry(image_width=a.droid_width)
        return None
    reference_times=read(a.reference/'timestamps.json')
    if a.reference_limit: reference_times=reference_times[:a.reference_limit]
    reference_k=np.array(read(a.reference/'camera_info.json')['intrinsics'])
    provenance={'created_at':datetime.now(timezone.utc).isoformat(),'reference_dataset':str(a.reference),
        'reference_session':a.reference.parent.name,'query_dataset':str(a.query), 'query_pose_files_read':[],
        'joint_alignment_files_read':[], 'lidar_files_read':[], 'query_frames_are_chronological':True,
        'models':'local SuperPoint + LightGlue', 'independent_absolute_accuracy_verified':False,
        'world_write_gate':'temporal anchor agreement, current-depth checks, bounded 8 s/12 m odometry',
        'relocalize_interval_s':a.relocalize_interval,'retrieval_count':a.retrieval_count,
        'landmark_database':str(a.landmarks or a.output/'landmarks.sqlite3'),'odometry':a.odometry,
        'max_features':a.max_features,'match_score_threshold':a.match_score,'landmark_depth_m':a.landmark_depth,
        'guided_retrieval_count':a.guided_count,
        'source_code_sha256':hashlib.sha256((Path(__file__).resolve().parents[1]/'src/park_memory/online_localization.py').read_bytes()).hexdigest()}
    if not loc.count():
        started=time.perf_counter()
        if a.bootstrap_reference:
            tracker=StreamingRGBDTracker(loc,a.reference.parent.name,bootstrap=True,odometry=odometry())
            reference_results=[]
            for frame,t in enumerate(reference_times):
                out=tracker.process(rgb(a.reference,frame),depth(a.reference,frame),reference_k,t,frame)
                reference_results.append(out)
                if frame%100==0: print('reference causal bootstrap',frame,loc.count(),out['localization']['status'],flush=True)
            provenance['reference_pose_source']='causal RGB-D odometry; no pose file read'
            (a.output/'reference-frames.ndjson').write_text(''.join(json.dumps(row)+'\n' for row in reference_results))
            provenance['reference_tracking_summary']=summary(reference_results,reference_times[-1]-reference_times[0])
        else:
            # Only the historical reference map can use its native first-session poses.
            pose_path=a.reference/'pose/poses.txt';poses=np.loadtxt(pose_path).reshape(-1,4,4)[:len(reference_times)]
            if len(poses)!=len(reference_times): raise ValueError('reference pose and timestamp count mismatch')
            for frame in range(0,len(reference_times),a.reference_step):
                loc.add(a.reference.parent.name,frame,reference_times[frame],rgb(a.reference,frame),
                    depth(a.reference,frame),reference_k,poses[frame],provenance={'pose_source':str(pose_path),'first_session_native':True,'query_data_used':False})
                if frame%(a.reference_step*20)==0: print('reference',frame,'landmarks',loc.count(),flush=True)
            provenance['reference_pose_source']=str(pose_path)
        provenance['reference_build_s']=time.perf_counter()-started
    provenance['reference_keyframes']=loc.count()
    if a.build_only:
        (a.output/'reference-report.json').write_text(json.dumps(provenance,indent=2));loc.close();return
    times=read(a.query/'timestamps.json');k=np.array(read(a.query/'camera_info.json')['intrinsics'])
    if a.limit:times=times[:a.limit]
    if a.probe_count:
        rows=[]
        for frame in np.linspace(0,len(times)-1,a.probe_count).astype(int):
            result=loc.localize(rgb(a.query,frame),k,depth_m=depth(a.query,frame),exclude_session=a.query.parent.name)
            rows.append({'frame_id':int(frame),'timestamp':times[frame],'result':result,'attempts':loc.last_attempts})
            print('probe',frame,result['status'],result.get('reference_keyframe'),round(result['processing_ms']),flush=True)
        (a.output/'probes.json').write_text(json.dumps({'provenance':provenance,'results':rows},indent=2))
    else:
        tracker=StreamingRGBDTracker(loc,a.query.parent.name,relocalize_interval_s=a.relocalize_interval,odometry=odometry())
        rows=[];start=time.perf_counter()
        with (a.output/'frames.ndjson').open('w') as f:
            for frame in range(0,len(times),a.query_step):
                result=tracker.process(rgb(a.query,frame),depth(a.query,frame),k,times[frame],frame)
                f.write(json.dumps(result)+'\n');rows.append(result)
                if frame%100==0:
                    f.flush();report={'provenance':provenance,'completed':False,'wall_s':time.perf_counter()-start,'summary':summary(rows,times[frame]-times[0])}
                    (a.output/'report.json').write_text(json.dumps(report,indent=2)); print('query',frame,result['localization']['status'],'accepted',report['summary']['accepted_landmark_queries'],'localized',report['summary']['localized_frames'],'wall_s',round(report['wall_s']),flush=True)
        report={'provenance':provenance,'completed':True,'wall_s':time.perf_counter()-start,'summary':summary(rows,times[-1]-times[0])}
        (a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    loc.close()
if __name__=='__main__':main()
