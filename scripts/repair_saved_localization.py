"""Re-run raw visual localization with saved causal DROID motion and wider search.

No DAM execution or source memory edits. Chronological input; explicit separate
geometry revision. The historical landmark DB is copied before model loading.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import cv2
import numpy as np
from park_memory.online_localization import LearnedLandmarkLocalizer,StreamingRGBDTracker
from park_memory.raw_comparison import RawComparison

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--interval',type=float,default=.5);args=p.parse_args()
args.output.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2);cv2.setRNGSeed(1729)
import torch
torch.set_num_threads(2)
v=RawComparison('artifacts/online');v.status();archive=v.archives['new'];source=archive.folder/'frames.ndjson'
config=json.loads((v.raw/'config.json').read_text());root=Path(config['query_dataset']);k=np.array(json.loads((root/'camera_info.json').read_text())['intrinsics'])
rows=[json.loads(line) for line in source.open()];rows=rows[:args.limit] if args.limit else rows
class SavedMotion:
    def __init__(self):self.index=0
    def process(self,rgb,depth,k,at):
        row=rows[self.index];self.index+=1
        assert row['timestamp']==at
        return row['odometry']
landmarks=args.output/'landmarks.sqlite3'
if not landmarks.exists():shutil.copyfile(config['landmarks'],landmarks)
localizer=LearnedLandmarkLocalizer(landmarks,device='cuda:0',weights_dir=config['localization_weights'],
    max_features=2048,retrieval_count=16,guided_retrieval_count=16,check_guided_with_global=True)
localizer.preload()
tracker=StreamingRGBDTracker(localizer,config['query_session'],odometry=SavedMotion(),relocalize_interval_s=args.interval)
receipt=dict(source_run=archive.run_id,source_frames=str(source),source_frames_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    source_dataset=str(root),landmark_source=config['landmarks'],models='local SuperPoint + LightGlue; saved causal DROID motion',
    dam_rerun=False,query_pose_files_used=False,original_memory_modified=False,interval_s=args.interval,
    retrieval_count=16,guided_retrieval_count=16,check_guided_with_global=True)
(args.output/'receipt.json').write_text(json.dumps(receipt,indent=2))
started=time.perf_counter();valid=0;anchors=0
with (args.output/'frames.ndjson').open('w') as output:
 for i,row in enumerate(rows):
    fid=row['frame_id'];rgb=cv2.cvtColor(cv2.imread(str(root/'rgb'/f'{fid:06d}.png')),cv2.COLOR_BGR2RGB)
    depth=np.load(root/'depth'/f'{fid:06d}.npy',allow_pickle=False)
    result=tracker.process(rgb,depth,k,row['timestamp'],fid)
    if result['relocalization_attempt']:
        result['attempt_diagnostics']=localizer.last_attempts
    output.write(json.dumps(result)+'\n')
    valid+=result['world_T_camera'] is not None
    anchors+=bool(result['relocalization_attempt'] and result['relocalization_attempt']['status']=='localized')
    if i%100==0 or i==len(rows)-1:
        output.flush();status=dict(processed_frames=i+1,total_frames=len(rows),localized_frames=valid,geometric_queries_passed=anchors,
            elapsed_s=time.perf_counter()-started,completed=i==len(rows)-1)
        (args.output/'status.json').write_text(json.dumps(status,indent=2));print(status,flush=True)
localizer.close()
