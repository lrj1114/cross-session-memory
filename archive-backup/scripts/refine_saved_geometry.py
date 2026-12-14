"""Build a separate offline RGB-D geometry revision from measured constraints."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from park_memory.raw_comparison import RawComparison
from park_memory.online_localization import RGBDOdometry,_rotation_distance
from park_memory.trajectory_refinement import refine_trajectory

p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--partial',action='store_true');args=p.parse_args()
v=RawComparison('artifacts/online');v.status();archive=v.archives['new']
original=[json.loads(l) for l in (archive.folder/'frames.ndjson').open()]
rows=[json.loads(l) for l in (args.folder/'frames.ndjson').open() if l.endswith('\n')]
if not args.partial:assert len(rows)==len(original),'localization branch incomplete'
original=original[:len(rows)];times=np.array([r['timestamp'] for r in rows]);elapsed=times-times[0]
local=np.array([r['odometry']['local_T_camera'] for r in rows]);valid=np.array([r['odometry']['status']=='tracked' for r in rows]);sources=np.array(['saved_causal_droid']*len(rows),dtype=object)
motion_repairs=args.folder/'motion-repairs.json'
if motion_repairs.is_file():
 repair=json.loads(motion_repairs.read_text());assert repair['source_run']==archive.run_id
 for row in repair['repairs']:
  fid=row['frame_id']
  if fid<len(rows):local[fid]=row['local_T_camera'];valid[fid]=True;sources[fid]='learned_rgbd_pair_reconstruction'
assert len({r['odometry']['epoch'] for r in rows})==1,'epochs require independent graphs'
config=json.loads((v.raw/'config.json').read_text());root=Path(config['query_dataset']);k=np.array(json.loads((root/'camera_info.json').read_text())['intrinsics'])
cv2.setNumThreads(2);cv2.setRNGSeed(1729)
def sensor(i):return cv2.cvtColor(cv2.imread(str(root/'rgb'/f'{i:06d}.png')),cv2.COLOR_BGR2RGB),np.load(root/'depth'/f'{i:06d}.npy',allow_pickle=False)
bridges=[];i=0
while i<len(rows):
 if valid[i]:i+=1;continue
 first=i
 while i<len(rows) and not valid[i]:i+=1
 last=i-1;before=first-1;after=i
 if before<0 or after>=len(rows):continue
 odom=RGBDOdometry(max_gap_s=.8);rgb,depth=sensor(before);odom.process(rgb,depth,k,times[before]);candidate={}
 for frame in range(first,after+1):
  rgb,depth=sensor(frame);m=odom.process(rgb,depth,k,times[frame])
  if m['status']=='tracked' and m['epoch']==0:candidate[frame]=local[before]@np.asarray(m['local_T_camera'])
 error=np.linalg.norm(candidate[after][:3,3]-local[after,:3,3]) if after in candidate else float('inf')
 angle=_rotation_distance(candidate[after][:3,:3],local[after,:3,:3]) if after in candidate else float('inf')
 accepted=bool(error<.35+.1*(times[after]-times[before]) and angle<10)
 count=0
 if accepted:
  for frame in range(first,after):
   if frame in candidate:local[frame]=candidate[frame];valid[frame]=True;sources[frame]='rgbd_lk_gap_reconstruction';count+=1
 # Reverse RGB-D matching provides an independent chance when the frame before
 # the gap had too few usable features. It must agree with the other native
 # endpoint before any recovered observation is accepted.
 reverse_count=0;reverse_error=None;reverse_angle=None
 if count<last-first+1:
  reverse=RGBDOdometry(max_gap_s=.8);rgb,depth=sensor(after);reverse.process(rgb,depth,k,0.);back={}
  for frame in range(last,before-1,-1):
   rgb,depth=sensor(frame);m=reverse.process(rgb,depth,k,float(times[after]-times[frame]))
   if m['status']=='tracked' and m['epoch']==0:back[frame]=local[after]@np.asarray(m['local_T_camera'])
  if before in back:
   reverse_error=float(np.linalg.norm(back[before][:3,3]-local[before,:3,3]))
   reverse_angle=_rotation_distance(back[before][:3,:3],local[before,:3,:3])
   if reverse_error<.35+.1*(times[after]-times[before]) and reverse_angle<10:
    for frame in range(first,after):
     if not valid[frame] and frame in back:
      local[frame]=back[frame];valid[frame]=True;sources[frame]='rgbd_lk_reverse_gap_reconstruction';reverse_count+=1
 bridges.append(dict(first_frame=first,last_frame=last,accepted=accepted,recovered_frames=count,
     reverse_recovered_frames=reverse_count,reverse_endpoint_translation_error_m=reverse_error,reverse_endpoint_rotation_error_deg=reverse_angle,
     endpoint_translation_error_m=float(error) if np.isfinite(error) else None,endpoint_rotation_error_deg=float(angle) if np.isfinite(angle) else None))
# Reconstruct the short native warmup interval using measured reverse RGB-D
# motion. This is explicitly retrospective and does not alter online warmup.
first_valid=int(np.flatnonzero(valid)[0]);backward=[]
if first_valid<=20 and first_valid>0:
 odom=RGBDOdometry();rgb,depth=sensor(first_valid);odom.process(rgb,depth,k,0.)
 for frame in range(first_valid-1,-1,-1):
  rgb,depth=sensor(frame);m=odom.process(rgb,depth,k,float(times[first_valid]-times[frame]))
  if m['status']=='tracked' and m['epoch']==0:
   local[frame]=local[first_valid]@np.asarray(m['local_T_camera']);valid[frame]=True;sources[frame]='rgbd_lk_reverse_warmup_reconstruction';backward.append(frame)
  else:break
anchors=[]
for i,r in enumerate(rows):
 if r['world_T_camera'] is not None and r['localization'].get('anchor_age_s')==0:
  anchors.append((i,r['world_T_camera']))
poses,valid,report,diagnostics=refine_trajectory(local,elapsed,valid,anchors)
report.update(total_frames=len(rows),valid_frames=int(valid.sum()),missing_frames=np.flatnonzero(~valid).tolist(),
    recovered_gap_frames=int(np.sum((sources=='rgbd_lk_gap_reconstruction')|(sources=='rgbd_lk_reverse_gap_reconstruction'))),warmup_reconstructed_frames=backward,
    learned_rgbd_pair_recovered_frames=int(np.sum(sources=='learned_rgbd_pair_reconstruction')),
    gap_reconstruction=bridges,source_run=archive.run_id,geometry_source='raw RGB-D + saved DROID motion + independent map PnP; retrospective SE3 graph',
    original_memory_modified=False,query_pose_files_used=False)
output=args.folder/('refined-partial.json' if args.partial else 'refined.json')
result=dict(version=1,source_run=archive.run_id,source_session=v.session,future_frames_used=True,read_only=True,
    hfov_deg=float(np.degrees(2*np.arctan(640/(2*k[0,0])))),
    report=report,anchor_diagnostics=diagnostics,frames=[dict(frame_id=i,timestamp=float(times[i]),time=float(elapsed[i]),
    world_T_camera=poses[i].tolist() if valid[i] else None,motion_source=str(sources[i]),method='retrospective_rgbd_pose_graph',
    future_frames_used=True) for i in range(len(rows))])
output.write_text(json.dumps(result,ensure_ascii=False)+'\n');(args.folder/'refinement-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
print('saved',output,flush=True)
