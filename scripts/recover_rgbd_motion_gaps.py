"""Independent learned RGB-D pair matching for native odometry gaps.

Measured relative PnP + withheld current-depth checks; a chain must agree with
both surrounding native poses. No straight-line interpolation of missing poses.
"""
import argparse,json
from pathlib import Path
import cv2,numpy as np,torch
from park_memory.online_localization import LearnedLandmarkLocalizer,sample_depth,verify_pose,_rotation_distance
from park_memory.live_bridge import unproject
from park_memory.raw_comparison import RawComparison
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
cv2.setNumThreads(2);torch.set_num_threads(2);cv2.setRNGSeed(1729)
v=RawComparison('artifacts/online');v.status();a=v.archives['new'];rows=[json.loads(l) for l in (a.folder/'frames.ndjson').open()]
config=json.loads((v.raw/'config.json').read_text());root=Path(config['query_dataset']);k=np.array(json.loads((root/'camera_info.json').read_text())['intrinsics'])
model=LearnedLandmarkLocalizer(args.output/'landmarks.sqlite3',device='cuda:0',weights_dir=config['localization_weights'],max_features=3072)
local=np.array([r['odometry']['local_T_camera'] for r in rows]);tracked=np.array([r['odometry']['status']=='tracked' for r in rows]);times=np.array([r['timestamp'] for r in rows]);cache={}
def features(fid):
 if fid not in cache:
  rgb=cv2.cvtColor(cv2.imread(str(root/'rgb'/f'{fid:06d}.png')),cv2.COLOR_BGR2RGB);depth=np.load(root/'depth'/f'{fid:06d}.npy',allow_pickle=False)
  cache[fid]=(model.features(rgb),depth)
 return cache[fid]
def relative(previous,current):
 f0,d0=features(previous);f1,d1=features(current)
 with torch.inference_mode():
  m=model.matcher({'image0':f0,'image1':f1});pairs=m['matches'][0].cpu().numpy();scores=m['scores'][0].cpu().numpy();pairs=pairs[scores>=.25]
 uv0=f0['keypoints'][0].cpu().numpy()[pairs[:,0]];uv1=f1['keypoints'][0].cpu().numpy()[pairs[:,1]]
 z=sample_depth(d0,uv0,max_depth=25);ok=np.isfinite(z)
 pose,diag=verify_pose(unproject(uv0[ok],z[ok],k),uv1[ok],d1,k,d1.shape,
     min_inliers=25,min_ratio=.45,min_coverage=.06,depth_tolerance=.25,max_depth=25)
 if pose is None:return None,diag
 delta=np.linalg.inv(pose);dt=abs(times[current]-times[previous]);distance=float(np.linalg.norm(delta[:3,3]));angle=_rotation_distance(np.eye(3),delta[:3,:3])
 if distance>4*dt+.1 or angle>180*dt+3:return None,{**diag,'reason':'implausible_pair_motion'}
 return delta,diag
repairs={};receipts=[];i=0
while i<len(rows):
 if tracked[i]:i+=1;continue
 first=i
 while i<len(rows) and not tracked[i]:i+=1
 last=i-1;before=first-1;after=i
 if before<0 or after>=len(rows):continue
 for direction in [1,-1]:
  start=before if direction==1 else after;end=after if direction==1 else before
  previous=start;pose=local[start].copy();candidate={};diags=[]
  for fid in range(start+direction,end+direction,direction):
   if abs(times[fid]-times[previous])>.8:break
   delta,diag=relative(previous,fid);diags.append(dict(reference_frame=previous,frame_id=fid,**diag))
   if delta is not None:
    pose=pose@delta;candidate[fid]=pose.copy();previous=fid
  error=float(np.linalg.norm(candidate[end][:3,3]-local[end,:3,3])) if end in candidate else None
  angle=_rotation_distance(candidate[end][:3,:3],local[end,:3,:3]) if end in candidate else None
  accepted=bool(error is not None and error<.35+.1*(times[after]-times[before]) and angle<10)
  count=0
  if accepted:
   for fid,pose in candidate.items():
    if first<=fid<=last and fid not in repairs:
     repairs[fid]=dict(frame_id=fid,local_T_camera=pose.tolist(),source='learned_rgbd_pair_reconstruction',
        future_frames_used=True,endpoint_translation_error_m=error,endpoint_rotation_error_deg=angle);count+=1
  receipts.append(dict(first_frame=first,last_frame=last,direction=direction,accepted=accepted,recovered_frames=count,
      endpoint_translation_error_m=error,endpoint_rotation_error_deg=angle,measurements=diags))
  print({k:receipts[-1][k] for k in ['first_frame','last_frame','direction','accepted','recovered_frames','endpoint_translation_error_m']},flush=True)
result=dict(source_run=a.run_id,method='SuperPoint LightGlue paired measured RGB-D PnP; two-endpoint validated',future_frames_used=True,
    repairs=list(repairs.values()),intervals=receipts,query_pose_files_used=False)
(args.output/'motion-repairs.json').write_text(json.dumps(result,indent=2)+'\n');model.close();print('total recovered',len(repairs),flush=True)
