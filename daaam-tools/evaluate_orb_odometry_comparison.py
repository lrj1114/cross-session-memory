"""Same-frame coverage, rigid gauge alignment and held-out RGB-D consistency.
No nonlinear alignment, scale fit, floor deformation, or missing-pose filling.
"""
from pathlib import Path
import json,csv
import numpy as np,cv2
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
B=Path('/home/jialianzheng/daaam-runtime');O=B/'odometry-comparison-20261106';D=B/'trajectory-fix-20261030/data';ts=np.array(json.loads((D/'timestamps.json').read_text()));rt=ts-ts[0]+1;N=len(ts);obs=json.loads((B/'visual-height-20261106/rgbd-ground-v1/floor-observations.json').read_text());held=[m for m in obs if m['holdout']];train=[m for m in obs if not m['holdout']]
def locate(t):
 j=int(np.searchsorted(rt,t));c=[k for k in [j-1,j] if 0<=k<N];i=min(c,key=lambda k:abs(rt[k]-t));return i if abs(rt[i]-t)<.00001 else None
methods={};old=np.loadtxt(D/'pose/poses.txt').reshape(-1,4,4);ground=np.loadtxt(B/'visual-height-20261106/rgbd-ground-loop-v2/pose/poses.txt').reshape(-1,4,4)
methods['historical_vo_loop']={'P':old,'valid':np.ones(N,bool),'scope':'Historical VO estimated at 30Hz then evaluated on these 10Hz frames; reference, not a strict same-input frontend comparison','uses_ground_prior':False}
methods['rgbd_ground_loop']={'P':ground,'valid':np.ones(N,bool),'scope':'Same historical visual poses plus explicit planar ground constraints','uses_ground_prior':True}
for name in ['rgbd-full-v1','rgbdi-full-v1']:
 w=O/name
 if not (w/'final-camera-poses.csv').exists():continue
 rows=list(csv.DictReader((w/'final-camera-poses.csv').open()));audit=list(csv.DictReader((w/'frame-audit.csv').open()));states={int(r['frame']):int(r['state']) for r in audit};counts={}
 for r in rows:
  i=locate(float(r['t']))
  if i is not None and int(r['lost'])==0 and states.get(i)==2:counts[int(r['map_id'])]=counts.get(int(r['map_id']),0)+1
 assert counts,'No final coherent tracked map';main=max(counts,key=counts.get);P=np.full((N,4,4),np.nan);valid=np.zeros(N,bool)
 for r in rows:
  i=locate(float(r['t']))
  if i is None or int(r['lost']) or states.get(i)!=2 or int(r['map_id'])!=main:continue
  q=[float(r[k]) for k in ['qx','qy','qz','qw']];P[i]=np.eye(4);P[i,:3,:3]=Rotation.from_quat(q).as_matrix();P[i,:3,3]=[float(r[k]) for k in ['x','y','z']];valid[i]=True
 statecounts={str(k):sum(int(r['state'])==k for r in audit) for k in sorted({int(r['state']) for r in audit})};meta={'input_frames':len(audit),'tracking_state_counts':statecounts,'state_2_means':'OK; recently lost predictions excluded','online_map_ids':sorted({int(r['map_id']) for r in audit}),'final_valid_frame_counts_by_map':counts,'selected_final_map_id':main,'imu_initialized_any':any(int(r['imu_initialized']) for r in audit),'imu_initialized_frames':sum(int(r['imu_initialized']) for r in audit),'completed':json.loads((w/'completed.json').read_text()) if (w/'completed.json').exists() else False,'active_map_reset_log_count':(w/'run.log').read_text(errors='replace').count('LM: Active map reset recieved'),'new_map_creation_log_count':(w/'run.log').read_text(errors='replace').count('Creation of new map with id:')}
 methods[name]={'P':P,'valid':valid,'scope':'Same 5997 RGB-D images; final camera poses in largest coherent atlas map; no pose interpolation','uses_ground_prior':False,'tracking':meta}

def align_gauge(P,valid):
 available=[m for m in train if valid[m['frame']]];assert len(available)>=3
 start=available[0]['time'];ref=[m for m in available if m['time']<start+10];ref=ref if len(ref)>=3 else available[:5];ns=np.array([P[m['frame'],:3,:3]@np.array(m['normal_camera']) for m in ref]);n=np.median(ns,axis=0);n/=np.linalg.norm(n);axis=np.cross(n,[0,0,1]);angle=np.arctan2(np.linalg.norm(axis),n[2]);Q=Rotation.from_rotvec(axis/max(np.linalg.norm(axis),1e-12)*angle).as_matrix();out=P.copy();out[valid,:3,:3]=Q@P[valid,:3,:3];out[valid,:3,3]=P[valid,:3,3]@Q.T;h=[out[m['frame'],2,3]-m['camera_ground_distance_m']*(out[m['frame'],:3,:3]@np.array(m['normal_camera']))[2] for m in ref];out[valid,2,3]-=np.median(h);return out,{'type':'one fixed SE3 orientation/vertical-origin gauge adjustment; no scale or per-frame leveling','reference_frames':[m['frame'] for m in ref],'rotation_deg':float(np.degrees(angle))}
def metrics(P,valid,observations):
 available=[m for m in observations if valid[m['frame']]];h=[];tilt=[]
 for m in available:
  i=m['frame'];n=P[i,:3,:3]@np.array(m['normal_camera']);h.append(P[i,2,3]-m['camera_ground_distance_m']*n[2]);tilt.append(float(np.degrees(np.arccos(np.clip(n[2],-1,1)))))
 if not h:return {'observations':0}
 return {'observations':len(h),'floor_height_p05_p95_span_m':float(np.ptp(np.percentile(h,[5,95]))),'floor_tilt_median_deg':float(np.median(tilt)),'floor_tilt_p95_deg':float(np.percentile(tilt,95)),'per_observation':[{'frame':m['frame'],'floor_height_m':z,'tilt_deg':a} for m,z,a in zip(available,h,tilt)]}
common=np.logical_and.reduce([v['valid'] for v in methods.values()]);report={'dataset':json.loads((O/'dataset/manifest.json').read_text()),'methods':{},'common_valid_frames':int(common.sum()),'common_heldout_floor_observations':int(sum(common[m['frame']] for m in held)),'limits':['No independent surveyed trajectory; these are internal consistency comparisons','All native modes identical 10Hz input, 640x360 and depth range; historical VO originated at 30Hz','Ground used only for one rigid evaluation-coordinate alignment, never fed to native ORB-SLAM3','Real slopes/stairs would change ground-height interpretation; smaller span alone is not absolute accuracy','Lost frames and separate unmerged submaps are excluded, never bridged or scaled']}
for name,v in methods.items():
 P,alignment=align_gauge(v['P'],v['valid']);v['aligned']=P;valid=v['valid'];ids=np.flatnonzero(valid);adj=valid[:-1]&valid[1:];m={'scope':v['scope'],'uses_ground_prior':v['uses_ground_prior'],'valid_frames':int(valid.sum()),'coverage_fraction':float(valid.mean()),'first_last_frame':[int(ids[0]),int(ids[-1])],'covered_time_span_s':float(ts[ids[-1]]-ts[ids[0]]),'endpoint_distance_m':float(np.linalg.norm(P[-1,:3,3]-P[0,:3,3])) if valid[0] and valid[-1] else None,'first_last_available_distance_m':float(np.linalg.norm(P[ids[-1],:3,3]-P[ids[0],:3,3])),'adjacent_valid_path_length_m':float(np.linalg.norm(np.diff(P[:,:3,3],axis=0)[adj],axis=1).sum()),'gauge_alignment':alignment,'heldout_floor_available':metrics(P,valid,held),'heldout_floor_common':metrics(P,common,held),'tracking':v.get('tracking')};report['methods'][name]=m;np.savez_compressed(O/(name+'-evaluated-poses.npz'),poses=P,valid=valid)
 # Only store valid contiguous frames for native reconstruction, never fill missing poses.
 if name.startswith('rgbd') and name.endswith('v1'):
  dst=O/name/'evaluated-dataset';dst.mkdir(exist_ok=True);(dst/'pose').mkdir(exist_ok=True)
  # Geometry runs require a full-length finite pose array; invalid frames explicitly stay NaN and are selected out.
  np.savetxt(dst/'pose/poses.txt',P.reshape(-1,16));(dst/'valid-frame-indices.json').write_text(json.dumps(ids.tolist()));
  for part in ['rgb','depth']:
   if not (dst/part).exists():(dst/part).symlink_to((D/part).resolve(),target_is_directory=True)
  for f in ['camera_info.json','timestamps.json']:
   if not (dst/f).exists():(dst/f).symlink_to((D/f).resolve())
# Temporal comparison on exact common held-out pairs, upper image region, depth edges excluded.
K=np.array(report['dataset']['K']);cv2.setNumThreads(3)
def cloud(i):
 d=cv2.imread(str(O/'dataset/depth'/f'{i:06d}.png'),-1).astype(np.float32)/1000;v,u=np.mgrid[0:360:4,0:640:4];z=d[::4,::4];edge=cv2.dilate(d,np.ones((3,3),np.uint8))-cv2.erode(d,np.ones((3,3),np.uint8));good=(v<216)&(z>.3)&(z<7)&(edge[::4,::4]<.15);zz=z[good];return np.column_stack(((u[good]-K[0,2])*zz/K[0,0],(v[good]-K[1,2])*zz/K[1,1],zz))
pairs=[m['frame'] for m in held[::2] if m['frame']+5<N and common[m['frame']] and common[m['frame']+5]];temps={k:[] for k in methods}
for i in pairs:
 j=i+5;P=cloud(i);target=cloud(j)
 if len(P)<100 or len(target)<100:continue
 tree=cKDTree(target)
 for name,v in methods.items():
  A=v['aligned'];T=np.linalg.inv(A[j])@A[i];ds,_=tree.query(P@T[:3,:3].T+T[:3,3],workers=2);temps[name].append({'i':i,'j':j,'median_m':float(np.median(ds)),'p90_m':float(np.percentile(ds,90))})
for name,per in temps.items():report['methods'][name]['temporal_upper_image_consistency']={'pairs':len(per),'median_nn_m':float(np.median([x['median_m'] for x in per])) if per else None,'median_p90_nn_m':float(np.median([x['p90_m'] for x in per])) if per else None,'per_pair':per}
(O/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps({k:{x:v[x] for x in ['valid_frames','coverage_fraction','first_last_frame','endpoint_distance_m']} for k,v in report['methods'].items()},indent=2));print('common floor obs',report['common_heldout_floor_observations'])
