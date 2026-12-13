"""Rank local RGB-D trials, with explicit global-review status. Never equate this ranking with global map acceptance."""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('--rgbd',type=Path,required=True);p.add_argument('--candidate',action='append',required=True,help='name=dataset directory');p.add_argument('--output',type=Path,required=True);a=p.parse_args();D=a.rgbd;ts=np.array(json.loads((D/'timestamps.json').read_text()));K=np.array(json.loads((D/'camera_info.json').read_text())['intrinsics']);candidates={};cv2.setNumThreads(2)
for spec in a.candidate:
 name,path=spec.split('=',1);path=Path(path);ct=np.array(json.loads((path/'timestamps.json').read_text()));raw=np.loadtxt(path/'pose/poses.txt').reshape(-1,4,4);ix=np.clip(np.searchsorted(ct,ts),1,len(ct)-1);ix=np.where(abs(ct[ix]-ts)<abs(ct[ix-1]-ts),ix,ix-1);v=(abs(ct[ix]-ts)<.005)&np.isfinite(raw[ix]).all((1,2));P=np.full((len(ts),4,4),np.nan);P[v]=raw[ix[v]];candidates[name]={'P':P,'valid':v,'path':str(path)}
def cloud(i):
 d=np.load(D/'depth'/f'{i:06d}.npy');v,u=np.mgrid[0:d.shape[0]:6,0:d.shape[1]:6];z=d[::6,::6];edge=cv2.dilate(d,np.ones((3,3),np.uint8))-cv2.erode(d,np.ones((3,3),np.uint8));ok=(v<d.shape[0]*.6)&np.isfinite(z)&(z>.3)&(z<7)&(edge[::6,::6]<.15);z=z[ok];return np.column_stack(((u[ok]-K[0,2])*z/K[0,0],(v[ok]-K[1,2])*z/K[1,1],z))
common=np.logical_and.reduce([x['valid'] for x in candidates.values()]);pairs=[]
for i in np.unique(np.linspace(0,len(ts)-10,90,dtype=int)):
 j=int(np.searchsorted(ts,ts[i]+.5))
 if j>=len(ts) or not(common[i] and common[j]):continue
 points,target=cloud(i),cloud(j)
 if min(len(points),len(target))<100:continue
 pairs.append((int(i),j,points,cKDTree(target)))
results={}
for name,c in candidates.items():
 P,v=c['P'],c['valid'];adj=v[:-1]&v[1:];delta=np.diff(P[:,:3,3],axis=0)[adj];dt=np.diff(ts)[adj];speed=np.linalg.norm(delta,axis=1)/dt;rot=Rotation.from_matrix(P[:-1,:3,:3][adj]).inv()*Rotation.from_matrix(P[1:,:3,:3][adj]);ang=np.degrees(rot.magnitude())/dt;per=[]
 for i,j,points,tree in pairs:
  T=np.linalg.inv(P[j])@P[i];ds,_=tree.query(points@T[:3,:3].T+T[:3,3],workers=2);per.append({'i':i,'j':j,'median_m':float(np.median(ds)),'p90_m':float(np.percentile(ds,90))})
 median=float(np.median([x['median_m'] for x in per])) if per else None;eligible=bool(v.mean()>=.95 and len(per)>=20 and median is not None and median<.5 and np.percentile(speed,99)<5 and speed.max()<5 and np.percentile(ang,99)<180)
 results[name]={'dataset':c['path'],'coverage':float(v.mean()),'valid_frames':int(v.sum()),'temporal_samples':len(per),'upper_scene_median_nn_m':median,'speed_p99_mps':float(np.percentile(speed,99)),'speed_max_mps':float(speed.max()),'full_trajectory_max_speed_gate_passed':bool(speed.max()<5),'angular_speed_p99_dps':float(np.percentile(ang,99)),'eligible_for_mapping_trial':eligible,'per_pair':per}
eligible=[(r['upper_scene_median_nn_m'],name) for name,r in results.items() if r['eligible_for_mapping_trial']];selected=min(eligible)[1] if eligible else None
# Near ties do not establish superiority; prefer the no-ground route when available.
if selected and 'droid' in results and results['droid']['eligible_for_mapping_trial'] and results['droid']['upper_scene_median_nn_m']<=min(eligible)[0]*1.05+.005:selected='droid'
for name,c in candidates.items():
 valid_poses=c['P'][c['valid']]; distance=float(np.linalg.norm(valid_poses[-1,:3,3]-valid_poses[0,:3,3])); path_length=float(np.linalg.norm(np.diff(valid_poses[:,:3,3],axis=0),axis=1).sum())
 results[name]['endpoint_distance_m']=distance
 results[name]['path_length_m']=path_length
 results[name]['global_review_required']=True
 results[name]['return_distance_warning']=bool(distance>max(5.,path_length*.01))
 results[name]['global_quality_accepted']=False
report={'selection_scope':'Local consistency trial ranking only; requires independent fixed-background revisits before global acceptance','methods':results,'selected_candidate':selected,'selection':'Non-ground temporal depth consistency + pose coverage and motion sanity; no endpoint, floor-flatness or surveyed accuracy ranking','shared_pairs':len(pairs),'limits':['Heuristic internal quality screen, not proof globally optimal','Dense nearest-neighbor consistency does not verify object identities or whole-route drift','Only eligible candidates available for this date compared; rejected raw odometry is not passed into mapping']};a.output.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='methods'},indent=2))
