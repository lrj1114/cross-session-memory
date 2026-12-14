"""One fixed coordinate change for a visual map; preserves every relative pose and shape."""
from pathlib import Path
import argparse,json
import numpy as np,cv2
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--poses',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();D=a.dataset;ts=np.array(json.loads((D/'timestamps.json').read_text()));P=np.loadtxt(a.poses).reshape(-1,4,4);meta=json.loads((D/'camera_info.json').read_text());K=np.array(meta['intrinsics']);scale=min(1,640/meta['width']);K[:2]*=scale;K[0,2]+=(scale-1)/2;K[1,2]+=(scale-1)/2;rng=np.random.default_rng(73);cv2.setNumThreads(3)
from floor_plane import fit_plane
if len(P)!=len(ts) or len(P)<2 or not np.isfinite(P).all():
 raise ValueError('Orientation requires at least two finite poses, one per dataset timestamp')
def fit(i):
 return fit_plane(D,K,scale,rng,ts,i)
obs=[]
for i in range(0,min(len(P),300),10):
 m=fit(i)
 if m:obs.append(m)
source='fixed initial optical camera-axis convention; gravity not independently verified';normal=P[0,:3,:3]@np.array([0.,-1.,0.]);scatter=None
if len(obs)>=3:
 normals=np.array([P[m['frame'],:3,:3]@m['normal_camera'] for m in obs]);guess=np.median(normals,axis=0);guess/=np.linalg.norm(guess);scatter=float(np.percentile(np.degrees(np.arccos(np.clip(normals@guess,-1,1))),90))
 if scatter<10:normal=guess;source='one fixed up direction from initial local RGB-D floor observations, no along-route flattening'
normal/=np.linalg.norm(normal);axis=np.cross(normal,[0,0,1]);angle=np.arctan2(np.linalg.norm(axis),normal[2]);Q=Rotation.from_rotvec(axis/max(np.linalg.norm(axis),1e-12)*angle).as_matrix();C=np.eye(4);C[:3,:3]=Q;C[:3,3]=-Q@P[0,:3,3];out=C@P
old_delta=np.linalg.inv(P[:-1])@P[1:];new_delta=np.linalg.inv(out[:-1])@out[1:];error=float(np.max(abs(old_delta-new_delta)));assert error<1e-8
(a.output).mkdir(parents=True,exist_ok=False)
(a.output/'timestamps.json').write_text(json.dumps(ts.tolist())+'\n')
(a.output/'pose').mkdir(parents=True,exist_ok=False);np.savetxt(a.output/'pose/poses.txt',out.reshape(-1,16));(a.output/'world-orientation.json').write_text(json.dumps({'fixed_transform':C.tolist(),'source':source,'floor_observation_frames':[m['frame'] for m in obs],'normal_dispersion_p90_deg':scatter,'max_relative_pose_change':error,'no_scale':True,'no_time_varying_transform':True,'no_endpoint_constraint':True,'no_along_route_flat_ground_constraint':True,'limits':['An initial local floor can be sloped; this is a coordinate choice, not verified physical gravity','No observation can remove genuine trajectory deformation by a single fixed transform']},indent=2));print('Fixed world orientation only; relative-pose difference',error,flush=True)
