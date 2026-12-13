"""Reapply independently measured historical RGB-D loop translations after floor correction.
Uses camera-only measurements; no terminal equality or LiDAR trajectory.
"""
from pathlib import Path
import json,numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr
from scipy.spatial.transform import Rotation
R=Path('/home/jialianzheng/daaam-runtime');O=R/'visual-height-20261106';D=O/'rgbd-ground-v1';P=np.loadtxt(D/'pose/poses.txt').reshape(-1,4,4);old=np.loadtxt(R/'trajectory-fix-20261030/data/pose/poses.txt').reshape(-1,4,4);N=len(P);times=np.array(json.loads((D/'timestamps.json').read_text()));rawtimes=np.array(json.loads((R/'trajectory-fix-20261030/poses-1/timestamps.json').read_text()));edges=json.loads((R/'trajectory-fix-20261030/poses-1/loop_edges_used.json').read_text())['edges'];selected=[]
for e in sorted(edges,key=lambda e:-e['inliers']):
 a=int(np.argmin(np.abs(times-rawtimes[e['a']])));b=int(np.argmin(np.abs(times-rawtimes[e['b']])));
 if abs(times[a]-rawtimes[e['a']])>.06 or abs(times[b]-rawtimes[e['b']])>.06:continue
 if any(abs(times[a]-times[x['a']])<2 and abs(times[b]-times[x['b']])<2 for x in selected):continue
 selected.append({'a':a,'b':b,'T_b_a':e['T_b_a'],'inliers':e['inliers']})
# XY optimizer only: keep the separately constrained heights and rotations.
step=np.diff(P[:,:3,3],axis=0);A=lil_matrix((N-1+len(selected)+1,N));B=np.zeros((A.shape[0],2))
for i in range(N-1):A[i,i]=-1/.04;A[i,i+1]=1/.04;B[i]=step[i,:2]/.04
for j,e in enumerate(selected):
 a,b=e['a'],e['b'];A[N-1+j,a]=1/.08;A[N-1+j,b]=-1/.08;B[N-1+j]=(P[b,:3,:3]@np.array(e['T_b_a'])[:3,3])[:2]/.08
A[-1,0]=1e3;A=A.tocsr();new=P.copy()
for k in range(2):new[:,k,3]=lsqr(A,B[:,k],atol=1e-11,btol=1e-11,iter_lim=25000)[0]
out=O/'rgbd-ground-loop-v2';out.mkdir(exist_ok=False)
(out/'pose').mkdir();np.savetxt(out/'pose/poses.txt',new.reshape(-1,16))
for n in ['rgb','depth','camera_info.json','timestamps.json']:(out/n).symlink_to((D/n).resolve(),target_is_directory=n in ['rgb','depth'])
checks=[]
for e in selected:
 a,b=e['a'],e['b'];M=np.array(e['T_b_a']);checks.append({'a':a,'b':b,'before_translation_residual_m':float(np.linalg.norm((np.linalg.inv(P[b])@P[a])[:3,3]-M[:3,3])),'after_translation_residual_m':float(np.linalg.norm((np.linalg.inv(new[b])@new[a])[:3,3]-M[:3,3])),'after_rotation_residual_deg':float(np.degrees(Rotation.from_matrix(M[:3,:3].T@(new[b,:3,:3].T@new[a,:3,:3])).magnitude()))})
rep=json.loads((D/'report.json').read_text());rep.update(method=rep['method']+' + historical verified RGB-D loop XY constraints',loop_constraints_used=len(selected),loops=checks,no_forced_endpoint_identity=True,source_ground_candidate=str(D),endpoint_before_floor_m=float(np.linalg.norm(old[-1,:3,3]-old[0,:3,3])),endpoint_after_ground_only_m=float(np.linalg.norm(P[-1,:3,3]-P[0,:3,3])),endpoint_after_ground_and_loops_m=float(np.linalg.norm(new[-1,:3,3]-new[0,:3,3])),max_xy_shift_from_ground_only_m=float(np.linalg.norm(new[:,:2,3]-P[:,:2,3],axis=1).max()));rep['after']['endpoint_distance_m']=rep['endpoint_after_ground_and_loops_m'];(out/'report.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k.startswith('endpoint') or k.startswith('loop_constraints')})
