"""Compare local ground consistency in saved meshes using the same robust estimator."""
import json,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from sklearn.linear_model import RANSACRegressor,LinearRegression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');NEW=Path('/home/jialianzheng/daaam-runtime/improvements-20261102');start=time.monotonic();out={}
sets=[('previous',BASE/'maps/20260914_111154',BASE/'datasets/20260914_111154'),('refined',NEW/'refined-full',NEW/'datasets/20260914_111154')]
for name,folder,data in sets:
 with (folder/'hydra_output/backend/mesh.ply').open() as f:
  for line in f:
   if line.startswith('element vertex '):n=int(line.split()[-1])
   if line.strip()=='end_header':break
  points=np.loadtxt(f,max_rows=n)[:,:3]
 poses=np.loadtxt(data/'pose/poses.txt').reshape(-1,4,4)[:,:3,3];tree=cKDTree(points[:,:2]);measures=[]
 for i in np.linspace(50,len(poses)-51,80,dtype=int):
  camera=poses[i];idx=tree.query_ball_point(camera[:2],2.5);P=points[idx];P=P[(P[:,2]<camera[2]-.55)&(P[:,2]>camera[2]-2.2)]
  if len(P)<50:continue
  fit=RANSACRegressor(estimator=LinearRegression(),min_samples=3,residual_threshold=.07,max_trials=100,random_state=11).fit(P[:,:2],P[:,2]);slope=fit.estimator_.coef_
  if np.linalg.norm(slope)>.35 or fit.inlier_mask_.sum()<30:continue
  measures.append(dict(frame=int(i),floor_z_m=float(fit.predict(camera[:2][None])[0]),inlier_fraction=float(fit.inlier_mask_.mean())))
 z=np.array([x['floor_z_m'] for x in measures]);out[name]=dict(local_floor_z_span_m=float(np.ptp(z)),local_floor_z_p05_p95_m=np.percentile(z,[5,95]).tolist(),local_floor_z_p95_range_m=float(np.percentile(z,95)-np.percentile(z,5)),camera_z_span_m=float(np.ptp(poses[:,2])),samples=len(z),measurements=measures);print(name,{k:v for k,v in out[name].items() if k!='measurements'},flush=True)
fig,ax=plt.subplots(figsize=(11,4.4))
for label,vals in out.items():ax.plot([x['frame'] for x in vals['measurements']],[x['floor_z_m'] for x in vals['measurements']],'.-',label=label)
ax.set(xlabel='Frame index',ylabel='Estimated local ground z (m)',title='Saved mesh local ground: previous vs refined calibration');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(NEW/'geometry/mesh-ground-comparison.png',dpi=180)
report=dict(mesh_ground=out,elapsed_s=time.monotonic()-start,method='Same local RANSAC estimator, 80 uniform camera locations, actual fused meshes',limits=['Local ground consistency under a flat-ground prior, not surveyed absolute accuracy','Sparse reconstruction and viewpoint can bias selected local planes','Improved cross-sensor NN alone does not guarantee every mesh metric improves']);(NEW/'geometry/mesh-ground-comparison.json').write_text(json.dumps(report,indent=2))
