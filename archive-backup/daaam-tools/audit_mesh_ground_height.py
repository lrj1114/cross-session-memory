"""Measure local floor height from fused meshes, without selecting points by zero height."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from sklearn.linear_model import RANSACRegressor,LinearRegression
ROOT=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');sets=[('previous_visual_odometry',Path('/home/jialianzheng/daaam-runtime/trajectory-fix-20261030/map'),Path('/home/jialianzheng/daaam-runtime/trajectory-fix-20261030/data')),('corrected_lidar_camera',ROOT/'maps/20260827_151638',ROOT/'datasets/20260827_151638')];sets.extend([(name,ROOT/'maps'/name,ROOT/'datasets'/name) for name in ['20260911_151539','20260914_111154']]);reports={}
for label,folder,data in sets:
 with (folder/'hydra_output/backend/mesh.ply').open() as f:
  for line in f:
   if line.startswith('element vertex '):n=int(line.split()[-1])
   if line.strip()=='end_header':break
  points=np.loadtxt(f,max_rows=n)[:,:3]
 poses=np.loadtxt(data/'pose/poses.txt').reshape(-1,4,4)[:,:3,3];tree=cKDTree(points[:,:2]);measurements=[]
 for i in np.linspace(50,len(poses)-51,80,dtype=int):
  camera=poses[i];idx=tree.query_ball_point(camera[:2],2.5);P=points[idx];P=P[(P[:,2]<camera[2]-.55)&(P[:,2]>camera[2]-2.2)]
  if len(P)<50:continue
  fit=RANSACRegressor(estimator=LinearRegression(),min_samples=3,residual_threshold=.07,max_trials=100,random_state=11).fit(P[:,:2],P[:,2]);slope=fit.estimator_.coef_
  if np.linalg.norm(slope)>.35 or fit.inlier_mask_.sum()<30:continue
  floor=float(fit.predict(camera[:2][None])[0]);measurements.append(dict(frame=int(i),floor_z_m=floor,inlier_fraction=float(fit.inlier_mask_.mean())))
 z=np.array([x['floor_z_m'] for x in measurements]);reports[label]=dict(samples=len(z),local_floor_z_span_m=float(np.ptp(z)),local_floor_z_p05_p95_m=np.percentile(z,[5,95]).tolist(),local_floor_z_p95_range_m=float(np.percentile(z,95)-np.percentile(z,5)),camera_z_span_m=float(np.ptp(poses[:,2])),measurements=measurements)
 print(label,{k:v for k,v in reports[label].items() if k!='measurements'},flush=True)
(ROOT/'mesh-height-validation.json').write_text(json.dumps(reports,indent=2))
