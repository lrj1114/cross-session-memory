import sys,json,numpy as np
sys.path.insert(0,'/home/jialianzheng/daaam-tools')
from audit_private_geometry_inputs import *
from scipy.spatial import cKDTree
cal=json.load(open(OUT/'depth-lidar-refinement/refinement-report.json'));X=np.array(cal['T_body_camera']);lag=cal['time_offset_s'];results={}
for sid in SESSIONS:
 d,K,intr,ts,poses=load(sid);body,bt,rows=body_interp(sid);stats={str(r):[] for r in [(0.3,5),(5,8),(8,10),(10,12),(12,16)]}
 for i in np.linspace(20,len(ts)-30,20,dtype=int):
  _,dep=image(d,i);v,u=np.mgrid[0:dep.shape[0]:12,0:dep.shape[1]:12];z=dep[::12,::12];T=body(ts[i]+lag)[0]@X;near=np.argmin(abs(bt-ts[i]-lag));cloud=np.concatenate([np.load(Path('/home/jialianzheng/demo-l3')/sid/'lidar/frames'/rows[j]['frame_file'])['points'] for j in range(max(0,near-4),min(len(rows),near+5))]);tree=cKDTree(cloud)
  for lo,hi in [(0.3,5),(5,8),(8,10),(10,12),(12,16)]:
   m=(z>=lo)&(z<hi)
   if m.sum()<10:continue
   zz=z[m];P=np.column_stack(((u[m]-K[0,2])*zz/K[0,0],(v[m]-K[1,2])*zz/K[1,1],zz));P=P@T[:3,:3].T+T[:3,3];dist,_=tree.query(P,workers=2);stats[str((lo,hi))].append(dict(frame=int(i),n=int(m.sum()),median_m=float(np.median(dist)),p90_m=float(np.percentile(dist,90)),within_30cm=float(np.mean(dist<.3))))
 results[sid]={k:dict(frames=len(v),median_of_frame_medians_m=float(np.median([r['median_m'] for r in v])) if v else None,median_fraction_within30cm=float(np.median([r['within_30cm'] for r in v])) if v else None,per_frame=v) for k,v in stats.items()};print(sid,{k:{x:y for x,y in v.items() if x!='per_frame'} for k,v in results[sid].items()},flush=True)
(OUT/'depth-range-check.json').write_text(json.dumps(results,indent=2))
