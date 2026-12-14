"""Per-frame depth coverage and occlusion-aware adjacent-view depth projection audit."""
import json
import numpy as np,cv2
from pathlib import Path
from audit_private_geometry_inputs import ROOT,OUT,SESSIONS,load,image

def check(d,K,Ta,Tb,i,j):
 rgb,dep=image(d,i);_,other=image(d,j);v,u=np.mgrid[0:dep.shape[0]:5,0:dep.shape[1]:5];z=dep[::5,::5];good=(z>.35)&(z<7);z=z[good];P=np.column_stack(((u[good]-K[0,2])*z/K[0,0],(v[good]-K[1,2])*z/K[1,1],z));T=np.linalg.inv(Tb)@Ta;P=P@T[:3,:3].T+T[:3,3];front=P[:,2]>.1;P=P[front];u=np.rint(P[:,0]/P[:,2]*K[0,0]+K[0,2]).astype(int);v=np.rint(P[:,1]/P[:,2]*K[1,1]+K[1,2]).astype(int);inside=(u>=1)&(u<dep.shape[1]-1)&(v>=1)&(v<dep.shape[0]-1);P=P[inside];u=u[inside];v=v[inside];measured=other[v,u];valid=(measured>.35)&(measured<7);# Only exclude clear foreground occlusion. Do not filter by agreement magnitude.
 visible=valid&(measured>=P[:,2]-.2);res=np.abs(measured[visible]-P[visible,2]);return dict(projected_points=len(P),supported_points=len(res),median_abs_depth_m=float(np.median(res)) if len(res) else None,p90_abs_depth_m=float(np.percentile(res,90)) if len(res) else None), (u[visible],v[visible],res)

def run():
 reports={}
 for sid in SESSIONS:
  d,K,_,ts,poses=load(sid);new=np.loadtxt(OUT/'candidate-data'/sid/'pose/poses-aligned.txt').reshape(-1,4,4);rows=[]
  for i in range(0,239):
   rgb,dep=image(d,i);r=dict(frame=i,timestamp=ts[i],raw_nonzero_fraction=float(np.mean(dep>0)),usable_fraction=float(np.mean((dep>=.25)&(dep<=8))))
   for name,T in [('previous',poses),('candidate',new)]:
    r[name],(u,v,res)=check(d,K,T[i],T[i+1],i,i+1)
    if sid==SESSIONS[-1] and i==100:
     img,_=image(d,i+1);colors=cv2.applyColorMap(np.clip(res/.3*255,0,255).astype(np.uint8),cv2.COLORMAP_TURBO).reshape(-1,3)
     for x,y,c in zip(u,v,colors):cv2.circle(img,(int(x),int(y)),2,tuple(int(z) for z in c),-1)
     cv2.imwrite(str(OUT/('projection-'+name+'.png')),img)
   rows.append(r)
  reports[sid]=dict(frames=239,per_frame=rows,previous_median=float(np.median([r['previous']['median_abs_depth_m'] for r in rows if r['previous']['median_abs_depth_m'] is not None])),candidate_median=float(np.median([r['candidate']['median_abs_depth_m'] for r in rows if r['candidate']['median_abs_depth_m'] is not None])))
  print(sid,reports[sid]['previous_median'],reports[sid]['candidate_median'],flush=True)
 (OUT/'projection-audit.json').write_text(json.dumps(dict(sessions=reports,metric='Adjacent frame projected depth residual; obvious foreground occlusion excluded, sampling stride5; not survey accuracy',limits=['Adjacent consistency cannot detect common global drift','Depth holes, dynamic people and remaining occlusion affect residuals']),indent=2))
if __name__=='__main__':run()
