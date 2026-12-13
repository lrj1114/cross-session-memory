"""Verify image/depth correspondences across dates and revisits, not semantic identity.

Measurements use two independent depth maps and broad mutual SIFT support.
No loop or cross-date identity is forced from proximity alone.
"""
import json,time
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from audit_private_geometry_inputs import ROOT,OUT,SESSIONS,load,image
cv2.setNumThreads(4);cv2.setRNGSeed(29)
sift=cv2.SIFT_create(nfeatures=2200);matcher=cv2.BFMatcher(cv2.NORM_L2)
data={s:load(s) for s in SESSIONS};cache={}
def frame(s,i):
 key=(s,i)
 if key not in cache:
  d,K,_,ts,T=data[s];rgb,depth=image(d,i);kp,des=sift.detectAndCompute(cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY),None);cache[key]=(rgb,depth,np.array([p.pt for p in kp]),des)
 return cache[key]
def depth_points(depth,pixels,K):
 xy=np.rint(pixels).astype(int);xy[:,0]=np.clip(xy[:,0],1,depth.shape[1]-2);xy[:,1]=np.clip(xy[:,1],1,depth.shape[0]-2);patch=np.array([depth[xy[:,1]+j,xy[:,0]+i] for i in [-1,0,1] for j in [-1,0,1]]);valid=(patch>.35)&(patch<7)&np.isfinite(patch);good=(valid.sum(0)>=7)&((patch.max(0)-patch.min(0))<.12);z=np.median(patch,axis=0);return np.column_stack(((pixels[:,0]-K[0,2])*z/K[0,0],(pixels[:,1]-K[1,2])*z/K[1,1],z)),good
def rigid(A,B):
 ca=A.mean(0);cb=B.mean(0);u,_,vt=np.linalg.svd((A-ca).T@(B-cb));R=vt.T@u.T
 if np.linalg.det(R)<0:vt[-1]*=-1;R=vt.T@u.T
 T=np.eye(4);T[:3,:3]=R;T[:3,3]=cb-R@ca;return T
def verify(sa,ia,sb,ib,matched_pixels=None):
 ra,da,pa,fa=frame(sa,ia);rb,db,pb,fb=frame(sb,ib)
 if matched_pixels is None:
  if fa is None or fb is None:return None
  ab=matcher.knnMatch(fa,fb,k=2);ba=matcher.knnMatch(fb,fa,k=2);reverse={m[0].queryIdx:m[0].trainIdx for m in ba if len(m)==2 and m[0].distance<.72*m[1].distance};matches=[m[0] for m in ab if len(m)==2 and m[0].distance<.72*m[1].distance and reverse.get(m[0].trainIdx)==m[0].queryIdx]
  if len(matches)<30:return None
  p=pa[[m.queryIdx for m in matches]];q=pb[[m.trainIdx for m in matches]]
 else:p,q=matched_pixels
 Ka=data[sa][1];Kb=data[sb][1];A,ga=depth_points(da,p,Ka);B,gb=depth_points(db,q,Kb);valid=ga&gb;A=A[valid];B=B[valid];p=p[valid];q=q[valid]
 if len(A)<25:return None
 ok,r,t,ids=cv2.solvePnPRansac(A,q,Kb,None,iterationsCount=1200,reprojectionError=2.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
 if not ok or ids is None or len(ids)<25:return None
 ids=ids[:,0];R=cv2.Rodrigues(r)[0];err=np.linalg.norm(A@R.T+t.ravel()-B,axis=1);ids=ids[err[ids]<.12]
 if len(ids)<25 or np.ptp(p[ids,0])<120 or np.ptp(p[ids,1])<70:return None
 T=rigid(A[ids],B[ids]);err=np.linalg.norm(A@T[:3,:3].T+T[:3,3]-B,axis=1);ids=np.flatnonzero(err<.10)
 if len(ids)<25:return None
 T=rigid(A[ids],B[ids]);res=np.linalg.norm(A[ids]@T[:3,:3].T+T[:3,3]-B[ids],axis=1);projected,_=cv2.projectPoints(A[ids],Rotation.from_matrix(T[:3,:3]).as_rotvec(),T[:3,3],Kb,None);px=np.linalg.norm(projected[:,0]-q[ids],axis=1)
 if np.median(res)>.05 or np.median(px)>2:return None
 Ta=data[sa][4][ia];Tb=data[sb][4][ib];pred=np.linalg.inv(Tb)@Ta;worlda=A[ids]@Ta[:3,:3].T+Ta[:3,3];worldb=B[ids]@Tb[:3,:3].T+Tb[:3,3]
 return dict(sa=sa,sb=sb,a=int(ia),b=int(ib),T_b_a=T.tolist(),inliers=len(ids),median_3d_error_m=float(np.median(res)),median_reprojection_px=float(np.median(px)),old_translation_residual_m=float(np.linalg.norm(pred[:3,3]-T[:3,3])),old_rotation_residual_deg=float(np.degrees(Rotation.from_matrix(pred[:3,:3].T@T[:3,:3]).magnitude())),position_a=Ta[:3,3].tolist(),position_b=Tb[:3,3].tolist(),world_points_a=worlda.tolist(),world_points_b=worldb.tolist(),pixels_a=p[ids].tolist(),pixels_b=q[ids].tolist(),manual_semantic_verified=False)

def run():
 start=time.monotonic();report={'cross_date':[],'revisits':{},'attempted':{},'limits':['Geometric features, not manually identified physical objects','Near-pose candidate retrieval can miss large drifts','No claim of independently surveyed ground truth']}
 for sa,sb in [(SESSIONS[0],SESSIONS[1]),(SESSIONS[0],SESSIONS[2])]+[(s,s) for s in SESSIONS]:
  ta=data[sa][4];tb=data[sb][4];tsa=data[sa][3];tsb=data[sb][3];candidates=set();step=50 if sa!=sb else 30
  for ia in range(0,len(ta),step):
   ids=np.arange(0,len(tb),step);dist=np.linalg.norm(tb[ids,:3,3]-ta[ia,:3,3],axis=1);cos=tb[ids,:3,2]@ta[ia,:3,2];valid=(dist<6)&(cos>.65)
   if sa==sb:valid&=(np.abs(tsb[ids]-tsa[ia])>35)&(ids>ia)
   js=ids[valid][np.argsort(dist[valid])[:2]]
   for ib in js:candidates.add((ia,int(ib)))
  accepted=[]
  for n,(ia,ib) in enumerate(sorted(candidates)):
   e=verify(sa,ia,sb,ib)
   if e:accepted.append(e)
   if n%30==0:print(sa,sb,n,'/',len(candidates),'verified',len(accepted),flush=True)
  key=sa+'_'+sb;report['attempted'][key]=len(candidates)
  if sa==sb:report['revisits'][sa]=accepted
  else:report['cross_date']+=accepted
  report['elapsed_s']=time.monotonic()-start;(OUT/'landmark-checks.json').write_text(json.dumps(report,indent=2))
 print('Completed',len(report['cross_date']),'cross-date checks; revisits',{k:len(v) for k,v in report['revisits'].items()},flush=True)
if __name__=='__main__':run()
