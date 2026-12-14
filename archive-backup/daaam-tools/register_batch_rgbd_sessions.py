"""Cross-date rigid alignment from retrieved RGB-D images, with held-out image pairs.
No LiDAR, ground-plane, forced loop closure or scale fitting is used.
"""
from pathlib import Path
import argparse,json,time
import numpy as np,cv2
from PIL import Image
from daaam.utils.embedding import CLIPHandler
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:7');p.add_argument('--reference',default='20260827_151638');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2);cv2.setRNGSeed(791)
B=Path('/home/jialianzheng/daaam-runtime/all-sessions-20261106');sids=sorted(json.loads((B/'plan.json').read_text())['sessions']);ref=a.reference;rng=np.random.default_rng(791)
def dump(p,d):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False));t.replace(p)
clip=CLIPHandler(model_name='ViT-B-16',pretrained='/home/jialianzheng/daaam-runtime/models/clip-verified/ViT-B-16-state.pt',device=a.device)
sift=cv2.SIFT_create(nfeatures=2000);matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=50));cache={}
def load(sid):
 d=B/sid/'droid-dataset';ts=np.array(json.loads((d/'timestamps.json').read_text()));K=np.array(json.loads((d/'camera_info.json').read_text())['intrinsics']);T=np.loadtxt(d/'pose/poses.txt').reshape(-1,4,4);ix=np.unique(np.r_[np.linspace(0,len(ts)-1,96,dtype=int),[10,40,80,120,180,240]])
 path=a.output/(sid+'-images.npz')
 if path.exists():f=np.load(path);features=f['features']
 else:
  images=[Image.open(d/'rgb'/f'{i:06d}.png').convert('RGB') for i in ix];features=clip.extract_image_features(images,batch_size=32);np.savez(path,frames=ix,features=features)
 return d,K,T,ix,features
D={sid:load(sid) for sid in sids}
def frame(sid,i):
 key=(sid,int(i))
 if key not in cache:
  d,K,T,_,_=D[sid];gray=cv2.imread(str(d/'rgb'/f'{i:06d}.png'),0);kp,des=sift.detectAndCompute(gray,None);uv=np.array([k.pt for k in kp]);depth=np.load(d/'depth'/f'{i:06d}.npy');x=np.clip(np.rint(uv[:,0]).astype(int),0,depth.shape[1]-1);y=np.clip(np.rint(uv[:,1]).astype(int),0,depth.shape[0]-1);z=depth[y,x];valid=np.isfinite(z)&(z>.4)&(z<7);spread=cv2.dilate(depth,np.ones((3,3),np.uint8))-cv2.erode(depth,np.ones((3,3),np.uint8));valid &= spread[y,x]<.15;P=np.c_[(uv[:,0]-K[0,2])*z/K[0,0],(uv[:,1]-K[1,2])*z/K[1,1],z];world=P@T[i,:3,:3].T+T[i,:3,3];cache[key]=(uv,des,world,valid)
 return cache[key]
def correspond(sid,i,j):
 ua,da,pa,va=frame(sid,i);ub,db,pb,vb=frame(ref,j)
 if da is None or db is None or len(da)<4 or len(db)<4:return None
 forward=matcher.knnMatch(da,db,k=2);reverse=matcher.knnMatch(db,da,k=2);rev={m.queryIdx:m.trainIdx for m,n in reverse if m.distance<.75*n.distance};pairs=[(m.queryIdx,m.trainIdx) for m,n in forward if m.distance<.75*n.distance and rev.get(m.trainIdx)==m.queryIdx and va[m.queryIdx] and vb[m.trainIdx]]
 if len(pairs)<12:return None
 ii,jj=np.array(pairs).T
 return pa[ii],pb[jj],ua[ii],ub[jj]
def rigid(P,Q):
 pc=P.mean(0);qc=Q.mean(0);u,s,v=np.linalg.svd((P-pc).T@(Q-qc));R=v.T@u.T
 if np.linalg.det(R)<0:v[-1]*=-1;R=v.T@u.T
 T=np.eye(4);T[:3,:3]=R;T[:3,3]=qc-R@pc;return T
results=[]
for sid in sids:
 path=a.output/(sid+'.json')
 if path.exists():results.append(json.loads(path.read_text()));continue
 if sid==ref:r={'session_id':sid,'reference':ref,'T_reference_session':np.eye(4).tolist(),'alignment_gate_passed':True,'reference_identity':True,'human_landmarks_verified':False}
 else:
  _,_,poses,ix,f=D[sid];_,_,_,jx,rf=D[ref];sim=f@rf.T;pairs=[];cloudA=[];cloudB=[];groups=[]
  for k,i in enumerate(ix):
   for l in np.argsort(sim[k])[-3:][::-1]:
    if sim[k,l]<.75:continue
    j=int(jx[l]);found=correspond(sid,int(i),j)
    if found is None:continue
    A,C,ua,ub=found
    if len(A)>100:pick=np.linspace(0,len(A)-1,100,dtype=int);A,C,ua,ub=A[pick],C[pick],ua[pick],ub[pick]
    group=len(pairs);pairs.append({'source_frame':int(i),'reference_frame':j,'image_similarity':float(sim[k,l]),'correspondences':len(A),'partition':'holdout' if k%4==3 else 'train'});cloudA.extend(A);cloudB.extend(C);groups.extend([group]*len(A))
  P=np.array(cloudA);Q=np.array(cloudB);G=np.array(groups,dtype=int);held=np.array([pairs[g]['partition']=='holdout' for g in G]);train=~held;best=None;bestn=0
  if train.sum()>=30 and held.sum()>=20:
   options=np.flatnonzero(train)
   for it in range(1600):
    ids=rng.choice(options,3,replace=False)
    if np.linalg.norm(np.cross(P[ids[1]]-P[ids[0]],P[ids[2]]-P[ids[0]]))<.03:continue
    T=rigid(P[ids],Q[ids]);err=np.linalg.norm(P@T[:3,:3].T+T[:3,3]-Q,axis=1);n=int(np.count_nonzero((err<.18)&train))
    if n>bestn:best,bestn=T,n
   if best is not None:
    for _ in range(4):
     err=np.linalg.norm(P@best[:3,:3].T+best[:3,3]-Q,axis=1);mask=(err<.20)&train
     if mask.sum()<10:break
     best=rigid(P[mask],Q[mask])
  r={'session_id':sid,'reference':ref,'alignment_gate_passed':False,'human_landmarks_verified':False,'method':'CLIP image retrieval + mutual SIFT ratio matches + RGB-D 3D rigid RANSAC; held-out source frames excluded from fit','image_pairs':pairs,'scale_fitted':False}
  if best is not None:
   err=np.linalg.norm(P@best[:3,:3].T+best[:3,3]-Q,axis=1);goodpairs=[]
   for n,pair in enumerate(pairs):
    e=err[G==n];pair.update(median_residual_m=float(np.median(e)),inlier_fraction_20cm=float(np.mean(e<.2)))
    if pair['partition']=='holdout' and np.median(e)<.2 and np.mean(e<.2)>.55:goodpairs.append(pair)
   loc=np.array([poses[pair['source_frame'],:3,3] for pair in goodpairs]);spread=float(np.max(np.linalg.norm(loc[:,None]-loc[None,:],axis=2))) if len(loc)>1 else 0;distinct=len(set(p['source_frame'] for p in goodpairs));fraction=float(np.mean(err[held]<.2));gate=bool(distinct>=3 and spread>=5 and fraction>=.35 and np.median(err[held])<.35)
   r.update(T_reference_session=best.tolist(),train_inliers=int(np.sum((err<.2)&train)),heldout_correspondences=int(held.sum()),heldout_median_m=float(np.median(err[held])),heldout_p90_m=float(np.percentile(err[held],90)),heldout_fraction_20cm=fraction,heldout_good_source_frames=distinct,heldout_camera_spread_m=spread,alignment_gate_passed=gate)
   np.savez(a.output/(sid+'-correspondences.npz'),source=P,reference=Q,image_pair=G,holdout=held,residual=err)
  else:r['reason']='Insufficient consistent independent depth-supported visual correspondences'
  # Native candidates remain in their own coordinate namespace if the gate fails.
 dump(path,r);results.append(r);dump(a.output/'summary.json',{'reference':ref,'sessions':results,'accepted':sum(x['alignment_gate_passed'] for x in results),'limits':['Internal geometric verification, not surveyed absolute accuracy','No physical object identity confirmation','Unaccepted transforms are proposals only and never used for cross-session identity or absence']});print(sid,r['alignment_gate_passed'],r.get('heldout_median_m'),r.get('heldout_good_source_frames'),flush=True)
