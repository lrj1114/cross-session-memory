"""Version-pinned cross-date registration; masked dual-depth anchors and spatial holdouts."""
import argparse,json,os,hashlib,time,fcntl
from pathlib import Path
os.environ.setdefault('TORCH_HOME','/home/jialianzheng/daaam-runtime/models/lightglue')
import numpy as np, cv2, torch
from scipy.spatial.transform import Rotation
from lightglue import SuperPoint,LightGlue
from lightglue.utils import load_image
from ultralytics import YOLO
from find_rgbd_loops import make_intr,verify
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--only');p.add_argument('--topk',type=int,default=8);p.add_argument('--self-loop',action='store_true');p.add_argument('--local-motion',action='store_true');p.add_argument('--global-neighbors',action='store_true');p.add_argument('--frame-range',type=int,nargs=2);a=p.parse_args()
manifest=json.loads((a.root/'input-manifest.json').read_text());ref=manifest['reference'];base=Path('/home/jialianzheng/daaam-runtime');torch.set_num_threads(3);cv2.setNumThreads(3);cv2.setRNGSeed(71)
def dump(path,data):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(path)
def load(sid):
 d=Path(manifest['sessions'][sid]['dataset']);assert hashlib.sha256((d/'pose/poses.txt').read_bytes()).hexdigest()==manifest['sessions'][sid]['pose_sha256']
 dense=a.root/'features'/(sid+'.npz')
 if dense.exists():
  f=np.load(dense);assert str(d)==str(f['dataset']);fs=f['features'];fs=fs/np.linalg.norm(fs,axis=1,keepdims=True)
  return {'d':d,'P':np.loadtxt(d/'pose/poses.txt').reshape(-1,4,4),'intr':make_intr(json.loads((d/'camera_info.json').read_text())),'ix':f['frames'].tolist(),'clip':fs,'cache':{}}
 old=base/'all-sessions-20261106'/sid/'droid-dataset';f=np.load(base/'recovery-quality-20261110/registration'/f'{sid}-images.npz');ot=np.array(json.loads((old/'timestamps.json').read_text()));nt=np.array(json.loads((d/'timestamps.json').read_text()));ix=[];features=[]
 for k,i in enumerate(f['frames']):
  j=int(np.argmin(abs(nt-ot[i])))
  if abs(nt[j]-ot[i])>.001:continue
  x=old/'rgb'/f'{i:06d}.png';y=d/'rgb'/f'{j:06d}.png'
  if x.resolve()!=y.resolve():assert hashlib.sha256(x.read_bytes()).digest()==hashlib.sha256(y.read_bytes()).digest()
  ix.append(j);features.append(f['features'][k])
 fs=np.array(features);fs/=np.linalg.norm(fs,axis=1,keepdims=True)
 return {'d':d,'P':np.loadtxt(d/'pose/poses.txt').reshape(-1,4,4),'intr':make_intr(json.loads((d/'camera_info.json').read_text())),'ix':ix,'clip':fs,'cache':{}}
extractor=SuperPoint(max_num_keypoints=2048).eval().cuda();matcher=LightGlue(features='superpoint',mp=True).eval().cuda();detector=YOLO(str(base/'models/yolo11n.pt'))
def frame(D,i):
 if i not in D['cache']:
  path=D['d']/'rgb'/f'{i:06d}.png';f=extractor.extract(load_image(path).cuda(),resize=640);boxes=detector.predict(str(path),device=0,conf=.20,verbose=False)[0].boxes
  b=boxes.xyxy.cpu().numpy();c=boxes.cls.cpu().numpy();b=b[np.isin(c,[0,1,2,3,5,6,7,14,15,16,17,18,19,20,21,22,23])];uv=f['keypoints'][0].cpu().numpy();valid=np.ones(len(uv),bool)
  for x1,y1,x2,y2 in b:valid &= ~((uv[:,0]>=x1-8)&(uv[:,0]<=x2+8)&(uv[:,1]>=y1-8)&(uv[:,1]<=y2+8))
  if a.global_neighbors and len(D['cache'])>=16:D['cache'].pop(next(iter(D['cache'])))
  D['cache'][i]=(f,uv,valid,np.load(D['d']/'depth'/f'{i:06d}.npy'))
 return D['cache'][i]
def estimate(es,P):
 # Each anchor supplies an independent SE(3) observation. Fit orientation and translation, without scale.
 Ts=np.array([e['T_reference_session'] for e in es]);R=Rotation.from_matrix(Ts[:,:3,:3]).mean().as_matrix();X=np.array([P[e['target_frame'],:3,3] for e in es]);Y=np.array([e['target_pose_in_reference'] for e in es])[:,:3,3];T=np.eye(4);T[:3,:3]=R;T[:3,3]=np.median(Y-X@R.T,axis=0);return T
R=load(ref)
pool={s:load(s) for s in manifest['sessions']} if a.global_neighbors else {}
if pool:
 global_keys=[(s,i) for s,D in pool.items() for i in D['ix']]
 global_clip=np.concatenate([D['clip'] for D in pool.values()])
with torch.inference_mode():
 for sid in sorted(s for s in manifest['sessions'] if (a.global_neighbors or a.self_loop or a.local_motion or s!=ref) and (not a.only or s==a.only))[a.shard::a.shards]:
  lock=(a.root/(sid+'.lock')).open('a')
  try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:continue
  path=a.root/(sid+'.json')
  if path.exists() and json.loads(path.read_text()).get('completed'):continue
  started=time.monotonic();D=pool[sid] if a.global_neighbors else load(sid);pair_reference=sid if a.self_loop or a.local_motion else ref
  if a.self_loop or a.local_motion:R=D
  timestamps=np.array(json.loads((D['d']/'timestamps.json').read_text()))
  sim=None if a.local_motion else D['clip']@(global_clip if a.global_neighbors else R['clip']).T;es=[];checked=0
  bounds=a.frame_range or [10,len(D['P'])]
  for k,j in enumerate(range(max(10,bounds[0]),min(len(D['P']),bounds[1]),10) if a.local_motion else D['ix']):
   fj,y,vy,dy=frame(D,j)
   if a.global_neighbors:
    ranked=[];per_date={}
    for n in np.argsort(sim[k])[::-1]:
     s,i=global_keys[n]
     if s==sid or per_date.get(s,0)>=2:continue
     ranked.append((s,i));per_date[s]=per_date.get(s,0)+1
     if len(ranked)>=a.topk:break
   else:ranked=[j-10,j-20] if a.local_motion else [R['ix'][l] for l in np.argsort(sim[k])[::-1]]
   if a.self_loop:ranked=[i for i in ranked if timestamps[j]-timestamps[i]>30]
   for i in ranked[:a.topk]:
    if a.global_neighbors:
     pair_reference,i=i;R=pool[pair_reference]
    if i<0:continue
    fi,x,vx,dx=frame(R,i);m=matcher({'image0':fi,'image1':fj})['matches'][0].cpu().numpy();checked+=1
    m=m[vx[m[:,0]]&vy[m[:,1]]]
    if len(m)<30:continue
    e=verify(x[m[:,0]],y[m[:,1]],dx,dy,R['intr'],min_pnp_ratio=.25,intr_b=D['intr'])
    if e and a.local_motion:
     reverse=verify(y[m[:,1]],x[m[:,0]],dy,dx,D['intr'],min_pnp_ratio=.25,intr_b=R['intr'])
     if not reverse:continue
     cycle=np.array(reverse['T_b_a'])@np.array(e['T_b_a'])
     if np.linalg.norm(cycle[:3,3])>.03 or Rotation.from_matrix(cycle[:3,:3]).magnitude()>np.deg2rad(.5):continue
     e['bidirectional_verified']=True
    if e:
     Q=R['P'][i]@np.linalg.inv(e['T_b_a']);e.update(reference_frame=int(i),target_frame=int(j),reference_session=pair_reference,target_pose_in_reference=Q.tolist(),T_reference_session=(Q@np.linalg.inv(D['P'][j])).tolist(),movable_boxes_excluded=True);es.append(e)
   if k%10==0:print(sid,k,len(es),flush=True)
  # One strongest anchor per target image; repeated nearby images form a single holdout region.
  best={}
  for e in es:
   j=e['target_frame']
   if j not in best or e['inliers']>best[j]['inliers']:best[j]=e
  anchors=list(best.values());result={'session_id':sid,'reference':pair_reference,'completed':True,'alignment_gate_passed':False,'anchors':es,'unique_target_frames':len(anchors),'checked_pairs':checked,'pose_sha256':manifest['sessions'][sid]['pose_sha256'],'reference_pose_sha256':manifest['sessions'][pair_reference]['pose_sha256'],'limits':['Estimated reference, not surveyed ground truth','Movable-class masks do not guarantee static background','No object identity or disappearance confirmation']}
  if len(anchors)>=4 and not a.global_neighbors:
   T=estimate(anchors,D['P']);X=np.array([D['P'][e['target_frame'],:3,3] for e in anchors]);Y=np.array([e['target_pose_in_reference'] for e in anchors])[:,:3,3];err=np.linalg.norm(X@T[:3,:3].T+T[:3,3]-Y,axis=1)
   # Fixed 20 m cells; omit a 10 m buffer around each held-out cell from fitting.
   cells=np.floor(X[:,:2]/20).astype(int);groups=[np.flatnonzero(np.all(cells==cell,axis=1)).tolist() for cell in np.unique(cells,axis=0)]
   held=[]
   for g in groups:
    train=[e for n,e in enumerate(anchors) if n not in g and np.min(np.linalg.norm(X[n]-X[g],axis=1))>=10]
    if len(train)<3:continue
    H=estimate(train,D['P']);errors=np.linalg.norm(X[g]@H[:3,:3].T+H[:3,3]-Y[g],axis=1);held.extend(errors.tolist())
   span=float(np.max(np.linalg.norm(X[:,None]-X[None,:],axis=2)))
   passed=bool(len(groups)>=3 and len(held)==len(X) and span>=30 and max(held)<.3)
   result.update(T_reference_session=T.tolist(),fit_median_m=float(np.median(err)),fit_max_m=float(max(err)),spatial_groups=len(groups),spatial_span_m=span,heldout_errors_m=held,alignment_gate_passed=passed)
  result['elapsed_s']=time.monotonic()-started;dump(path,result);print('DONE',sid,len(anchors),result.get('fit_median_m'),result['alignment_gate_passed'],flush=True)
  del D;torch.cuda.empty_cache()
