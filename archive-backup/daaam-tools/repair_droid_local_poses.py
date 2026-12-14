"""Metric RGB-D pose-graph repair of independently flagged non-keyframe failures.
No endpoint closure, flat ground, guessed velocity or coordinate interpolation.
Fit uses SIFT+dual depth PnP, spatially held-out features are evaluated separately.
"""
from pathlib import Path
import argparse,json,sys,time,hashlib,traceback
import numpy as np,cv2
from scipy.spatial.transform import Rotation
sys.path.append('/home/jialianzheng/daaam-runtime/env/lib/python3.12/site-packages')
import gtsam
p=argparse.ArgumentParser();p.add_argument('--session',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--reuse',type=Path);p.add_argument('--relax-keyframes',action='store_true');p.add_argument('--trigger-speed',type=float,default=5.);p.add_argument('--gate-validation',action='store_true');p.add_argument('--learned-fallback',action='store_true');p.add_argument('--keyframe-odometry',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
B=Path('/home/jialianzheng/daaam-runtime/all-sessions-20261106');root=B/a.session;data=root/'droid-dataset';old=np.loadtxt(data/'pose/poses.txt').reshape(-1,4,4);ts=np.array(json.loads((data/'timestamps.json').read_text()));K=np.array(json.loads((data/'camera_info.json').read_text())['intrinsics']);N=len(ts);cv2.setNumThreads(3);cv2.setRNGSeed(1911)
run=next(p for p in root.glob('droid-*') if (p/'keyframes.npz').exists());kf=np.load(run/'keyframes.npz')['frame_indices'].astype(int);dt=np.diff(ts);v=np.linalg.norm(np.diff(old[:,:3,3],axis=0),axis=1)/dt;bad=np.flatnonzero(v>a.trigger_speed)
assert len(bad)>0 and (a.relax_keyframes or not any(int(i+1) in kf for i in bad)),'This repair is specifically for non-keyframe failures; investigate keyframe corruption separately'
sift=cv2.SIFT_create(nfeatures=4000,contrastThreshold=.01);matcher=cv2.BFMatcher();cache={};learned={};edges=[];rejected=[];start=time.monotonic()
def save(name,obj):
 path=a.output/name;q=path.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2,allow_nan=False));q.replace(path)
def frame(i):
 if i not in cache:
  gray=cv2.imread(str(data/'rgb'/f'{i:06d}.png'),0);z=np.load(data/'depth'/f'{i:06d}.npy');kp,des=sift.detectAndCompute(gray,None);uv=np.array([k.pt for k in kp]);xy=np.rint(uv).astype(int);x=np.clip(xy[:,0],1,z.shape[1]-2);y=np.clip(xy[:,1],1,z.shape[0]-2);depth=z[y,x];spread=cv2.dilate(z,np.ones((3,3),np.uint8))-cv2.erode(z,np.ones((3,3),np.uint8));valid=np.isfinite(depth)&(depth>.35)&(depth<7)&(spread[y,x]<.20);P=np.c_[(uv[:,0]-K[0,2])*depth/K[0,0],(uv[:,1]-K[1,2])*depth/K[1,1],depth];cache[i]=(uv,des,P,valid,z)
 return cache[i]
def verify(i,j,mode='sift'):
 ua,da,A,va,za=frame(i);ub,db,C,vb,zb=frame(j)
 if mode=='sift':
  if da is None or db is None:return None
  m=matcher.knnMatch(da,db,k=2);back=matcher.knnMatch(db,da,k=2);rev={x.queryIdx:x.trainIdx for x,y in back if x.distance<.72*y.distance};pairs=[(x.queryIdx,x.trainIdx) for x,y in m if x.distance<.72*y.distance and rev.get(x.trainIdx)==x.queryIdx and va[x.queryIdx] and vb[x.trainIdx]]
  if len(pairs)<35:return None
  ii,jj=np.array(pairs).T;A=A[ii].astype('float64');C=C[jj].astype('float64');u=ua[ii].astype('float64');q=ub[jj].astype('float64')
 elif mode=='lightglue':
  import os,torch
  os.environ.setdefault('TORCH_HOME','/home/jialianzheng/daaam-runtime/models/lightglue')
  from lightglue import SuperPoint,LightGlue
  from lightglue.utils import load_image
  if 'extractor' not in learned:learned['extractor']=SuperPoint(max_num_keypoints=2048).eval().cuda();learned['matcher']=LightGlue(features='superpoint',mp=True).eval().cuda()
  with torch.inference_mode():
   for index in [i,j]:
    if index not in learned:learned[index]=learned['extractor'].extract(load_image(data/'rgb'/f'{index:06d}.png').cuda(),resize=640)
   matches=learned['matcher']({'image0':learned[i],'image1':learned[j]})['matches'][0].cpu().numpy();u=learned[i]['keypoints'][0,matches[:,0]].cpu().numpy().astype('float64');q=learned[j]['keypoints'][0,matches[:,1]].cpu().numpy().astype('float64')
  if len(u)<35:return None
  xy=np.rint(u).astype(int);qq=np.rint(q).astype(int);xy[:,0]=np.clip(xy[:,0],0,za.shape[1]-1);xy[:,1]=np.clip(xy[:,1],0,za.shape[0]-1);qq[:,0]=np.clip(qq[:,0],0,zb.shape[1]-1);qq[:,1]=np.clip(qq[:,1],0,zb.shape[0]-1);dz=za[xy[:,1],xy[:,0]];ez=zb[qq[:,1],qq[:,0]];valid=np.isfinite(dz)&np.isfinite(ez)&(dz>.35)&(dz<7)&(ez>.35)&(ez<7);u,q,dz,ez=u[valid],q[valid],dz[valid],ez[valid];A=np.c_[(u[:,0]-K[0,2])*dz/K[0,0],(u[:,1]-K[1,2])*dz/K[1,1],dz];C=np.c_[(q[:,0]-K[0,2])*ez/K[0,0],(q[:,1]-K[1,2])*ez/K[1,1],ez]
  if len(A)<35:return None
 else:
  ga=cv2.imread(str(data/'rgb'/f'{i:06d}.png'),0);gb=cv2.imread(str(data/'rgb'/f'{j:06d}.png'),0);mask=((za>.35)&(za<7)).astype('uint8')*255;points=cv2.goodFeaturesToTrack(ga,2200,.005,7,mask=mask)
  if points is None or len(points)<50:return None
  opts=dict(winSize=(31,31),maxLevel=4,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.005));track,ok,_=cv2.calcOpticalFlowPyrLK(ga,gb,points,None,**opts);back,bok,_=cv2.calcOpticalFlowPyrLK(gb,ga,track,None,**opts);valid=(ok[:,0]>0)&(bok[:,0]>0)&(np.linalg.norm(back[:,0]-points[:,0],axis=1)<.6);u=points[valid,0].astype('float64');q=track[valid,0].astype('float64');h,w=za.shape;inside=(q[:,0]>=3)&(q[:,0]<w-3)&(q[:,1]>=3)&(q[:,1]<h-3);u=u[inside];q=q[inside];xy=np.rint(u).astype(int);qq=np.rint(q).astype(int);dz=za[xy[:,1],xy[:,0]];ez=zb[qq[:,1],qq[:,0]];sa=cv2.dilate(za,np.ones((3,3),np.uint8))-cv2.erode(za,np.ones((3,3),np.uint8));sb=cv2.dilate(zb,np.ones((3,3),np.uint8))-cv2.erode(zb,np.ones((3,3),np.uint8));valid=np.isfinite(dz)&np.isfinite(ez)&(dz>.35)&(dz<7)&(ez>.35)&(ez<7)&(sa[xy[:,1],xy[:,0]]<.20)&(sb[qq[:,1],qq[:,0]]<.20);u,q,dz,ez=u[valid],q[valid],dz[valid],ez[valid];A=np.c_[(u[:,0]-K[0,2])*dz/K[0,0],(u[:,1]-K[1,2])*dz/K[1,1],dz];C=np.c_[(q[:,0]-K[0,2])*ez/K[0,0],(q[:,1]-K[1,2])*ez/K[1,1],ez]
  if len(A)<35:return None
 hold=(np.floor(u[:,0]/55).astype(int)+3*np.floor(u[:,1]/45).astype(int))%4==0;train=~hold;validation=hold&(np.floor(u[:,0]/55).astype(int)%2==0);test=hold&~validation
 if train.sum()<25 or hold.sum()<8:return None
 success,rv,tv,inliers=cv2.solvePnPRansac(A[train],q[train],K,None,iterationsCount=500,reprojectionError=2.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
 if not success or inliers is None or len(inliers)<20 or len(inliers)/train.sum()<.45:return None
 ids=np.flatnonzero(train)[inliers[:,0]];rv,tv=cv2.solvePnPRefineLM(A[ids],q[ids],K,None,rv,tv);R=cv2.Rodrigues(rv)[0];trans=A@R.T+tv.reshape(3);metric=np.linalg.norm(trans-C,axis=1);good=ids[metric[ids]<.12]
 if len(good)<20 or len(good)<len(ids)*.65:return None
 if np.ptp(u[good,0])<100 or np.ptp(u[good,1])<70:return None
 # PnP keeps the camera geometry; dual-depth consistency rejects moving/incorrect matches.
 rv,tv=cv2.solvePnPRefineLM(A[good],q[good],K,None,rv,tv);R=cv2.Rodrigues(rv)[0];T=np.eye(4);T[:3,:3]=R;T[:3,3]=tv[:,0];trans=A@R.T+tv.reshape(3);pix=trans[:,:2]/trans[:,2:];pred=pix@np.diag([K[0,0],K[1,1]])+K[:2,2];ep=np.linalg.norm(pred-q,axis=1);em=np.linalg.norm(trans-C,axis=1)
 testmask=test if a.gate_validation else hold
 if a.gate_validation and (validation.sum()<4 or test.sum()<4):return None
 val_gate=bool(np.median(ep[validation])<3 and np.median(em[validation])<.15 and np.mean((ep[validation]<4)&(em[validation]<.2))>=.55) if validation.any() else False
 heldpix=float(np.median(ep[testmask]));heldmetric=float(np.median(em[testmask]));heldfraction=float(np.mean((ep[testmask]<4)&(em[testmask]<.2)));angle=float(Rotation.from_matrix(R).magnitude());shift=float(np.linalg.norm(tv));span=float(ts[j]-ts[i])
 train_gate=bool(shift<=max(.15,5*span) and angle<=max(.12,2*span))
 if not train_gate:return None
 # Holdout is saved now; it is not used in RANSAC, pose fitting or factor weights.
 row={'matcher':mode,'validation_gate_passed':val_gate,'validation_n':int(validation.sum()),'independent_test_n':int(testmask.sum()),'a':i,'b':j,'T_b_a':T.tolist(),'matches':len(A),'training_inliers':len(good),'train_median_reprojection_px':float(np.median(ep[good])),'train_median_3d_m':float(np.median(em[good])),'holdout_n':int(hold.sum()),'holdout_median_reprojection_px':heldpix,'holdout_median_3d_m':heldmetric,'holdout_good_fraction':heldfraction,'holdout_gate_passed':bool(heldpix<3 and heldmetric<.15 and heldfraction>=.55),'shift_m':shift,'rotation_deg':float(np.degrees(angle))}
 np.savez_compressed(a.output/f'matches-{i}-{j}.npz',A=A,C=C,uv_a=u,uv_b=q,holdout=hold,test_holdout=testmask,validation=validation,train_inliers=good)
 return row
windows=[]
for i in bad:
 lo=int(kf[kf<=max(0,i-10)][-1]) if np.any(kf<=max(0,i-10)) else 0;hi=int(kf[kf>=min(N-1,i+11)][0]) if np.any(kf>=min(N-1,i+11)) else N-1
 if windows and lo<=windows[-1][1]+3:windows[-1][1]=max(hi,windows[-1][1])
 else:windows.append([lo,hi])
new=old.copy();parts=[];unconnected=[]
for wi,(lo,hi) in enumerate(windows):
 base=new.copy()
 print(a.session,'window',wi,lo,hi,flush=True);pairs=set()
 for i in range(lo,hi):
  for lag in [1,3,5]:
   if i+lag<=hi:pairs.add((i,i+lag))
 anchors=[int(i) for i in kf if lo<=i<=hi]
 for i in range(lo,hi+1):
  for anchor in sorted(anchors,key=lambda k:abs(k-i))[:2]:
   if i!=anchor and abs(i-anchor)<=45:pairs.add(tuple(sorted([i,anchor])))
 local=[]
 if a.reuse and any(lo<=e['a']<e['b']<=hi for e in json.loads((a.reuse/'measurements.json').read_text())['edges']):
  prior=json.loads((a.reuse/'measurements.json').read_text())
  for e in prior['edges']:
   if lo<=e['a']<e['b']<=hi:
    local.append(e);edges.append(e);name=f"matches-{e['a']}-{e['b']}.npz";(a.output/name).symlink_to((a.reuse/name).resolve())
 else:
  for n,(i,j) in enumerate(sorted(pairs)):
   e=verify(i,j)
   if e is None or (a.gate_validation and not e['validation_gate_passed']):e=verify(i,j,'lk')
   if e is not None and a.gate_validation and not e['validation_gate_passed']:e=None
   if e:local.append(e);edges.append(e)
   else:rejected.append({'a':i,'b':j,'reason':'insufficient distributed metric RGB-D training evidence'})
   if n%100==0:print('verified',len(local),'of',n+1,flush=True)
 save('measurements.json',{'session_id':a.session,'edges':edges,'rejected':rejected,'windows':windows})
 # Every node must connect to a keyframe through measured RGB-D edges.
 adj={i:set() for i in range(lo,hi+1)}
 for e in local:adj[e['a']].add(e['b']);adj[e['b']].add(e['a'])
 reached=set(anchors);queue=list(anchors)
 while queue:
  i=queue.pop()
  for j in adj[i]-reached:reached.add(j);queue.append(j)
 missing=sorted(set(adj)-reached)
 if missing and a.learned_fallback:
  print('learned matching fallback for',missing,flush=True)
  for i in missing:
   for j in range(max(lo,i-6),min(hi,i+6)+1):
    if j==i or j not in reached:continue
    e=None
    for mode in ['sift','lk','lightglue']:
     candidate=verify(min(i,j),max(i,j),mode)
     if candidate is not None and (not a.gate_validation or candidate['validation_gate_passed']):e=candidate;break
    if e is not None:local.append(e);edges.append(e);adj[i].add(j);adj[j].add(i)
  reached=set(anchors);queue=list(anchors)
  while queue:
   i=queue.pop()
   for j in adj[i]-reached:reached.add(j);queue.append(j)
  missing=sorted(set(adj)-reached);save('measurements.json',{'session_id':a.session,'edges':edges,'rejected':rejected,'windows':windows})
 unconnected.extend(missing)
 if missing:
  save('unconnected.json',{'frames':unconnected});raise RuntimeError('Frames lack verified RGB-D support: '+str(missing[:20]))
 graph=gtsam.NonlinearFactorGraph();initial=gtsam.Values()
 # Seed each previously unsupported pose through measured geometry, not its
 # corrupted dense filler estimate; this avoids a false robust-loss basin.
 seeds={lo:base[lo]} if a.keyframe_odometry else {i:base[i] for i in anchors};queue=list(seeds);by_node={i:[] for i in adj}
 for e in sorted(local,key=lambda e:e['train_median_3d_m']):
  Z=np.array(e['T_b_a']);by_node[e['a']].append((e['b'],np.linalg.inv(Z)));by_node[e['b']].append((e['a'],Z))
 if a.keyframe_odometry:
  for i,j in zip(anchors[:-1],anchors[1:]):
   Z=np.linalg.inv(base[i])@base[j];by_node[i].append((j,Z));by_node[j].append((i,np.linalg.inv(Z)))
 for i in queue:
  for j,Z in by_node[i]:
   if j not in seeds:seeds[j]=seeds[i]@Z;queue.append(j)
 for i in range(lo,hi+1):initial.insert(i,gtsam.Pose3(seeds[i]))
 # Keyframe observations are anchors, not a guessed end-to-end equality constraint.
 for i in anchors:
  if a.keyframe_odometry and i!=lo:continue
  sigmas=np.array([.002]*3+[.005]*3)
  if a.relax_keyframes:sigmas=np.array([.10]*3+[.50]*3) if i!=lo else np.ones(6)*1e-5
  graph.add(gtsam.PriorFactorPose3(i,gtsam.Pose3(base[i]),gtsam.noiseModel.Diagonal.Sigmas(sigmas)))
 if a.keyframe_odometry:
  for i,j in zip(anchors[:-1],anchors[1:]):
   Z=np.linalg.inv(base[i])@base[j];scale=np.sqrt(max(ts[j]-ts[i],.1));sigmas=np.array([.03]*3+[.10]*3)*scale;graph.add(gtsam.BetweenFactorPose3(i,j,gtsam.Pose3(Z),gtsam.noiseModel.Diagonal.Sigmas(sigmas)))
 for e in local:
  Z=np.linalg.inv(np.array(e['T_b_a']));sigma=max(.015,min(.08,e['train_median_3d_m']));base_noise=gtsam.noiseModel.Diagonal.Sigmas(np.array([.015]*3+[sigma]*3));noise=gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(1.345),base_noise);graph.add(gtsam.BetweenFactorPose3(e['a'],e['b'],gtsam.Pose3(Z),noise))
 params=gtsam.LevenbergMarquardtParams();params.setMaxIterations(100);params.setRelativeErrorTol(1e-7);before=float(graph.error(initial));fit=gtsam.LevenbergMarquardtOptimizer(graph,initial,params).optimize();after=float(graph.error(fit));assert np.isfinite(after) and after<=before+1e-8
 for i in range(lo,hi+1):new[i]=fit.atPose3(i).matrix()
 if a.relax_keyframes and hi<N-1:
  C=new[hi]@np.linalg.inv(base[hi]);new[hi+1:]=C@base[hi+1:]
 parts.append({'lo':lo,'hi':hi,'keyframe_anchors':anchors,'measurements':len(local),'objective_before':before,'objective_after':after})
# Evaluate held-out matches under the optimized absolute poses, not just each pair's PnP.
validation=[]
for e in edges:
 f=np.load(a.output/f"matches-{e['a']}-{e['b']}.npz");mask=f['test_holdout'] if a.gate_validation and 'test_holdout' in f else f['holdout'];A=f['A'][mask];Q=f['C'][mask];q=f['uv_b'][mask];row={'a':e['a'],'b':e['b'],'n':len(A)}
 for label,P in [('before',old),('after',new)]:
  T=np.linalg.inv(P[e['b']])@P[e['a']];world=A@T[:3,:3].T+T[:3,3];z=np.maximum(world[:,2],1e-5);uv=world[:,:2]/z[:,None]@np.diag([K[0,0],K[1,1]])+K[:2,2];row[label+'_median_3d_m']=float(np.median(np.linalg.norm(world-Q,axis=1)));row[label+'_median_px']=float(np.median(np.linalg.norm(uv-q,axis=1)))
 validation.append(row)
newv=np.linalg.norm(np.diff(new[:,:3,3],axis=0),axis=1)/dt;modified=np.zeros(N,bool)
for lo,hi in windows:modified[lo:hi+1]=True
outside_equal=bool(np.array_equal(old[~modified],new[~modified]));
if not a.relax_keyframes:assert outside_equal
outside_pairs=(~modified[:-1])&(~modified[1:]);relative_error=float(np.max(abs((np.linalg.inv(old[:-1])@old[1:])[outside_pairs]-(np.linalg.inv(new[:-1])@new[1:])[outside_pairs]))) if np.any(outside_pairs) else 0;assert relative_error<1e-7
beforemed=float(np.median([r['before_median_3d_m'] for r in validation]));aftermed=float(np.median([r['after_median_3d_m'] for r in validation]));oldbad=[r for r in validation if any(r['a']<=i<r['b'] for i in bad)];flagbefore=float(np.median([r['before_median_3d_m'] for r in oldbad]));flagafter=float(np.median([r['after_median_3d_m'] for r in oldbad]));gate=bool(newv.max()<5 and aftermed<=beforemed*1.10+.005 and flagafter<flagbefore*.8)
report={'session_id':a.session,'method':'Measured dual-depth RGB-D feature constraints + local Pose3 graph, original DROID keyframe anchors','windows':parts,'frames':N,'frames_reestimated':int(modified.sum()),'all_flagged_poses_nonkeyframes':not any(int(i+1) in kf for i in bad),'trigger_speed_mps':a.trigger_speed,'train_validation_test_split':bool(a.gate_validation),'native_keyframe_relative_factors_used':bool(a.keyframe_odometry),'old_max_speed_mps':float(v.max()),'new_max_speed_mps':float(newv.max()),'new_speed_p99_mps':float(np.quantile(newv,.99)),'new_flagged_intervals':np.flatnonzero(newv>5).tolist(),'heldout_edge_median_3d_before_m':beforemed,'heldout_edge_median_3d_after_m':aftermed,'flagged_edge_holdout_before_m':flagbefore,'flagged_edge_holdout_after_m':flagafter,'outside_windows_unchanged':outside_equal,'outside_windows_relative_motion_max_error':relative_error,'original_keyframe_priors_relaxed':bool(a.relax_keyframes),'post_window_rigid_correction_propagated':bool(a.relax_keyframes),'uses_flat_ground_prior':False,'uses_endpoint_closure_prior':False,'interpolated_poses':False,'repair_gate_passed':gate,'elapsed_s':time.monotonic()-start,'source_pose_sha256':hashlib.sha256((data/'pose/poses.txt').read_bytes()).hexdigest(),'limits':['No surveyed absolute pose truth','Repairs non-keyframe local outliers; does not certify whole-route drift or cross-date alignment','First local keyframe is anchored; other keyframes may use relaxed priors; global accuracy still unverified','All feature/depth checks are internal consistency, not independent sensor ground truth']}
save('repair-report.json',report);save('heldout-validation.json',validation)
(a.output/'candidate/pose').mkdir(parents=True);np.savetxt(a.output/'candidate/pose/poses.txt',new.reshape(-1,16))
if gate:
 d=a.output/'candidate'
 for name in ['rgb','depth','camera_info.json','timestamps.json']:(d/name).symlink_to((data/name).resolve(),target_is_directory=name in ['rgb','depth'])
 selection=a.output/'pose-selection.json';save('pose-selection.json',{'selected_candidate':'rgbd_local_repair','methods':{'rgbd_local_repair':{'eligible_for_mapping_trial':True,'report':str(a.output/'repair-report.json')}},'selection':'Verified local metric-motion repair, full-speed screen and excluded-feature residual checks; no GT claim'})
 manifest=json.loads((data/'manifest.json').read_text());manifest.update(selected_pose_method='DROID RGB-D + measured local RGB-D pose-graph repair',pose_selection_passed=True,pose_selection_report=str(selection),pose_source='DROID keyframes with locally measured RGB-D nonkeyframe repair',pose_limitations='No absolute trajectory ground truth; original keyframe/global drift can persist',local_repair_report=str(a.output/'repair-report.json'));save('candidate/manifest.json',manifest)
print(json.dumps(report,indent=2),flush=True)
