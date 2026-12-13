"""RGB-D-only planar-ground constraints on visual poses, with held-out blocks.
No LiDAR/body pose/extrinsic/time offsets; no mesh edits or endpoint identity prior.
"""
from pathlib import Path
import argparse,json,time,hashlib
import numpy as np,cv2
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation,Slerp
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);started=time.monotonic();cv2.setNumThreads(4);rng=np.random.default_rng(73)
D=a.data;poses=np.loadtxt(D/'pose/poses.txt').reshape(-1,4,4);ts=np.array(json.loads((D/'timestamps.json').read_text()));cam=json.loads((D/'camera_info.json').read_text());K=np.array(cam['intrinsics']);scale=min(1,640/cam['width']);K[:2]*=scale;K[0,2]+=(scale-1)/2;K[1,2]+=(scale-1)/2;N=len(ts);measure=[]
def fit(i):
 d=np.load(D/'depth'/f'{i:06d}.npy');h,w=d.shape
 if scale<1:d=cv2.resize(d,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_NEAREST)
 h,w=d.shape;v,u=np.mgrid[0:h:3,0:w:3];z=d[::3,::3];edge=cv2.dilate(d,np.ones((3,3),np.uint8))-cv2.erode(d,np.ones((3,3),np.uint8));mask=(v>h*.48)&(v<h*.98)&(u>w*.04)&(u<w*.96)&np.isfinite(z)&(z>.35)&(z<5)&(edge[::3,::3]<.16);zz=z[mask];P=np.column_stack(((u[mask]-K[0,2])*zz/K[0,0],(v[mask]-K[1,2])*zz/K[1,1],zz));pixels=np.column_stack((u[mask],v[mask]))
 if len(P)<250:return None
 if len(P)>4000:ix=rng.choice(len(P),4000,replace=False);P=P[ix];pixels=pixels[ix]
 ix=rng.integers(0,len(P),(240,3));V=P[ix];norm=np.cross(V[:,1]-V[:,0],V[:,2]-V[:,0]);norm/=np.maximum(np.linalg.norm(norm,axis=1)[:,None],1e-12);norm[norm[:,1]>0]*=-1;dist=-np.einsum('ij,ij->i',norm,V[:,0]);good=(norm[:,1]<-.65)&(dist>.55)&(dist<1.9);norm=norm[good];dist=dist[good]
 if not len(norm):return None
 scores=(np.abs(P@norm.T+dist)<.045).sum(0);best=int(scores.argmax());n=norm[best];dd=dist[best];inside=np.abs(P@n+dd)<.045
 for _ in range(3):
  Q=P[inside]
  if len(Q)<200:return None
  center=Q.mean(0);_,_,vh=np.linalg.svd(Q-center,full_matrices=False);n=vh[-1];n*=(-1 if n[1]>0 else 1);dd=-n@center;inside=np.abs(P@n+dd)<.045
 Q=P[inside];uv=pixels[inside];fraction=float(inside.mean());spread=np.ptp(np.percentile(Q,[5,95],axis=0),axis=0)
 if fraction<.22 or n[1]>-.65 or not .55<dd<1.9 or spread[0]<.6 or spread[2]<.5:return None
 return {'frame':i,'time':float(ts[i]),'normal_camera':n.tolist(),'camera_ground_distance_m':float(dd),'inliers':int(inside.sum()),'fraction':fraction,'residual_p95_m':float(np.percentile(np.abs(Q@n+dd),95)),'holdout':int((ts[i]-ts[0])//4)%5==4,'inlier_pixels':uv[::max(1,len(uv)//350)].astype(int).tolist()}
for i in range(0,N,10):
 m=fit(i)
 if m:measure.append(m)
 if i%500==0:print('Ground measurements',i,'/',N,'accepted',len(measure),flush=True)
(a.output/'floor-observations.json').write_text(json.dumps(measure,indent=2));train=[m for m in measure if not m['holdout']];held=[m for m in measure if m['holdout']];assert len(train)>100 and len(held)>20,'Insufficient visual floor coverage'
idx=np.array([m['frame'] for m in train]);t=np.array([m['time'] for m in train]);nc=np.array([m['normal_camera'] for m in train]);nw=np.einsum('nij,nj->ni',poses[idx,:3,:3],nc)
# Smooth the inferred orientation drift in world coordinates, preserving measured camera motion.
nw=gaussian_filter1d(nw,1.3,axis=0);nw/=np.linalg.norm(nw,axis=1)[:,None];nall=np.column_stack([np.interp(ts,t,nw[:,k]) for k in range(3)]);nall/=np.linalg.norm(nall,axis=1)[:,None];up=np.array([0.,0.,1.]);axis=np.cross(nall,up);angle=np.arctan2(np.linalg.norm(axis,axis=1),nall[:,2]);axis/=np.maximum(np.linalg.norm(axis,axis=1)[:,None],1e-12);Q=Rotation.from_rotvec(axis*angle[:,None]).as_matrix();newrot=Q@poses[:,:3,:3]
# Reintegrate original measured relative translations with corrected orientation.
delta=np.einsum('nji,nj->ni',poses[:-1,:3,:3],np.diff(poses[:,:3,3],axis=0));step=np.einsum('nij,nj->ni',newrot[:-1],delta);integrated=np.vstack([np.zeros(3),np.cumsum(step,axis=0)])
# Sparse least squares: original relative translations + measured camera height over near-flat floor.
# No absolute constraints on wall/tree/object points, no terminal position constraint.
h=np.array([m['camera_ground_distance_m'] for m in train]);weights=1/.04;A=lil_matrix((N-1+len(idx)+1,N));b=np.zeros((A.shape[0],3))
for i in range(N-1):A[i,i]=-weights;A[i,i+1]=weights;b[i]=step[i]*weights
for j,(i,z) in enumerate(zip(idx,h)):A[N-1+j,i]=1/.035;b[N-1+j,2]=z/.035
A[-1,0]=1e3;b[-1,2]=h[0]*1e3
# XY has no floor observations: retain the reintegrated path. Floor constrains Z only.
newxyz=integrated.copy();newxyz[:,2]=lsqr(A.tocsr(),b[:,2],atol=1e-10,btol=1e-10,iter_lim=20000)[0]
newposes=poses.copy();newposes[:,:3,:3]=newrot;newposes[:,:3,3]=newxyz

def metrics(P,obs):
 heights=[];tilts=[]
 for m in obs:
  i=m['frame'];n=P[i,:3,:3]@np.array(m['normal_camera']);foot=P[i,:3,3]-m['camera_ground_distance_m']*n;heights.append(float(foot[2]));tilts.append(float(np.degrees(np.arccos(np.clip(n[2],-1,1)))))
 return {'n':len(obs),'floor_height_p05_p95_span_m':float(np.ptp(np.percentile(heights,[5,95]))),'floor_height_abs_p95_m':float(np.percentile(np.abs(heights),95)),'floor_tilt_median_deg':float(np.median(tilts)),'floor_tilt_p95_deg':float(np.percentile(tilts,95)),'camera_z_span_m':float(np.ptp(P[:,2,3])),'endpoint_distance_m':float(np.linalg.norm(P[-1,:3,3]-P[0,:3,3]))}
before=metrics(poses,held);after=metrics(newposes,held);maxgap=float(np.max(np.diff(t)));report={'frames':N,'source':str(D),'source_poses_sha256':hashlib.sha256((D/'pose/poses.txt').read_bytes()).hexdigest(),'uses_lidar':False,'uses_saved_body_trajectory':False,'uses_camera_body_extrinsic':False,'uses_camera_body_time_offset':False,'uses_imu':False,'method':'RGB-D local plane normals + visual relative translations + sparse camera-height constraints; near-planar walking surface assumption','train_observations':len(train),'heldout_observations':len(held),'max_gap_between_training_ground_s':maxgap,'before':before,'after':after,'height_tilt_gate_passed':after['floor_height_p05_p95_span_m']<before['floor_height_p05_p95_span_m']*.3 and after['floor_tilt_median_deg']<before['floor_tilt_median_deg'],'limits':['RGB-D planar-ground constraint experiment, not full visual-inertial SLAM','Holdout separated four-second blocks; shared scene/visual odometry, not surveyed ground truth','True ramps/stairs cannot be assumed flat','Horizontal trajectory/revisit consistency must be checked separately before adoption','No new endpoint closure or preserved old loop constraints are guaranteed']}
(a.output/'pose').mkdir();np.savetxt(a.output/'pose/poses.txt',newposes.reshape(-1,16));(a.output/'report.json').write_text(json.dumps(report,indent=2))
for name in ['rgb','depth']:(a.output/name).symlink_to((D/name).resolve(),target_is_directory=True)
for name in ['camera_info.json','timestamps.json']:shutil_path=D/name;import shutil;shutil.copy2(shutil_path,a.output/name)
# Show source pixels that actually supported floor estimates, including held-out examples.
from PIL import Image,ImageDraw,ImageFont
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',15);sheet=Image.new('RGB',(1280,3*220),'white');draw=ImageDraw.Draw(sheet)
for j,k in enumerate(np.linspace(0,len(measure)-1,12,dtype=int)):
 m=measure[k];im=Image.open(D/'rgb'/f"{m['frame']:06d}.png").convert('RGB');im=im.resize((640,360));dr=ImageDraw.Draw(im)
 for u,v in m['inlier_pixels']:dr.ellipse((u-1,v-1,u+1,v+1),fill=(0,255,100))
 im.thumbnail((320,180));x=j%4*320;y=j//4*220;sheet.paste(im,(x,y));draw.text((x+3,y+182),f"帧{m['frame']} {'留出' if m['holdout'] else '拟合'} 高{m['camera_ground_distance_m']:.2f}m",font=font,fill='#20354a')
sheet.save(a.output/'floor-support.png');print(json.dumps(report,indent=2),flush=True)
