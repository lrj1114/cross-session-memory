"""Finite native DROID RGB-D run for one exported recording, with immutable source images."""
from pathlib import Path
import argparse,sys,json,time,csv,traceback,math,os
BASE=Path(os.environ.get('PARK_DROID_RUNTIME', str(Path(__file__).resolve().parents[2]/'daaam-runtime/odometry-comparison-20261106')));REPO=BASE/'DROID-SLAM'
sys.path[:0]=[str(BASE/'droid-native-runtime'),str(REPO/'droid_slam'),str(REPO),str(REPO/'thirdparty/lietorch'),str(REPO/'thirdparty/pytorch_scatter')]
import numpy as np,torch,cv2
from scipy.spatial.transform import Rotation
from droid import Droid
p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--buffer',type=int);a=p.parse_args();D=a.dataset;W=a.output;W.mkdir(parents=True,exist_ok=False);start=time.monotonic()
def status(stage,**kw):
 d={'stage':stage,'elapsed_s':time.monotonic()-start,**kw};temp=W/'status.tmp';temp.write_text(json.dumps(d,indent=2));temp.replace(W/'status.json');print(json.dumps(d),flush=True)
try:
 torch.set_num_threads(4);cv2.setNumThreads(2);ts=np.array(json.loads((D/'timestamps.json').read_text()));ts=ts[:a.limit] if a.limit else ts;meta=json.loads((D/'camera_info.json').read_text());K=np.array(meta['intrinsics']);h,w=meta['height']//8*8,meta['width']//8*8;intr=torch.tensor([K[0,0],K[1,1],K[0,2],K[1,2]],dtype=torch.float32)
 buffer=a.buffer or min(3072,max(1024,math.ceil(len(ts)*.15/256)*256));cfg=argparse.Namespace(weights=str(REPO/'droid.pth'),buffer=buffer,image_size=[h,w],disable_vis=True,stereo=False,beta=.3,filter_thresh=2.4,warmup=8,keyframe_thresh=4.,frontend_thresh=16.,frontend_window=25,frontend_radius=2,frontend_nms=1,backend_thresh=22.,backend_radius=2,backend_nms=3,upsample=False)
 (W/'config.json').write_text(json.dumps({**vars(cfg),'dataset':str(D),'K':K.tolist(),'crop':'bottom/right edges to multiple of eight; no pixel origin or scale change','no_lidar':True,'no_ground_prior':True,'no_body_camera_extrinsic':True},indent=2))
 def stream(depth=False):
  for i in range(len(ts)):
   im=cv2.imread(str(D/'rgb'/f'{i:06d}.png'));assert im is not None;im=im[:h,:w].copy();im=torch.from_numpy(im).permute(2,0,1)[None]
   if depth:
    z=np.load(D/'depth'/f'{i:06d}.npy')[:h,:w].copy();z=np.where(np.isfinite(z)&(z>=.25)&(z<=8),z,0).astype(np.float32);yield i,im,torch.from_numpy(z),intr
   else:yield i,im,intr
 native=Droid(cfg);status('tracking',input_frames=len(ts),buffer=buffer)
 with (W/'frame-audit.csv').open('w') as f:
  wr=csv.writer(f);wr.writerow(['frame','timestamp','keyframes','wall_s'])
  for i,im,dep,k in stream(True):
   assert native.video.counter.value<buffer-32,'Keyframe buffer near capacity; preserve failure, retry larger buffer explicitly'
   st=time.monotonic();native.track(i,im,depth=dep,intrinsics=k);torch.cuda.synchronize();wr.writerow([i,ts[i],native.video.counter.value,time.monotonic()-st])
   if i%100==0:f.flush();status('tracking',completed_input_frames=i+1,input_frames=len(ts),keyframes=native.video.counter.value)
 assert native.video.counter.value>=8,'Insufficient motion/initialized keyframes; do not invent a complete trajectory'
 status('global_optimization',input_frames=len(ts));traj=native.terminate(stream());assert traj.shape==(len(ts),7) and np.isfinite(traj).all();P=np.repeat(np.eye(4)[None],len(ts),axis=0);P[:,:3,:3]=Rotation.from_quat(traj[:,3:]).as_matrix();P[:,:3,3]=traj[:,:3];(W/'pose').mkdir();np.savetxt(W/'pose/poses.txt',P.reshape(-1,16));np.save(W/'trajectory.npy',traj)
 (W/'timestamps.json').write_text(json.dumps(ts.tolist())+'\n')
 n=native.video.counter.value;np.savez_compressed(W/'keyframes.npz',frame_indices=native.video.tstamp[:n].cpu().numpy(),poses_world_to_camera=native.video.poses[:n].cpu().numpy())
 done={'frames':len(ts),'keyframes':n,'sensor_depth_constraints':int((native.video.disps_sens[:n]>0).sum().item()),'wall_s':time.monotonic()-start,'no_ground_prior':True,'no_lidar':True,'native_nonkeyframe_optimization':True,'per_frame_tracking_OK_not_independently_certified':True};(W/'completed.json').write_text(json.dumps(done,indent=2));status('complete',**done)
except Exception as e:status('failed',error=str(e),traceback=traceback.format_exc());raise
