"""Official DROID RGB-D track/terminate, same recorded images; no floor/pose input."""
from pathlib import Path
import sys,os,json,time,traceback,argparse,csv
O=Path('/home/jialianzheng/daaam-runtime/odometry-comparison-20261106')
R=O/'DROID-SLAM'
sys.path[:0]=[str(O/'droid-native-runtime'),str(R/'droid_slam'),str(R),str(R/'thirdparty/lietorch'),str(R/'thirdparty/pytorch_scatter')]
import torch,cv2,numpy as np
from droid import Droid
p=argparse.ArgumentParser();p.add_argument('label');p.add_argument('--limit',type=int,default=5997);args=p.parse_args()
W=O/args.label;W.mkdir(exist_ok=False);start=time.monotonic()
def status(stage,**kw):
 d={'stage':stage,'elapsed_s':time.monotonic()-start,'no_ground_prior':True,**kw};(W/'status.json').write_text(json.dumps(d,indent=2));print(json.dumps(d),flush=True)
try:
 torch.set_num_threads(4);cv2.setNumThreads(2)
 a=argparse.Namespace(weights=str(R/'droid.pth'),buffer=2048,image_size=[352,640],disable_vis=True,stereo=False,
 beta=.3,filter_thresh=2.4,warmup=8,keyframe_thresh=4.,frontend_thresh=16.,frontend_window=25,frontend_radius=2,
 frontend_nms=1,backend_thresh=22.,backend_radius=2,backend_nms=3,upsample=False)
 (W/'config.json').write_text(json.dumps({**vars(a),'input_crop':'bottom 8 rows removed for divisibility by eight; K unchanged','all_other_input':'same RGB and measured depth, no scale fit','trajectory_filler':'native DROID non-keyframe motion optimization, not independent tracking-state certification'},indent=2))
 manifest=json.loads((O/'dataset/manifest.json').read_text());K=np.array(manifest['K']);intr=torch.tensor([K[0,0],K[1,1],K[0,2],K[1,2]],dtype=torch.float32)
 times=[float(s.split()[0]) for s in (O/'dataset/associations.txt').read_text().splitlines()][:args.limit]
 def stream(depth=False):
  for i in range(len(times)):
   im=cv2.imread(str(O/'dataset/rgb'/f'{i:06d}.png'))[:352].copy();image=torch.from_numpy(im).permute(2,0,1)[None]
   if depth:
    d=cv2.imread(str(O/'dataset/depth'/f'{i:06d}.png'),-1)[:352].astype(np.float32)/1000
    yield i,image,torch.from_numpy(d),intr
   else:yield i,image,intr
 droid=Droid(a);status('tracking',input_frames=len(times))
 with (W/'frame-audit.csv').open('w') as f:
  writer=csv.writer(f);writer.writerow(['frame','t','keyframes','track_wall_s'])
  for i,image,depth,ki in stream(True):
   t=time.monotonic();droid.track(i,image,depth=depth,intrinsics=ki);torch.cuda.synchronize();writer.writerow([i,times[i],droid.video.counter.value,time.monotonic()-t])
   if i%50==0:f.flush();status('tracking',completed_input_frames=i+1,keyframes=droid.video.counter.value)
 status('global_optimization_and_native_nonkeyframe_filling',completed_input_frames=len(times))
 trajectory=droid.terminate(stream());assert trajectory.shape==(len(times),7);assert np.isfinite(trajectory).all()
 np.save(W/'trajectory.npy',trajectory)
 with (W/'final-camera-poses.csv').open('w') as f:
  writer=csv.writer(f);writer.writerow(['frame','t','map_id','lost','x','y','z','qx','qy','qz','qw'])
  for i,row in enumerate(trajectory):writer.writerow([i,times[i],0,0,*map(float,row)])
 n=droid.video.counter.value
 np.savez_compressed(W/'keyframe-map.npz',frame_indices=droid.video.tstamp[:n].cpu().numpy(),poses_w2c=droid.video.poses[:n].cpu().numpy(),sensor_depth_constraints=int((droid.video.disps_sens[:n]>0).sum().item()))
 done={'input_frames':len(times),'wall_s':time.monotonic()-start,'keyframes':n,'uses_ground_prior':False,'coverage_caveat':'native full-trajectory filling is not proof every frame tracked correctly'}
 (W/'completed.json').write_text(json.dumps(done,indent=2));status('complete',**done)
except Exception as e:status('failed',error=str(e),traceback=traceback.format_exc());raise
