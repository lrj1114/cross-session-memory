"""Export aligned, SDK-rectified RGB-D at 10 Hz without inventing camera poses."""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np,pyrealsense2 as rs
p=argparse.ArgumentParser();p.add_argument('--bag',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--stride',type=int,default=3);p.add_argument('--scale',type=float,default=.5);p.add_argument('--max-frames',type=int,default=1000000);args=p.parse_args()
if args.output.exists():raise FileExistsError(args.output)
for s in ['rgb','depth']:(args.output/s).mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(4);pipeline=rs.pipeline();config=rs.config();config.enable_device_from_file(str(args.bag),repeat_playback=False);config.enable_stream(rs.stream.color);config.enable_stream(rs.stream.depth);profile=pipeline.start(config);playback=profile.get_device().as_playback();playback.set_real_time(False);scale=profile.get_device().first_depth_sensor().get_depth_scale();align=rs.align(rs.stream.color);last=-1;seen=0;timestamps=[];mapping=None;started=time.monotonic();validdepth=[]
try:
 while len(timestamps)<args.max_frames:
  try:frames=pipeline.wait_for_frames(10000)
  except RuntimeError:
   if playback.current_status()==rs.playback_status.stopped:break
   raise
  color=frames.get_color_frame()
  if not color or color.get_frame_number()==last:continue
  last=color.get_frame_number();seen+=1
  if (seen-1)%args.stride:continue
  frames=align.process(frames);color=frames.get_color_frame();dep=frames.get_depth_frame()
  if not color or not dep:continue
  intr=color.profile.as_video_stream_profile().get_intrinsics()
  if mapping is None:
   w,h=intr.width,intr.height;print('Preparing SDK rectification',w,h,flush=True)
   rays=np.array([rs.rs2_deproject_pixel_to_point(intr,[float(x),float(y)],1.) for y in range(h) for x in range(w)],dtype=np.float32).reshape(h,w,3)
   fx=rays[:,:,0]*intr.fx+intr.ppx;fy=rays[:,:,1]*intr.fy+intr.ppy;gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32));mx,my=gx.copy(),gy.copy()
   for _ in range(12):mx+=gx-cv2.remap(fx,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);my+=gy-cv2.remap(fy,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
   residual=np.hypot(cv2.remap(fx,mx,my,cv2.INTER_LINEAR)-gx,cv2.remap(fy,mx,my,cv2.INTER_LINEAR)-gy);valid=(mx>=0)&(mx<w-1)&(my>=0)&(my<h-1)&(residual<.08);mx[~valid]=-1;my[~valid]=-1;mapping=(mx,my)
   nw,nh=round(w*args.scale),round(h*args.scale);sx,sy=nw/w,nh/h;camera=dict(width=nw,height=nh,intrinsics=[[intr.fx*sx,0,(intr.ppx+.5)*sx-.5],[0,intr.fy*sy,(intr.ppy+.5)*sy-.5],[0,0,1]],distortion=[0.]*5,distortion_model='none');(args.output/'camera_info.json').write_text(json.dumps(camera,indent=2))
  rgb=np.asanyarray(color.get_data())
  if color.profile.format()==rs.format.rgb8:rgb=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
  elif color.profile.format()!=rs.format.bgr8:raise RuntimeError('Unexpected RGB format')
  depth=np.asanyarray(dep.get_data()).astype(np.float32)*scale;rgb=cv2.remap(rgb,*mapping,cv2.INTER_LINEAR);depth=cv2.remap(depth,*mapping,cv2.INTER_NEAREST)
  if args.scale!=1:rgb=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_AREA);depth=cv2.resize(depth,(nw,nh),interpolation=cv2.INTER_NEAREST)
  i=len(timestamps);ts=color.get_timestamp()/1000
  if timestamps and ts<=timestamps[-1]:raise RuntimeError('Non-increasing camera timestamps')
  cv2.imwrite(str(args.output/'rgb'/f'{i:06d}.png'),rgb,[cv2.IMWRITE_PNG_COMPRESSION,2]);np.save(args.output/'depth'/f'{i:06d}.npy',depth);timestamps.append(ts);validdepth.append(float(np.mean(depth>0)))
  if i%100==0:
   print('Export',i,'seconds',ts-timestamps[0],flush=True);(args.output/'progress.json').write_text(json.dumps(dict(frames=i+1,span_s=ts-timestamps[0],elapsed_s=time.monotonic()-started)))
finally:pipeline.stop()
if not timestamps:raise RuntimeError('No synchronized RGB-D frames')
(args.output/'timestamps.json').write_text(json.dumps(timestamps));report=dict(source_bag=str(args.bag),source_color_frames_seen=seen,frames=len(timestamps),duration_s=timestamps[-1]-timestamps[0],elapsed_s=time.monotonic()-started,stride=args.stride,image_scale=args.scale,depth_units='metres',depth_valid_fraction_median=float(np.median(validdepth)),poses='not estimated here; use calibrated body odometry',rectification='SDK inverse-Brown deprojection, inverse mapping; same camera optical frame')
(args.output/'export-report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
