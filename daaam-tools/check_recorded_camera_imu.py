"""Read a short actual camera IMU interval and factory extrinsics; diagnostic only."""
import json,time,threading
from pathlib import Path
import numpy as np,pyrealsense2 as rs
O=Path('/home/jialianzheng/daaam-runtime/visual-height-20261106');done=threading.Event();data=[];errors=[];first=[None];p=rs.pipeline();c=rs.config();c.enable_device_from_file('/home/jialianzheng/20260827_151638/realsense.bag',False);c.enable_stream(rs.stream.accel,rs.format.motion_xyz32f,100);c.enable_stream(rs.stream.gyro,rs.format.motion_xyz32f,200)
def cb(f):
 if not f.is_motion_frame():return
 kind=str(f.profile.stream_type());t=f.get_timestamp()/1000
 if first[0] is None:first[0]=t
 if t-first[0]>10:done.set();return
 v=f.as_motion_frame().get_motion_data();data.append([kind,t,v.x,v.y,v.z])
try:
 profile=p.start(c,cb);playback=profile.get_device().as_playback();playback.set_real_time(False);motions={str(s.stream_type()):s for s in profile.get_streams()};colors=[s for sensor in profile.get_device().query_sensors() for s in sensor.get_stream_profiles() if s.stream_type()==rs.stream.color];factory={}
 for k,s in motions.items():
  try:
   e=s.get_extrinsics_to(colors[0]);factory[k]={'rotation_column_major':list(e.rotation),'translation_m':list(e.translation)}
  except Exception as ex:errors.append(str(ex))
 done.wait(40)
finally:p.stop()
acc=np.array([r[2:] for r in data if r[0]=='stream.accel']);gyro=np.array([r[2:] for r in data if r[0]=='stream.gyro']);result={'scope':'First ten seconds of recorded camera IMU, diagnostic only; not used to optimize poses','samples':len(data),'accel_samples':len(acc),'gyro_samples':len(gyro),'factory_extrinsics_to_color':factory,'errors':errors,'elapsed_recording_s':float(max(r[1] for r in data)-min(r[1] for r in data)) if data else 0}
if len(acc):result.update(accel_norm_median_mps2=float(np.median(np.linalg.norm(acc,axis=1))),accel_median_xyz=np.median(acc,axis=0).tolist())
if len(gyro):result.update(gyro_norm_median_rad_s=float(np.median(np.linalg.norm(gyro,axis=1))))
(O/'imu-sample-check.json').write_text(json.dumps(result,indent=2));np.savez_compressed(O/'imu-first10s.npz',samples=np.array([r[1:] for r in data]),stream=np.array([r[0] for r in data]));print(json.dumps(result,indent=2))
