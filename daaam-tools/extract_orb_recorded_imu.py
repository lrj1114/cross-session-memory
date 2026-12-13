"""Read actual recorded IMU messages directly, avoiding SDK callback frame drops.
Validate clock against recorder's timestamps CSV; no saved robot trajectory is read.
"""
from pathlib import Path
import json,csv,time
import numpy as np
from scipy.spatial.transform import Rotation
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores,get_typestore
B=Path('/home/jialianzheng');O=B/'daaam-runtime/odometry-comparison-20261106';S=B/'20260827_151638';store=get_typestore(Stores.ROS1_NOETIC);samples={'Accel':[],'Gyro':[]};tf={};now=time.monotonic()
print('Opening actual indexed bag',flush=True)
with Reader(S/'realsense.bag') as reader:
 conns=[c for c in reader.connections if c.msgtype in ['sensor_msgs/msg/Imu','geometry_msgs/msg/Transform']];print('Reading',[(c.id,c.topic,c.msgcount) for c in conns],flush=True)
 for conn,t,raw in reader.messages(connections=conns):
  msg=store.deserialize_ros1(raw,conn.msgtype)
  if conn.msgtype=='geometry_msgs/msg/Transform':tf[conn.topic]={'translation':[msg.translation.x,msg.translation.y,msg.translation.z],'quaternion_xyzw':[msg.rotation.x,msg.rotation.y,msg.rotation.z,msg.rotation.w]};continue
  stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9;kind='Accel' if 'Accel' in conn.topic else 'Gyro';v=msg.linear_acceleration if kind=='Accel' else msg.angular_velocity;samples[kind].append([stamp,v.x,v.y,v.z,float(msg.header.seq),t/1e9])
  if sum(len(x) for x in samples.values())%20000==0:print('IMU messages',sum(len(x) for x in samples.values()),flush=True)
print('Read complete; checking recorder clocks',flush=True);csvtimes={'Accel':{},'Gyro':{}};color=[]
with (S/'realsense.timestamps.csv').open() as f:
 for r in csv.DictReader(f):
  kind=r['stream_name']
  if kind in csvtimes:csvtimes[kind][int(r['frame_number'])]=float(r['rs_timestamp_ms'])/1000
  elif kind=='Color':color.append(float(r['rs_timestamp_ms'])/1000)
checks={}
for kind,rows in samples.items():
 A=np.array(rows);np.save(O/(kind.lower()+'-raw.npy'),A);errs=[abs(r[0]-csvtimes[kind][int(r[4])]) for r in A if int(r[4]) in csvtimes[kind]];good=np.r_[True,np.diff(A[:,0])>0];A=A[good];samples[kind]=A;checks[kind]={'bag_count':len(rows),'unique_monotonic_count':len(A),'start_s':float(A[0,0]),'end_s':float(A[-1,0]),'median_hz':float(1/np.median(np.diff(A[:,0]))),'p99_gap_s':float(np.percentile(np.diff(A[:,0]),99)),'max_gap_s':float(np.max(np.diff(A[:,0]))),'matched_sequence_to_csv':len(errs),'median_stamp_vs_csv_s':float(np.median(errs)) if errs else None,'max_stamp_vs_csv_s':max(errs) if errs else None}
 if errs:assert np.median(errs)<.002,'IMU header stamp differs from GLOBAL_TIME CSV; explicit clock conversion required'
# Pair each recorded gyro sample with interpolated accelerometer data; within shared support only.
A=samples['Accel'];W=samples['Gyro'];mask=(W[:,0]>=A[0,0])&(W[:,0]<=A[-1,0]);W=W[mask];acc=np.column_stack([np.interp(W[:,0],A[:,0],A[:,k]) for k in range(1,4)]);ts=np.array(json.loads((B/'daaam-runtime/trajectory-fix-20261030/data/timestamps.json').read_text()));merged=np.column_stack((W[:,0]-ts[0]+1,acc,W[:,1:4]));np.savetxt(O/'imu.csv',merged,delimiter=',',header='t,ax,ay,az,wx,wy,wz',comments='');np.savez_compressed(O/'imu-absolute.npz',gyro=W,accel=A)
# Exact same recorded device's factory IMU->color transform, previously read via SDK.
factory=json.loads((B/'daaam-runtime/visual-height-20261106/imu-sample-check.json').read_text());e=factory['factory_extrinsics_to_color']['stream.gyro'];T=np.eye(4);T[:3,:3]=np.array(e['rotation_column_major']).reshape(3,3,order='F');T[:3,3]=e['translation_m'];Tbc=np.linalg.inv(T)
color=np.sort(np.array(color));ix=np.clip(np.searchsorted(color,ts),1,len(color)-1);err=np.minimum(np.abs(color[ix]-ts),np.abs(color[ix-1]-ts));report={'streams':checks,'factory_T_camera_imu':T.tolist(),'T_imu_camera_for_ORBSLAM3':Tbc.tolist(),'factory_source':'Actual recorded device profiles via librealsense; no robot mount extrinsic','image_timestamps_csv_nn_median_s':float(np.median(err)),'image_timestamps_csv_nn_max_s':float(np.max(err)),'imu_rows':len(merged),'image_frames':len(ts),'imu_image_shared_time_range_s':[float(max(A[0,0],W[0,0],ts[0])),float(min(A[-1,0],W[-1,0],ts[-1]))],'noise_parameters':'Official ORB-SLAM3 D435i example defaults; not independently calibrated','timestamps_prove':'Representation consistency with recorded GLOBAL_TIME, not hardware synchronization accuracy','no_ground_prior':True,'no_lidar_or_body_trajectory':True,'recorded_tf':tf,'elapsed_s':time.monotonic()-now};assert err.max()<.005;assert merged[0,0]<1 and merged[-1,0]>ts[-1]-ts[0]+1;(O/'imu-audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
