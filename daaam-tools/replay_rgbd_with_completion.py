"""Offline one-frame-in-flight ROS bag replay with real active-window completion.
Uses original messages/timestamps and existing DAAAM geometry. Not a real-time benchmark.
"""
import argparse,csv,itertools,json,time,traceback
from pathlib import Path
import rclpy,rosbag2_py
from rclpy.serialization import deserialize_message
from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
from rosidl_runtime_py.utilities import get_message
from rosgraph_msgs.msg import Clock
p=argparse.ArgumentParser();p.add_argument('--bag',required=True);p.add_argument('--run-dir',required=True);p.add_argument('--max-frames',type=int,default=0);p.add_argument('--timeout',type=float,default=120);p.add_argument('--warmup',type=float,default=10);a=p.parse_args()
out=Path(a.run_dir);out.mkdir(parents=True,exist_ok=True)
reader=rosbag2_py.SequentialReader();reader.open(rosbag2_py.StorageOptions(uri=a.bag,storage_id='sqlite3'),rosbag2_py.ConverterOptions('',''))
types={x.name:get_message(x.type) for x in reader.get_all_topics_and_types()}
def records():
 while reader.has_next():yield reader.read_next()
def groups():
 for stamp,items in itertools.groupby(records(),lambda x:x[2]):
  data={topic:deserialize_message(raw,types[topic]) for topic,raw,_ in items}
  if '/cam0/rgb_image' in data:yield stamp,data
rclpy.init();node=rclpy.create_node('offline_acknowledged_rgbd_replay');pubs={}
for topic in ['/tf_static','/tf','/cam0/camera_info','/cam0/rgb_image','/cam0/depth_image']:
 pubs[topic]=node.create_publisher(types[topic],topic,QoSProfile(depth=100,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL if topic=='/tf_static' else DurabilityPolicy.VOLATILE))
clockpub=node.create_publisher(Clock,'/clock',10)
last_clock=None;last_clock_wall=0
expected=[];done=set();active_file=None;start=time.monotonic();status={'mode':'offline_acknowledged','real_time_benchmark':False,'started_unix':time.time(),'input_bag':a.bag,'completed':False}
played=(out/'played.csv').open('w',buffering=1);writer=csv.writer(played);writer.writerow(['frame_index','timestamp_ns','wall_unix'])
def save(**kwargs):
 status.update(kwargs,updated_unix=time.time());temp=out/'replay-status.tmp';temp.write_text(json.dumps(status,indent=2));temp.replace(out/'replay-status.json')
def spin():
 global last_clock_wall,active_file
 if last_clock and time.monotonic()-last_clock_wall>.1:clockpub.publish(last_clock);last_clock_wall=time.monotonic()
 rclpy.spin_once(node,timeout_sec=.01)
 if active_file is None and (out/'active-window.csv').exists():active_file=(out/'active-window.csv').open()
 if active_file:
  for line in active_file:
   parts=line.strip().split(',')
   if len(parts)>=2 and parts[1]=='active_window_integrated':done.add(int(parts[0]))
try:
 save(stage='calibration_warmup')
 iterator=groups();first=next(iterator)
 for stamp,data in itertools.chain([first],iterator):
  rgb=data['/cam0/rgb_image'];depth=data['/cam0/depth_image']
  rgb_stamp=rgb.header.stamp.sec*10**9+rgb.header.stamp.nanosec;depth_stamp=depth.header.stamp.sec*10**9+depth.header.stamp.nanosec
  assert rgb_stamp==depth_stamp,(rgb_stamp,depth_stamp)
  assert rgb_stamp not in expected,'duplicate source image timestamp'
  last_clock=Clock();last_clock.clock=rgb.header.stamp
  if not expected:
   end=time.monotonic()+a.warmup
   while time.monotonic()<end:
    for topic in ['/tf_static','/tf','/cam0/camera_info']:
     if topic in data:pubs[topic].publish(data[topic])
    spin();time.sleep(.04)
  for topic in ['/tf_static','/tf','/cam0/camera_info']:
   if topic in data:pubs[topic].publish(data[topic])
  clockpub.publish(last_clock)
  pubs['/cam0/rgb_image'].publish(rgb);pubs['/cam0/depth_image'].publish(depth)
  expected.append(rgb_stamp);writer.writerow([len(expected)-1,rgb_stamp,time.time()])
  save(stage='waiting_active_window_completion',frames_sent=len(expected),frames_integrated=len(done),current_timestamp_ns=rgb_stamp)
  deadline=time.monotonic()+a.timeout
  while rgb_stamp not in done:
   spin()
   if time.monotonic()>deadline:raise TimeoutError('Frame did not reach integration: '+str(rgb_stamp))
  if len(expected)%100==0:print('Sent and integrated',len(expected),'frames',flush=True)
  if a.max_frames and len(expected)>=a.max_frames:break
 save(stage='draining_output',frames_sent=len(expected),frames_integrated=len(done))
 end=time.monotonic()+5
 while time.monotonic()<end:spin()
 assert set(expected)==done,{'missing':len(set(expected)-done),'unexpected':len(done-set(expected))}
 save(stage='all_sent_frames_integrated',completed=True,frames_sent=len(expected),frames_integrated=len(done),elapsed_seconds=time.monotonic()-start)
except Exception as e:
 save(stage='failed',error=repr(e),traceback=traceback.format_exc(),frames_sent=len(expected),frames_integrated=len(done));raise
finally:
 played.close()
 if active_file:active_file.close()
 node.destroy_node();rclpy.shutdown()
