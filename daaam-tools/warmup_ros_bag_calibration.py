"""Republish only first calibration and TF messages before image replay.
No RGB/depth image is sent, so this does not duplicate evaluated image frames.
"""
import argparse,time,json
import rclpy,rosbag2_py
from rclpy.serialization import deserialize_message
from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
from rosidl_runtime_py.utilities import get_message
p=argparse.ArgumentParser();p.add_argument('bag');p.add_argument('--seconds',type=float,default=6);a=p.parse_args()
r=rosbag2_py.SequentialReader();r.open(rosbag2_py.StorageOptions(uri=a.bag,storage_id='sqlite3'),rosbag2_py.ConverterOptions('',''))
types={x.name:x.type for x in r.get_all_topics_and_types()}; selected={}
wanted={'/cam0/camera_info','/tf_static','/tf'}
while r.has_next() and selected.keys()!=wanted:
 topic,raw,stamp=r.read_next()
 if topic in wanted and topic not in selected:selected[topic]=(deserialize_message(raw,get_message(types[topic])),stamp)
assert selected.keys()==wanted,selected.keys()
rclpy.init();node=rclpy.create_node('reproduction_calibration_warmup');pubs={}
for topic,(msg,_) in selected.items():
 qos=QoSProfile(depth=10,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL if topic=='/tf_static' else DurabilityPolicy.VOLATILE)
 pubs[topic]=node.create_publisher(type(msg),topic,qos)
start=time.monotonic()
while time.monotonic()-start<a.seconds:
 for topic,(msg,_) in selected.items():pubs[topic].publish(msg)
 rclpy.spin_once(node,timeout_sec=.1)
print(json.dumps({'calibration_only':True,'topics':list(selected),'wall_seconds':time.monotonic()-start}),flush=True)
node.destroy_node();rclpy.shutdown()
