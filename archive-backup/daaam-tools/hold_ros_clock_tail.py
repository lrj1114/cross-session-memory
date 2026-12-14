"""Keep clock publisher alive after bag playback to allow final image/label delivery.
Never changes or advances the recorded time. Never sends additional image frames.
"""
import argparse,time,json,os
import psutil,rclpy
from rosgraph_msgs.msg import Clock
from rclpy.qos import QoSProfile,ReliabilityPolicy
p=argparse.ArgumentParser();p.add_argument('--player-pid',type=int,required=True);p.add_argument('--grace-seconds',type=float,default=5);a=p.parse_args()
rclpy.init();n=rclpy.create_node('reproduction_clock_tail');pub=n.create_publisher(Clock,'/clock',QoSProfile(depth=10,reliability=ReliabilityPolicy.BEST_EFFORT));last=[]
def receive(m):last[:]=[m]
sub=n.create_subscription(Clock,'/clock',receive,QoSProfile(depth=10,reliability=ReliabilityPolicy.BEST_EFFORT))
start=time.monotonic()
while psutil.pid_exists(a.player_pid):
 try:
  if psutil.Process(a.player_pid).status()==psutil.STATUS_ZOMBIE:break
 except psutil.NoSuchProcess:break
 rclpy.spin_once(n,timeout_sec=.1)
 if time.monotonic()-start>6000:raise TimeoutError('Playback never exited')
end=time.monotonic()+a.grace_seconds
while time.monotonic()<end:
 if last:pub.publish(last[0])
 rclpy.spin_once(n,timeout_sec=.05)
print(json.dumps({'player_pid':a.player_pid,'tail_grace_seconds':a.grace_seconds,'last_clock':{'sec':last[0].clock.sec,'nanosec':last[0].clock.nanosec} if last else None,'additional_images':0}),flush=True)
n.destroy_node();rclpy.shutdown()
