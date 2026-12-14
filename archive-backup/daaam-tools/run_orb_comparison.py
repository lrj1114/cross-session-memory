"""Finite paired ORB-SLAM3 experiment on same recorded RGB-D, with read-only audit exports."""
from pathlib import Path
import os,sys,json,subprocess,time,traceback
from datetime import datetime
from zoneinfo import ZoneInfo
O=Path('/home/jialianzheng/daaam-runtime/odometry-comparison-20261106');G=O.parent/'multi-session-20261031/technical-guide';mode=sys.argv[1];label=sys.argv[2];limit=int(sys.argv[3]) if len(sys.argv)>3 else 5997;pace=float(sys.argv[4]) if len(sys.argv)>4 else 1.;W=O/label;W.mkdir(exist_ok=False);start=time.monotonic();G.mkdir(exist_ok=True)
def status(stage,**kw):
 d={'mode':mode,'label':label,'stage':stage,'updated_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'elapsed_s':time.monotonic()-start,'input_frames':limit,'ground_constraint':False,**kw};(W/'status.json').write_text(json.dumps(d,ensure_ascii=False,indent=2));print(json.dumps(d,ensure_ascii=False),flush=True)
try:
 assert (O/'dataset/manifest.json').exists();exe=O/'ORB_SLAM3/audit-bin/recorded_rgbd_audit';assert exe.exists();env=os.environ.copy();env['LD_LIBRARY_PATH']=str(O/'ORB_SLAM3/lib')+':'+str(O/'pangolin-install/lib')+':'+str(O.parent/'env/lib')+':'+env.get('LD_LIBRARY_PATH','');env['OMP_NUM_THREADS']='4';env['OPENBLAS_NUM_THREADS']='1';cmd=[str(exe),str(O/'ORB_SLAM3/Vocabulary/ORBvoc.txt'),str(O/('rgbdi.yaml' if mode=='imu' else 'rgbd.yaml')),str(O/'dataset'),str(W),mode,str(limit),str(pace)];(W/'command.json').write_text(json.dumps({'command':cmd,'OMP_NUM_THREADS':'4','pace':pace,'viewer':False,'no_ground_prior':True},indent=2));status('running')
 with (W/'run.log').open('ab') as f:p=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
 while p.poll() is None:
  count=0;path=W/'frame-audit.csv'
  if path.exists():
   with path.open() as f:count=max(0,sum(1 for _ in f)-1)
  status('running',completed_input_frames=count,pid=p.pid);time.sleep(10)
 if p.returncode:raise RuntimeError(f'ORB process returned {p.returncode}; preserve run.log and partial audit')
 assert (W/'completed.json').exists() and (W/'final-camera-poses.csv').exists();status('complete',result=json.loads((W/'completed.json').read_text()))
except Exception as e:status('failed',error=str(e),traceback=traceback.format_exc());raise
