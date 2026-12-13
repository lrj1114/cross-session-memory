"""Bounded complete real-video workflow, detached by start_fire_workflow.py."""
import fcntl,json,os,subprocess,sys,time,traceback
from pathlib import Path
R=Path('/home/jialianzheng/daaam-runtime/fire-vision-20261103');T=Path(__file__).resolve().parent
STEPS=['run_fire_vision.py','refine_fire_classification.py','run_fire_vision.py','refine_fire_alignment.py','finalize_fire_memory.py','render_fire_evidence.py','build_fire_result_panels.py']
def write(data):
 p=R/'workflow-status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(p)
if __name__=='__main__':
 R.mkdir(exist_ok=True);lock=(R/'workflow.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);status=dict(status='running',pid=os.getpid(),started_unix_s=time.time(),completed_steps=[],scope='complete finite real-video workflow; no independent AI continuation');write(status)
 try:
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='0')
  for i,name in enumerate(STEPS):
   status.update(stage=name,step=i+1,total_steps=len(STEPS));write(status)
   with (R/f'workflow-{i+1}-{Path(name).stem}.log').open('ab') as log:subprocess.run([sys.executable,'-u',str(T/name)],cwd='/home/jialianzheng',env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,check=True)
   status['completed_steps'].append(name);write(status)
  status.update(status='complete',finished_unix_s=time.time());write(status)
 except Exception:
  status.update(status='failed',error=traceback.format_exc(),finished_unix_s=time.time());write(status);raise
