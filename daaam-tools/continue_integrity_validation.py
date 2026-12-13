"""Finite continuation: audit short static run, native dynamic contrast, full static run.
Does not claim unattended arbitrary development or continue after the finite plan ends.
"""
import json,subprocess,sys,time,traceback,os
from pathlib import Path
ROOT=Path('/home/jialianzheng/daaam-runtime/integrity-fix-20261105');TOOL='/home/jialianzheng/daaam-tools/run_integrity_experiment.py';PY='/home/jialianzheng/.venvs/daaam/bin/python'
s={'pid':os.getpid(),'completed':False,'stage':'waiting_static300','started_unix':time.time()}
def save(**kw):
 s.update(kw,updated_unix=time.time());t=ROOT/'continuation.tmp';t.write_text(json.dumps(s,ensure_ascii=False,indent=2));t.replace(ROOT/'continuation-status.json')
def run(name,frames,dynamic=False):
 save(stage=name)
 with (ROOT/(name+'-driver.log')).open('w') as f:
  cmd=[PY,'-u',TOOL,'--frames',str(frames),'--output',str(ROOT/name)]
  if dynamic:cmd.append('--dynamic')
  proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT);s['active_child_pid']=proc.pid;save();code=proc.wait(timeout=max(1200,frames*4))
 data=json.loads((ROOT/name/'status.json').read_text());s[name]=data;save()
 return bool(data.get('integrity_passed'))
try:
 save();deadline=time.monotonic()+900
 while True:
  data=json.loads((ROOT/'static300/status.json').read_text())
  if data['stage']=='failed':raise RuntimeError('static300 failed; no full run launched')
  if data.get('completed'):break
  if time.monotonic()>deadline:raise TimeoutError('static300 never completed')
  time.sleep(2)
 if not data.get('integrity_passed'):raise RuntimeError('static300 ledger did not pass')
 s['static300']=data;save()
 try:s['dynamic300_integrity_passed']=run('dynamic300',300,True)
 except Exception as e:s['dynamic300_error']=repr(e);save()
 passed=run('full8213',8213)
 save(stage='finite_validation_finished',completed=True,full_integrity_passed=passed,finished_unix=time.time(),remaining=['Strict singleGPU10Hz performance and dependency/TRT alignment','Dynamic quality and trajectory verification, not just frame accounting','Other6 benchmark sequences and full scoring'])
 with (ROOT/'README.md').open('a') as f:f.write('\n\n后台有限测试链已结束；逐项实际结果见continuation-status.json。完整性结论为'+str(passed)+'；不能等同完整论文复现。\n')
except Exception as e:
 save(stage='failed',error=repr(e),traceback=traceback.format_exc());print(traceback.format_exc(),flush=True)
