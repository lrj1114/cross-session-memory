import json,os,subprocess,sys
from pathlib import Path
ROOT=Path('/home/jialianzheng/daaam-runtime/fire-vision-20261103');p=ROOT/'background-job.json'
if p.exists():
 d=json.loads(p.read_text());proc=Path('/proc')/str(d['pid'])/'cmdline'
 if proc.exists() and 'run_fire_vision.py' in proc.read_text().replace('\0',' '):print('Already running',d['pid']);sys.exit()
cmd=[sys.executable,'-u',str(Path(__file__).with_name('run_fire_vision.py'))];env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='8')
with (ROOT/'job.log').open('ab') as log:q=subprocess.Popen(cmd,cwd='/home/jialianzheng',env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
p.write_text(json.dumps(dict(pid=q.pid,command=cmd,physical_gpu=0,detached=True,status=str(ROOT/'status.json'),log=str(ROOT/'job.log')),indent=2));print('Detached GPU job',q.pid)
