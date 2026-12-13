"""Start the bounded, resumable patrol-memory job detached from the terminal."""
import json,os,subprocess,sys
from pathlib import Path
from patrol_memory import ROOT
ROOT.mkdir(parents=True,exist_ok=True);file=ROOT/'background-job.json'
if file.exists():
 old=json.loads(file.read_text());proc=Path('/proc')/str(old['pid'])/'cmdline'
 if proc.exists() and str(Path(__file__).with_name('run_patrol_memory.py')) in proc.read_bytes().decode().split('\0'):
  print('Already running',old['pid']);sys.exit(0)
cmd=[sys.executable,'-u',str(Path(__file__).with_name('run_patrol_memory.py'))]
with (ROOT/'job.log').open('ab') as log:job=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,cwd='/home/jialianzheng')
file.write_text(json.dumps(dict(pid=job.pid,command=cmd,log=str(ROOT/'job.log'),status=str(ROOT/'status.json'),detached=True,scope='finite data import and replay checks; no autonomous AI continuation'),ensure_ascii=False,indent=2));print('Detached PID',job.pid)
