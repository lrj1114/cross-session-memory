"""Start the entire finite real-video workflow independently of this terminal."""
import json,subprocess,sys
from pathlib import Path
R=Path('/home/jialianzheng/daaam-runtime/fire-vision-20261103');p=R/'workflow-job.json'
if p.exists():
 old=json.loads(p.read_text());cmdline=Path('/proc')/str(old['pid'])/'cmdline'
 if cmdline.exists() and '/home/jialianzheng/daaam-tools/run_fire_workflow.py' in cmdline.read_bytes().decode().split('\0'):print('Already running',old['pid']);sys.exit()
cmd=[sys.executable,'-u',str(Path(__file__).with_name('run_fire_workflow.py'))]
with (R/'workflow.log').open('ab') as log:job=subprocess.Popen(cmd,cwd='/home/jialianzheng',stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
p.write_text(json.dumps(dict(pid=job.pid,command=cmd,status=str(R/'workflow-status.json'),all_seven_stages=True),indent=2));print('Detached complete workflow',job.pid)
