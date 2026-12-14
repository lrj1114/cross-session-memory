"""Native rsync transfer, detached, with an in-memory password and private PTY."""
import os,sys,getpass,subprocess,json,time,hashlib,shlex
from pathlib import Path
import pexpect,paramiko
ROOT=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');DEST=Path('/home/jialianzheng/demo-l3');REMOTE='/mnt/raid5-01/baorui/g1/demo-l3'
if '--worker' not in sys.argv:
 secret=getpass.getpass('Remote server password: ')
 with (ROOT/'logs/rsync-driver.log').open('ab') as log:
  p=subprocess.Popen([sys.executable,'-u',__file__,'--worker'],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  p.stdin.write(secret.encode()+b'\n');p.stdin.close()
 (ROOT/'data-transfer-job.json').write_text(json.dumps(dict(pid=p.pid,status='running',method='native rsync, password not written to disk'),indent=2));print('Detached rsync driver PID',p.pid);sys.exit()
secret=sys.stdin.readline().rstrip('\n');inventory=json.loads((ROOT/'remote-inventory.json').read_text())
def update(**x):x['updated_unix_s']=time.time();(ROOT/'transfer-status.json').write_text(json.dumps(x,indent=2))
for name in ['20260911_151539','20260914_111154']:
 dest=DEST/name;partial=dest/'realsense.bag.partial';bag=dest/'realsense.bag'
 if partial.exists() and not bag.exists():os.replace(partial,bag)
 expected=next(x for x in inventory['sessions'] if x['session']==name);size=next(x['size'] for x in expected['files'] if x['path']=='realsense.bag')
 cmd=['-avz','--partial','--append-verify','--info=progress2','--include=/realsense.bag','--include=/realsense.timestamps.csv','--exclude=*','-e','ssh -p 2222 -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30',f'baorui@10.208.40.14:{REMOTE}/{name}/',str(dest)+'/']
 start=time.monotonic();initial=bag.stat().st_size if bag.exists() else 0;prompts=0
 with (ROOT/'logs'/('rsync-'+name+'.log')).open('a') as log:
  child=pexpect.spawn('/usr/bin/rsync',cmd,encoding='utf-8',timeout=2);child.logfile_read=log
  while True:
   event=child.expect([r'(?i)password:',pexpect.EOF,pexpect.TIMEOUT])
   if event==0:
    prompts+=1
    if prompts>1:raise RuntimeError('SSH authentication failed')
    child.sendline(secret)
   elif event==1:break
   copied=bag.stat().st_size if bag.exists() else 0
   update(stage='fetch_camera_rsync',session=name,bytes=copied,total_bytes=size,logical_mbps=max(0,copied-initial)/max(1,time.monotonic()-start)/1e6)
  child.close()
  if child.exitstatus!=0:raise RuntimeError('rsync failed; inspect log')
 if bag.stat().st_size!=size:raise RuntimeError('Size mismatch after rsync')
 update(stage='verify_camera_sha256',session=name)
 c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.AutoAddPolicy());c.connect('10.208.40.14',port=2222,username='baorui',password=secret,timeout=20,look_for_keys=False,allow_agent=False)
 _,stdout,_=c.exec_command('sha256sum -- '+shlex.quote(REMOTE+'/'+name+'/realsense.bag'));remote_hash=stdout.read().decode().split()[0];c.close()
 h=hashlib.sha256()
 with bag.open('rb') as stream:
  while chunk:=stream.read(8*1024*1024):h.update(chunk)
 if h.hexdigest()!=remote_hash:raise RuntimeError('SHA256 mismatch after rsync')
 (dest/'realsense.bag.verification.json').write_text(json.dumps(dict(bytes=size,sha256=remote_hash,source=REMOTE+'/'+name+'/realsense.bag'),indent=2))
 print('Verified',name,flush=True)
update(stage='complete',camera_sessions=['20260827_151638','20260911_151539','20260914_111154'])
