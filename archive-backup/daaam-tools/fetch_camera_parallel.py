"""Parallel bounded SSH streams for large bags; resume chunks and verify whole-file SHA256."""
import sys,os,json,getpass,subprocess,time,shlex,hashlib,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,wait
import pexpect,paramiko
ROOT=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');DEST=Path('/home/jialianzheng/demo-l3');REMOTE='/mnt/raid5-01/baorui/g1/demo-l3'
if '--worker' not in sys.argv:
 secret=getpass.getpass('Remote server password: ')
 with (ROOT/'logs/parallel-transfer.log').open('ab') as log:
  p=subprocess.Popen([sys.executable,'-u',__file__,'--worker'],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  p.stdin.write(secret.encode()+b'\n');p.stdin.close()
 (ROOT/'data-transfer-job.json').write_text(json.dumps(dict(pid=p.pid,status='running',method='four native SSH gzip-1 ranges, resumed and SHA256 verified'),indent=2));print('Detached parallel transfer PID',p.pid);sys.exit()
secret=sys.stdin.readline().rstrip('\n');inventory=json.loads((ROOT/'remote-inventory.json').read_text())
def status(**x):x['updated_unix_s']=time.time();(ROOT/'transfer-status.json').write_text(json.dumps(x,indent=2));print(json.dumps(x),flush=True)
def connect():
 c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.AutoAddPolicy());c.connect('10.208.40.14',port=2222,username='baorui',password=secret,timeout=20,look_for_keys=False,allow_agent=False);return c
for name in ['20260911_151539','20260914_111154']:
 dest=DEST/name;bag=dest/'realsense.bag';expected=next(x for x in inventory['sessions'] if x['session']==name);size=next(x['size'] for x in expected['files'] if x['path']=='realsense.bag');parts=dest/'.bag-transfer-parts';parts.mkdir(exist_ok=True);block=(size+3)//4
 if (dest/'realsense.bag.verification.json').exists():continue
 if bag.exists() and bag.stat().st_size<block and not (parts/'0.part').exists():os.replace(bag,parts/'0.part')
 ranges=[(i,i*block,min(size,(i+1)*block)-i*block) for i in range(4)]
 def fetch(spec):
  index,start,length=spec;part=parts/f'{index}.part'
  for attempt in range(4):
   offset=part.stat().st_size if part.exists() else 0
   if offset==length:return
   if offset>length:raise RuntimeError('Oversized part')
   code='import sys\nf=open(sys.argv[1],"rb"); f.seek(int(sys.argv[2])); n=int(sys.argv[3])\nwhile n:\n b=f.read(min(n,4*1024*1024))\n if not b: raise RuntimeError("short source")\n sys.stdout.buffer.write(b); n-=len(b)'
   remote='set -o pipefail; python3 -c '+shlex.quote(code)+' '+shlex.quote(REMOTE+'/'+name+'/realsense.bag')+' '+str(start+offset)+' '+str(length-offset)+' | gzip -1'
   ssh=['ssh','-T','-p','2222','-o','StrictHostKeyChecking=accept-new','-o','ServerAliveInterval=30','-o','Compression=no','baorui@10.208.40.14',remote]
   command=shlex.join(ssh)+' | gzip -d >> '+shlex.quote(str(part))
   with (ROOT/'logs'/f'camera-{name}-part{index}.log').open('a') as log:
    child=pexpect.spawn('/bin/bash',['-o','pipefail','-c',command],encoding='utf-8',timeout=3);child.logfile_read=log;prompts=0
    while True:
     event=child.expect([r'(?i)password:',pexpect.EOF,pexpect.TIMEOUT])
     if event==0:
      prompts+=1
      if prompts>1:raise RuntimeError('SSH authentication failed')
      child.sendline(secret)
     elif event==1:break
    child.close()
   if child.exitstatus==0 and part.stat().st_size==length:return
   time.sleep(2)
  raise RuntimeError('Range transfer failed')
 start=time.monotonic();initial=sum(p.stat().st_size for p in parts.glob('*.part'))
 with ThreadPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(fetch,spec) for spec in ranges]
  while not all(f.done() for f in futures):
   total=sum(p.stat().st_size for p in parts.glob('*.part'));status(stage='fetch_camera_parallel',session=name,bytes=total,total_bytes=size,logical_mbps=(total-initial)/max(1,time.monotonic()-start)/1e6)
   wait(futures,timeout=5)
  for f in futures:f.result()
 c=connect();s=c.open_sftp();s.get(REMOTE+'/'+name+'/realsense.timestamps.csv',str(dest/'realsense.timestamps.csv'));s.close()
 _,out,_=c.exec_command('sha256sum -- '+shlex.quote(REMOTE+'/'+name+'/realsense.bag'))
 status(stage='assemble_and_verify_camera',session=name)
 assembled=bag.with_suffix('.bag.assembling');h=hashlib.sha256()
 with assembled.open('wb') as target:
  for i,_,_ in ranges:
   with (parts/f'{i}.part').open('rb') as stream:
    while data:=stream.read(8*1024*1024):target.write(data);h.update(data)
 remote_hash=out.read().decode().split()[0];c.close()
 if assembled.stat().st_size!=size or h.hexdigest()!=remote_hash:raise RuntimeError('Whole-file size or SHA256 mismatch')
 os.replace(assembled,bag);(dest/'realsense.bag.verification.json').write_text(json.dumps(dict(bytes=size,sha256=remote_hash,source=REMOTE+'/'+name+'/realsense.bag'),indent=2))
 for i,_,_ in ranges:(parts/f'{i}.part').unlink()
 parts.rmdir();print('Verified',name,flush=True)
status(stage='complete',camera_sessions=['20260827_151638','20260911_151539','20260914_111154'])
