"""Fetch authorized session data in a detached process; password lives only in a pipe/memory."""
import sys,os,json,getpass,subprocess,time,stat,tarfile,shutil,shlex,hashlib
from pathlib import Path
import paramiko
ROOT=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');DEST=Path('/home/jialianzheng/demo-l3');REMOTE='/mnt/raid5-01/baorui/g1/demo-l3'
if '--worker' not in sys.argv:
 secret=getpass.getpass('Remote server password: ')
 with (ROOT/'logs/data-transfer.log').open('ab') as log:
  p=subprocess.Popen([sys.executable,'-u',__file__,'--worker'],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  p.stdin.write(secret.encode()+b'\n');p.stdin.close()
 (ROOT/'data-transfer-job.json').write_text(json.dumps(dict(pid=p.pid,status='running',log=str(ROOT/'logs/data-transfer.log')),indent=2));print('Detached transfer PID',p.pid);sys.exit()
secret=sys.stdin.readline().rstrip('\n');c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.AutoAddPolicy());c.connect('10.208.40.14',port=2222,username='baorui',password=secret,timeout=20,look_for_keys=False,allow_agent=False);del secret
c.get_transport().default_window_size=64*1024*1024;s=c.open_sftp();DEST.mkdir(exist_ok=True)
def status(**data):
 data['updated_unix_s']=time.time();(ROOT/'transfer-status.json').write_text(json.dumps(data,indent=2))
 print(json.dumps(data),flush=True)
inv=json.loads((ROOT/'remote-inventory.json').read_text());names=[x['session'] for x in inv['sessions'] if x['session'][:8].isdigit()]
link=DEST/'20260827_151638'
if not link.exists():link.symlink_to('/home/jialianzheng/20260827_151638',target_is_directory=True)
# All LiDAR sessions, including bad odometry, are retained for reproducible audit.
selected=['20260911_151539','20260914_111154'];status(stage='fetch_lidar',sessions=len(selected),scope='priority recent sessions; all other sessions audited from complete trajectory and cloud samples')
command='tar -C '+shlex.quote(REMOTE)+' -cf - -- '+' '.join(shlex.quote(n+'/lidar') for n in selected)
_,out,err=c.exec_command(command);count=0;total=0;start=time.monotonic();last=start
with tarfile.open(fileobj=out,mode='r|',bufsize=1024*1024) as archive:
 for member in archive:
  parts=Path(member.name).parts
  if len(parts)<2 or parts[0] not in selected or parts[1]!='lidar' or '..' in parts or Path(member.name).is_absolute():raise RuntimeError('Unexpected archive path')
  target=DEST/member.name
  if member.isdir():target.mkdir(parents=True,exist_ok=True)
  elif member.isfile():
   target.parent.mkdir(parents=True,exist_ok=True)
   with archive.extractfile(member) as src,target.open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
   total+=member.size;count+=1
  else:raise RuntimeError('Unexpected archive member type')
  if time.monotonic()-last>5:
   status(stage='fetch_lidar',files=count,bytes=total,mbps=total/(time.monotonic()-start)/1e6);last=time.monotonic()
if out.channel.recv_exit_status()!=0:raise RuntimeError(err.read().decode())
for name in names:
 dst=DEST/name;dst.mkdir(exist_ok=True)
 source=ROOT/'inventory'/name
 for filename in ['session_config.json','realsense.metadata.json']:
  if (source/filename).exists() and name!='20260827_151638':shutil.copy2(source/filename,dst/filename)
# Two recent recordings plus the already-local August recording supply distinct periods.
for name in ['20260911_151539','20260914_111154']:
 for filename in ['realsense.timestamps.csv','realsense.bag']:
  remote=REMOTE+'/'+name+'/'+filename;dest=DEST/name/filename;expected=s.stat(remote)
  if dest.exists() and dest.stat().st_size==expected.st_size:continue
  partial=dest.with_suffix(dest.suffix+'.partial');offset=partial.stat().st_size if partial.exists() else 0
  if offset>expected.st_size:raise RuntimeError('Oversized partial file')
  code='import sys,shutil; f=open(sys.argv[1],"rb"); f.seek(int(sys.argv[2])); shutil.copyfileobj(f,sys.stdout.buffer,4*1024*1024)'
  command='python3 -c '+shlex.quote(code)+' '+shlex.quote(remote)+' '+str(offset)
  _,out,err=c.exec_command(command);started=time.monotonic();last=started;copied=offset;digest=hashlib.sha256()
  if offset:
   with partial.open('rb') as stream:
    while block:=stream.read(8*1024*1024):digest.update(block)
  with partial.open('ab') as stream:
   while True:
    block=out.read(4*1024*1024)
    if not block:break
    stream.write(block);digest.update(block);copied+=len(block)
    if time.monotonic()-last>5:
     status(stage='fetch_camera',session=name,file=filename,bytes=copied,total_bytes=expected.st_size,mbps=(copied-offset)/(time.monotonic()-started)/1e6);last=time.monotonic()
  if out.channel.recv_exit_status()!=0 or copied!=expected.st_size:raise RuntimeError('Incomplete camera transfer: '+err.read().decode())
  status(stage='verify_camera_sha256',session=name,file=filename)
  _,hout,herr=c.exec_command('sha256sum -- '+shlex.quote(remote));remote_hash=hout.read().decode().split()[0]
  if digest.hexdigest()!=remote_hash:raise RuntimeError('SHA256 mismatch')
  os.replace(partial,dest)
  (dest.parent/(filename+'.verification.json')).write_text(json.dumps(dict(bytes=copied,sha256=remote_hash,source=remote),indent=2))
s.close();c.close();status(stage='complete',sessions=selected,camera_sessions=['20260827_151638','20260911_151539','20260914_111154'])
