"""Read-only inventory and bounded metadata/point-cloud sampling via SSH/SFTP."""
import getpass,json,sys,stat,time
from pathlib import Path,PurePosixPath
import paramiko
OUT=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031')
REMOTE='/mnt/raid5-01/baorui/g1/demo-l3'
c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
password=getpass.getpass('Remote server password: ')
c.connect('10.208.40.14',port=2222,username='baorui',password=password,timeout=20,auth_timeout=20,banner_timeout=20,look_for_keys=False,allow_agent=False)
del password
s=c.open_sftp(); inventory=[]
for entry in sorted(s.listdir_attr(REMOTE),key=lambda e:e.filename):
 if not stat.S_ISDIR(entry.st_mode):continue
 name=entry.filename; remote=REMOTE+'/'+name; local=OUT/'inventory'/name;local.mkdir(parents=True,exist_ok=True)
 result=dict(session=name,files=[],samples=[],errors=[])
 for sub in ['', 'lidar']:
  try:entries=s.listdir_attr(remote+('/'+sub if sub else ''))
  except IOError as e:result['errors'].append(str(e));continue
  for f in entries:
   rel=(sub+'/' if sub else '')+f.filename
   result['files'].append(dict(path=rel,size=f.st_size,is_dir=stat.S_ISDIR(f.st_mode)))
   if stat.S_ISREG(f.st_mode) and (f.filename.endswith(('.json','.yaml','.yml','.txt')) or rel=='lidar/trajectory.csv') and f.st_size<20*1024*1024:
    dst=local/rel;dst.parent.mkdir(parents=True,exist_ok=True);s.get(remote+'/'+rel,str(dst))
 try:
  frames=sorted([f for f in s.listdir_attr(remote+'/lidar/frames') if f.filename.endswith(('.npz','.pcd','.ply','.bin'))],key=lambda f:f.filename)
  result['lidar_frames']=len(frames);result['lidar_frame_bytes']=sum(f.st_size for f in frames)
  if frames:
   indices=sorted(set(round(i*(len(frames)-1)/11) for i in range(12)))
   for i in indices:
    f=frames[i];dst=local/'lidar/frames'/f.filename;dst.parent.mkdir(parents=True,exist_ok=True)
    s.get(remote+'/lidar/frames/'+f.filename,str(dst));result['samples'].append(f.filename)
 except IOError as e:result['errors'].append(str(e))
 inventory.append(result);(OUT/'remote-inventory.json').write_text(json.dumps(dict(remote=REMOTE,sessions=inventory),ensure_ascii=False,indent=2))
 print(name,'frames',result.get('lidar_frames'), 'bag GiB',round(next((f['size'] for f in result['files'] if f['path']=='realsense.bag'),0)/1024**3,2),flush=True)
s.close();c.close();print('Inventory collection complete',flush=True)
