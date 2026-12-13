"""Native ORB RGB-D fallback; excludes lost frames and unmerged maps, never fills gaps."""
from pathlib import Path
import argparse,json,subprocess,os,csv,re,time,sys
import numpy as np,cv2
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();D=a.dataset;W=a.output;W.mkdir(parents=True,exist_ok=False);O=Path('/home/jialianzheng/daaam-runtime/odometry-comparison-20261106');meta=json.loads((D/'camera_info.json').read_text());K=np.array(meta['intrinsics']);ts=np.array(json.loads((D/'timestamps.json').read_text()));N=len(ts);inp=W/'input';(inp/'depth').mkdir(parents=True);(inp/'rgb').symlink_to((D/'rgb').resolve(),target_is_directory=True);cv2.setNumThreads(3)
with (inp/'associations.txt').open('w') as f:
 for i,t in enumerate(ts):
  z=np.load(D/'depth'/f'{i:06d}.npy');z=np.where(np.isfinite(z)&(z>=.25)&(z<=8),np.rint(z*1000),0).astype(np.uint16);cv2.imwrite(str(inp/'depth'/f'{i:06d}.png'),z);f.write(f'{t-ts[0]+1:.9f} rgb/{i:06d}.png {t-ts[0]+1:.9f} depth/{i:06d}.png\n')
cfg=(O/'rgbd.yaml').read_text()
for key,value in {'Camera1.fx':K[0,0],'Camera1.fy':K[1,1],'Camera1.cx':K[0,2],'Camera1.cy':K[1,2],'Camera.width':meta['width'],'Camera.height':meta['height'],'Camera.fps':float(1/np.median(np.diff(ts)))}.items():cfg=re.sub(r'^'+re.escape(key)+r':.*$',key+': '+str(value),cfg,flags=re.M)
(W/'camera.yaml').write_text(cfg);native=W/'native';native.mkdir();cmd=[str(O/'ORB_SLAM3/audit-bin/recorded_rgbd_audit'),str(O/'ORB_SLAM3/Vocabulary/ORBvoc.txt'),str(W/'camera.yaml'),str(inp),str(native),'rgbd',str(N),'1'];env=os.environ.copy();env['LD_LIBRARY_PATH']=str(O/'ORB_SLAM3/lib')+':'+str(O/'pangolin-install/lib')+':'+env.get('LD_LIBRARY_PATH','');env['OMP_NUM_THREADS']='4';(W/'command.json').write_text(json.dumps(cmd,indent=2))
with (W/'native.log').open('ab') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
rows=list(csv.DictReader((native/'final-camera-poses.csv').open()));states={int(r['frame']):int(r['state']) for r in csv.DictReader((native/'frame-audit.csv').open())};mapped=[]
for r in rows:
 i=int(np.argmin(abs((ts-ts[0]+1)-float(r['t']))))
 if abs(ts[i]-ts[0]+1-float(r['t']))<1e-5 and states.get(i)==2 and int(r['lost'])==0:mapped.append((i,r))
counts={}
for i,r in mapped:counts[int(r['map_id'])]=counts.get(int(r['map_id']),0)+1
assert counts,'No successfully tracked final map';main=max(counts,key=counts.get);mapped=sorted([(i,r) for i,r in mapped if int(r['map_id'])==main]);assert len(mapped)>=N*.95,'Largest coherent map has less than 95% valid coverage; fallback rejected'
data=W/'dataset'
for part in ['rgb','depth','pose']:(data/part).mkdir(parents=True,exist_ok=True)
poses=[];ids=[]
for j,(i,r) in enumerate(mapped):
 ids.append(i);T=np.eye(4);T[:3,:3]=Rotation.from_quat([float(r[k]) for k in ['qx','qy','qz','qw']]).as_matrix();T[:3,3]=[float(r[k]) for k in ['x','y','z']];poses.append(T)
 for part,ext in [('rgb','png'),('depth','npy')]:(data/part/f'{j:06d}.{ext}').symlink_to((D/part/f'{i:06d}.{ext}').resolve())
(data/'camera_info.json').symlink_to((D/'camera_info.json').resolve());(data/'timestamps.json').write_text(json.dumps(ts[ids].tolist()));np.savetxt(data/'pose/poses.txt',np.array(poses).reshape(-1,16));(data/'original-frame-indices.json').write_text(json.dumps(ids));(data/'manifest.json').write_text(json.dumps({'frames':len(ids),'nominal_fps':float(1/np.median(np.diff(ts[ids]))),'original_frames':N,'excluded_lost_or_other_map_frames':N-len(ids),'pose_source':'Native ORB-SLAM3 RGB-D; largest coherent map; no interpolated missing poses','no_ground_prior':True},indent=2))
subprocess.run([sys.executable,str(Path(__file__).parent/'orient_visual_world.py'),'--dataset',str(data),'--poses',str(data/'pose/poses.txt'),'--output',str(W/'world')],check=True)
(data/'pose/poses.txt').rename(data/'pose/poses-optical-world.txt')
(data/'pose/poses.txt').symlink_to((W/'world/pose/poses.txt').resolve())
(W/'completed.json').write_text(json.dumps({'raw_frames':N,'valid_frames':len(ids),'coverage':len(ids)/N,'map_counts':counts,'selected_map':main,'dataset':str(data)},indent=2));print('ORB fallback complete',len(ids),'/',N,flush=True)
