"""Join measured local motion to the surrounding trajectory in real time.

The correction vanishes smoothly at each window boundary. This controls the
transition, not endpoint identity, scale, floor height or validation scores.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def blend(source,trial,times,transition_seconds):
 distance=np.minimum(times-times[0],times[-1]-times);u=np.clip(distance/transition_seconds,0,1);weight=u*u*(3-2*u)
 Q=source.copy();delta=trial[:,:3,:3]@np.swapaxes(source[:,:3,:3],1,2)
 Q[:,:3,:3]=Rotation.from_rotvec(Rotation.from_matrix(delta).as_rotvec()*weight[:,None]).as_matrix()@source[:,:3,:3]
 Q[:,:3,3]=source[:,:3,3]+weight[:,None]*(trial[:,:3,3]-source[:,:3,3])
 return Q

def main():
 p=argparse.ArgumentParser();p.add_argument('--repair',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--transition-seconds',type=float,default=8.);a=p.parse_args()
 report=json.loads((a.repair/'report.json').read_text());src=Path(report['source_dataset']);P=np.loadtxt(src/'pose/poses.txt').reshape(-1,4,4);Q=P.copy();ts=np.array(json.loads((src/'timestamps.json').read_text()))
 for w in report['windows']:
  if not w['adopted']:continue
  lo,hi=w['start'],w['end'];trial=np.loadtxt(a.repair/f'window-{lo}-{hi}-trial-poses.txt').reshape(-1,4,4);Q[lo:hi+1]=blend(P[lo:hi+1],trial,ts[lo:hi+1],a.transition_seconds)
 dest=a.output/'dataset';(dest/'pose').mkdir(parents=True,exist_ok=True)
 for name in ['rgb','depth','camera_info.json','timestamps.json']:
  path=dest/name
  if not path.exists():path.symlink_to((src/name).resolve(),target_is_directory=(src/name).is_dir())
 np.savetxt(dest/'pose/poses.txt',Q.reshape(-1,16));out={**report,'dataset':str(dest.resolve()),'pose_sha256':hashlib.sha256((dest/'pose/poses.txt').read_bytes()).hexdigest(),'transition_seconds':a.transition_seconds,'blended_from':str(a.repair.resolve()),'method':'Timestamp-based smoothstep correction to original poses at local-window boundaries; no endpoint closure or rescaling','accuracy_accepted':False}
 (a.output/'report.json').write_text(json.dumps(out,indent=2));print(report['session_id'],np.max(np.linalg.norm(np.diff(Q[:,:3,3],axis=0),axis=1)/np.diff(ts)))
if __name__=='__main__':main()
