"""Measure camera rotation from calibrated, masked, independent image features.

Depth is not used, so distant buildings also constrain orientation. A measured
rotation must have three-image cycle support before it enters a repair.
"""
import argparse,json
from pathlib import Path
import cv2,numpy as np,pyrealsense2 as rs
from scipy.spatial.transform import Rotation
from ultralytics import YOLO
from find_rgbd_loops import make_intr

def cycle_support(edges,limit_deg=1.5):
 adjacency={}
 for k,e in enumerate(edges):
  i,j=e['i'],e['j'];R=np.array(e['R_b_a']);adjacency.setdefault(i,{})[j]=(R,k);adjacency.setdefault(j,{})[i]=(R.T,k)
 result=[]
 for k,e in enumerate(edges):
  i,j=e['i'],e['j'];R=np.array(e['R_b_a']);cycles=[]
  for mid in set(adjacency[i])&set(adjacency[j]):
   via=adjacency[mid][j][0]@adjacency[i][mid][0]
   error=float(np.rad2deg(Rotation.from_matrix(R.T@via).magnitude()))
   if error<limit_deg:cycles.append(dict(frame=mid,error_deg=error))
  if cycles:result.append({**e,'cycles':cycles})
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--session',required=True);p.add_argument('--ranges',type=int,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--step',type=int,default=10);a=p.parse_args()
 assert len(a.ranges)%2==0;a.output.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(4);cv2.setRNGSeed(113)
 m=json.loads(a.manifest.read_text());d=Path(m['sessions'][a.session]['dataset']);intr=make_intr(json.loads((d/'camera_info.json').read_text()));sift=cv2.SIFT_create(nfeatures=6000,contrastThreshold=.018);detector=YOLO('/home/jialianzheng/daaam-runtime/models/yolo11n.pt');cache={}
 def frame(i):
  if i not in cache:
   path=d/'rgb'/f'{i:06d}.png';im=cv2.imread(str(path),0);mask=np.full(im.shape,255,np.uint8);boxes=detector.predict(str(path),device=0,verbose=False,conf=.2)[0].boxes
   for box,cls in zip(boxes.xyxy.cpu().numpy(),boxes.cls.cpu().numpy()):
    if cls not in [0,1,2,3,5,6,7,14,15,16,17,18,19,20,21,22,23]:continue
    x1,y1,x2,y2=box.astype(int);mask[max(0,y1-8):y2+9,max(0,x1-8):x2+9]=0
   kp,desc=sift.detectAndCompute(im,mask);uv=np.array([k.pt for k in kp]);xy=np.array([rs.rs2_deproject_pixel_to_point(intr,q.tolist(),1.)[:2] for q in uv]);cache[i]=(uv,xy,desc)
  return cache[i]
 windows=[]
 for lo,hi in zip(a.ranges[::2],a.ranges[1::2]):
  path=a.output/f'window-{lo}-{hi}.json'
  if path.exists():windows.append(json.loads(path.read_text()));continue
  edges=[]
  for j in range(lo+a.step,hi+1,a.step):
   uj,y,dj=frame(j)
   for lag in [a.step,2*a.step,4*a.step]:
    i=j-lag
    if i<lo:continue
    ui,x,di=frame(i);bf=cv2.BFMatcher();ab=bf.knnMatch(di,dj,k=2);ba=bf.knnMatch(dj,di,k=2);back={v[0].queryIdx:v[0].trainIdx for v in ba if len(v)==2 and v[0].distance<.7*v[1].distance}
    good=[v[0] for v in ab if len(v)==2 and v[0].distance<.7*v[1].distance and back.get(v[0].trainIdx)==v[0].queryIdx]
    if len(good)<40:continue
    ia=np.array([v.queryIdx for v in good]);ib=np.array([v.trainIdx for v in good]);X=x[ia];Y=y[ib]
    E,mask=cv2.findEssentialMat(X,Y,np.eye(3),method=cv2.USAC_MAGSAC,prob=.999,threshold=1/min(intr.fx,intr.fy),maxIters=5000)
    if E is None or E.shape!=(3,3):continue
    count,R,t,keep=cv2.recoverPose(E,X,Y,np.eye(3),mask=mask);valid=keep.ravel()>0
    if count<30 or count/len(good)<.25:continue
    if min(np.ptp(ui[ia][valid],axis=0))<100 or min(np.ptp(uj[ib][valid],axis=0))<100:continue
    edges.append(dict(i=i,j=j,R_b_a=R.tolist(),inliers=int(count),matches=len(good)))
   print(a.session,j,len(edges),flush=True)
  supported=cycle_support(edges);record=dict(start=lo,end=hi,raw=edges,edges=supported,step=a.step,threshold='>=30 positive-depth inliers, broad image support, >=1 three-image rotation cycle <1.5deg');path.write_text(json.dumps(record,indent=2));windows.append(record)
 out=dict(session_id=a.session,windows=windows,method='Masked SIFT, SDK-calibrated rays, essential rotation, independent three-image cycle support',limits=['Rotation only; no metric scale measured','Planar or low-parallax ambiguities can remain; requires separate cross-date checks'])
 (a.output/'measurements.json').write_text(json.dumps(out,indent=2));print('DONE',[(w['start'],len(w['edges']),len(w['raw'])) for w in windows],flush=True)
if __name__=='__main__':main()
