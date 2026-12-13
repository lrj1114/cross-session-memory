"""Independent RGB-D background alignment; excludes detected equipment pixels."""
import numpy as np,cv2

def rigid(a,b):
 ca=a.mean(0);cb=b.mean(0);u,s,vt=np.linalg.svd((a-ca).T@(b-cb));R=vt.T@u.T
 if np.linalg.det(R)<0:vt[-1]*=-1;R=vt.T@u.T
 return R,cb-R@ca

def scene_alignment(image_a,depth_a,K_a,image_b,depth_b,K_b,boxes_a=(),boxes_b=(),points_a=None,points_b=None):
 # Return a transform from B camera to A camera using background only.
 masks=[]
 for im,boxes in [(image_a,boxes_a),(image_b,boxes_b)]:
  mask=np.ones(im.shape[:2],dtype='uint8')*255
  for b in boxes:
   x0,y0,x1,y1=np.round(b).astype(int);cv2.rectangle(mask,(max(0,x0-4),max(0,y0-4)),(x1+4,y1+4),0,-1)
  masks.append(mask)
 result=dict(accepted=False,feature_matches=0,inliers=0,method='SIFT background + ratio test + RGB-D 3D rigid RANSAC',rotation_b_to_a=None,translation_b_to_a=None)
 if points_a is None:
  extractor=cv2.SIFT_create(nfeatures=4000,contrastThreshold=.025);ka,da=extractor.detectAndCompute(cv2.cvtColor(image_a,cv2.COLOR_RGB2GRAY),masks[0]);kb,db=extractor.detectAndCompute(cv2.cvtColor(image_b,cv2.COLOR_RGB2GRAY),masks[1])
  if da is None or db is None:return result
  pairs=cv2.BFMatcher(cv2.NORM_L2).knnMatch(db,da,k=2);matches=[m for p in pairs if len(p)==2 for m,n in [p] if m.distance<.72*n.distance]
 else:
  ka=[];kb=[];matches=[];result['method']='SuperPoint/LightGlue background + RGB-D rigid RANSAC'
  for a,b in zip(points_a,points_b):
   xa,ya=np.round(a).astype(int);xb,yb=np.round(b).astype(int)
   if not (0<=xa<masks[0].shape[1] and 0<=ya<masks[0].shape[0] and 0<=xb<masks[1].shape[1] and 0<=yb<masks[1].shape[0]):continue
   if masks[0][ya,xa]==0 or masks[1][yb,xb]==0:continue
   i=len(ka);ka.append(cv2.KeyPoint(float(a[0]),float(a[1]),1));kb.append(cv2.KeyPoint(float(b[0]),float(b[1]),1));matches.append(cv2.DMatch(i,i,0))
 result['feature_matches']=len(matches)
 aa=[];bb=[];pixels=[]
 def point(k,depth,K):
  u,v=k.pt;x=int(round(u));y=int(round(v));h,w=depth.shape
  if not (2<=x<w-2 and 2<=y<h-2):return None
  vals=depth[y-1:y+2,x-1:x+2];vals=vals[(vals>.3)&(vals<15)&np.isfinite(vals)]
  if len(vals)<5 or np.quantile(vals,.8)-np.quantile(vals,.2)>.3:return None
  z=float(np.median(vals));return np.array([(u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1],z])
 for m in matches:
  a=point(ka[m.trainIdx],depth_a,K_a);b=point(kb[m.queryIdx],depth_b,K_b)
  if a is not None and b is not None:aa.append(a);bb.append(b);pixels.append(ka[m.trainIdx].pt)
 if len(aa)<12:return result
 a=np.array(aa);b=np.array(bb);rng=np.random.default_rng(7);best=np.zeros(len(a),bool)
 for _ in range(180):
  ids=rng.choice(len(a),3,replace=False)
  if np.linalg.norm(np.cross(b[ids[1]]-b[ids[0]],b[ids[2]]-b[ids[0]]))<.005:continue
  R,t=rigid(b[ids],a[ids]);inliers=np.linalg.norm(b@R.T+t-a,axis=1)<.2
  if inliers.sum()>best.sum():best=inliers
 if best.sum()<12:return result
 R,t=rigid(b[best],a[best]);err=np.linalg.norm(b@R.T+t-a,axis=1);pts=np.array(pixels)[best];spread=np.ptp(pts,axis=0);area=float(np.prod(spread)/(image_a.shape[0]*image_a.shape[1]));ratio=float(best.mean());med=float(np.median(err[best]));accepted=int(best.sum())>=12 and ratio>=.3 and med<=.16 and area>=.025
 result.update(accepted=bool(accepted),inliers=int(best.sum()),inlier_ratio=ratio,median_error_m=med,background_coverage_fraction=area,rotation_b_to_a=R.tolist(),translation_b_to_a=t.tolist());return result
