"""Read-only input checks and independent candidate-pair RGB-D PnP diagnostics."""
from pathlib import Path
import json,hashlib
import numpy as np,cv2
O=Path('/home/jialianzheng/daaam-runtime/odometry-comparison-20261106');S=Path(json.loads((O/'dataset/manifest.json').read_text())['source']);D=O/'dataset'
K=np.array(json.loads((D/'manifest.json').read_text())['K']);fs=cv2.FileStorage(str(O/'rgbd.yaml'),cv2.FILE_STORAGE_READ)
config=np.array([[fs.getNode('Camera1.fx').real(),0,fs.getNode('Camera1.cx').real()],[0,fs.getNode('Camera1.fy').real(),fs.getNode('Camera1.cy').real()],[0,0,1]])
assert np.allclose(K,config,atol=1e-9);samples=[]
for i in [0,100,500,1000,2000,3000,4000,5000,5900,5996]:
 im=cv2.imread(str(S/'rgb'/f'{i:06d}.png'));raw=np.load(S/'depth'/f'{i:06d}.npy');rgb=cv2.imread(str(D/'rgb'/f'{i:06d}.png'));mm=cv2.imread(str(D/'depth'/f'{i:06d}.png'),-1)
 expected=cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA);dep=cv2.resize(raw,(640,360),interpolation=cv2.INTER_NEAREST);mask=np.isfinite(dep)&(dep>=.25)&(dep<=8)
 samples.append({'frame':i,'rgb_exact_source_resize':bool(np.array_equal(rgb,expected)),'depth_shape':list(mm.shape),'depth_type':str(mm.dtype),'valid_depth_fraction':float((mm>0).mean()),'depth_unit_max_error_m':float(np.max(np.abs(mm[mask]/1000-dep[mask])))})
loops=json.loads((O.parent/'visual-height-20261106/rgbd-ground-loop-v2/report.json').read_text())['loops'];orb=cv2.ORB_create(nfeatures=3000);matcher=cv2.BFMatcher(cv2.NORM_HAMMING);checks=[];montage=None
for pair in loops:
 a,b=pair['a'],pair['b'];ia=cv2.imread(str(D/'rgb'/f'{a:06d}.png'));ib=cv2.imread(str(D/'rgb'/f'{b:06d}.png'));ka,da=orb.detectAndCompute(ia,None);kb,db=orb.detectAndCompute(ib,None)
 matches=[p for p,q in matcher.knnMatch(da,db,k=2) if p.distance<.75*q.distance];dep=cv2.imread(str(D/'depth'/f'{a:06d}.png'),-1)/1000;obj=[];uv=[];kept=[]
 for m in matches:
  u,v=ka[m.queryIdx].pt;x,y=round(u),round(v);z=dep[y,x]
  if .25<z<=8:obj.append([(u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1],z]);uv.append(kb[m.trainIdx].pt);kept.append(m)
 n=0;error=None
 if len(obj)>=6:
  ok,r,t,inliers=cv2.solvePnPRansac(np.array(obj),np.array(uv),K,None,iterationsCount=300,reprojectionError=3,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
  if ok and inliers is not None:
   n=len(inliers);projected=cv2.projectPoints(np.array(obj)[inliers[:,0]],r,t,K,None)[0][:,0];error=float(np.median(np.linalg.norm(projected-np.array(uv)[inliers[:,0]],axis=1)))
   if montage is None and n>=20:montage=cv2.drawMatches(ia,ka,ib,kb,[kept[j] for j in inliers[:40,0]],None,flags=2)
 checks.append({'a':a,'b':b,'ratio_matches':len(matches),'matches_with_depth':len(obj),'pnp_ransac_inliers':n,'median_reprojection_px':error})
if montage is not None:cv2.imwrite(str(O/'revisit-pnp-diagnostic.png'),montage)
report={'K_manifest':K.tolist(),'K_config':config.tolist(),'K_matches':True,'samples':samples,'depth_factor':fs.getNode('RGBD.DepthMapFactor').real(),'loopClosing_enabled':bool(fs.getNode('loopClosing').real()),'revisit_pair_checks':checks,'limits':['Sampled file consistency is not independent sensor calibration or proof original depth/color alignment is accurate','PnP checks use previously selected revisit pairs, are diagnostics, and are not fed into native SLAM','Old wrong-principal-point v2 and RTAB v1 runs aborted and excluded; original K was already correct','Stereo.b is inherited from the official example, not independently measured device IR baseline; it affects synthetic stereo weighting/near-far threshold, not depth PNG units']}
(O/'input-and-revisit-audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
