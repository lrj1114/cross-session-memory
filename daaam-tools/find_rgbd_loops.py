"""Find geometrically verified RGB-D loop edges; no endpoint identity prior.

SIFT retrieval, mutual ratio matching, depth-backed PnP and independent
current-depth consistency. Uses actual SDK inverse distortion calibration.
"""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import pyrealsense2 as rs


def make_intr(camera):
    intr=rs.intrinsics()
    intr.width,intr.height=camera['width'],camera['height']
    K=np.array(camera['intrinsics'])
    intr.fx,intr.fy,intr.ppx,intr.ppy=K[0,0],K[1,1],K[0,2],K[1,2]
    intr.coeffs=camera['distortion']
    intr.model=getattr(rs.distortion,camera['distortion_model'].split('.')[-1])
    return intr


def depth_point(depth,pixel,intr):
    x,y=np.rint(pixel).astype(int)
    if x<2 or y<2 or x>=intr.width-2 or y>=intr.height-2:return None
    patch=depth[y-1:y+2,x-1:x+2]
    valid=patch[(patch>.3)&(patch<8)]
    if len(valid)<5 or np.ptp(valid)>.15:return None
    return rs.rs2_deproject_pixel_to_point(intr,pixel.tolist(),float(np.median(valid)))


def verify(points_a,points_b,depth_a,depth_b,intr,diagnostics=None,min_pnp_ratio=.4,intr_b=None):
    diagnostics={} if diagnostics is None else diagnostics
    intr_b = intr if intr_b is None else intr_b
    diagnostics['input_matches']=len(points_a)
    xyz=[];norm=[];pixels=[];xyz_b=[]
    for a,b in zip(points_a,points_b):
        point=depth_point(depth_a,a,intr)
        point_b=depth_point(depth_b,b,intr_b)
        if point is None or point_b is None:continue
        ray=rs.rs2_deproject_pixel_to_point(intr_b,b.tolist(),1.)
        xyz.append(point);norm.append(ray[:2]);pixels.append(a);xyz_b.append(point_b)
    xyz=np.array(xyz,dtype=np.float64);norm=np.array(norm,dtype=np.float64)
    xyz_b=np.array(xyz_b,dtype=np.float64)
    diagnostics['dual_depth_matches']=len(xyz)
    if len(xyz)<20:return None
    ok,rvec,tvec,ids=cv2.solvePnPRansac(xyz,norm,np.eye(3),None,iterationsCount=1000,
                                      reprojectionError=2.5/min(intr_b.fx,intr_b.fy),confidence=.999,
                                      flags=cv2.SOLVEPNP_EPNP)
    diagnostics['pnp_inliers']=0 if ids is None else len(ids)
    if not ok or ids is None or len(ids)<20 or len(ids)/len(xyz)<min_pnp_ratio:return None
    ids=ids[:,0]
    rvec,tvec=cv2.solvePnPRefineLM(xyz[ids],norm[ids],np.eye(3),None,rvec,tvec)
    R=cv2.Rodrigues(rvec)[0]
    transformed=xyz@R.T+tvec.reshape(3)
    residual=np.linalg.norm(transformed-xyz_b,axis=1)
    good=ids[residual[ids]<.15]
    diagnostics['metric_inliers']=len(good)
    diagnostics['pnp_depth_median_m']=float(np.median(residual[ids]))
    if len(good)<20 or len(good)/len(ids)<.7:return None
    xy=np.array(pixels)[good]
    if np.ptp(xy[:,0])<100 or np.ptp(xy[:,1])<80:return None
    # Refit the rigid transform with metric 3D-to-3D correspondences.
    a,b=xyz[good],xyz_b[good]
    ca,cb=a.mean(axis=0),b.mean(axis=0)
    U,_,Vt=np.linalg.svd((a-ca).T@(b-cb))
    R3=Vt.T@U.T
    if np.linalg.det(R3)<0:
        Vt[-1]*=-1
        R3=Vt.T@U.T
    t3=cb-R3@ca
    errors=np.linalg.norm(a@R3.T+t3-b,axis=1)
    if np.median(errors)>.06:return None
    if np.linalg.norm(t3-tvec.reshape(3))>.15:return None
    T=np.eye(4);T[:3,:3]=R3;T[:3,3]=t3
    return dict(T_b_a=T.tolist(),inliers=len(good),usable_matches=len(xyz),
                pnp_inliers=len(ids),median_3d_error_m=float(np.median(errors)),
                p90_3d_error_m=float(np.percentile(errors,90)),
                visual_separation_m=float(np.linalg.norm(t3)))


def verify_single_depth(points_a,points_b,depth_a,depth_b,intr,diagnostics=None,intr_b=None):
    """Standard depth-backed PnP, with current-depth checks where observable.

    A current frame need not provide depth for every old 3D landmark. Require
    broad, numerous PnP support and check available independent current depths.
    These candidates still need multi-view temporal consistency before use.
    """
    diagnostics={} if diagnostics is None else diagnostics
    intr_b = intr if intr_b is None else intr_b
    xyz=[];norm=[];pixels=[];current_xyz=[]
    for a,b in zip(points_a,points_b):
        p=depth_point(depth_a,a,intr)
        if p is None:continue
        xyz.append(p);pixels.append(a)
        norm.append(rs.rs2_deproject_pixel_to_point(intr_b,b.tolist(),1.)[:2])
        q=depth_point(depth_b,b,intr_b)
        current_xyz.append([np.nan]*3 if q is None else q)
    xyz=np.array(xyz,dtype=float);norm=np.array(norm,dtype=float)
    diagnostics['single_depth_matches']=len(xyz)
    if len(xyz)<25:return None
    ok,r,t,ids=cv2.solvePnPRansac(xyz,norm,np.eye(3),None,iterationsCount=10000,
                                  reprojectionError=2/min(intr_b.fx,intr_b.fy),confidence=.9999,
                                  flags=cv2.SOLVEPNP_EPNP)
    diagnostics['pnp_inliers']=0 if ids is None else len(ids)
    if not ok or ids is None or len(ids)<20 or len(ids)/len(xyz)<.2:return None
    ids=ids[:,0]
    xy=np.array(pixels)[ids]
    if np.ptp(xy[:,0])<150 or np.ptp(xy[:,1])<100:return None
    r,t=cv2.solvePnPRefineLM(xyz[ids],norm[ids],np.eye(3),None,r,t)
    R=cv2.Rodrigues(r)[0];projected=xyz[ids]@R.T+t.reshape(3)
    if np.any(projected[:,2]<=0):return None
    pixel_error=np.linalg.norm(projected[:,:2]/projected[:,2:]-norm[ids],axis=1)*min(intr_b.fx,intr_b.fy)
    if np.median(pixel_error)>1.2:return None
    observed=np.array(current_xyz)[ids]
    valid=np.isfinite(observed).all(axis=1)
    residual=np.linalg.norm(projected[valid]-observed[valid],axis=1)
    diagnostics['independent_depth_matches']=int(valid.sum())
    diagnostics['independent_depth_median_m']=float(np.median(residual)) if len(residual) else None
    if len(residual)>=8 and (np.median(residual)>.2 or np.mean(residual<.3)<.7):return None
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=t.reshape(3)
    return dict(T_b_a=T.tolist(),inliers=len(ids),usable_matches=len(xyz),pnp_inliers=len(ids),
                median_3d_error_m=float(np.median(residual)) if len(residual) else None,
                median_reprojection_px=float(np.median(pixel_error)),
                independent_depth_matches=int(valid.sum()),
                visual_separation_m=float(np.linalg.norm(t)),
                requires_temporal_consistency=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--step',type=int,default=60)
    parser.add_argument('--all-pairs',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(8);cv2.setRNGSeed(0)
    intr=make_intr(json.loads((args.source/'camera_info.json').read_text()))
    times=np.array(json.loads((args.source/'timestamps.json').read_text()))
    poses=np.loadtxt(args.source/'pose/poses.txt').reshape(-1,4,4)
    starts=list(range(0,min(2700,len(poses)),args.step))
    ends=list(range(max(0,len(poses)-4500),len(poses),args.step))+[len(poses)-1]
    indices=sorted(set(starts+ends)) if not args.all_pairs else list(range(0,len(poses),args.step))+[len(poses)-1]
    sift=cv2.SIFT_create(nfeatures=3500,contrastThreshold=.025)
    features={};depths={}
    started=time.monotonic()
    for index in indices:
        image=cv2.imread(str(args.source/'rgb'/f'{index:06d}.png'),cv2.IMREAD_GRAYSCALE)
        k,d=sift.detectAndCompute(image,None)
        features[index]=(np.array([p.pt for p in k],dtype=np.float32),d)
    print('Extracted SIFT for',len(indices),'frames',flush=True)
    matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=64))
    ranked=[]
    for ii,a in enumerate(indices if args.all_pairs else starts):
        candidates=indices[ii+1:] if args.all_pairs else ends
        da=features[a][1]
        if da is None:continue
        for b in candidates:
            if times[b]-times[a]<60:continue
            db=features[b][1]
            if db is None:continue
            matches=matcher.knnMatch(da,db,k=2)
            good=[m[0] for m in matches if len(m)==2 and m[0].distance<.72*m[1].distance]
            if len(good)>=25:
                ranked.append((len(good),a,b,[(m.queryIdx,m.trainIdx) for m in good]))
        if ii%10==0:print('Scored',ii,'query frames; candidates',len(ranked),flush=True)
    ranked.sort(reverse=True)
    edges=[];checked=[]
    for score,a,b,matches in ranked:
        # Mutual ratio filtering before metric geometric verification.
        reverse=matcher.knnMatch(features[b][1],features[a][1],k=2)
        backward={(m[0].trainIdx,m[0].queryIdx) for m in reverse if len(m)==2 and m[0].distance<.72*m[1].distance}
        matches=[m for m in matches if m in backward]
        if len(matches)<20:continue
        for index in (a,b):
            if index not in depths:depths[index]=np.load(args.source/'depth'/f'{index:06d}.npy')
        x=np.array([features[a][0][m[0]] for m in matches])
        y=np.array([features[b][0][m[1]] for m in matches])
        verified=verify(x,y,depths[a],depths[b],intr)
        checked.append(dict(a=a,b=b,appearance_matches=score,mutual_matches=len(matches),accepted=verified is not None))
        if verified:
            verified.update(a=a,b=b,time_a_s=float(times[a]-times[0]),time_b_s=float(times[b]-times[0]),
                            appearance_matches=score,mutual_matches=len(matches),
                            old_vo_separation_m=float(np.linalg.norm(poses[a,:3,3]-poses[b,:3,3])))
            edges.append(verified)
            print('VERIFIED',json.dumps(verified),flush=True)
            (args.output/'loops.json').write_text(json.dumps(dict(edges=edges,checked=checked),indent=2))
    report=dict(edges=edges,checked=checked,feature_frames=len(indices),elapsed_s=time.monotonic()-started,
                method='SIFT mutual-ratio + depth-backed PnP + metric 3D consistency + rigid refit',
                uses_endpoint_identity_prior=False)
    (args.output/'loops.json').write_text(json.dumps(report,indent=2))
    print('Finished:',len(edges),'verified edges;',report['elapsed_s'],'s',flush=True)


if __name__=='__main__':main()
