"""Offline metric SE(3) pose graph from measured local motion and RGB-D PnP.

This revision uses subsequent measurements and is never labelled causal online
localization. Absolute outliers are downweighted/rejected; no query pose files,
free scale, artificial gap lines or memory writes are involved.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation,Slerp


def refine_trajectory(local_poses, timestamps, valid, absolute, *, node_stride=10, max_nfev=70):
    local=np.asarray(local_poses,float);times=np.asarray(timestamps,float);valid=np.asarray(valid,bool)
    # absolute is a list of independently geometry-checked (frame, pose) pairs.
    anchors=[(int(i),np.asarray(p,float)) for i,p in absolute if valid[int(i)]]
    if len(anchors)<6:raise ValueError('at least six measured map anchors required')
    tracked=np.flatnonzero(valid)
    nodes=np.unique(np.r_[tracked[::node_stride],tracked[-1],[i for i,_ in anchors]])
    lookup={int(fid):j for j,fid in enumerate(nodes)};n=len(nodes)
    a_ids=np.array([i for i,_ in anchors]);a_nodes=np.array([lookup[i] for i in a_ids]);a_poses=np.array([p for _,p in anchors])
    relative_r=Rotation.from_matrix(local[nodes[:-1],:3,:3]).inv()*Rotation.from_matrix(local[nodes[1:],:3,:3])
    relative_p=Rotation.from_matrix(local[nodes[:-1],:3,:3]).inv().apply(local[nodes[1:],:3,3]-local[nodes[:-1],:3,3])
    distance=np.linalg.norm(relative_p,axis=1);dt=np.diff(times[nodes]);sigma_t=(.03+.04*np.maximum(distance,dt*.5))[:,None]
    sigma_r=(.006+.006*np.maximum(dt,distance))[:,None]
    corrections=a_poses[:,:3,:3]@np.transpose(local[a_ids,:3,:3],(0,2,1));rotation=Rotation.from_matrix(corrections).mean()
    shift=np.median(a_poses[:,:3,3]-rotation.apply(local[a_ids,:3,3]),axis=0)
    x=np.c_[rotation.apply(local[nodes,:3,3])+shift,(rotation*Rotation.from_matrix(local[nodes,:3,:3])).as_rotvec()]
    # Entire 5-second time blocks withheld from fitting, instead of randomly
    # splitting adjacent nearly identical source frames.
    heldout=(times[a_ids]%60>=20)&(times[a_ids]%60<25)
    anchor_rot=Rotation.from_matrix(a_poses[:,:3,:3]);weights=np.ones(len(anchors));weights[heldout]=0
    sparsity=lil_matrix((6*(n-1)+6*len(anchors),6*n),dtype=int)
    for i in range(n-1):sparsity[6*i:6*i+6,6*i:6*i+12]=1
    base=6*(n-1)
    for j,i in enumerate(a_nodes):sparsity[base+6*j:base+6*j+6,6*i:6*i+6]=1
    def metrics(x):
        r=Rotation.from_rotvec(x[:,3:]);ep=x[a_nodes,:3]-a_poses[:,:3,3]
        er=(anchor_rot.inv()*r[a_nodes]).as_rotvec()
        return ep,er
    def residual(flat):
        x=flat.reshape(-1,6);r=Rotation.from_rotvec(x[:,3:])
        ep=(r[:-1].inv().apply(x[1:,:3]-x[:-1,:3])-relative_p)/sigma_t
        er=(relative_r.inv()*(r[:-1].inv()*r[1:])).as_rotvec()/sigma_r
        ap,ar=metrics(x);absolute_res=np.c_[ap/.35,ar/.04]*np.sqrt(weights)[:,None]
        return np.r_[np.c_[ep,er].ravel(),absolute_res.ravel()]
    phases=[]
    for threshold in [6.,3.,1.5,1.5]:
        ep,er=metrics(x);error=np.linalg.norm(ep,axis=1);angle=np.linalg.norm(er,axis=1)
        # Fixed IRLS weights preserve strong local constraints, rather than
        # allowing a robust global loss to silently break a motion edge.
        weights=1/(1+(error/threshold)**2+(angle/.15)**2);weights[heldout]=0
        result=least_squares(residual,x.ravel(),jac_sparsity=sparsity.tocsr(),tr_solver='lsmr',
            max_nfev=max_nfev,ftol=1e-5,xtol=1e-6,gtol=1e-5,x_scale='jac')
        x=result.x.reshape(-1,6);phases.append(dict(cost=float(result.cost),evaluations=result.nfev,converged=bool(result.success)))
    ep,er=metrics(x);errors=np.linalg.norm(ep,axis=1);angles=np.degrees(np.linalg.norm(er,axis=1));rejected=(errors>3)|(angles>12)
    weights[rejected]=0
    result=least_squares(residual,x.ravel(),jac_sparsity=sparsity.tocsr(),tr_solver='lsmr',
        max_nfev=max_nfev,ftol=1e-5,xtol=1e-6,gtol=1e-5,x_scale='jac')
    x=result.x.reshape(-1,6)
    ep,er=metrics(x);errors=np.linalg.norm(ep,axis=1);angles=np.degrees(np.linalg.norm(er,axis=1))
    corrections=Rotation.from_rotvec(x[:,3:])*Rotation.from_matrix(local[nodes,:3,:3]).inv()
    shifts=x[:,:3]-corrections.apply(local[nodes,:3,3])
    inside=(times>=times[nodes[0]])&(times<=times[nodes[-1]])
    all_c=Rotation.identity(len(times));all_c_matrix=all_c.as_matrix();all_shift=np.zeros((len(times),3))
    all_c_matrix[inside]=Slerp(times[nodes],corrections)(times[inside]).as_matrix()
    for axis in range(3):all_shift[inside,axis]=np.interp(times[inside],times[nodes],shifts[:,axis])
    poses=np.tile(np.eye(4),(len(times),1,1));poses[:,:3,:3]=all_c_matrix@local[:,:3,:3]
    poses[:,:3,3]=(all_c_matrix@local[:,:3,3,None])[:,:,0]+all_shift
    output_valid=valid&inside
    speed=np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=1)/np.diff(times)
    adjacent=output_valid[1:]&output_valid[:-1]
    def quantile(values):return np.quantile(values,[.5,.9,.99,1]).tolist() if len(values) else []
    report=dict(method='metric_se3_pose_graph_robust_absolute_anchors',future_frames_used=True,nodes=n,
        absolute_anchors=len(anchors),heldout_anchors=int(heldout.sum()),rejected_anchors=int(rejected.sum()),
        rejected_fitting_anchors=int((rejected&~heldout).sum()),inconsistent_heldout_anchors=int((rejected&heldout).sum()),
        anchor_error_m_p50_p90_p99_max=quantile(errors[~heldout]),heldout_error_m_p50_p90_p99_max=quantile(errors[heldout]),
        consistent_heldout_error_m_p50_p90_p99_max=quantile(errors[heldout&~rejected]),
        speed_m_s_p50_p90_p99_max=quantile(speed[adjacent]),phases=phases,
        independent_ground_truth_used=False,scale_optimized=False,
        note='Held-out checks assess consistency with measured map PnP, not independent absolute accuracy.')
    diagnostics=[dict(frame_id=int(i),heldout=bool(h),rejected=bool(rej),translation_error_m=float(e),rotation_error_deg=float(a))
        for i,h,rej,e,a in zip(a_ids,heldout,rejected,errors,angles)]
    return poses,output_valid,report,diagnostics
