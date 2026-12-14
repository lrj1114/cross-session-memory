"""Optimize measured RGB-D loop constraints using GTSAM; no endpoint prior."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
sys.path.append('/home/jialianzheng/daaam-runtime/env/lib/python3.12/site-packages')
import gtsam


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--loops',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=args.source
    raw=np.loadtxt(source/'pose/poses.txt').reshape(-1,4,4)
    times=np.array(json.loads((source/'timestamps.json').read_text()))
    loop_input=json.loads(args.loops.read_text())
    edges=loop_input['edges']
    if not edges:raise RuntimeError('No verified RGB-D loops; refusing to force endpoints together')
    temporal_rejected=[]
    if any(e.get('requires_temporal_consistency') for e in edges):
        supported=[]
        for edge in edges:
            support=0
            for other in edges:
                if edge is other:continue
                a,b=edge['a'],edge['b'];c,d=other['a'],other['b']
                if abs(times[a]-times[c])>9 or abs(times[b]-times[d])>9:continue
                predicted=np.linalg.inv(raw[d])@raw[b]@np.array(edge['T_b_a'])@np.linalg.inv(raw[a])@raw[c]
                measured=np.array(other['T_b_a'])
                distance=np.linalg.norm(predicted[:3,3]-measured[:3,3])
                angle=Rotation.from_matrix(predicted[:3,:3].T@measured[:3,:3]).magnitude()
                if distance<.3 and angle<np.radians(3):support+=1
            edge['temporal_support']=support
            (supported if support>=2 else temporal_rejected).append(edge)
        edges=supported
        if not edges:raise RuntimeError('No loop candidates have two temporally consistent neighboring checks')
    selected=[]
    for edge in sorted(edges,key=lambda e:(-e['inliers'],e.get('median_3d_error_m') or .2)):
        if any(abs(edge['a']-other['a'])<30 and abs(edge['b']-other['b'])<30 for other in selected):continue
        selected.append(edge)
    ids=sorted(set(list(range(0,len(raw),30))+[len(raw)-1]+[e[k] for e in selected for k in ('a','b')]))
    lookup={index:i for i,index in enumerate(ids)}
    graph=gtsam.NonlinearFactorGraph();initial=gtsam.Values()
    for index,key in lookup.items():initial.insert(key,gtsam.Pose3(raw[index]))
    graph.add(gtsam.PriorFactorPose3(0,gtsam.Pose3(raw[0]),gtsam.noiseModel.Isotropic.Sigma(6,1e-6)))
    for a,b in zip(ids[:-1],ids[1:]):
        delta=np.linalg.inv(raw[a])@raw[b]
        scale=np.sqrt(max(times[b]-times[a],1/30))
        noise=gtsam.noiseModel.Diagonal.Sigmas(np.array([.01]*3+[.04]*3)*scale)
        graph.add(gtsam.BetweenFactorPose3(lookup[a],lookup[b],gtsam.Pose3(delta),noise))
    for edge in selected:
        measurement=np.linalg.inv(np.array(edge['T_b_a']))
        translation_sigma=max(.06,2*(edge.get('median_3d_error_m') or .15))
        noise=gtsam.noiseModel.Diagonal.Sigmas(np.array([.02]*3+[translation_sigma]*3))
        graph.add(gtsam.BetweenFactorPose3(lookup[edge['a']],lookup[edge['b']],gtsam.Pose3(measurement),noise))
    before=graph.error(initial)
    params=gtsam.LevenbergMarquardtParams();params.setMaxIterations(200)
    params.setRelativeErrorTol(1e-7)
    started=time.monotonic()
    result=gtsam.LevenbergMarquardtOptimizer(graph,initial,params).optimize()
    after=graph.error(result)
    assert np.isfinite(after) and after<before,'Pose graph did not reduce its objective'
    keyposes=np.array([result.atPose3(lookup[i]).matrix() for i in ids])
    corrections=np.array([pose@np.linalg.inv(raw[i]) for i,pose in zip(ids,keyposes)])
    rotations=Slerp(times[ids],Rotation.from_matrix(corrections[:,:3,:3]))(times).as_matrix()
    translations=np.column_stack([np.interp(times,times[ids],corrections[:,j,3]) for j in range(3)])
    C=np.repeat(np.eye(4)[None],len(raw),axis=0)
    C[:,:3,:3]=rotations;C[:,:3,3]=translations
    corrected=C@raw
    errors=[]
    for edge in selected:
        a,b=edge['a'],edge['b']
        predicted=np.linalg.inv(corrected[b])@corrected[a]
        measurement=np.array(edge['T_b_a'])
        errors.append(dict(a=a,b=b,inliers=edge['inliers'],
                           old_translation_residual_m=float(np.linalg.norm((np.linalg.inv(raw[b])@raw[a])[:3,3]-measurement[:3,3])),
                           new_translation_residual_m=float(np.linalg.norm(predicted[:3,3]-measurement[:3,3])),
                           new_rotation_residual_deg=float(np.degrees(Rotation.from_matrix(measurement[:3,:3].T@predicted[:3,:3]).magnitude()))))
    report=dict(method='RGB-D landmark loop constraints + GTSAM Pose3 graph optimization',
                matcher_method=loop_input.get('method','See loop-search source'),
                pose_source=str(source),
                constraint_source=loop_input.get('method','See loop input'),
                uses_reference_map=any(e.get('reference_dataset') for e in selected),
                source=str(source),loop_file=str(args.loops),frames=len(raw),keyframes=len(ids),
                loops_available=len(edges),loops_used=len(selected),temporally_rejected=len(temporal_rejected),
                optimizer_elapsed_s=time.monotonic()-started,initial_objective=before,final_objective=after,
                old_endpoint_separation_m=float(np.linalg.norm(raw[-1,:3,3]-raw[0,:3,3])),
                new_endpoint_separation_m=float(np.linalg.norm(corrected[-1,:3,3]-corrected[0,:3,3])),
                old_path_m=float(np.linalg.norm(np.diff(raw[:,:3,3],axis=0),axis=1).sum()),
                new_path_m=float(np.linalg.norm(np.diff(corrected[:,:3,3],axis=0),axis=1).sum()),
                uses_endpoint_identity_prior=False,uses_lidar=False,uses_body_trajectory=False,
                loop_residuals=errors,
                limitations=['Heuristic factor covariances; not ground-truth accuracy validation.',
                             'Non-keyframe poses use interpolated world-frame corrections, not full bundle adjustment.',
                             'Endpoint orientations and exact positions are not assumed identical.'])
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'pose').mkdir()
    for name in ('rgb','depth'):(args.output/name).symlink_to((source/name).resolve(),target_is_directory=True)
    for name in ('camera_info.json','timestamps.json'):shutil.copy2(source/name,args.output/name)
    np.savetxt(args.output/'pose/poses.txt',corrected.reshape(-1,16))
    tum=np.column_stack([times,corrected[:,:3,3],Rotation.from_matrix(corrected[:,:3,:3]).as_quat()])
    np.savetxt(args.output/'trajectory.tum',tum,fmt='%.9f',header='timestamp tx ty tz qx qy qz qw')
    report['return_check']='improved' if report['new_endpoint_separation_m']<report['old_endpoint_separation_m'] else 'worsened_reject_for_mapping'
    (args.output/'loop_edges_used.json').write_text(json.dumps(dict(edges=selected),indent=2))
    (args.output/'trajectory_metadata.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
