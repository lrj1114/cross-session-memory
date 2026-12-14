"""RGB-D keyframe VO on exported frames; no synthetic endpoint correction.

Estimate poses against a persistent local keyframe instead of concatenating
every adjacent-frame estimate. Export dense poses using world correction
interpolation of the old high-rate trajectory, with explicit limitations.
"""
import argparse
import json
from pathlib import Path
import shutil
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from rgbd_vo import estimate
from find_rgbd_loops import make_intr


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--step',type=int,default=6)
    args=p.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    cv2.setNumThreads(8);cv2.setRNGSeed(0)
    src=args.source
    raw=np.loadtxt(src/'pose/poses.txt').reshape(-1,4,4)
    times=np.array(json.loads((src/'timestamps.json').read_text()))
    intr=make_intr(json.loads((src/'camera_info.json').read_text()))
    indices=list(range(0,len(raw),args.step))
    if indices[-1]!=len(raw)-1:indices.append(len(raw)-1)
    def gray(i):return cv2.imread(str(src/'rgb'/f'{i:06d}.png'),cv2.IMREAD_GRAYSCALE)
    key_index=0;key_gray=gray(0);key_depth=np.load(src/'depth/000000.npy')
    key_pose=np.eye(4);poses=[key_pose.copy()];records=[]
    previous_gray=key_gray;previous_depth=key_depth;previous_index=0
    keyframes=[0];fallbacks=0;start=time.monotonic()
    for count,index in enumerate(indices[1:],1):
        image=gray(index)
        fallback=False
        dt=float(times[index]-times[key_index])
        try:
            delta,stats=estimate(key_gray,image,key_depth,intr,dt)
            pose=key_pose@np.linalg.inv(delta)
        except RuntimeError:
            try:
                delta,stats=estimate(key_gray,image,key_depth,intr,dt,'orb')
                pose=key_pose@np.linalg.inv(delta)
            except RuntimeError:
                # This interval was already tracked at full 30 Hz in the
                # original run. Reuse its measured relative motion explicitly
                # rather than invent a pose or fail on the downsampled gap.
                pose=poses[-1]@np.linalg.inv(raw[previous_index])@raw[index]
                stats=dict(method='original_30hz_relative_fallback',inlier_ratio=0.)
                fallback=True;fallbacks+=1
        poses.append(pose.copy())
        reset=(np.linalg.norm((np.linalg.inv(key_pose)@pose)[:3,3])>.5
               or Rotation.from_matrix(key_pose[:3,:3].T@pose[:3,:3]).magnitude()>np.radians(8)
               or dt>2 or fallback or stats['inlier_ratio']<.5)
        depth=np.load(src/'depth'/f'{index:06d}.npy')
        if reset:
            key_index=index;key_gray=image;key_depth=depth;key_pose=pose.copy();keyframes.append(index)
        records.append(dict(frame=index,keyframe=key_index,fallback=fallback,**stats))
        previous_gray,previous_depth,previous_index=image,depth,index
        if count%100==0:
            print(f'frame {count}/{len(indices)}; source {index}; keyframes={len(keyframes)}; position={pose[:3,3]}',flush=True)
    sampled=np.array(poses)
    corrections=sampled@np.linalg.inv(raw[indices])
    rot=Slerp(times[indices],Rotation.from_matrix(corrections[:,:3,:3]))(times).as_matrix()
    trans=np.column_stack([np.interp(times,times[indices],corrections[:,j,3]) for j in range(3)])
    C=np.repeat(np.eye(4)[None],len(raw),axis=0);C[:,:3,:3]=rot;C[:,:3,3]=trans
    dense=C@raw
    (args.output/'pose').mkdir()
    for name in ('rgb','depth'):(args.output/name).symlink_to((src/name).resolve(),target_is_directory=True)
    for name in ('camera_info.json','timestamps.json'):shutil.copy2(src/name,args.output/name)
    np.savetxt(args.output/'pose/poses.txt',dense.reshape(-1,16))
    np.savetxt(args.output/'sampled-poses.txt',sampled.reshape(-1,16))
    np.savetxt(args.output/'sampled-frame-indices.txt',indices,fmt='%d')
    report=dict(pose_source='Camera-only persistent-keyframe RGB-D VO',frames=len(raw),estimated_frames=len(indices),
                keyframes=len(keyframes),adjacent_fallbacks=fallbacks,elapsed_s=time.monotonic()-start,
                old_endpoint_separation_m=float(np.linalg.norm(raw[-1,:3,3])),
                new_endpoint_separation_m=float(np.linalg.norm(dense[-1,:3,3])),
                estimated_path_m=float(np.linalg.norm(np.diff(dense[:,:3,3],axis=0),axis=1).sum()),
                uses_endpoint_identity_prior=False,uses_endpoint_position_prior=False,
                loops_used=0,uses_lidar=False,uses_body_trajectory=False,
                limitations=['No loop closure in this frontend stage.',
                             'Failed sampled keyframe estimates reuse original measured 30 Hz relative motion, with counts recorded.',
                             'Intermediate poses interpolate corrections of old high-rate trajectory; not bundle adjustment.'])
    (args.output/'trajectory_metadata.json').write_text(json.dumps(report,indent=2))
    (args.output/'tracking.json').write_text(json.dumps(records))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
