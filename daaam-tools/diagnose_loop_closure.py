"""Check start/end RGB-D overlap without changing any poses or map."""
import json
from pathlib import Path
import cv2
import numpy as np
import pyrealsense2 as rs
from scipy.spatial.transform import Rotation
from rgbd_vo import estimate

root = Path('/home/jialianzheng/daaam-runtime/full-recording-20261029')
data = root/'vo'
out = root/'loop-diagnostic'
out.mkdir(exist_ok=False)
cv2.setNumThreads(8)
cv2.setRNGSeed(0)
poses = np.loadtxt(data/'pose/poses.txt').reshape(-1,4,4)
times = np.array(json.loads((data/'timestamps.json').read_text()))
camera = json.loads((data/'camera_info.json').read_text())
intr = rs.intrinsics()
intr.width, intr.height = camera['width'], camera['height']
K = np.array(camera['intrinsics'])
intr.fx, intr.fy, intr.ppx, intr.ppy = K[0,0], K[1,1], K[0,2], K[1,2]
intr.coeffs = camera['distortion']
intr.model = getattr(rs.distortion,camera['distortion_model'].split('.')[-1])
starts = list(range(0,1800,90))
ends = list(range(len(poses)-2700,len(poses),90)) + [len(poses)-1]
orb = cv2.ORB_create(nfeatures=2500,fastThreshold=10)
frames = {}
for i in starts+ends:
    image = cv2.imread(str(data/'rgb'/f'{i:06d}.png'),cv2.IMREAD_GRAYSCALE)
    _, desc = orb.detectAndCompute(image,None)
    frames[i]=(image,desc)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
candidates=[]
for a in starts:
    for b in ends:
        da,db=frames[a][1],frames[b][1]
        if da is None or db is None:continue
        matches=matcher.knnMatch(da,db,k=2)
        score=sum(len(m)==2 and m[0].distance<.75*m[1].distance for m in matches)
        candidates.append((score,a,b))
checks=[]
for score,a,b in sorted(candidates,reverse=True)[:20]:
    row=dict(start_frame=a,end_frame=b,appearance_matches=score,
             start_s=float(times[a]-times[0]),end_s=float(times[b]-times[0]))
    try:
        relative,stats=estimate(frames[a][0],frames[b][0],
                                np.load(data/'depth'/f'{a:06d}.npy'),intr,float(times[b]-times[a]),'orb')
        predicted=np.linalg.inv(poses[b])@poses[a]
        row.update(geometry_verified=True,relative_current_previous=relative.tolist(),stats=stats,
                   visual_separation_m=float(np.linalg.norm(relative[:3,3])),
                   vo_separation_m=float(np.linalg.norm(predicted[:3,3])),
                   rotation_disagreement_deg=float(np.degrees(Rotation.from_matrix(relative[:3,:3].T@predicted[:3,:3]).magnitude())))
    except RuntimeError as exc:
        row.update(geometry_verified=False,rejection=str(exc))
    checks.append(row)
    print(json.dumps(row),flush=True)
report=dict(endpoint_translation_m=float(np.linalg.norm(poses[-1,:3,3]-poses[0,:3,3])),
            endpoint_rotation_deg=float(np.degrees(Rotation.from_matrix(poses[0,:3,:3].T@poses[-1,:3,:3]).magnitude())),
            estimated_path_m=float(np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=1).sum()),
            candidate_checks=checks,
            note='Pairwise loop candidates only. Not a ground-truth evaluation or a corrected trajectory; maps unchanged.')
(out/'report.json').write_text(json.dumps(report,indent=2))
print('Saved',out/'report.json',flush=True)
