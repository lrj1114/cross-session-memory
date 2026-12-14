"""Check frozen shared geometry using reserved images and static feature landmarks.

These are independent image observations, not surveyed or manually identified
landmarks. No measured transform or point from this script is sent to optimization.
The manifest pins both candidate poses and all training constraint files.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('TORCH_HOME', '/home/jialianzheng/daaam-runtime/models/lightglue')
import cv2
import numpy as np
import torch
from lightglue import SuperPoint, LightGlue
from lightglue.utils import load_image
from ultralytics import YOLO
from find_rgbd_loops import make_intr, depth_point, verify


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--joint', default='joint-no-local')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--offset', type=int, default=7)
    p.add_argument('--cell-size', type=float, default=20.)
    p.add_argument('--per-cell', type=int, default=2)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.root/'input-manifest.json').read_text())
    validation_path=args.root/args.joint/'validation.json'
    if not validation_path.exists():validation_path=args.root/args.joint/'fit-inputs.json'
    validation = json.loads(validation_path.read_text())
    # Exclude images used in ANY previous local, loop, or cross-date experiment,
    # including rejected local motion. This is stricter than the selected fit.
    excluded = {s: set() for s in manifest['sessions']}
    training = []
    for record in validation['input_files']:
        training.append(Path(record['path']))
    training += list((args.root/'local-motion').glob('*.json'))
    for path in sorted(set(training)):
        if path.suffix!='.json':continue
        d = json.loads(path.read_text())
        if 'anchors' not in d or 'session_id' not in d:
            continue
        b = d['session_id']; a = d.get('reference', manifest['reference'])
        if 'local-motion' in path.parts or 'intra' in path.parts: a = b
        for e in d['anchors']:
            excluded[a].add(e['reference_frame']); excluded[b].add(e['target_frame'])
    poses = {}; data = {}; intr = {}; hashes = {}
    for s, entry in manifest['sessions'].items():
        data[s] = Path(entry['dataset'])
        path = args.root/args.joint/(s+'-poses.txt')
        poses[s] = np.loadtxt(path).reshape(-1, 4, 4)
        hashes[s] = digest(path)
        intr[s] = make_intr(json.loads((data[s]/'camera_info.json').read_text()))
    seeds = json.loads((args.root/args.joint/'fit-residuals.json').read_text())
    # Two distinct seeds per 20m cell, every cell; do not choose by fit residual.
    counts = {}; plan = []
    for e in seeds:
        a, b = e['a'], e['b']; i, j = e['reference_frame'], e['target_frame']
        cell = tuple(np.floor(poses[b][j,:3,3]/args.cell_size).astype(int))
        key = (b, cell)
        if counts.get(key, 0) >= args.per_cell: continue
        pair = None
        for delta in [args.offset,-args.offset]:
            ii, jj = i+delta, j+delta
            if 0 <= ii < len(poses[a]) and 0 <= jj < len(poses[b]) and ii not in excluded[a] and jj not in excluded[b]:
                pair = dict(a=a,b=b,i=ii,j=jj,seed_i=i,seed_j=j,cell=list(map(int,cell)))
                break
        if pair is not None:
            counts[key] = counts.get(key,0)+1; plan.append(pair)
    provenance = dict(candidate_pose_sha256=hashes, training_files=[dict(path=str(x),sha256=digest(x)) for x in sorted(set(training))],
                      offset=args.offset,cell_size_m=args.cell_size,per_cell=args.per_cell,
                      plan=plan, limits=['Reserved frames; same physical landmarks may be seen in training',
                      'Automatic background feature matches, not surveyed or human-confirmed landmarks',
                      'Checks overlap regions only; unobserved route sections remain unverified'],
                      thresholds=dict(median_world_error_m=.15,p90_world_error_m=.30,min_landmarks=20))
    fingerprint = hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()
    provenance['fingerprint']=fingerprint
    write(args.output/f'plan-{args.shard}.json',provenance)
    torch.set_num_threads(3); cv2.setNumThreads(3); cv2.setRNGSeed(113)
    extractor=SuperPoint(max_num_keypoints=2048).eval().cuda()
    matcher=LightGlue(features='superpoint',mp=True).eval().cuda()
    detector=YOLO('/home/jialianzheng/daaam-runtime/models/yolo11n.pt')
    cache={}
    def frame(s,i):
        key=(s,i)
        if key not in cache:
            path=data[s]/'rgb'/f'{i:06d}.png'
            f=extractor.extract(load_image(path).cuda(),resize=640)
            uv=f['keypoints'][0].cpu().numpy()
            boxes=detector.predict(str(path),device=0,conf=.2,verbose=False)[0].boxes
            bb=boxes.xyxy.cpu().numpy();cc=boxes.cls.cpu().numpy()
            valid=np.ones(len(uv),bool)
            for x1,y1,x2,y2 in bb[np.isin(cc,[0,1,2,3,5,6,7,14,15,16,17,18,19,20,21,22,23])]:
                valid &= ~((uv[:,0]>=x1-8)&(uv[:,0]<=x2+8)&(uv[:,1]>=y1-8)&(uv[:,1]<=y2+8))
            if len(cache)>40: cache.pop(next(iter(cache)))
            cache[key]=(f,uv,valid,np.load(data[s]/'depth'/f'{i:06d}.npy'))
        return cache[key]
    with torch.inference_mode():
        for n,e in list(enumerate(plan))[args.shard::args.shards]:
            path=args.output/f'pair-{n:05d}.json'
            if path.exists() and json.loads(path.read_text()).get('fingerprint')==fingerprint:continue
            a,b,i,j=e['a'],e['b'],e['i'],e['j']
            fa,ua,va,da=frame(a,i);fb,ub,vb,db=frame(b,j)
            m=matcher({'image0':fa,'image1':fb})['matches'][0].cpu().numpy()
            m=m[va[m[:,0]] & vb[m[:,1]]]
            x,y=ua[m[:,0]],ub[m[:,1]]
            check=verify(x,y,da,db,intr[a],min_pnp_ratio=.25,intr_b=intr[b])
            row=dict(**e,fingerprint=fingerprint,matched=len(m),status='insufficient_independent_correspondences',passed=False,
                     rgb_sha256_a=digest(data[a]/'rgb'/f'{i:06d}.png'),rgb_sha256_b=digest(data[b]/'rgb'/f'{j:06d}.png'))
            if check:
                A=[];B=[];U=[];V=[]
                for u,v in zip(x,y):
                    pa=depth_point(da,u,intr[a]);pb=depth_point(db,v,intr[b])
                    if pa is not None and pb is not None:A.append(pa);B.append(pb);U.append(u);V.append(v)
                A=np.array(A);B=np.array(B);T=np.array(check['T_b_a'])
                # Correspondence filtering uses only the two reserved images,
                # NEVER the map residual being evaluated.
                keep=np.linalg.norm(A@T[:3,:3].T+T[:3,3]-B,axis=1)<.10
                A=A[keep];B=B[keep];U=np.array(U)[keep];V=np.array(V)[keep]
                W=A@poses[a][i,:3,:3].T+poses[a][i,:3,3]
                Z=B@poses[b][j,:3,:3].T+poses[b][j,:3,3]
                errors=np.linalg.norm(W-Z,axis=1)
                if len(errors)>=20:
                    row.update(status='checked',landmarks=len(errors),median_m=float(np.median(errors)),p90_m=float(np.percentile(errors,90)),max_m=float(errors.max()),
                               passed=bool(np.median(errors)<.15 and np.percentile(errors,90)<.30),
                               pixels_a=U.tolist(),pixels_b=V.tolist(),points_camera_a=A.tolist(),points_camera_b=B.tolist(),world_a=W.tolist(),world_b=Z.tolist())
            write(path,row)
            print(n,len(plan),a,b,i,j,row['status'],row.get('median_m'),row['passed'],flush=True)


if __name__=='__main__':main()
