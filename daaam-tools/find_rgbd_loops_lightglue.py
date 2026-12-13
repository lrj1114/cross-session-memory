"""SuperPoint/LightGlue loop search with independently checked RGB-D geometry."""
import argparse
import json
import os
from pathlib import Path
import time
os.environ.setdefault('TORCH_HOME','/home/jialianzheng/daaam-runtime/models/lightglue')
import cv2
import numpy as np
import torch
from lightglue import SuperPoint, LightGlue
from lightglue.utils import load_image
from find_rgbd_loops import make_intr, verify, verify_single_depth


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--step',type=int,default=90)
    parser.add_argument('--single-depth',action='store_true')
    parser.add_argument('--start-range',type=int,nargs=2)
    parser.add_argument('--end-range',type=int,nargs=2)
    parser.add_argument('--keypoints',type=int,default=2048)
    parser.add_argument('--resize',type=int,default=1024)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(4);cv2.setNumThreads(4);cv2.setRNGSeed(0)
    times=np.array(json.loads((args.source/'timestamps.json').read_text()))
    poses=np.loadtxt(args.source/'pose/poses.txt').reshape(-1,4,4)
    intr=make_intr(json.loads((args.source/'camera_info.json').read_text()))
    starts=list(range(0,2700,args.step))
    ends=list(range(len(poses)-4500,len(poses),args.step))+[len(poses)-1]
    if args.start_range:starts=list(range(*args.start_range,args.step))
    if args.end_range:ends=list(range(*args.end_range,args.step))
    extractor=SuperPoint(max_num_keypoints=args.keypoints).eval().cuda(0)
    matcher=LightGlue(features='superpoint',mp=True).eval().cuda(0)
    features={};depths={};edges=[];checked=[]
    start=time.monotonic()
    with torch.inference_mode():
        for i in sorted(set(starts+ends)):
            features[i]=extractor.extract(load_image(args.source/'rgb'/f'{i:06d}.png').cuda(0),resize=args.resize)
        print('Extracted learned features:',len(features),flush=True)
        for ii,a in enumerate(starts):
            for b in ends:
                if times[b]-times[a]<60:continue
                matches=matcher({'image0':features[a],'image1':features[b]})['matches'][0].cpu().numpy()
                if len(matches)<25:continue
                x=features[a]['keypoints'][0,matches[:,0]].cpu().numpy()
                y=features[b]['keypoints'][0,matches[:,1]].cpu().numpy()
                for i in (a,b):
                    if i not in depths:depths[i]=np.load(args.source/'depth'/f'{i:06d}.npy')
                diagnostics={}
                edge=(verify_single_depth(x,y,depths[a],depths[b],intr,diagnostics) if args.single_depth
                      else verify(x,y,depths[a],depths[b],intr,diagnostics,min_pnp_ratio=.15))
                checked.append(dict(a=a,b=b,matches=len(matches),accepted=edge is not None,diagnostics=diagnostics))
                if edge:
                    edge.update(a=a,b=b,time_a_s=float(times[a]-times[0]),time_b_s=float(times[b]-times[0]),
                                learned_matches=len(matches),
                                old_vo_separation_m=float(np.linalg.norm(poses[a,:3,3]-poses[b,:3,3])))
                    edges.append(edge)
                    np.savez_compressed(args.output/f'matches-{a}-{b}.npz',points_a=x,points_b=y)
                    print('VERIFIED',json.dumps(edge),flush=True)
                    (args.output/'loops.json').write_text(json.dumps(dict(edges=edges,checked=checked),indent=2))
            print('Query',ii+1,'/',len(starts),'; verified',len(edges),flush=True)
    report=dict(edges=edges,checked=checked,elapsed_s=time.monotonic()-start,
                method='Official SuperPoint + LightGlue, depth-backed PnP and metric 3D verification',
                uses_endpoint_identity_prior=False)
    (args.output/'loops.json').write_text(json.dumps(report,indent=2))
    print('Finished:',len(edges),'verified edges;',report['elapsed_s'],'s',flush=True)


if __name__=='__main__':main()
