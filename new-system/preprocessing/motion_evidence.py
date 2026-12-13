"""Camera-compensated RGB-D motion evidence, independent of flat-ground assumptions.

Conservative gate for native ever-free-space seeds, not semantic object detection.
Raw frames are untouched. File names use the exact same float-seconds-to-ns
conversion as the Hydra integration.
"""
import argparse, json, time
from pathlib import Path
import cv2
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--max-frames',type=int,default=1000000);p.add_argument('--lag',type=float,default=.3)
p.add_argument('--force-static-control',action='store_true');a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(4)
ts=np.array(json.loads((a.dataset/'timestamps.json').read_text()));N=min(len(ts),a.max_frames)
T=np.loadtxt(a.dataset/'pose/poses.txt').reshape(-1,4,4);K=np.array(json.loads((a.dataset/'camera_info.json').read_text())['intrinsics'])
samples=[];cache={};started=time.monotonic()
def load(i):
    if i not in cache:
        gray=cv2.imread(str(a.dataset/'rgb'/f'{i:06d}.png'),cv2.IMREAD_GRAYSCALE)
        z=np.load(a.dataset/'depth'/f'{i:06d}.npy').astype(np.float32)
        cache[i]=(gray,z)
    return cache[i]
gray,z=load(0);h,w=z.shape;yy,xx=np.mgrid[:h,:w].astype(np.float32)
rays=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],axis=-1)
flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
flow.setUseSpatialPropagation(True)
kernel=np.ones((3,3),np.uint8)
for i in range(N):
    gray,z=load(i);mask=np.zeros((h,w),np.uint8)
    j=int(np.searchsorted(ts,ts[i]-a.lag,side='right')-1)
    row={'frame':i,'timestamp_ns':int(float(ts[i])*1e9),'reference_frame':j,'moving_pixels':0}
    if j>=0 and .18<=ts[i]-ts[j]<=.8:
        pg,pz=load(j)
        if a.force_static_control:pg,pz=gray,z
        back=flow.calc(gray,pg,None);forward=flow.calc(pg,gray,None)
        rx=xx+back[:,:,0];ry=yy+back[:,:,1]
        refz=cv2.remap(pz,rx,ry,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
        refgray=cv2.remap(pg,rx,ry,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        roundtrip=back+cv2.remap(forward,rx,ry,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        valid=(z>.3)&(z<8)&(refz>.3)&(refz<8)&(rx>=2)&(rx<w-2)&(ry>=2)&(ry<h-2)
        valid &= np.linalg.norm(roundtrip,axis=-1)<.8
        valid &= np.abs(gray.astype(float)-refgray)<25
        # A mismatch across a foreground/depth boundary is not evidence of motion.
        spread=cv2.dilate(z,kernel)-cv2.erode(z,kernel)
        pspread=cv2.dilate(pz,kernel)-cv2.erode(pz,kernel)
        valid &= spread<np.maximum(.12,.035*z)
        valid &= cv2.remap(pspread,rx,ry,cv2.INTER_NEAREST)<np.maximum(.12,.035*refz)
        valid = cv2.erode(valid.astype(np.uint8),kernel).astype(bool)
        prev_rays=np.stack([(rx-K[0,2])/K[0,0],(ry-K[1,2])/K[1,1],np.ones_like(rx)],axis=-1)
        oldT=T[i] if a.force_static_control else T[j]
        prev_world=(prev_rays*refz[:,:,None])@oldT[:3,:3].T+oldT[:3,3]
        curr_world=(rays*z[:,:,None])@T[i,:3,:3].T+T[i,:3,3]
        delta=curr_world-prev_world
        if np.count_nonzero(valid)>1000:
            # Remove the dominant residual translation caused by small pose errors.
            offset=np.median(delta[valid],axis=0)
            error=np.linalg.norm(delta-offset,axis=-1)
            med=float(np.median(error[valid]));mad=float(np.median(np.abs(error[valid]-med)))
            threshold=max(.10,med+4*1.4826*mad)
            predicted=(prev_world+offset-T[i,:3,3])@T[i,:3,:3]
            safe_z=np.maximum(predicted[:,:,2],.01)
            ex=K[0,0]*predicted[:,:,0]/safe_z+K[0,2]-xx
            ey=K[1,1]*predicted[:,:,1]/safe_z+K[1,2]-yy
            image_error=np.hypot(ex,ey)
            imed=float(np.median(image_error[valid]));imad=float(np.median(np.abs(image_error[valid]-imed)))
            ithreshold=max(1.5,imed+4*1.4826*imad)
            moving=valid&(error>threshold)&(image_error>ithreshold)
            mask[moving]=255
            # Remove isolated flow noise, while retaining coherent small moving regions.
            mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
            n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
            for k in range(1,n):
                if stats[k,cv2.CC_STAT_AREA]<40:mask[labels==k]=0
            row.update(valid_correspondences=int(valid.sum()),world_residual_threshold_m=threshold,
                image_residual_threshold_px=ithreshold,background_offset_m=offset.tolist(),moving_pixels=int(np.count_nonzero(mask)))
    mask.tofile(a.output/f'{row["timestamp_ns"]}.bin')
    samples.append(row)
    for k in list(cache):
        if k<max(0,j-1):del cache[k]
    if i%50==0:print(json.dumps({'frames':i+1,'total':N,'moving_pixels':row['moving_pixels'],'elapsed_s':time.monotonic()-started}),flush=True)
report={'frames':N,'width':w,'height':h,'dataset':str(a.dataset),'lag_s':a.lag,'force_static_control':a.force_static_control,
        'elapsed_s':time.monotonic()-started,'frames_with_motion_evidence':sum(s['moving_pixels']>0 for s in samples),
        'motion_pixels_total':sum(s['moving_pixels'] for s in samples),'samples':samples,
        'limitations':'Conservative image+depth motion evidence, not object identity or surveyed motion truth. A zero gate does not prove absence.'}
(a.output/'report.json').write_text(json.dumps(report,indent=2));print('Motion evidence complete',report['frames_with_motion_evidence'],flush=True)
