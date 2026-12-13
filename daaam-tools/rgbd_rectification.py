"""SDK-calibrated resampling for pinhole-only RGB-D fusion backends."""
import json
import numpy as np
import cv2
import pyrealsense2 as rs
from scipy.spatial import cKDTree
from find_rgbd_loops import make_intr


def rectification(camera, width=640):
    intr=make_intr(camera);scale=min(1.,width/intr.width)
    w,h=round(intr.width*scale),round(intr.height*scale)
    K=np.array(camera['intrinsics'],dtype=float).copy();K[:2,:]*=scale
    K[0,2]+=(scale-1)*.5;K[1,2]+=(scale-1)*.5
    v,u=np.mgrid[:intr.height,:intr.width]
    # Inverse Brown-Conrady cannot be passed as OpenCV forward distortion.
    rays=np.array([rs.rs2_deproject_pixel_to_point(intr,[float(x),float(y)],1.) for x,y in zip(u.ravel(),v.ravel())])
    projected=rays[:,:2]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
    yy,xx=np.mgrid[:h,:w];dist,index=cKDTree(projected).query(np.c_[xx.ravel(),yy.ravel()],workers=4)
    mx=u.ravel()[index].reshape(h,w).astype(np.float32);my=v.ravel()[index].reshape(h,w).astype(np.float32)
    valid=dist.reshape(h,w)<.8
    return K,mx,my,valid


def rectify(rgb,depth,mapping):
    K,mx,my,valid=mapping
    color=cv2.remap(rgb,mx,my,cv2.INTER_NEAREST)
    z=cv2.remap(depth.astype(np.float32),mx,my,cv2.INTER_NEAREST)
    z[~valid|~np.isfinite(z)|(z<.3)|(z>8.)]=0
    return np.ascontiguousarray(color),np.ascontiguousarray(z)
