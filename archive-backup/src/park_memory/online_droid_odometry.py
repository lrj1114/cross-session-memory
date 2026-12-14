"""Causal native DROID frontend adapter, without terminate or offline backend.

Only the latest received frame is exposed. Initialization consumes past frames;
frames before warmup have no valid pose. Native loop/backend optimization and
trajectory interpolation over future frames are deliberately never invoked.
"""
from __future__ import annotations
import argparse
import math
from pathlib import Path
import sys
import time
import numpy as np
from .live_bridge import intrinsics_matrix
from .online_localization import _rotation_distance


class CausalDroidOdometry:
    def __init__(self, *, runtime='/home/jialianzheng/daaam-runtime/odometry-comparison-20261106',
                 image_width=384, buffer=1536, max_gap_s=.8, max_depth_m=12.):
        if image_width < 64 or buffer < 32 or not math.isfinite(max_gap_s) or max_gap_s <= 0 or not 1.<max_depth_m<=40.:
            raise ValueError('valid image width, buffer size and sensor gap required')
        root=Path(runtime);repo=root/'DROID-SLAM'
        for path in [root/'droid-native-runtime',repo/'droid_slam',repo,repo/'thirdparty/lietorch',repo/'thirdparty/pytorch_scatter']:
            if str(path) not in sys.path:sys.path.insert(0,str(path))
        from droid import Droid
        import torch
        import cv2
        self.Droid,self.torch,self.cv=Droid,torch,cv2
        self.weights=repo/'droid.pth'
        if not self.weights.exists():raise FileNotFoundError(self.weights)
        self.image_width,self.buffer,self.max_gap_s=image_width,buffer,max_gap_s
        self.max_depth_m=float(max_depth_m)
        self.last_warmup_report=None
        self._reset_runtime_state()

    def _reset_runtime_state(self):
        """Discard all sensor/map state; model/CUDA caches are process-local."""
        self.native=None;self.last_timestamp=None;self.frame_counter=0;self.epoch=0
        self.local_T_camera=np.eye(4);self.previous_pose=None;self.distance=0.;self.failed_since=None
        self.previous_image=None;self.previous_depth=None;self.k=None
        self.size=None

    def _initialize(self, shape):
        h,w=shape
        ratio=min(1.,self.image_width/w)
        self.size=(int(w*ratio)//8*8,int(h*ratio)//8*8)
        cfg=argparse.Namespace(weights=str(self.weights),buffer=self.buffer,image_size=[self.size[1],self.size[0]],
            disable_vis=True,stereo=False,beta=.3,filter_thresh=0.,warmup=8,keyframe_thresh=4.,
            frontend_thresh=16.,frontend_window=25,frontend_radius=2,frontend_nms=1,
            backend_thresh=22.,backend_radius=2,backend_nms=3,upsample=False)
        # Force current input through frontend. Removing redundant *past* frames
        # is allowed; substituting a previous keyframe pose for this image is not.
        self.native=self.Droid(cfg)
        self.frame_counter=0;self.local_T_camera=np.eye(4);self.previous_pose=None
        self.distance=0.;self.failed_since=None

    def _track_native(self,rgb,depth,k,frame_index):
        sx,sy=self.size[0]/rgb.shape[1],self.size[1]/rgb.shape[0]
        resized=self.cv.resize(rgb,self.size,interpolation=self.cv.INTER_AREA)
        resized_depth=self.cv.resize(depth,self.size,interpolation=self.cv.INTER_NEAREST)
        resized_depth=np.where(np.isfinite(resized_depth)&(resized_depth>.3)&(resized_depth<self.max_depth_m),resized_depth,0).astype(np.float32)
        intr=self.torch.tensor([k[0,0]*sx,k[1,1]*sy,k[0,2]*sx,k[1,2]*sy],dtype=self.torch.float32)
        # Native input is BGR; MotionFilter converts it to RGB internally.
        image=self.torch.from_numpy(resized[:,:,::-1].copy()).permute(2,0,1)[None]
        with self.torch.no_grad():
            self.native.track(frame_index,image,depth=self.torch.from_numpy(resized_depth),intrinsics=intr)
            self.torch.cuda.synchronize()

    def warmup(self, image_shape=(360,640), *, frames=10):
        """Opt-in CUDA/frontend preparation before the real source clock starts.

        Program-generated RGB-D only; no process() output, real sensor frame,
        landmark database or world pose is involved. The synthetic native object
        is destroyed and replaced with an empty frontend before this returns.
        Real input must still earn its own eight-frame initialization. Failures
        discard all synthetic state and propagate to the caller.
        """
        if self.last_timestamp is not None or self.frame_counter or self.previous_pose is not None:
            raise RuntimeError('synthetic warmup is only allowed before receiving real frames')
        if (len(image_shape)!=2 or any(not isinstance(v,(int,np.integer)) or v<16 for v in image_shape)
                or not isinstance(frames,int) or not 10<=frames<=64):
            raise ValueError('warmup requires an image (height,width) >=16 and 10..64 frames')
        started=time.perf_counter();completed=False;synthetic_initialized=False
        h,w=map(int,image_shape)
        report={'source':'generated_synthetic_rgbd','synthetic_frames':frames,
                'image_shape':[h,w],'sensor_frames_consumed':0,'poses_exported':0,
                'world_map_modified':False,'completed':False,'state_reset':False}
        try:
            self._initialize((h,w))
            texture=np.random.default_rng(1729).integers(0,256,size=(h,w,3),dtype=np.uint8)
            depth=np.full((h,w),4.,dtype=np.float32)
            k=np.array([[.8*w,0,w/2],[0,.8*w,h/2],[0,0,1.]])
            for index in range(frames):
                self._track_native(np.roll(texture,index*2,axis=1),depth,k,index)
            synthetic_initialized=bool(self.native.frontend.is_initialized)
            if not synthetic_initialized:
                raise RuntimeError('synthetic warmup did not reach native frontend initialization')
            completed=True
        finally:
            # Do not retain the synthetic graph, images, depths, timestamps or
            # poses. Keep allocator/kernel caches warm; do not empty CUDA cache.
            self._reset_runtime_state()
            try:
                if completed:
                    self._initialize((h,w))
                    if self.native.video.counter.value or self.native.frontend.is_initialized:
                        raise RuntimeError('fresh DROID frontend must be empty after warmup')
                report.update(completed=completed,synthetic_frontend_initialized=synthetic_initialized,
                              state_reset=True,warmup_wall_s=time.perf_counter()-started)
            except Exception:
                self._reset_runtime_state()
                report.update(completed=False,state_reset=True,warmup_wall_s=time.perf_counter()-started)
                raise
            finally:
                self.last_warmup_report=report
        return dict(report)

    def _quality(self, current):
        graph=self.native.frontend.graph
        edges=graph.jj==current
        if not edges.any():return False,{'reason':'no_current_dense_factors'}
        with self.torch.no_grad():
            projected,mask=self.native.video.reproject(graph.ii[edges],graph.jj[edges])
            residual=(projected-graph.target[:,edges]).norm(dim=-1)*8
            weight=graph.weight[:,edges].mean(dim=-1)
            valid=(mask[...,0]>0)&(weight>.1)&self.torch.isfinite(residual)
            count=int(valid.sum().item())
            if count<150:return False,{'reason':'insufficient_confident_dense_support','dense_support':count}
            p90=float(self.torch.quantile(residual[valid].float(),.9).item())
            coverage=float(valid.any(dim=1).float().mean().item())
            valid_depth=int((self.native.video.disps_sens[current]>0).sum().item())
            info={'dense_support':count,'dense_reprojection_p90_px':p90,
                  'dense_image_coverage':coverage,'metric_depth_cells':valid_depth}
            if p90>3. or coverage<.12 or valid_depth<40:
                return False,{**info,'reason':'dense_reprojection_or_depth_support'}
        return True,{**info,'reason':'causal_dense_frontend_geometry_passed'}

    @staticmethod
    def validate_frame(rgb,depth,k,timestamp):
        timestamp=float(timestamp)
        if not math.isfinite(timestamp):raise ValueError('finite sensor timestamp required')
        rgb=np.asarray(rgb);depth=np.asarray(depth,np.float32);k=intrinsics_matrix(k)
        if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
            raise ValueError('RGB must be an H x W x 3 uint8 image')
        if depth.ndim!=2 or rgb.shape[:2]!=depth.shape or min(depth.shape)<16:
            raise ValueError('aligned RGB and metric depth image dimensions required')
        return rgb,depth,k,timestamp

    def process(self,rgb,depth,k,timestamp):
        started=time.perf_counter();rgb,depth,k,timestamp=self.validate_frame(rgb,depth,k,timestamp)
        if self.last_timestamp is not None and timestamp<=self.last_timestamp:raise ValueError('strictly increasing sensor timestamps required')
        gap=timestamp-self.last_timestamp if self.last_timestamp is not None else 0.
        reset=self.native is None or gap>self.max_gap_s or self.native.video.counter.value>=self.buffer-16
        if reset:
            if self.native is not None:
                del self.native;self.native=None;self.torch.cuda.empty_cache();self.epoch+=1
            self._initialize(depth.shape)
        dt=gap
        self.last_timestamp=timestamp
        self._track_native(rgb,depth,k,self.frame_counter)
        n=self.native.video.counter.value
        result={'status':'warming_up','reason':'causal_frontend_initialization','dense_keyframes':n}
        if self.native.frontend.is_initialized:
            if int(self.native.video.tstamp[n-1].item())!=self.frame_counter:
                result.update(status='lost',reason='current_frame_pose_not_available')
            else:
                from lietorch import SE3
                pose=SE3(self.native.video.poses[n-1]).inv().matrix().detach().cpu().numpy()
                accepted,quality=self._quality(n-1)
                result.update(quality)
                finite=np.isfinite(pose).all()
                step=float(np.linalg.norm(pose[:3,3]-self.previous_pose[:3,3])) if self.previous_pose is not None else 0.
                angle=_rotation_distance(self.previous_pose[:3,:3],pose[:3,:3]) if self.previous_pose is not None else 0.
                if finite and accepted and (self.previous_pose is None or (step<=4.*max(dt,.01)+.1 and angle<=180.*max(dt,.01)+3.)):
                    self.local_T_camera=pose;self.distance+=step;self.failed_since=None
                    result.update(status='tracked',translation_m=step,rotation_deg=angle)
                else:
                    result['status']='lost'
                    if not finite or step>4.*max(dt,.01)+.1 or angle>180.*max(dt,.01)+3.:result['reason']='implausible_dense_motion'
                    if self.failed_since is None:self.failed_since=timestamp
                # Compare subsequent estimates in the native stable epoch even if
                # this frame failed output gates; rejected frames have no worldpose.
                if finite:self.previous_pose=pose
        self.frame_counter+=1
        return {**result,'method':'causal_droid_rgbd_frontend','epoch':self.epoch,'timestamp':timestamp,
                'local_T_camera':self.local_T_camera.tolist(),'travelled_distance_m':self.distance,
                'future_frames_used':False,'offline_backend_called':False,
                'processing_ms':(time.perf_counter()-started)*1000}
