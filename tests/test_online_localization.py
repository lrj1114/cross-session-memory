import unittest
from unittest.mock import Mock
from types import SimpleNamespace
import numpy as np
from park_memory.online_localization import sample_depth, verify_pose, RGBDOdometry, StreamingRGBDTracker, LearnedLandmarkLocalizer

K=np.array([[300.,0,160],[0,300,120],[0,0,1]])

class DepthGeometryTests(unittest.TestCase):
    def test_missing_and_boundary_depth_rejected(self):
        d=np.full((20,20),3.,np.float32); d[2:5,2:5]=0;d[:,10:]=8
        z=sample_depth(d,np.array([[3,3],[0,0],[9,5],[5,8],[13,8]]))
        self.assertTrue(np.isnan(z[:3]).all());np.testing.assert_allclose(z[3:],[3,8])

    def test_geometry_requires_independent_depth(self):
        import cv2
        rng=np.random.default_rng(99)
        uv=rng.uniform([20,20],[300,220],size=(100,2)); z=rng.uniform(2.,5.,100)
        xyz=np.c_[(uv[:,0]-160)*z/300,(uv[:,1]-120)*z/300,z]
        d=np.zeros((240,320),np.float32)
        pose,info=verify_pose(xyz,uv,d,K,d.shape)
        self.assertIsNone(pose);self.assertEqual(info['reason'],'insufficient_independent_current_depth')

    def test_independent_depth_rejects_wrong_metric_scale(self):
        rng=np.random.default_rng(99)
        uv=rng.uniform([20,20],[300,220],size=(100,2));z=np.full(100,4.)
        xyz=np.c_[(uv[:,0]-160)*z/300,(uv[:,1]-120)*z/300,z]
        pose,info=verify_pose(xyz,uv,np.full((240,320),2.,np.float32),K,(240,320))
        self.assertIsNone(pose);self.assertEqual(info['reason'],'current_depth_disagreement')

    def test_raw_odometry_rejects_duplicate_time_and_blank_motion(self):
        odom=RGBDOdometry();im=np.zeros((240,320,3),np.uint8);d=np.ones((240,320),np.float32)*3
        self.assertEqual(odom.process(im,d,K,1)['status'],'initializing')
        with self.assertRaises(ValueError):odom.process(im,d,K,1)
        result=odom.process(im,d,K,1.1)
        self.assertEqual(result['status'],'lost');self.assertEqual(result['epoch'],0)
        self.assertEqual(odom.process(im,d,K,2)['epoch'],1)

class NativeInputTests(unittest.TestCase):
    def test_droid_rejects_nonfinite_time_and_misaligned_images_without_gpu(self):
        from park_memory.online_droid_odometry import CausalDroidOdometry
        rgb=np.zeros((240,320,3),np.uint8);depth=np.ones((240,320),np.float32)
        for stamp in [float('nan'),float('inf')]:
            with self.assertRaises(ValueError):CausalDroidOdometry.validate_frame(rgb,depth,K,stamp)
        with self.assertRaises(ValueError):CausalDroidOdometry.validate_frame(rgb,depth[:100],K,1)
        with self.assertRaises(ValueError):CausalDroidOdometry.validate_frame(rgb.astype(float),depth,K,1)
        self.assertEqual(CausalDroidOdometry.validate_frame(rgb,depth,K,1)[3],1.)

class SyntheticWarmupTests(unittest.TestCase):
    def make_odometry(self):
        from park_memory.online_droid_odometry import CausalDroidOdometry
        odom=CausalDroidOdometry.__new__(CausalDroidOdometry)
        odom._reset_runtime_state();odom.last_warmup_report=None;odom.max_gap_s=.8;odom.buffer=1536
        created=[]
        def initialize(shape):
            native=SimpleNamespace(video=SimpleNamespace(counter=SimpleNamespace(value=0)),
                frontend=SimpleNamespace(is_initialized=False),sensor_records=[])
            created.append(native);odom.native=native;odom.size=(shape[1],shape[0])
        def track(rgb,depth,k,index):
            odom.native.sensor_records.append(index)
            odom.native.video.counter.value+=1
            odom.native.frontend.is_initialized=odom.native.video.counter.value>=8
        odom._initialize=Mock(side_effect=initialize);odom._track_native=Mock(side_effect=track)
        return odom,created
    def assert_clean(self,odom):
        self.assertIsNone(odom.last_timestamp);self.assertEqual(odom.frame_counter,0)
        self.assertEqual(odom.epoch,0);self.assertEqual(odom.distance,0.)
        self.assertIsNone(odom.previous_pose);self.assertIsNone(odom.previous_image)
        self.assertIsNone(odom.previous_depth);self.assertIsNone(odom.failed_since);self.assertIsNone(odom.k)
        np.testing.assert_array_equal(odom.local_T_camera,np.eye(4))
    def test_synthetic_state_is_destroyed_and_real_frame_starts_at_zero(self):
        odom,created=self.make_odometry();report=odom.warmup((240,320))
        self.assertTrue(report['completed']);self.assertTrue(report['state_reset'])
        self.assertEqual(report['sensor_frames_consumed'],0);self.assertEqual(report['poses_exported'],0)
        self.assertEqual(len(created),2);self.assertIs(odom.native,created[-1])
        self.assertEqual(created[0].sensor_records,list(range(10)))
        self.assertEqual(created[1].sensor_records,[]);self.assertFalse(odom.native.frontend.is_initialized)
        self.assert_clean(odom)
        result=odom.process(np.zeros((240,320,3),np.uint8),np.ones((240,320),np.float32),K,42.)
        self.assertEqual(result['status'],'warming_up');self.assertEqual(odom.native.sensor_records,[0])
        self.assertEqual(odom.last_timestamp,42.);self.assertEqual(odom.frame_counter,1)
    def test_warmup_exception_discards_every_state_field(self):
        odom,created=self.make_odometry()
        def fail(*args):
            odom.last_timestamp=999.;odom.frame_counter=8;odom.epoch=3;odom.distance=12.
            odom.local_T_camera=np.full((4,4),9.);odom.previous_pose=np.eye(4)
            odom.previous_image=np.ones((10,10));odom.previous_depth=np.ones((10,10))
            odom.failed_since=998.;odom.k=K
            raise RuntimeError('synthetic backend failure')
        odom._track_native.side_effect=fail
        with self.assertRaisesRegex(RuntimeError,'synthetic backend failure'):odom.warmup((240,320))
        self.assert_clean(odom);self.assertIsNone(odom.native)
        self.assertTrue(odom.last_warmup_report['state_reset']);self.assertFalse(odom.last_warmup_report['completed'])
    def test_warmup_refuses_to_erase_real_sensor_state(self):
        odom,_=self.make_odometry();odom.last_timestamp=42.
        with self.assertRaises(RuntimeError):odom.warmup((240,320))
        self.assertEqual(odom.last_timestamp,42.);odom._initialize.assert_not_called()

class FakeOdom:
    def __init__(self):self.mode='tracked';self.pose=np.eye(4);self.distance=0.
    def process(self,rgb,depth,k,t):return {'status':self.mode,'local_T_camera':self.pose.tolist(),'travelled_distance_m':self.distance,'epoch':0}

class TemporalAnchorTests(unittest.TestCase):
    def setup_tracker(self,**kw):
        loc=Mock();loc.count.return_value=10;loc.localize.return_value={'status':'localized','world_T_camera':np.eye(4).tolist()}
        odom=FakeOdom();tracker=StreamingRGBDTracker(loc,'query',odometry=odom,**kw)
        return tracker,loc,odom
    def process(self,t,time):return t.process(None,None,K,time,int(time*10))
    def test_two_distinct_times_required_before_world_writes(self):
        t,loc,o=self.setup_tracker();self.assertIsNone(self.process(t,0)['world_T_camera'])
        self.assertIsNotNone(self.process(t,1)['world_T_camera'])
    def test_incompatible_anchor_does_not_create_world_pose(self):
        t,loc,o=self.setup_tracker();self.process(t,0);pose=np.eye(4);pose[0,3]=10
        loc.localize.return_value={'status':'localized','world_T_camera':pose.tolist()}
        self.assertIsNone(self.process(t,1)['world_T_camera'])
    def test_conflicting_fresh_anchor_stops_previous_world_output(self):
        t,loc,o=self.setup_tracker();self.process(t,0);self.process(t,1)
        pose=np.eye(4);pose[0,3]=5
        loc.localize.return_value={'status':'localized','world_T_camera':pose.tolist()}
        self.assertIsNone(self.process(t,2)['world_T_camera'])
        self.assertIsNotNone(self.process(t,3)['world_T_camera'])
    def test_native_warmup_has_no_world_output(self):
        t,loc,o=self.setup_tracker();o.mode='warming_up'
        self.assertIsNone(self.process(t,0)['world_T_camera']);loc.localize.assert_not_called()
    def test_stale_pending_anchor_cannot_confirm_new_match(self):
        t,loc,o=self.setup_tracker();self.process(t,0)
        self.assertIsNone(self.process(t,6)['world_T_camera'])
    def test_lost_or_expired_odometry_stops_world_writes(self):
        t,loc,o=self.setup_tracker();self.process(t,0);self.process(t,1)
        loc.localize.return_value={'status':'unlocalized','reason':'no_match'}
        self.assertIsNotNone(self.process(t,2)['world_T_camera'])
        self.assertIsNone(self.process(t,10)['world_T_camera'])
        t,loc,o=self.setup_tracker();self.process(t,0);self.process(t,1);o.mode='lost'
        self.assertIsNone(self.process(t,2)['world_T_camera'])
    def test_anchor_timestamp_preserved_when_world_position_expires(self):
        t,loc,o=self.setup_tracker();self.process(t,0)
        self.assertEqual(self.process(t,1)['localization']['last_visual_verification_at'],1.)
        loc.localize.return_value={'status':'unlocalized','reason':'no_match'}
        expired=self.process(t,10)
        self.assertIsNone(expired['world_T_camera'])
        self.assertEqual(expired['localization']['last_visual_verification_at'],1.)
        self.assertEqual(expired['localization']['anchor_age_s'],9.)
    def test_search_hint_cannot_extend_world_anchor(self):
        t,loc,o=self.setup_tracker();self.process(t,0);self.process(t,1)
        loc.localize.return_value={'status':'unlocalized','reason':'no_match'}
        self.assertIsNone(self.process(t,10)['world_T_camera'])
        self.assertIsNotNone(loc.localize.call_args.kwargs['pose_hint'])
        self.assertIsNone(self.process(t,47)['world_T_camera'])
        self.assertIsNone(loc.localize.call_args.kwargs['pose_hint'])
    def test_distance_gate_and_restart_require_new_visual_anchor(self):
        t,loc,o=self.setup_tracker();self.process(t,0);self.process(t,1)
        loc.localize.return_value={'status':'unlocalized','reason':'no_match'};o.distance=13
        self.assertIsNone(self.process(t,2)['world_T_camera'])
        restored=StreamingRGBDTracker(loc,'query',odometry=FakeOdom())
        self.assertIsNone(self.process(restored,3)['world_T_camera'])
    def test_temporal_check_uses_current_camera_not_local_origin(self):
        t,loc,o=self.setup_tracker();o.pose[0,3]=1000;pose=np.eye(4);pose[0,3]=1000
        loc.localize.return_value={'status':'localized','world_T_camera':pose.tolist()};self.process(t,0)
        # A small rotation at the current camera must not become a 100 m error at the epoch origin.
        angle=.01;pose[:3,:3]=[[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]]
        loc.localize.return_value={'status':'localized','world_T_camera':pose.tolist()}
        self.assertIsNotNone(self.process(t,1)['world_T_camera'])

class GuidedRetrievalTests(unittest.TestCase):
    def test_guidance_only_proposes_near_diverse_reference_views(self):
        localizer=LearnedLandmarkLocalizer.__new__(LearnedLandmarkLocalizer)
        localizer.guided_retrieval_count=6
        localizer._rows=[]
        for distance,session in [(0,'history'),(.2,'history'),(3,'history'),(30,'history'),(5,'query')]:
            pose=np.eye(4);pose[0,3]=distance
            localizer._rows.append({'pose':pose,'session_id':session})
        self.assertEqual(localizer._guided_candidates(np.eye(4),'query',set()),[0,2])
        self.assertEqual(localizer._guided_candidates(np.eye(4),'query',{0}),[1,2])
        self.assertEqual(localizer._guided_candidates(None,'query',set()),[])

if __name__=='__main__':unittest.main()
