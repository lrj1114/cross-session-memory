import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from park_memory.live_bridge import KeyframeLocalizer, DAAAMMemoryBridge, pose_matrix, coarse_category, prepare_causal_native_frame
from park_memory.online import OnlineMemory

try:
    import cv2
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2 is not None, 'OpenCV is an optional live localization dependency')
class LiveBridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        rng = np.random.default_rng(12)
        self.rgb = rng.integers(0, 256, (240, 320, 3), np.uint8)
        self.depth = np.full((240, 320), 3., np.float32)
        self.k = {'fx': 280., 'fy': 280., 'cx': 160., 'cy': 120.}
        self.localizer = KeyframeLocalizer(self.folder/'landmarks.sqlite3')
        self.memory = OnlineMemory(self.folder/'memory.sqlite3')

    def tearDown(self):
        self.localizer.close()
        self.memory.close()
        self.tmp.cleanup()

    def pipeline(self):
        mask = np.zeros((240, 320), bool)
        mask[70:170, 110:210] = True
        track = SimpleNamespace(id=4, bbox=np.array([110,70,210,170]), depth_valid=True, get_mask=lambda:mask)
        def process(frame):
            frame.tracks = [track]
            return 'original-daaam-result'
        return SimpleNamespace(object_labels={4:77}, scene_graph_service=SimpleNamespace(
            corrections={77:SimpleNamespace(semantic_label='green door with brass handle')}), process_frame=process)

    def frame(self, frame_id=1, timestamp=1., transform=None):
        return SimpleNamespace(rgb_image=self.rgb, depth_image=self.depth,
            camera_intrinsics=self.k, frame_id=frame_id, timestamp=timestamp,
            transform=np.eye(4) if transform is None else transform, tracks=[])

    def test_persistent_keyframes_localize_restart(self):
        world_pose = np.eye(4)
        world_pose[:3,3] = [5., 2., 1.]
        self.assertTrue(self.localizer.add('first', 1, 1., self.rgb, self.depth, self.k, world_pose))
        self.localizer.close()
        self.localizer = KeyframeLocalizer(self.folder/'landmarks.sqlite3')
        result = self.localizer.localize(self.rgb, self.k, exclude_session='next')
        self.assertEqual(result['status'], 'localized')
        np.testing.assert_allclose(result['world_T_camera'], world_pose, atol=.03)
        self.assertGreaterEqual(result['inliers'], 20)
        blank = np.zeros_like(self.rgb)
        self.assertEqual(self.localizer.localize(blank, self.k)['status'], 'unlocalized')

    def test_bridge_reuses_entity_across_local_origin_restart(self):
        first = DAAAMMemoryBridge(self.memory, self.localizer, 'first', self.folder/'images', bootstrap=True)
        pipeline = self.pipeline()
        detach = first.attach(pipeline)
        self.assertEqual(pipeline.process_frame(self.frame()), 'original-daaam-result')
        eid = first.last_result['created_entity_ids'][0]
        self.assertGreater(self.localizer.count(), 0)
        detach()
        local_pose = np.eye(4)
        local_pose[:3,3] = [100., -20., 9.]
        second = DAAAMMemoryBridge(self.memory, self.localizer, 'restart', self.folder/'images')
        second.attach(pipeline)
        pipeline.process_frame(self.frame(timestamp=10., transform=local_pose))
        self.assertIn(eid, second.last_result['reused_entity_ids'])
        history = self.memory.history(eid)
        self.assertEqual(len(history['observations']), 2)
        np.testing.assert_allclose(history['observations'][0]['position'], history['observations'][1]['position'], atol=.04)

    def test_unknown_restart_cannot_contaminate_map(self):
        bridge = DAAAMMemoryBridge(self.memory, self.localizer, 'unknown', self.folder/'images')
        pipeline = self.pipeline()
        bridge.attach(pipeline)
        pipeline.process_frame(self.frame())
        self.assertEqual(len(bridge.last_result['quarantined_entity_ids']), 1)
        self.assertEqual(self.memory.snapshot()['counts']['map_cells'], 0)

    def test_raw_rgbd_result_is_authoritative_and_loss_does_not_use_supplied_pose(self):
        pipeline = self.pipeline()
        bridge = DAAAMMemoryBridge(self.memory, None, 'raw', self.folder/'images')
        current = self.frame()
        pipeline.process_frame(current)
        pose = np.eye(4); pose[:3, 3] = [2., 3., 4.]
        current.memory_pose_result = {'timestamp': 1., 'world_T_camera': pose.tolist(),
            'localization': {'status': 'localized', 'version': 'causal-rgbd-v1', 'no_query_pose_input': True}}
        bridge.process(pipeline, current)
        np.testing.assert_allclose(bridge.last_packet['camera_position'], [2., 3., 4.])
        before = self.memory.snapshot()['counts']['map_cells']
        lost = self.frame(frame_id=2, timestamp=2.)
        pipeline.process_frame(lost)
        lost.memory_pose_result = {'timestamp': 2., 'world_T_camera': None,
            'localization': {'status': 'unlocalized', 'reason': 'local_odometry_lost'}}
        bridge.process(pipeline, lost)
        self.assertIsNone(bridge.last_packet['camera_position'])
        self.assertIsNone(bridge.last_packet['observations'][0]['position'])
        self.assertEqual(self.memory.snapshot()['counts']['map_cells'], before)
        lost.memory_pose_result['timestamp'] = 1.
        with self.assertRaisesRegex(ValueError, 'current frame'):
            bridge.process(pipeline, lost)

    def test_causal_native_and_memory_geometry_use_one_world_transform(self):
        pipeline=self.pipeline();native_calls=[];original=pipeline.process_frame
        def native(frame):
            native_calls.append((frame.camera_intrinsics,pose_matrix(frame.transform)))
            original(frame)
            return None,None
        pipeline.process_frame=native
        bridge=DAAAMMemoryBridge(self.memory,None,'causal-world',self.folder/'images')
        stale_local=np.eye(4);stale_local[:3,3]=[1000.,2000.,3000.]
        frame=self.frame(transform=stale_local)
        world=np.eye(4);world[:3,3]=[10.,20.,30.]
        frame.memory_pose_result={'timestamp':1.,'world_T_camera':world.tolist(),
            'localization':{'status':'localized','last_visual_verification_at':.75}}
        # CLI preparation plus bridge.step preparation must be idempotent.
        prepare_causal_native_frame(frame)
        bridge.step(pipeline,frame)
        np.testing.assert_allclose(native_calls[0][1],world)
        self.assertEqual(native_calls[0][0],self.k)
        np.testing.assert_allclose(bridge.last_packet['camera_position'],[10.,20.,30.])
        np.testing.assert_allclose(bridge.last_packet['map_points'][0],
            [10.-160.*3./280.,20.-120.*3./280.,33.])
        self.assertAlmostEqual(bridge.last_packet['observations'][0]['position'][2],33.)
        self.assertEqual(bridge.last_packet['localization']['last_visual_verification_at'],.75)

    def test_causal_loss_blocks_native_camera_as_world_fallback_but_keeps_tracking(self):
        pipeline=self.pipeline();native_positions=[];original=pipeline.process_frame
        def native(frame):
            # Reproduce DAAAM's native 3D branch: no transform alone is unsafe,
            # because it otherwise stores camera coordinates as world positions.
            if frame.camera_intrinsics:
                native_positions.append([0.,0.,3.])
            original(frame)
            return None,None
        pipeline.process_frame=native
        bridge=DAAAMMemoryBridge(self.memory,None,'causal-lost',self.folder/'images')
        frame=self.frame()
        frame.memory_pose_result={'timestamp':1.,'world_T_camera':None,
            'localization':{'status':'unlocalized','reason':'local_odometry_lost'}}
        prepare_causal_native_frame(frame)
        bridge.step(pipeline,frame)
        self.assertEqual(native_positions,[]);self.assertIsNone(frame.transform)
        self.assertIsNone(frame.camera_intrinsics);self.assertEqual(frame.memory_camera_intrinsics,self.k)
        self.assertIs(frame.rgb_image,self.rgb);self.assertIs(frame.depth_image,self.depth)
        self.assertEqual(len(frame.tracks),1);self.assertEqual(len(bridge.last_packet['observations']),1)
        self.assertIsNone(bridge.last_packet['observations'][0]['position'])
        self.assertEqual(self.memory.snapshot()['counts']['map_cells'],0)

    def test_wrong_time_causal_pose_is_rejected_before_native_processing(self):
        pipeline=self.pipeline();calls=[];pipeline.process_frame=lambda frame:calls.append(frame)
        bridge=DAAAMMemoryBridge(self.memory,None,'wrong-time',self.folder/'images')
        frame=self.frame()
        frame.memory_pose_result={'timestamp':99.,'world_T_camera':np.eye(4).tolist(),
            'localization':{'status':'localized'}}
        with self.assertRaisesRegex(ValueError,'current frame'):bridge.step(pipeline,frame)
        self.assertEqual(calls,[])

    def test_only_current_correction_available_and_detach(self):
        pipeline = self.pipeline()
        pipeline.scene_graph_service.corrections.clear()
        bridge = DAAAMMemoryBridge(self.memory, self.localizer, 'a', self.folder/'images', bootstrap=True)
        detach = bridge.attach(pipeline)
        pipeline.process_frame(self.frame())
        eid = bridge.last_result['quarantined_entity_ids'][0]
        self.assertEqual(self.memory.history(eid)['observations'][0]['description'], '')
        pipeline.scene_graph_service.corrections[77] = SimpleNamespace(semantic_label='green door with brass handle')
        pipeline.process_frame(self.frame(frame_id=2, timestamp=2.))
        self.assertEqual(len(self.memory.history(eid)['observations']), 2)
        detach()
        pipeline.process_frame(self.frame(frame_id=3, timestamp=3.))
        self.assertEqual(self.memory.snapshot()['counts']['frames'], 2)

    def test_frame_mask_box_keeps_exact_image_coordinates(self):
        pipeline = self.pipeline()
        bridge = DAAAMMemoryBridge(self.memory, self.localizer, 'bbox', self.folder/'images', bootstrap=True)
        bridge.attach(pipeline)
        pipeline.process_frame(self.frame(frame_id=3, timestamp=10.))
        evidence = bridge.last_packet['observations'][0]['evidence']
        self.assertEqual(evidence['bbox'], [110, 70, 210, 170])
        self.assertEqual(evidence['bbox_format'], 'xyxy')
        self.assertEqual(evidence['bbox_source'], 'current_daaam_mask')
        self.assertEqual([evidence['image_width'], evidence['image_height']], [320, 240])
        self.assertEqual(evidence['frame_id'], 3)
        self.assertEqual(evidence['observed_at'], 10.)

    def test_live_safety_mission_defers_non_safety_identity_work(self):
        pipeline = self.pipeline()
        pipeline.scene_graph_service.corrections[77] = SimpleNamespace(semantic_label='A purple decorative cushion')
        bridge = DAAAMMemoryBridge(self.memory, self.localizer, 'mission', self.folder/'images',
                                  bootstrap=True, mission='safety')
        bridge.attach(pipeline)
        pipeline.process_frame(self.frame())
        self.assertEqual(bridge.last_result['mission']['mode'], 'safety')
        self.assertEqual(bridge.last_result['mission']['deferred'], 1)
        self.assertEqual(bridge.last_result['mission']['processed'], 0)
        self.assertEqual(len(bridge.last_packet['observations']), 1)
        self.assertEqual(self.memory.snapshot()['counts']['entities'], 0)
        self.assertGreater(self.memory.snapshot()['counts']['map_cells'], 0)
        with self.assertRaises(ValueError):
            DAAAMMemoryBridge(self.memory, self.localizer, 'bad', self.folder/'images', mission='invalid')

    def test_nonrigid_pose_rejected(self):
        with self.assertRaises(ValueError):
            pose_matrix(np.diag([2., 1., 1., 1.]))

    def test_dynamic_categories_and_word_boundaries(self):
        self.assertEqual(coarse_category('A man standing beside a doorway'),'person')
        self.assertEqual(coarse_category('A red car'),'vehicle')
        self.assertEqual(coarse_category('A pair of black trousers'),'clothing')
        self.assertEqual(coarse_category('An outdoor sign'),'sign')
        self.assertEqual(coarse_category('A pottery vase on a carpet'),'object')

    def test_person_appearance_does_not_link_across_recordings(self):
        pipeline = self.pipeline()
        pipeline.scene_graph_service.corrections[77] = SimpleNamespace(semantic_label='A man in a green shirt')
        first = DAAAMMemoryBridge(self.memory,self.localizer,'people-first',self.folder/'images',bootstrap=True)
        detach = first.attach(pipeline)
        pipeline.process_frame(self.frame())
        old_id = first.last_result['created_entity_ids'][0]
        detach()
        second = DAAAMMemoryBridge(self.memory,self.localizer,'people-next',self.folder/'images')
        second.attach(pipeline)
        pipeline.process_frame(self.frame(timestamp=10.))
        self.assertNotIn(old_id,second.last_result['reused_entity_ids'])
        self.assertEqual(second.last_packet['observations'][0]['evidence']['identity_policy'],'session_local')
        self.assertEqual(len(self.memory.history(old_id)['observations']),1)

    def test_native_hydra_receives_localized_world_pose_only(self):
        calls = []
        hydra = SimpleNamespace(process_frame=lambda **kwargs: calls.append(kwargs) or True)
        pipeline = self.pipeline()
        original = pipeline.process_frame
        pipeline.process_frame = lambda frame: (original(frame), np.zeros(self.rgb.shape[:2]))
        pose = np.eye(4)
        pose[:3,3] = [20., 30., 40.]
        bridge = DAAAMMemoryBridge(self.memory,self.localizer,'native-first',self.folder/'images',bootstrap=True)
        result,_,_ = bridge.step(pipeline,self.frame(transform=pose),hydra)
        self.assertEqual(result['native_geometry'],'integrated')
        self.assertEqual(len(calls),1)
        np.testing.assert_allclose(calls[0]['transform'][:3],[0.,0.,0.])
        self.assertEqual(bridge.last_packet['source']['mode'],'live_daaam_post_frame')

    def test_native_map_waits_when_restart_is_unlocalized(self):
        calls = []
        hydra = SimpleNamespace(process_frame=lambda **kwargs: calls.append(kwargs) or True)
        pipeline = self.pipeline()
        original = pipeline.process_frame
        pipeline.process_frame = lambda frame:(original(frame),None)
        bridge = DAAAMMemoryBridge(self.memory,self.localizer,'unlocated',self.folder/'images')
        result,_,_ = bridge.step(pipeline,self.frame(),hydra)
        self.assertEqual(result['native_geometry'],'waiting_for_localization')
        self.assertEqual(calls,[])

    def test_conflicting_frame_keeps_original_evidence_bytes(self):
        pipeline = self.pipeline()
        bridge = DAAAMMemoryBridge(self.memory,self.localizer,'images',self.folder/'images',bootstrap=True)
        bridge.attach(pipeline)
        pipeline.process_frame(self.frame())
        eid = bridge.last_result['created_entity_ids'][0]
        original = Path(self.memory.history(eid)['observations'][0]['evidence']['rgb_path'])
        before = original.read_bytes()
        changed = self.frame()
        changed.rgb_image = 255-self.rgb
        with self.assertRaises(ValueError):
            pipeline.process_frame(changed)
        self.assertEqual(original.read_bytes(),before)

    def test_late_caption_after_object_leaves_is_not_new_sighting(self):
        pipeline = self.pipeline()
        pipeline.scene_graph_service.corrections.clear()
        bridge = DAAAMMemoryBridge(self.memory,self.localizer,'late',self.folder/'images',bootstrap=True)
        bridge.attach(pipeline)
        pipeline.process_frame(self.frame(timestamp=1.))
        eid = bridge.last_result['quarantined_entity_ids'][0]
        empty = self.frame(frame_id=2,timestamp=2.)
        bridge.process(pipeline,empty)
        pipeline.scene_graph_service.corrections[77] = SimpleNamespace(semantic_label='green door with brass handle')
        results = bridge.flush_semantics(pipeline,available_at=3.)
        self.assertEqual(results[0]['entity_id'],eid)
        entity = self.memory.history(eid)['entity']
        self.assertEqual(entity['last_seen'],1.)
        self.assertEqual(entity['description'],'green door with brass handle')
        self.assertEqual(self.memory.history(eid)['observations'][0]['description'],'')
        self.assertEqual(bridge.flush_semantics(pipeline,available_at=4.),[])

    def test_late_caption_reconnects_to_historical_entity_after_restart(self):
        pipeline = self.pipeline()
        first = DAAAMMemoryBridge(self.memory,self.localizer,'first',self.folder/'images',bootstrap=True)
        detach = first.attach(pipeline)
        pipeline.process_frame(self.frame())
        historical_id = first.last_result['created_entity_ids'][0]
        detach()
        pipeline.scene_graph_service.corrections.clear()
        restart = DAAAMMemoryBridge(self.memory,self.localizer,'restart',self.folder/'images')
        restart.attach(pipeline)
        local_pose = np.eye(4)
        local_pose[:3,3] = [100.,-20.,9.]
        pipeline.process_frame(self.frame(timestamp=10.,transform=local_pose))
        provisional_id = restart.last_result['quarantined_entity_ids'][0]
        self.assertEqual(self.memory.snapshot()['counts']['canonical_entities'],1)
        restart.process(pipeline,self.frame(frame_id=2,timestamp=11.,transform=local_pose))
        pipeline.scene_graph_service.corrections[77] = SimpleNamespace(semantic_label='green door with brass handle')
        deltas = restart.flush_semantics(pipeline,available_at=12.)
        self.assertEqual(deltas[0]['entity_id'],historical_id)
        self.assertEqual(deltas[0]['identity_links'][0]['alias_id'],provisional_id)
        history = self.memory.history(historical_id)
        self.assertEqual(len(history['observations']),2)
        self.assertEqual(history['entity']['last_seen'],10.)
        self.assertEqual(self.memory.snapshot()['counts']['canonical_entities'],1)


if __name__ == '__main__':
    unittest.main()
