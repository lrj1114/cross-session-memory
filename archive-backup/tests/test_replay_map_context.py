import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from park_memory.replay_map_context import ReplayMapContext


class CameraContextTests(unittest.TestCase):
    def context(self):
        context = ReplayMapContext.__new__(ReplayMapContext)
        context.poses = np.repeat(np.eye(4)[None], 30, axis=0)
        context.poses[:,0,3] = np.arange(30)*.1
        # Camera looks north in the horizontal world, travel is east.
        context.poses[:,:3,2] = [0,1,0]
        context.times = np.arange(30)*.1+100
        context.start = 100
        context.hfov = np.pi/2
        return context

    def test_camera_sight_and_robot_travel_are_independent(self):
        result = self.context().camera(1.5)
        np.testing.assert_allclose(result['forward_xy'], [0,1])
        np.testing.assert_allclose(result['movement_xy'], [1,0])
        self.assertAlmostEqual(result['hfov_deg'], 90)

    def test_camera_position_interpolates_at_video_time(self):
        result = self.context().camera(.55)
        self.assertAlmostEqual(result['position'][0], .55)
        self.assertAlmostEqual(result['offset_s'], .55)

    def test_missing_inputs_do_not_claim_a_camera_direction(self):
        with tempfile.TemporaryDirectory() as root:
            context = ReplayMapContext(root, {'session_id':'missing'}, runtime=root)
            self.assertFalse(context.metadata['available'])
            self.assertIsNone(context.camera(1))
