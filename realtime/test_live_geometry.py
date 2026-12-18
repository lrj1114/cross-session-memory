import unittest
from argparse import Namespace
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from live_geometry import LiveGeometry, shape_ok
from run_realtime import plan_frames

K = np.diag([500.,500.,1.])


def track(tid, x, box):
    return SimpleNamespace(cls="traffic_cone",track_id=tid, center=[x,0,-1],
                   observations=[dict(box=box,frame_idx=i,depth_m=5.,quality=.7,truncated=False) for i in range(5)])


class TestLiveGeometry(unittest.TestCase):
    def test_full_by_default(self):
        args=Namespace(start=0, limit=None,auto_trim_indoor=False,keep_indoor=False,outdoor_range=None)
        with patch("indoor_trim.detect_outdoor_range") as detect:
            config,complete=plan_frames(args,list(range(5989)))
            self.assertEqual((config["start_frame"],config["end_frame_exclusive"]),(0,5989))
            self.assertTrue(complete)
            detect.assert_not_called()

    def test_wide_crop_not_used_as_individual(self):
        guard=LiveGeometry(K)
        good=track(1,0,[40,30,71,90])
        row=dict(good.observations[-1],frame_idx=5,quality=1.,box=[4,30,380,100])
        good.observations.append(row)
        good.best_frame=5
        guard.rank(good)
        self.assertEqual(good.best_box,[40,30,71,90])
        self.assertTrue(guard.accept(good))
        self.assertFalse(shape_ok("traffic_cone",row,K))
        self.assertFalse(shape_ok("lamp_post",row,K))
        self.assertTrue(shape_ok("lamp_post",dict(row,box=[2,5,23,201]),K))

    def test_collision_needs_same_view_evidence(self):
        guard=LiveGeometry(K)
        guard.record(track(1,0,[40,30,71,90]))
        self.assertFalse(guard.accept(track(2,.15,[40,30,71,90])))
        self.assertTrue(guard.accept(track(3,.2,[94,30,131,90])))
        self.assertTrue(guard.accept(track(4,1.2,[144,30,171,90])))
