"""Camera view cones must come from a current pose, never old replay poses."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from park_memory.raw_map_context import camera_context, RawMapContext, supported_voxels

class RawMapContextTests(unittest.TestCase):
    def test_isolated_noise_removed_without_filling_unobserved_gap(self):
        line = np.array([[i*.1,0,0] for i in range(10)])
        points = np.vstack((line, line+[4,0,0], [[50,50,50]], [[np.nan,0,0]]))
        colors = np.tile([220,30,20],(len(points),1))
        kept,rgb = supported_voxels(points,colors)
        self.assertTrue(np.isfinite(kept).all())
        self.assertTrue(np.all(kept[:,0]<6))
        self.assertGreater(len(kept),10)
        self.assertFalse(np.any((kept[:,0]>1)&(kept[:,0]<4)))

    def test_current_camera_rotation_and_horizontal_fov(self):
        pose=np.eye(4);pose[:3,2]=[.6,.8,0]
        k=np.array([[320,0,320],[0,320,180],[0,0,1.]])
        camera=camera_context({'pose':{'world_T_camera':pose.tolist()}},k,640,[0,1])
        np.testing.assert_allclose(camera['forward'],[.6,.8])
        self.assertAlmostEqual(camera['hfov_deg'],90)
        self.assertEqual(camera['source'],'current_raw_rgbd_pose')
        self.assertIsNone(camera_context({'pose':{'world_T_camera':None}},k,640,[0,1]))
        self.assertIsNone(camera_context({},k,640,[0,1]))

    def test_reference_preview_needs_only_first_session(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary);root=folder/'reference'
            for sub in ['pose','rgb','depth']:(root/sub).mkdir(parents=True)
            np.savetxt(root/'pose/poses.txt',np.eye(4))
            np.save(root/'depth/000000.npy',np.ones((20,30),np.float32))
            Image.new('RGB',(30,20),(220,30,20)).save(root/'rgb/000000.png')
            (root/'camera_info.json').write_text(json.dumps({'intrinsics':[[20,0,15],[0,20,10],[0,0,1]]}))
            (folder/'raw-stream').mkdir()
            (folder/'raw-stream/config.json').write_text(json.dumps(dict(reference_dataset=str(root),reference_session='first',coordinate_frame='native:first',map_axes=[0,1],query_dataset='/must-not-read')))
            context=RawMapContext(folder);data=context.metadata()
            self.assertEqual(data['source_scope'],'historical_first_session_only')
            self.assertEqual(data['coordinate_frame'],'native:first')
            self.assertTrue(context.image.exists())
            self.assertEqual(context.metadata(),data)
