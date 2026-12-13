"""Regression: two dates need separate camera intrinsics in dual-depth verification."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from find_rgbd_loops import make_intr,verify
class CameraCalibrationTest(unittest.TestCase):
 def test_distinct_intrinsics_recover_metric_translation(self):
  ca={'width':640,'height':360,'intrinsics':[[320,0,320],[0,320,180],[0,0,1]],'distortion':[0]*5,'distortion_model':'none'}
  cb=dict(ca,intrinsics=[[440,0,315],[0,410,175],[0,0,1]])
  x=np.array([[u,v] for u in np.linspace(180,430,12) for v in np.linspace(100,250,9)])
  y=np.column_stack([315+440*((x[:,0]-320)/320+.1),175+410*(x[:,1]-180)/320])
  depth=np.full((360,640),2.,np.float32)
  e=verify(x,y,depth,depth,make_intr(ca),intr_b=make_intr(cb))
  self.assertIsNotNone(e)
  np.testing.assert_allclose(np.array(e['T_b_a'])[:3,3],[.2,0,0],atol=1e-4)
if __name__=='__main__':unittest.main()
