import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
from blend_local_repairs import blend

class Blend(unittest.TestCase):
 def test_timestamp_taper_keeps_distinct_endpoints_and_interior_motion(self):
  t=np.linspace(0,30,301);P=np.repeat(np.eye(4)[None],len(t),axis=0);P[:,0,3]=t;trial=P.copy();trial[:,1,3]=1;trial[:,:3,:3]=Rotation.from_euler('z',10,degrees=True).as_matrix();Q=blend(P,trial,t,8.)
  np.testing.assert_allclose(Q[[0,-1]],P[[0,-1]],atol=1e-12)
  np.testing.assert_allclose(Q[150],trial[150],atol=1e-12)
  self.assertGreater(Q[-1,0,3],Q[0,0,3]);self.assertLess(np.max(np.linalg.norm(np.diff(Q[:,:3,3],axis=0),axis=1)/np.diff(t)),1.1)
if __name__=='__main__':unittest.main()
