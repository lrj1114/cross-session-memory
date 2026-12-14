import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from fit_consensus_route import robust_center,fit

class Consensus(unittest.TestCase):
 def test_minority_outlier_and_open_route(self):
  c=robust_center([[0,-.1,0],[0,0,0],[0,.1,0],[0,4,0]])
  self.assertLess(abs(c[1]),.12)
  p=np.c_[np.arange(21.),np.zeros((21,2))]
  out=fit({str(i):p+[0,d,0] for i,d in enumerate([-.2,0,.2,3])})
  pts=out['points'];self.assertGreater(np.linalg.norm(np.array(pts[0]['position'])-pts[-1]['position']),19)
  self.assertTrue(all(x['support']==4 for x in pts))
  self.assertLess(abs(pts[10]['position'][1]),.3)
if __name__=='__main__':unittest.main()
