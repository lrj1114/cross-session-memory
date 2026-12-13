import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
from measure_temporal_rotations import cycle_support

class Cycles(unittest.TestCase):
 def test_good_cycles_preserve_direction_and_reject_false_rotation(self):
  R=Rotation.from_euler('zyx',[[0,0,0],[20,3,0],[30,4,2],[40,1,3]],degrees=True).as_matrix();edges=[]
  for i in range(4):
   for j in range(i+1,4):edges.append(dict(i=i,j=j,R_b_a=(R[j].T@R[i]).tolist()))
  self.assertEqual(len(cycle_support(edges)),6)
  edges[-1]['R_b_a']=(Rotation.from_euler('x',20,degrees=True).as_matrix()@np.array(edges[-1]['R_b_a'])).tolist()
  kept=cycle_support(edges);self.assertEqual(len(kept),5);self.assertFalse(any(e['i']==2 and e['j']==3 for e in kept))
if __name__=='__main__':unittest.main()
