import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from motion_regularization import acceleration_factor,gtsam
import numpy as np

class Acceleration(unittest.TestCase):
 def test_constant_velocity_and_known_acceleration_nonuniform_times(self):
  ts=np.array([0.,.1,.3]);f=acceleration_factor([0,1,2],ts,2.)
  for accel in [0.,3.]:
   v=gtsam.Values()
   for k,t in enumerate(ts):v.insert(k,gtsam.Pose3(gtsam.Rot3.Rz(.4),np.array([t+.5*accel*t*t,0,0])))
   np.testing.assert_allclose(f.unwhitenedError(v),[accel,0,0],atol=1e-10)
   linear=f.linearize(v);A,_=linear.jacobian();eps=1e-6
   for k in range(3):
    for c in range(6):
     w=gtsam.Values(v);d=np.zeros(6);d[c]=eps;w.update(k,v.atPose3(k).retract(d));num=(f.whitenedError(w)-f.whitenedError(v))/eps
     np.testing.assert_allclose(A[:,k*6+c],num,atol=1e-6)
if __name__=='__main__':unittest.main()
