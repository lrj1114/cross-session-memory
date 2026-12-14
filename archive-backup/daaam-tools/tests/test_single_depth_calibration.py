import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,cv2
from find_rgbd_loops import make_intr,verify_single_depth

class Calibration(unittest.TestCase):
 def test_different_camera_intrinsics_and_reverse(self):
  def camera(f):return make_intr(dict(width=800,height=600,intrinsics=[[f,0,400],[0,f,300],[0,0,1]],distortion=[0]*5,distortion_model='none'))
  a,b=camera(450),camera(620);rng=np.random.default_rng(4);xyz=rng.uniform([-1.2,-.9,3],[1.2,.9,5],size=(150,3));R=cv2.Rodrigues(np.array([.01,-.03,.02]))[0];t=np.array([.17,-.04,.08]);target=xyz@R.T+t
  def project(p,f):return p[:,:2]/p[:,2:]*f+[400,300]
  u,v=project(xyz,450),project(target,620)
  def depth(p,pixels):
   d=np.zeros((600,800),np.float32)
   for q,(x,y) in zip(p,np.rint(pixels).astype(int)):d[y-1:y+2,x-1:x+2]=q[2]
   return d
  da,db=depth(xyz,u),depth(target,v);cv2.setRNGSeed(4)
  e=verify_single_depth(u,v,da,db,a,intr_b=b);self.assertIsNotNone(e)
  T=np.array(e['T_b_a']);np.testing.assert_allclose(T[:3,3],t,atol=.005)
  reverse=verify_single_depth(v,u,db,da,b,intr_b=a);self.assertIsNotNone(reverse)
  np.testing.assert_allclose(np.array(reverse['T_b_a'])@T,np.eye(4),atol=.005)

if __name__=='__main__':unittest.main()
