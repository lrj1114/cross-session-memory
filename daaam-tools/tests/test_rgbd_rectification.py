import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyrealsense2 as rs
from rgbd_rectification import rectification,rectify
from find_rgbd_loops import make_intr

class Rectification(unittest.TestCase):
 def camera(self):
  return dict(width=64,height=48,intrinsics=[[50,0,31.5],[0,50,23.5],[0,0,1]],distortion=[0]*5,distortion_model='none')
 def test_pinhole_identity_and_invalid_depth(self):
  c=self.camera();m=rectification(c,64);rgb=np.arange(64*48*3,dtype=np.uint8).reshape(48,64,3);depth=np.ones((48,64),np.float32);depth[0,0]=np.nan
  color,z=rectify(rgb,depth,m);np.testing.assert_array_equal(color,rgb);self.assertEqual(z[0,0],0);np.testing.assert_allclose(z[1:],1)
 def test_inverse_brown_matches_sdk_rays(self):
  c=self.camera();c['distortion_model']='inverse_brown_conrady';c['distortion']=[.12,-.04,.001,-.002,0]
  K,mx,my,valid=rectification(c,32);intr=make_intr(c)
  for y,x in zip(*np.where(valid)):
   ray=np.array(rs.rs2_deproject_pixel_to_point(intr,[float(mx[y,x]),float(my[y,x])],1.))
   uv=ray[:2]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
   self.assertLess(np.linalg.norm(uv-[x,y]),.801)

if __name__=='__main__':unittest.main()
