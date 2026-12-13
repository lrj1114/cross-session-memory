"""Known-transform recovery with non-coincident cross-session camera matches."""
import unittest,tempfile,json,subprocess,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
class JointRegistration(unittest.TestCase):
 def test_recovers_metric_frame_without_endpoint_constraint(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);N=361;theta=np.linspace(0,5.4,N);world=np.repeat(np.eye(4)[None],N,axis=0);world[:,:3,3]=np.c_[80*np.cos(theta),50*np.sin(theta),.4*np.sin(theta*3)];sessions={}
   for k,sid in enumerate(['ref','session_a','session_b']):
    src=root/sid;(src/'pose').mkdir(parents=True);A=np.eye(4);A[:3,:3]=Rotation.from_euler('zyx',[k*.7,k*.02,0]).as_matrix();A[:3,3]=[k*12,-k*8,k*2];local=np.linalg.inv(A)@world;np.savetxt(src/'pose/poses.txt',local.reshape(-1,16));(src/'timestamps.json').write_text(json.dumps((np.arange(N)*.1).tolist()));sessions[sid]={'dataset':str(src)}
    if k:
     anchors=[]
     for j in range(0,N-2,10):
      i=j+2;anchors.append({'target_frame':j,'reference_frame':i,'T_b_a':(np.linalg.inv(world[j])@world[i]).tolist(),'inliers':100})
     (root/(sid+'.json')).write_text(json.dumps({'anchors':anchors}))
   (root/'input-manifest.json').write_text(json.dumps({'reference':'ref','sessions':sessions}));script=Path(__file__).resolve().parents[1]/'optimize_joint_sessions.py';r=subprocess.run([sys.executable,str(script),'--root',str(root)],capture_output=True,text=True);self.assertEqual(r.returncode,0,r.stderr)
   result=json.loads((root/'joint/validation.json').read_text());self.assertTrue(all(s['passed'] for s in result['sessions']))
   for sid in sessions:
    poses=np.loadtxt(root/'joint'/f'{sid}-poses.txt').reshape(-1,4,4);np.testing.assert_allclose(poses,world,atol=1e-5)
if __name__=='__main__':unittest.main()
