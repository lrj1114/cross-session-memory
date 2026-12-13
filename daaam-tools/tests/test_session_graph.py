"""Check bridge-only connectivity, SE(3) direction, and holdout isolation."""
import unittest,tempfile,json,subprocess,sys,importlib.util
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
SCRIPT=Path(__file__).resolve().parents[1]/'optimize_session_graph.py'
spec=importlib.util.spec_from_file_location('session_graph',SCRIPT);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
class SessionGraph(unittest.TestCase):
 def test_measured_interior_replaces_visual_deformation_without_bridging_gaps(self):
  P=np.repeat(np.eye(4)[None],5,axis=0);P[:,0,3]=np.arange(5);bad=P.copy();bad[1,1,3]=3;bad[3,1,3]=4
  A=np.eye(4);A[:3,:3]=Rotation.from_euler('z',.4).as_matrix();A[:3,3]=[6,-3,2]
  nodes=[0,2,4];Q=A@P[nodes];valid=np.ones(5,bool)
  got=module.interpolate_geometry(bad,np.arange(5.),nodes,Q,(P,valid))
  np.testing.assert_allclose(got,A@P,atol=1e-9)
  valid[3]=False
  got=module.interpolate_geometry(bad,np.arange(5.),nodes,Q,(P,valid))
  np.testing.assert_allclose(got[:3],(A@P)[:3],atol=1e-9)
  np.testing.assert_allclose(got[3],(A@bad)[3],atol=1e-9)
  np.testing.assert_allclose(got[nodes],Q,atol=1e-9)
 def test_holdout_blocks_alternative_edges_at_either_endpoint(self):
  P=np.repeat(np.eye(4)[None],2,axis=0);P[1,:3,3]=[30,0,0];poses={'a':P,'b':P,'c':P}
  held={'b':np.array([[0,0,0]])}
  self.assertTrue(module.blocked_edge({'a':'a','b':'b','i':1,'j':0},held,poses))
  self.assertTrue(module.blocked_edge({'a':'b','b':'c','i':0,'j':1},held,poses))
  self.assertFalse(module.blocked_edge({'a':'b','b':'c','i':1,'j':0},held,poses))
  self.assertEqual(set(module.reachable_transforms('a',[],poses)),{'a'})
 def test_bridge_only_session_recovers_frame(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);N=361;t=np.linspace(0,5.4,N);world=np.repeat(np.eye(4)[None],N,axis=0);world[:,:3,3]=np.c_[80*np.cos(t),50*np.sin(t),.4*np.sin(3*t)];sessions={}
   for k,s in enumerate(['ref','a','b']):
    d=root/s;(d/'pose').mkdir(parents=True);A=np.eye(4);A[:3,:3]=Rotation.from_euler('zyx',[k*.6,k*.02,0]).as_matrix();A[:3,3]=[k*12,-k*8,k*2]
    np.savetxt(d/'pose/poses.txt',(np.linalg.inv(A)@world).reshape(-1,16));(d/'timestamps.json').write_text(json.dumps((np.arange(N)*.1).tolist()));sessions[s]={'dataset':str(d)}
   anchors=[{'reference_frame':j+2,'target_frame':j,'T_b_a':(np.linalg.inv(world[j])@world[j+2]).tolist(),'inliers':100} for j in range(0,N-2,10)]
   (root/'a.json').write_text(json.dumps({'session_id':'a','anchors':anchors}));(root/'b.json').write_text(json.dumps({'session_id':'b','anchors':[]}))
   (root/'input-manifest.json').write_text(json.dumps({'reference':'ref','sessions':sessions}));bridge=root/'bridges'/'a';bridge.mkdir(parents=True)
   (bridge/'input-manifest.json').write_text(json.dumps({'reference':'a'}));(bridge/'b-temporal-support.json').write_text(json.dumps({'session_id':'b','anchors':anchors}))
   local=root/'local-motion';local.mkdir();(local/'b.json').write_text(json.dumps({'session_id':'b','anchors':[{'reference_frame':0,'target_frame':10,'T_b_a':(np.linalg.inv(world[10])@world[0]).tolist(),'inliers':100,'bidirectional_verified':True,'median_3d_error_m':.01}]}))
   intra=root/'intra';intra.mkdir();(intra/'a-temporal-support.json').write_text(json.dumps({'session_id':'a','anchors':[{'reference_frame':0,'target_frame':300,'T_b_a':(np.linalg.inv(world[300])@world[0]).tolist(),'inliers':100}]}))
   p=subprocess.run([sys.executable,str(SCRIPT),'--root',str(root)],capture_output=True,text=True);self.assertEqual(p.returncode,0,p.stderr)
   result=json.loads((root/'joint/validation.json').read_text());self.assertEqual(result['session_pairs'],2);self.assertEqual(result['intra_loop_edges'],1);self.assertEqual(result['measured_local_edges'],1);self.assertTrue(all(s['passed'] for s in result['sessions']),result)
   for s in sessions:np.testing.assert_allclose(np.loadtxt(root/'joint'/f'{s}-poses.txt').reshape(-1,4,4),world,atol=1e-5)
if __name__=='__main__':unittest.main()
