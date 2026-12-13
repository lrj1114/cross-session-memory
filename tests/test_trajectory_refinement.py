import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from park_memory.trajectory_refinement import refine_trajectory

class TrajectoryRefinementTests(unittest.TestCase):
    def test_metric_motion_graph_rejects_bad_anchors_without_teleportation(self):
        times=np.arange(400)*.1;world=np.tile(np.eye(4),(400,1,1))
        world[:,:3,3]=np.c_[.3*times,np.sin(times/8),np.zeros(400)]
        local=world.copy();local[:,0,3]+=.001*times**2
        local[:,:3,:3]=Rotation.from_rotvec(np.c_[np.zeros((400,2)),.001*times]).as_matrix()
        anchors=[]
        for i in range(0,400,10):
            p=world[i].copy()
            if i in [100,110]:p[:3,3]+=[0,12,0]
            anchors.append((i,p))
        original=local.copy()
        poses,valid,report,diagnostics=refine_trajectory(local,times,np.ones(400,bool),anchors,max_nfev=45)
        np.testing.assert_array_equal(local,original)
        self.assertEqual(int(valid.sum()),400)
        self.assertGreaterEqual(report['rejected_anchors'],2)
        self.assertGreater(report['heldout_anchors'],0)
        self.assertLess(np.median(np.linalg.norm(poses[:,:3,3]-world[:,:3,3],axis=1)),.3)
        self.assertLess(report['speed_m_s_p50_p90_p99_max'][-1],1.)
        self.assertTrue(report['future_frames_used']);self.assertFalse(report['scale_optimized'])
        self.assertTrue(all(next(d for d in diagnostics if d['frame_id']==i)['rejected'] for i in [100,110]))
    def test_insufficient_geometry_is_not_invented(self):
        poses=np.tile(np.eye(4),(20,1,1))
        with self.assertRaises(ValueError):refine_trajectory(poses,np.arange(20),np.ones(20,bool),[(0,np.eye(4))])

if __name__=='__main__':unittest.main()
