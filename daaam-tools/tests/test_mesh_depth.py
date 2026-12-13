"""Guard optical-depth interpretation for oblique rays and missing geometry."""
import sys,unittest
sys.path.append('/home/jialianzheng/daaam-runtime/geometry-audit-deps')
import numpy as np
import open3d as o3d

class MeshDepth(unittest.TestCase):
 def test_optical_depth_is_not_euclidean_range(self):
  mesh=o3d.geometry.TriangleMesh()
  mesh.vertices=o3d.utility.Vector3dVector([[-3,-3,2],[3,-3,2],[3,3,2],[-3,3,2]])
  mesh.triangles=o3d.utility.Vector3iVector([[0,1,2],[0,2,3]])
  scene=o3d.t.geometry.RaycastingScene()
  scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
  rays=np.array([[0,0,0,0,0,1],[0,0,0,1,0,1],[0,0,0,3,0,1]],np.float32)
  t=scene.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
  np.testing.assert_allclose(t[:2],[2,2],atol=1e-5)
  self.assertTrue(np.isinf(t[2]))

if __name__=='__main__':unittest.main()
