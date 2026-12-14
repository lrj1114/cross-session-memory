import json,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
from park_memory.trajectory import prepare_trajectories

class TrajectoryEvidenceTests(unittest.TestCase):
 def test_keeps_real_endpoint_and_source_hash(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);d=root/'data';(d/'pose').mkdir(parents=True);(d/'rgb').mkdir();poses=np.tile(np.eye(4),(45,1,1));poses[:,0,3]=np.arange(45)*.1
   np.savetxt(d/'pose/poses.txt',poses.reshape(-1,16));(d/'timestamps.json').write_text(json.dumps(list(range(45))))
   for i in range(45):Image.new('RGB',(10,10)).save(d/'rgb'/f'{i:06d}.png')
   original=(d/'pose/poses.txt').read_bytes();s={'id':'test','dataset':str(d),'mapping':'old-map'};prepare_trajectories([s],root/'out')
   self.assertAlmostEqual(s['trajectory']['endpoint_distance_m'],4.4);self.assertEqual(s['camera'][-1],[4.4,0,0]);self.assertEqual(s['trajectory']['samples'][-1]['frame'],44);self.assertEqual(original,(d/'pose/poses.txt').read_bytes())
   self.assertFalse(s['trajectory']['absolute_accuracy_verified'])
 def test_rejects_nonmonotonic_time(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'pose').mkdir();np.savetxt(root/'pose/poses.txt',np.tile(np.eye(4),(3,1,1)).reshape(-1,16));(root/'timestamps.json').write_text('[0,1,1]')
   with self.assertRaises(ValueError):prepare_trajectories([{'id':'bad','dataset':str(root),'mapping':'old'}],root/'out')
