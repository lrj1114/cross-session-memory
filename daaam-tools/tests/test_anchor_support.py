import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from anchor_support import supported_indices

class Support(unittest.TestCase):
 def test_sequence_endpoints_and_isolated_wrong_match(self):
  P=np.repeat(np.eye(4)[None],4,axis=0);P[:,0,3]=np.arange(4)*2;t=np.array([0.,8.,16.,100.])
  es=[dict(reference_frame=i,target_frame=i,T_b_a=np.eye(4).tolist()) for i in range(4)]
  old,_=supported_indices(es,P,P,t,t,False);new,_=supported_indices(es,P,P,t,t,True)
  self.assertEqual(old,[1]);self.assertEqual(new,[0,1,2])
  es[0]['T_b_a'][0][3]=4
  bad,_=supported_indices(es,P,P,t,t,True);self.assertEqual(bad,[])
 def test_repeated_reference_is_not_independent_support(self):
  P=np.repeat(np.eye(4)[None],3,axis=0);t=np.arange(3.)
  es=[dict(reference_frame=0,target_frame=i,T_b_a=np.eye(4).tolist()) for i in range(3)]
  keep,_=supported_indices(es,P,P,t,t,True);self.assertEqual(keep,[])

if __name__=='__main__':unittest.main()
