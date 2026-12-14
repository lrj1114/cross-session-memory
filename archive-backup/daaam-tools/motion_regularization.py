"""World-translation acceleration prior with actual, nonuniform timestamps."""
import sys
sys.path.append('/home/jialianzheng/daaam-runtime/env/lib/python3.12/site-packages')
import gtsam
import numpy as np

def acceleration_factor(keys,timestamps,sigma_m_s2):
 dt1,dt2=np.diff(timestamps);assert min(dt1,dt2)>0 and sigma_m_s2>0
 scale=2/(dt1+dt2);weights=np.array([1/dt1,-1/dt1-1/dt2,1/dt2])*scale
 def error(this,values,jacobians):
  poses=[values.atPose3(int(k)) for k in keys]
  if jacobians is not None:
   for n,(pose,w) in enumerate(zip(poses,weights)):
    J=np.zeros((3,6),order='F');J[:,3:]=w*pose.rotation().matrix();jacobians[n]=J
  return sum(w*p.translation() for w,p in zip(weights,poses))
 return gtsam.CustomFactor(gtsam.noiseModel.Isotropic.Sigma(3,sigma_m_s2),list(map(int,keys)),error)
