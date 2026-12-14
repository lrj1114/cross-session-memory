"""Plot old/corrected trajectories without overlaying an obsolete mesh."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('/home/jialianzheng/daaam-runtime')
job=root/'trajectory-fix-20261030'
state=json.loads((job/'status.json').read_text())
corrected=Path(state['candidate_trajectory'])
raw=np.loadtxt(root/'full-recording-20261029/vo/pose/poses.txt').reshape(-1,4,4)
new=np.loadtxt(corrected/'pose/poses.txt').reshape(-1,4,4)
world=np.array([[0,0,1],[-1,0,0],[0,-1,0]])
a=raw[:,:3,3]@world.T;b=new[:,:3,3]@world.T
times=np.array(json.loads((corrected/'timestamps.json').read_text()))
times-=times[0]
fig=plt.figure(figsize=(13,9))
ax=fig.add_subplot(221)
ax.plot(a[:,0],a[:,1],c='tomato',label='Original VO: 37.03 m return gap')
ax.plot(b[:,0],b[:,1],c='royalblue',label=f'Corrected: {np.linalg.norm(b[-1]-b[0]):.2f} m return gap')
ax.scatter(*b[0,:2],c='green',s=45,label='Start',zorder=5)
ax.scatter(*b[-1,:2],c='blue',s=35,label='Corrected end',zorder=5)
ax.set(xlabel='Nominal world x (m)',ylabel='Nominal world y (m)',title='Top-down trajectory comparison')
ax.axis('equal');ax.grid(alpha=.3);ax.legend(fontsize=8)
ax=fig.add_subplot(222,projection='3d')
ax.plot(*a.T,c='tomato',alpha=.5);ax.plot(*b.T,c='royalblue')
ax.set(xlabel='x (m)',ylabel='y (m)',zlabel='nominal z (m)',title='3-D paths; no IMU gravity alignment')
ax.set_box_aspect(np.maximum(np.ptp(np.vstack([a,b]),axis=0),1))
ax=fig.add_subplot(223)
ax.plot(times,a[:,2],c='tomato',label='Original')
ax.plot(times,b[:,2],c='royalblue',label='Corrected')
ax.set(xlabel='Recording time (s)',ylabel='Nominal z (m)',title='Axis convention only: not true elevation')
ax.grid(alpha=.3);ax.legend()
ax=fig.add_subplot(224)
ax.plot(b[:,0],b[:,1],c='royalblue')
ax.scatter(*b[0,:2],c='green',s=60,label='Start')
ax.scatter(*b[-1,:2],c='blue',s=40,label='End')
ax.plot([b[0,0],b[-1,0]],[b[0,1],b[-1,1]],'k--',lw=1,label='Remaining return gap')
ax.set_xlim(-4,4);ax.set_ylim(-4,4);ax.set_aspect('equal');ax.grid(alpha=.3);ax.legend(fontsize=8)
ax.set(title='Start/end detail; endpoints were not forced equal',xlabel='x (m)',ylabel='y (m)')
fig.suptitle('Offline multi-view return constraints + pose graph optimization\nTrajectory comparison only; corrected map is rebuilt separately')
fig.tight_layout();fig.savefig(job/'trajectory-comparison.png',dpi=170)
print(job/'trajectory-comparison.png')
