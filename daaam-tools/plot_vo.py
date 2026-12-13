"""Plot an estimated trajectory and tracking diagnostics without a display."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('output', type=Path)
args = parser.parse_args()
poses = np.loadtxt(args.output/'trajectory.tum', ndmin=2)
tracking = np.genfromtxt(args.output/'tracking.csv', names=True, delimiter=',')
fig = plt.figure(figsize=(12, 5))
ax = fig.add_subplot(121, projection='3d')
xyz = poses[:, 1:4]
ax.plot(*xyz.T, linewidth=1.5)
ax.scatter(*xyz[0], color='green', label='Start')
ax.scatter(*xyz[-1], color='red', label='End')
ax.set(xlabel='World x (m)', ylabel='World y (m)', zlabel='World z (m)',
       title='Estimated camera trajectory (no ground truth)')
ax.legend()
ax2 = fig.add_subplot(222)
t = poses[:, 0]-poses[0, 0]
ax2.plot(t, tracking['inlier_ratio'])
ax2.set(ylabel='PnP inlier ratio', ylim=(0, 1.05), title='Tracking diagnostics')
ax3 = fig.add_subplot(224)
ax3.plot(t, tracking['median_reprojection_px'])
ax3.set(xlabel='Recording time (s)', ylabel='Median residual (px)')
fig.tight_layout()
fig.savefig(args.output/'trajectory.png', dpi=160)
print(args.output/'trajectory.png')
