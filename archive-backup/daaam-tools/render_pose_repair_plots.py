"""Render saved pose comparisons in Chinese; does not rerun or change measurements."""
from pathlib import Path
import json,numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
B=Path('/home/jialianzheng');R=B/'daaam-runtime/pose-repair-20261111'
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');plt.rcParams['font.family']=font.get_name();plt.rcParams['axes.unicode_minus']=False
for sid,j in json.loads((R/'repair-plan.json').read_text()).items():
 t=Path(j['trial']);r=json.loads((t/'repair-report.json').read_text());old=B/'daaam-runtime/all-sessions-20261106'/sid/'droid-dataset';P=np.loadtxt(old/'pose/poses.txt').reshape(-1,4,4);Q=np.loadtxt(Path(j['dataset'])/'pose/poses.txt').reshape(-1,4,4);ts=np.array(json.loads((old/'timestamps.json').read_text()))
 for n,w in enumerate(r['windows']):
  lo,hi=w['lo'],w['hi'];sl=slice(max(0,lo-5),min(len(ts),hi+6));base=P[lo,:2,3];fig,ax=plt.subplots(1,2,figsize=(12,4.6))
  for label,A,color in [('修复前',P,'#bc6456'),('根据RGB-D重新估计',Q,'#16897c')]:
   ax[0].plot(A[sl,0,3]-base[0],A[sl,1,3]-base[1],'.-',markersize=2,label=label,color=color);ax[1].plot(ts[sl]-ts[lo],A[sl,2,3],label=label,color=color)
  ax[0].set(xlabel='相对窗口起点的地图X（米）',ylabel='相对窗口起点的地图Y（米）',title='俯视轨迹：排查突然跳跃');ax[0].axis('equal');ax[1].set(xlabel='相对窗口起点的时间（秒）',ylabel='地图Z坐标（米，非测量海拔）',title='高度对照：没有强行压到平面')
  for a in ax:a.grid(alpha=.2);a.legend(fontsize=9)
  fig.suptitle(sid+f' · 输入第{lo}～{hi}帧（0起始）');fig.tight_layout();fig.savefig(t/f'window-{n+1}-comparison.png',dpi=130);plt.close(fig)
print('Saved Chinese plots from unchanged pose files')
