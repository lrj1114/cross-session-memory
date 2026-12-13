"""Re-measure the difficult gap at source image resolution and metric depth."""
import json
from pathlib import Path
import cv2,numpy as np,torch
from park_memory.raw_comparison import RawComparison
from park_memory.online_droid_odometry import CausalDroidOdometry
v=RawComparison('artifacts/online');v.status();config=json.loads((v.raw/'config.json').read_text());root=Path(config['query_dataset']);k=np.array(json.loads((root/'camera_info.json').read_text())['intrinsics']);times=v.timestamps
cv2.setNumThreads(2);torch.set_num_threads(2)
odom=CausalDroidOdometry(image_width=640,buffer=256,max_depth_m=25.)
rows=[]
for fid in range(2520,2670):
 rgb=cv2.cvtColor(cv2.imread(str(root/'rgb'/f'{fid:06d}.png')),cv2.COLOR_BGR2RGB);depth=np.load(root/'depth'/f'{fid:06d}.npy',allow_pickle=False)
 m=odom.process(rgb,depth,k,times[fid]);rows.append(dict(frame_id=fid,odometry=m))
 if fid%10==0:print(fid,m['status'],m['reason'],flush=True)
p=Path('artifacts/online/geometry-repair-20261116/dense-motion-segment.json');p.write_text(json.dumps(dict(source_run=v.archives['new'].run_id,source_width=640,max_depth_m=25.,future_frames_used=False,frames=rows))+'\n')
print('saved',p,flush=True)
