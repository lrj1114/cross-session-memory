"""Check native depth fusion before enabling DAAAM semantic model workers.

This is a geometry-only dependency check, not a complete DAAAM result.
"""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
import hydra_python as hydra

parser=argparse.ArgumentParser()
parser.add_argument('--frames',type=int,default=60)
parser.add_argument('--output',type=Path,default=Path('/home/jialianzheng/daaam-runtime/output/geometry-validation'))
args=parser.parse_args()
args.output.mkdir(parents=True,exist_ok=False)
data=Path('/home/jialianzheng/daaam-runtime/data/realsense-60s')
cfg=yaml.safe_load(Path('/home/jialianzheng/DAAAM-ROS/config/hydra_config/coda_dataset_khronos.yaml').read_text())
cfg.update(default_num_threads=8,total_semantic_labels=4,object_labels=[1,2,3],invalid_labels=[],dynamic_labels=[],
           label_names=[{'label':0,'name':'background'}],log_path=str(args.output/'hydra'))
cfg['frontend']['type']='GraphBuilder'
cfg['frontend']['traversability_places']['sinks']=[]
cfg['backend']['type']='BackendModule'
cfg['backend']['sinks']=[]
cfg['backend']['update_functors'].pop('zmq_labels',None)
(args.output/'hydra_config.yaml').write_text(yaml.safe_dump(cfg))
plugins=hydra.ExternalPluginConfig()
plugins.paths=['/home/jialianzheng/daaam-ws/install/lib/libkhronos.so']
hydra.init_plugins(plugins)  # Keep loaded until the process ends.
camera=json.loads((data/'camera_info.json').read_text())
K=np.array(camera['intrinsics'])
sensor=hydra.make_camera(fx=K[0,0],fy=K[1,1],cx=K[0,2],cy=K[1,2],
                         width=camera['width'],height=camera['height'],min_range=0.25,max_range=8)
pipeline=hydra.HydraPipeline.from_config(yaml.safe_dump(cfg),sensor,config_verbosity=0,use_step_mode=True,zmq_url='')
poses=np.loadtxt(data/'pose/poses.txt').reshape(-1,4,4)
timestamps=json.loads((data/'timestamps.json').read_text())
indices=np.linspace(0,len(poses)-1,args.frames,dtype=int)
success=0
started=time.monotonic()
for count,idx in enumerate(indices):
    rgb=cv2.cvtColor(cv2.imread(str(data/'rgb'/f'{idx:06d}.png')),cv2.COLOR_BGR2RGB)
    depth=np.load(data/'depth'/f'{idx:06d}.npy')
    mm=np.clip(depth*1000,0,65535).astype(np.uint16)
    labels=np.zeros(depth.shape,dtype=np.int32)
    q=Rotation.from_matrix(poses[idx,:3,:3]).as_quat()
    ok=pipeline.step(int(timestamps[idx]*1e9),poses[idx,:3,3],q[[3,0,1,2]],mm,labels,rgb)
    success+=bool(ok)
    if count%10==0:print(f'Fused {count+1}/{len(indices)} frames; success={success}',flush=True)
pipeline.save(args.output/'hydra')
pipeline.save_graph(str(args.output/'dsg.json'),True)
report=dict(stage='geometry-only native dependency validation; not full DAAAM',
            frames=len(indices),successful_steps=success,elapsed_s=time.monotonic()-started)
(args.output/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
