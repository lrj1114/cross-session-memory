"""Native Khronos/Hydra short-segment geometry experiment, isolated from production.

No semantics inference, synthetic geometry, endpoint prior, or source-file mutation.
"""
import argparse,json,time
from pathlib import Path
import hydra_python as h
import cv2,numpy as np,yaml
from scipy.spatial.transform import Rotation

p=argparse.ArgumentParser();p.add_argument('--session',default='20260914_111154');p.add_argument('--output',type=Path,required=True);p.add_argument('--voxel',type=float,default=.2);p.add_argument('--truncation',type=float,default=.6);p.add_argument('--start',type=int,default=0);p.add_argument('--frames',type=int,default=240);p.add_argument('--poses',type=Path);p.add_argument('--include-all',action='store_true');p.add_argument('--dataset',type=Path);a=p.parse_args()
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');D=a.dataset or R/'datasets'/a.session;a.output.mkdir(parents=True,exist_ok=False)
cfg=yaml.safe_load((R/'hydra-grounded.yaml').read_text())
cfg.update(total_semantic_labels=1,object_labels=[],dynamic_labels=[],invalid_labels=[],label_names=[{'label':0,'name':'background'}],log_path=str(a.output/'native'),default_num_threads=8,default_verbosity=0)
cfg['active_window']['volumetric_map'].update(voxel_size=a.voxel,truncation_distance=a.truncation)
cfg['frontend']['type']='GraphBuilder';cfg['backend']['type']='BackendModule'
cfg['frontend']['sinks']=[];cfg['backend']['sinks']=[]
cfg['backend']['update_functors'].pop('zmq_labels',None)
for k in ['labelspace','label_space']:cfg.pop(k,None)
(a.output/'config.yaml').write_text(yaml.safe_dump(cfg))
plugins=h.ExternalPluginConfig();plugins.paths=['/home/jialianzheng/daaam-ws/install/lib/libkhronos.so'];h.init_plugins(plugins)
camera=json.loads((D/'camera_info.json').read_text());K=np.array(camera['intrinsics']);scale=min(1,640/camera['width']);w=round(camera['width']*scale);ht=round(camera['height']*scale);K[0,:]*=scale;K[1,:]*=scale;K[0,2]+=(scale-1)*.5;K[1,2]+=(scale-1)*.5
sensor=h.make_camera(fx=K[0,0],fy=K[1,1],cx=K[0,2],cy=K[1,2],width=w,height=ht,min_range=.25,max_range=8.)
native=h.HydraPipeline.from_config(yaml.safe_dump(cfg),sensor,config_verbosity=0,use_step_mode=True,zmq_url='')
native.enable_parallel(2)
poses=np.loadtxt(a.poses or D/'pose/poses.txt').reshape(-1,4,4);ts=json.loads((D/'timestamps.json').read_text());indices=list(range(a.start,min(a.start+a.frames,len(poses))))
# Hold out whole two-second blocks rather than interleaved frames for evaluation.
train=indices if a.include_all else [i for i in indices if ((i-a.start)//20)%4!=3];held=[i for i in indices if i not in train];start=time.monotonic();ok=[]
for i in train:
 rgb=cv2.cvtColor(cv2.imread(str(D/'rgb'/f'{i:06d}.png')),cv2.COLOR_BGR2RGB);depth=np.load(D/'depth'/f'{i:06d}.npy')
 if scale!=1:rgb=cv2.resize(rgb,(w,ht),interpolation=cv2.INTER_AREA);depth=cv2.resize(depth,(w,ht),interpolation=cv2.INTER_NEAREST)
 depth=np.where(np.isfinite(depth)&(depth>=.25)&(depth<=8),depth,0);q=Rotation.from_matrix(poses[i,:3,:3]).as_quat();success=native.step(int(ts[i]*1e9),poses[i,:3,3],q[[3,0,1,2]],np.rint(depth*1000).astype(np.uint16),np.zeros(depth.shape,np.int32),rgb);ok.append(bool(success))
 if len(ok)%30==0:
  print('Fused',len(ok),'/',len(train),flush=True)
  (a.output/'status.json').write_text(json.dumps(dict(completed=False,session=a.session,integrated=int(native.processed_input_frames),expected=len(train),elapsed_s=time.monotonic()-start)))
native.finish_parallel();integrated=int(native.processed_input_frames);native.save(a.output/'native')
assert integrated==len(train),f'Incomplete integration {integrated}/{len(train)}'
report=dict(dataset=str(D),session=a.session,voxel_m=a.voxel,truncation_m=a.truncation,train_indices=train,heldout_indices=held,successful_steps=sum(ok),native_integrated_frames=integrated,expected_steps=len(train),elapsed_s=time.monotonic()-start,image_size=[w,ht],K=K.tolist(),pose_path=str(a.poses or D/'pose/poses.txt'),geometry_only=True,production_changed=False)
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if not k.endswith('indices')},indent=2),flush=True)
(a.output/'status.json').write_text(json.dumps(dict(completed=True,session=a.session,integrated=integrated,expected=len(train),elapsed_s=time.monotonic()-start)))
