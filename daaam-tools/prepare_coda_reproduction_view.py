"""Prepare auditable CODa view from existing inputs; no network, VO or floor flattening."""
from pathlib import Path
import argparse,ast,json,yaml,cv2,numpy as np
from concurrent.futures import ThreadPoolExecutor
from typing import Tuple
R=Path('/home/jialianzheng/daaam-runtime/reproduction-20261104')
ORIGINAL=Path('/home/jialianzheng/daaam-runtime/navqa-table1-20261103')
p=argparse.ArgumentParser();p.add_argument('--frames',type=int,default=300);args=p.parse_args()
src=ORIGINAL/'data/CODa';out=R/'data/CODa-seq0';calib=out/'calibrations/0';calib.mkdir(parents=True,exist_ok=True)
# Reuse official crop implementation without importing the ROS node package.
module=ast.parse((R/'sources/DAAAM-ROS/src/daaam_ros/nodes/dataloader/image_utils.py').read_text())
node=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='crop_and_resize')
ns=dict(cv2=cv2,np=np,Tuple=Tuple);exec(compile(ast.Module(body=[node],type_ignores=[]),'<official crop_and_resize>','exec'),ns);crop=ns['crop_and_resize']
intr=yaml.safe_load((src/'calibrations/0/calib_cam0_intrinsics.yaml').read_text());P=np.array(intr['projection_matrix']['data']).reshape(3,4);K=P[:,:3].copy()
probe=cv2.imread(str(src/'2d_rect/cam0/0/2d_rect_cam0_0_0.png'));_,rect=crop(probe,640,480);x,y,w,h=rect
K[0,2]-=x;K[1,2]-=y;K[0,:]*=640/w;K[1,:]*=480/h
new=dict(intr);new.update(image_width=640,image_height=480,camera_matrix=dict(rows=3,cols=3,data=K.ravel().tolist()),distortion_coefficients=dict(rows=1,cols=5,data=[0.0]*5))
(calib/'calib_cam0_undist_intrinsics.yaml').write_text(yaml.safe_dump(new))
ext=yaml.safe_load((src/'calibrations/0/calib_os1_to_cam0.yaml').read_text());E=np.array(ext['extrinsic_matrix']['data']).reshape(4,4);rectrot=np.eye(4);rectrot[:3,:3]=np.array(intr['rectification_matrix']['data']).reshape(3,3);E=rectrot@E
ext['extrinsic_matrix']['data']=E.ravel().tolist();(calib/'calib_os1_to_cam0_undist.yaml').write_text(yaml.safe_dump(ext))
for d in ['2d_rect/cam0/0','3d_raw_estimated/cam0/0','timestamps','poses/dense_global']:(out/d).mkdir(parents=True,exist_ok=True)
timestamps=(src/'timestamps/0.txt').read_text().splitlines();poses=(src/'poses/dense_global/0.txt').read_text().splitlines()
(out/'timestamps/0.txt').write_text('\n'.join(timestamps[:args.frames])+'\n')
# Keep all authoritative dense poses to preserve nearest timestamp composition.
(out/'poses/dense_global/0.txt').write_text('\n'.join(poses)+'\n')
def process(i):
 rgb=cv2.imread(str(src/f'2d_rect/cam0/0/2d_rect_cam0_0_{i}.png'))
 depth=cv2.imread(str(ORIGINAL/f'depth-seq0/depth-{i}-mm.png'),cv2.IMREAD_UNCHANGED)
 if rgb is None or depth is None:raise FileNotFoundError(i)
 depth=cv2.resize(depth,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_LINEAR)
 rgb,a=crop(rgb,640,480);depth,b=crop(depth,640,480)
 assert a==b
 cv2.imwrite(str(out/f'2d_rect/cam0/0/2d_rect_cam0_0_{i}.png'),rgb)
 cv2.imwrite(str(out/f'3d_raw_estimated/cam0/0/depth_cam0_0_{i}.png'),depth)
 return i
with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(process,range(args.frames)))
manifest=dict(frames=args.frames,source=str(src),derived_depth=str(ORIGINAL/'depth-seq0'),size=[480,640],crop=rect,intrinsics=K.tolist(),original_pose_source=str(src/'poses/dense_global/0.txt'),camera_frame='rectification_matrix @ original T_cam_os1; projection intrinsics crop-resized',limitations=['Depth was computed at half resolution with official ViT-small, not paper-matched depth','Depth calibration / metric accuracy not ground-truth validated','No local trajectory estimation or flattening is applied','Bilinear depth upsample/crop follows official RGB-D resize interpolation but does not restore missing detail'])
(out/'preparation.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
