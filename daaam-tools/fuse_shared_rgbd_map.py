"""One metric TSDF for multiple dates, using frozen per-frame shared poses.

Candidate geometry only: reconstruction completion is not accuracy acceptance.
No concatenation of previously distorted meshes, floor prior or endpoint snap.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
sys.path.append('/home/jialianzheng/daaam-runtime/geometry-audit-deps')
import open3d as o3d
import numpy as np
import cv2
from ultralytics import YOLO
from rgbd_rectification import rectification,rectify

def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--poses',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--stride',type=int,default=5);p.add_argument('--voxel',type=float,default=.15);p.add_argument('--max-frames',type=int);p.add_argument('--only');a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(4)
 m=json.loads(a.manifest.read_text());detector=YOLO('/home/jialianzheng/daaam-runtime/models/yolo11n.pt')
 volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=a.voxel,sdf_trunc=a.voxel*3,color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
 start=time.monotonic();sessions=[];count=0;maps={};hashes={}
 def status(done=False):
  d=dict(completed=done,integrated_frames=count,sessions=sessions,elapsed_s=time.monotonic()-start,pose_sha256=hashes,
    stride=a.stride,voxel_m=a.voxel,truncation_m=a.voxel*3,coordinate_frame='shared:'+a.poses.name,
    method='All selected raw RGB-D frames re-integrated into ONE Open3D metric TSDF; SDK distortion rectification; movable-class boxes masked',
    accuracy_accepted=False,limits=['Diagnostic candidate, not surveyed accuracy','Sampling stride and finite depth limit leave unobserved surfaces','Movable-class masks can omit static vehicles and miss detections','Semantics and entity positions are not promoted by this reconstruction'])
  tmp=a.output/'status.tmp';tmp.write_text(json.dumps(d,indent=2));tmp.replace(a.output/'status.json')
 for sid,e in sorted(m['sessions'].items()):
  if a.only and sid!=a.only:continue
  d=Path(e['dataset']);posepath=a.poses/(sid+'-poses.txt');P=np.loadtxt(posepath).reshape(-1,4,4);hashes[sid]=hashlib.sha256(posepath.read_bytes()).hexdigest()
  camera=json.loads((d/'camera_info.json').read_text());key=json.dumps(camera,sort_keys=True)
  if key not in maps:maps[key]=rectification(camera)
  mapping=maps[key];K=mapping[0];h,w=mapping[1].shape
  intrinsic=o3d.camera.PinholeCameraIntrinsic(w,h,K[0,0],K[1,1],K[0,2],K[1,2])
  indices=list(range(0,len(P),a.stride));indices=indices[:a.max_frames] if a.max_frames else indices
  record=dict(session_id=sid,source_frames=len(P),selected_frames=len(indices),integrated=0,indices=indices);sessions.append(record)
  for i in indices:
   rgb=cv2.cvtColor(cv2.imread(str(d/'rgb'/f'{i:06d}.png')),cv2.COLOR_BGR2RGB);depth=np.load(d/'depth'/f'{i:06d}.npy').copy()
   boxes=detector.predict(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),device=0,conf=.2,verbose=False)[0].boxes
   bb=boxes.xyxy.cpu().numpy();cc=boxes.cls.cpu().numpy()
   for x1,y1,x2,y2 in bb[np.isin(cc,[0,1,2,3,5,6,7,14,15,16,17,18,19,20,21,22,23])]:
    depth[max(0,int(y1)-8):min(depth.shape[0],int(y2)+9),max(0,int(x1)-8):min(depth.shape[1],int(x2)+9)]=0
   rgb,z=rectify(rgb,depth,mapping)
   image=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(rgb),o3d.geometry.Image(z),depth_scale=1.,depth_trunc=8.,convert_rgb_to_intensity=False)
   volume.integrate(image,intrinsic,np.linalg.inv(P[i]));count+=1;record['integrated']+=1
   if count%100==0:status();print(sid,record['integrated'],len(indices),count,round(time.monotonic()-start,1),flush=True)
  status()
 mesh=volume.extract_triangle_mesh();mesh.compute_vertex_normals()
 assert len(mesh.triangles)>0
 o3d.io.write_triangle_mesh(str(a.output/'shared-mesh.ply'),mesh)
 (a.output/'mesh-summary.json').write_text(json.dumps(dict(vertices=len(mesh.vertices),triangles=len(mesh.triangles),single_tsdf=True),indent=2))
 status(True);print('DONE',count,len(mesh.vertices),len(mesh.triangles),flush=True)

if __name__=='__main__':main()
