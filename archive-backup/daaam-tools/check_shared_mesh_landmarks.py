"""Raycast the actual fused mesh against reserved RGB-D landmark depths."""
import argparse,json,sys,hashlib
from pathlib import Path
sys.path.append('/home/jialianzheng/daaam-runtime/geometry-audit-deps')
import numpy as np
import open3d as o3d

def main():
 p=argparse.ArgumentParser();p.add_argument('--mesh',type=Path,required=True);p.add_argument('--measurements',type=Path,required=True);p.add_argument('--poses',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 mesh=o3d.io.read_triangle_mesh(str(a.mesh));scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
 poses={x.name.replace('-poses.txt',''):np.loadtxt(x).reshape(-1,4,4) for x in a.poses.glob('*-poses.txt')};results=[]
 for path in sorted(a.measurements.glob('pair-*.json')):
  r=json.loads(path.read_text())
  if r['status']!='checked':continue
  for side,index in [('a','i'),('b','j')]:
   s,i=r[side],r[index];P=poses[s][i];xyz=np.array(r['points_camera_'+side]);z=xyz[:,2];directions=(xyz/z[:,None])@P[:3,:3].T
   rays=np.c_[np.broadcast_to(P[:3,3],directions.shape),directions].astype(np.float32)
   hits=scene.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy();valid=np.isfinite(hits);error=np.abs(hits[valid]-z[valid]);fraction=float(valid.mean())
   results.append(dict(session_id=s,frame=i,pair_file=str(path),rays=len(z),hit_fraction=fraction,
     median_depth_error_m=float(np.median(error)) if len(error) else None,p90_depth_error_m=float(np.percentile(error,90)) if len(error) else None,
     passed=bool(len(error)>=20 and fraction>=.8 and np.median(error)<.15 and np.percentile(error,90)<.3)))
 out=dict(mesh=str(a.mesh),mesh_sha256=hashlib.sha256(a.mesh.read_bytes()).hexdigest(),observations=len(results),passed=sum(x['passed'] for x in results),checks=results,
          method='SDK-calibrated reserved image landmarks raycast into the actual shared TSDF mesh; optical depth compared in metres',
          limits=['Reconstruction consistency, not surveyed global accuracy','Some geometry can be observed in other training images','Missing intersections are reported, not counted as passing'])
 a.output.write_text(json.dumps(out,indent=2));print(out['observations'],out['passed'])

if __name__=='__main__':main()
