"""Compare separate-date RGB-D reconstructions without ICP realignment.

Poses share a fit: this is surface repeatability, not independent pose ground truth.
"""
import sys,argparse,json,hashlib
from pathlib import Path
sys.path.append('/home/jialianzheng/daaam-runtime/geometry-audit-deps')
import open3d as o3d
import numpy as np

def scene(mesh):
 s=o3d.t.geometry.RaycastingScene();s.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh));return s

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();meshes=[];statuses=[]
 for k in range(2):
  st=json.loads((a.root/f'group-{k}/status.json').read_text());assert st['completed'];statuses.append(st)
  meshes.append(o3d.io.read_triangle_mesh(str(a.root/f'group-{k}/shared-mesh.ply')))
 assert not set(statuses[0]['pose_sha256'])&set(statuses[1]['pose_sha256'])
 results=[]
 for k in range(2):
  xyz=np.asarray(meshes[k].vertices)[::4].astype(np.float32);dist=scene(meshes[1-k]).compute_distance(o3d.core.Tensor(xyz)).numpy()
  cells=np.floor(xyz/10).astype(int);keys,inverse=np.unique(cells,axis=0,return_inverse=True);areas=[]
  for n,key in enumerate(keys):
   ids=np.flatnonzero(inverse==n)
   if len(ids)<30:continue
   d=dist[ids];areas.append(dict(center=xyz[ids].mean(0).tolist(),samples=len(ids),median_m=float(np.median(d)),p90_m=float(np.percentile(d,90)),within_30cm_fraction=float(np.mean(d<.3)),cell=key.tolist()))
  results.append(dict(source_group=k,samples=len(xyz),median_m=float(np.median(dist)),p90_m=float(np.percentile(dist,90)),within_30cm_fraction=float(np.mean(dist<.3)),areas=areas))
 out=dict(groups=[dict(sessions=list(st['pose_sha256']),frames=st['integrated_frames']) for st in statuses],directions=results,method='Symmetric nearest triangle distance, separate 13-date raw-depth TSDF volumes; no extra ICP; 10m cells',limits=['Common camera poses fitted with all dates: not independent pose validation','Missing coverage, vegetation and scene changes can also produce disagreement','Nearest surface can hide tangential displacement; combines with retained-image checks','30cm proximity is a display diagnostic, not a new relaxed acceptance threshold'])
 a.output.write_text(json.dumps(out,indent=2));print([(x['median_m'],x['p90_m'],x['within_30cm_fraction']) for x in results])
if __name__=='__main__':main()
