"""Render current actual mesh/places/regions/objects with source evidence. Display only."""
from pathlib import Path
import argparse,json,base64,io,html,time,hashlib,shutil
import numpy as np
from PIL import Image
import spark_dsg as sd
from scipy.spatial import cKDTree
from publish_explainable_map import publish_map
p=argparse.ArgumentParser();p.add_argument('--session',required=True);a=p.parse_args();sid=a.session
B=Path('/home/jialianzheng');D=B/'daaam-runtime';O=D/'visual-review-20261111';G=D/'multi-session-20261031/technical-guide';out=O/sid;out.mkdir(parents=True,exist_ok=True);versions=json.loads((D/'pose-repair-20261111/current-versions.json').read_text());v=versions[sid];root=Path(v['map_root']);data=Path(v['dataset']);plan=json.loads((D/'pose-repair-20261111/repair-plan.json').read_text());sem=D/('pose-repair-20261111' if sid in plan else 'all-sessions-20261106')/sid/'semantics';quality=json.loads((D/'pose-repair-20261111/quality'/sid/'report.json').read_text());source_objects=json.loads((D/'pose-repair-20261111/quality'/sid/'objects.json').read_text());summary=json.loads((sem/'region_summaries.json').read_text());graph=sd.DynamicSceneGraph.load(str(sem/'hierarchical_dsg.json'));started=time.monotonic()
mesh=root/'hydra_output/backend/mesh.ply'
with mesh.open() as f:
 nv=nf=0
 for line in f:
  if line.startswith('element vertex '):nv=int(line.split()[-1])
  if line.startswith('element face '):nf=int(line.split()[-1])
  if line.strip()=='end_header':break
 vertices=np.loadtxt(f,max_rows=nv,usecols=(0,1,2,3,4,5));faces=np.loadtxt(f,max_rows=nf,usecols=(1,2,3),dtype=np.int64).reshape(-1,3)
assert np.isfinite(vertices).all() and faces.min()>=0 and faces.max()<nv
origin=vertices[:,:3].min(axis=0)
for voxel in [.14,.22,.32,.45,.60]:
 grid=np.floor((vertices[:,:3]-origin)/voxel).astype(np.int32);cells,inv=np.unique(grid,axis=0,return_inverse=True)
 if len(cells)<70000:break
counts=np.bincount(inv);verts=np.column_stack([np.bincount(inv,weights=vertices[:,k])/counts for k in range(6)]);tri=inv[faces];ok=(tri[:,0]!=tri[:,1])&(tri[:,0]!=tri[:,2])&(tri[:,1]!=tri[:,2]);tri=tri[ok];_,ix=np.unique(np.sort(tri,axis=1),axis=0,return_index=True);tri=tri[np.sort(ix)];P=np.loadtxt(data/'pose/poses.txt').reshape(-1,4,4);ts=np.asarray(json.loads((data/'timestamps.json').read_text()));ix=np.unique(np.linspace(0,len(P)-1,900,dtype=int))
rooms=list(graph.get_layer('ROOMS').nodes);places=list(graph.get_layer('TRAVERSABILITY').nodes);region_by_place={str(int(c)):str(r.id.value) for r in rooms for c in r.children()};positions=np.asarray([n.attributes.position for n in places]);place_ids=[str(n.id.value) for n in places];region_ids=[region_by_place.get(i,'') for i in place_ids];sby={str(s['node_id']):s for s in summary};regions=[]
for r in rooms:
 rid=str(r.id.value);s=sby[rid];mask=np.asarray([x==rid for x in region_ids]);center=positions[mask].mean(axis=0) if mask.any() else np.asarray(r.attributes.position);regions.append({'id':rid,'name':s['region_label'],'places':int(mask.sum()),'associated_fragments':s['num_associated_fragments'],'center':np.round(center,4).tolist(),'summary':s.get('llm_overview_zh') or s['region_description'],'evidence':[{**e,'node_id':str(e['node_id'])} for e in s['evidence']]})
lookup={str(n.id.value):n for n in graph.get_layer('OBJECTS').nodes};tree=cKDTree(positions);objects=[];framefiles=set()
def jpeg(path,maxsize=(640,360),quality=82):
 im=Image.open(path).convert('RGB');im.thumbnail(maxsize);buf=io.BytesIO();im.save(buf,format='JPEG',quality=quality);return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
for r in source_objects:
 oid=r['node_id'];o={'id':oid,'description':r['description'] or '无有效描述','position':r['position_m'],'dimensions':r['dimensions_m'],'observations':len(r['frame_ids']),'first':r['first_observed_unix_s'],'last':r['last_observed_unix_s'],'region':'','evidence_status':r['evidence_status'],'crop_is_segmentation':False};dist,ind=tree.query(r['position_m'],k=min(5,len(places)))
 for dd,ii in zip(np.atleast_1d(dist),np.atleast_1d(ind)):
  if dd<=5 and region_ids[int(ii)]:o['region']=region_ids[int(ii)];break
 if oid in lookup:
  box=lookup[oid].attributes.bounding_box
  if box.is_valid:
   corners=np.asarray(box.corners());corners=corners.T if corners.shape==(3,8) else corners;rot=np.asarray(box.world_R_center);segments=[]
   for i in range(8):
    for j in range(i+1,8):
     delta=(corners[i]-corners[j])@rot
     if np.sum(abs(delta)>1e-4)==1:segments.extend([corners[i].tolist(),corners[j].tolist(),None])
   o['box_segments']=segments
 if r['evidence_status']=='depth_supported_context_crop':
  o.update(frame=r['frame_index'],crop=jpeg(r['crop_path'],(160,120),73),box=r['box']);name=f'地图原帧-{sid}-{r["frame_index"]:06d}.json';o['frame_url']=name
  if name not in framefiles:
   payload={'session_id':sid,'frame':r['frame_index'],'timestamp':r['timestamp'],'image':jpeg(r['source_rgb']),'source_rgb':r['source_rgb'],'source_dataset':str(data),'image_is_unannotated_rgb':True};(G/name).write_text(json.dumps(payload,ensure_ascii=False));framefiles.add(name)
 objects.append(o)
meta={'session_id':sid,'map_root':str(root),'semantic_root':str(sem),'dataset':str(data),'original_vertices':nv,'original_faces':nf,'display_vertices':len(verts),'display_faces':len(tri),'display_voxel_m':voxel,'display_only':True,'no_geometry_refusion':True,'regions':len(regions),'places':len(places),'clustered_places':sum(bool(x) for x in region_ids),'unclustered_places':sum(not x for x in region_ids),'objects':len(objects),'source_frames_available':len(framefiles),'quality':quality,'generated_s':time.monotonic()-started}
payload={'meta':meta,'mesh':{'v':np.round(verts[:,:3],3).tolist(),'rgb':np.rint(verts[:,3:6]).astype(int).tolist(),'f':tri.tolist()},'camera':np.round(P[ix,:3,3],3).tolist(),'regions':regions,'places':{'xyz':np.round(positions,3).tolist(),'region':region_ids,'ids':place_ids},'objects':objects}
from current_map_annotations import attach_annotations
attach_annotations(payload)
(out/'map-evidence.json').write_text(json.dumps(payload,ensure_ascii=False,separators=(',',':')))
default=G/('全期地图-'+sid+'.html');backup=G/('全期地图-'+sid+'-旧调试显示.html')
if default.exists() and not backup.exists():shutil.copy2(default,backup)
aliases=(G/('全期地图-'+sid+'-位姿修复后.html'),) if sid in plan else ()
publish_map(payload,G,archive_path=out/'地图与语义.html',aliases=aliases)
(out/'viewer-validation.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2));print(json.dumps({k:meta[k] for k in ['session_id','display_vertices','display_faces','regions','places','objects','source_frames_available','generated_s']},ensure_ascii=False),flush=True)
