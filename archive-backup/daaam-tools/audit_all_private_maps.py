"""Read-only batch consistency audit and traceable candidate evidence export.
No survey truth, object labels or flat-ground assumption are invented.
"""
from pathlib import Path
import argparse,json,hashlib,html,re,time
import numpy as np,cv2
import spark_dsg as sd
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--versions',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
B=Path('/home/jialianzheng/daaam-runtime/all-sessions-20261106');cv2.setNumThreads(2)
versions=json.loads(a.versions.read_text()) if a.versions else {}
STATIC=re.compile(r'\b(door|pillar|column|pole|window|sign|bench|bin|extinguisher|hydrant|planter|tree|plant|cabinet|chair|table)\b',re.I)
DYNAMIC=re.compile(r'\b(person|people|man|woman|car|truck|bus|bicycle|motorcycle|dog|cat)\b',re.I)
def atomic(path,d):
 q=path.with_suffix('.tmp');q.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False));q.replace(path)
def projection(data,K,Ta,Tb,i,j):
 da=np.load(data/'depth'/f'{i:06d}.npy');db=np.load(data/'depth'/f'{j:06d}.npy');h,w=da.shape;v,u=np.mgrid[2:h-2:6,2:w-2:6];z=da[v,u];ok=np.isfinite(z)&(z>.3)&(z<8);z=z[ok];P=np.c_[(u[ok]-K[0,2])*z/K[0,0],(v[ok]-K[1,2])*z/K[1,1],z];T=np.linalg.inv(Tb)@Ta;Q=P@T[:3,:3].T+T[:3,3];front=Q[:,2]>.2;Q=Q[front];uu=np.rint(K[0,0]*Q[:,0]/Q[:,2]+K[0,2]).astype(int);vv=np.rint(K[1,1]*Q[:,1]/Q[:,2]+K[1,2]).astype(int);inside=(uu>=2)&(uu<w-2)&(vv>=2)&(vv<h-2);Q=Q[inside];uu=uu[inside];vv=vv[inside];meas=db[vv,uu];valid=np.isfinite(meas)&(meas>.3)&(meas<8);visible=valid&(meas>=Q[:,2]-.2);res=np.abs(meas[visible]-Q[visible,2]);return {'i':int(i),'j':int(j),'support':len(res),'median_m':float(np.median(res)) if len(res) else None,'p90_m':float(np.percentile(res,90)) if len(res) else None,'valid_projection_fraction':float(valid.mean()) if len(valid) else 0}
def audit(sid):
 root=B/sid;out=a.output/sid;out.mkdir(exist_ok=True);data=Path(versions.get(sid,{}).get('dataset',str(root/'droid-dataset')));ts=np.array(json.loads((data/'timestamps.json').read_text()));T=np.loadtxt(data/'pose/poses.txt').reshape(-1,4,4);N=len(ts);cam=json.loads((data/'camera_info.json').read_text());K=np.array(cam['intrinsics']);ids=np.unique(np.linspace(0,N-1,64,dtype=int));dep=[];proj=[]
 missing={part:[i for i in range(N) if not (data/part/f'{i:06d}.{ext}').exists()] for part,ext in [('rgb','png'),('depth','npy')]}
 for i in ids:
  z=np.load(data/'depth'/f'{i:06d}.npy');im=cv2.imread(str(data/'rgb'/f'{i:06d}.png'));dep.append({'frame':int(i),'shape_matches':bool(im is not None and im.shape[:2]==z.shape),'valid_fraction':float((np.isfinite(z)&(z>.25)&(z<8)).mean())})
  if i<N-6:
   for j in [i+1,i+5]:proj.append(projection(data,K,T[i],T[j],int(i),int(j)))
 maps=sorted(root.glob('mapping-*'),key=lambda x:int(x.name.split('-')[-1]));maps=[x for x in maps if (x/'result.json').exists()] or [x for x in maps if (x/'map/dsg.json').exists()];run=Path(versions.get(sid,{}).get('mapping',str(maps[-1])));m=run/'map';g=sd.DynamicSceneGraph.load(str(m/'dsg.json'));objects=[];evidence=[];bad=0
 for n in g.get_layer('OBJECTS').nodes:
  at=n.attributes;md=at.metadata.get();desc=str(md.get('description') or '');pos=np.array(at.position);dim=np.array(at.bounding_box.dimensions);hist=md.get('temporal_history',{});frames=hist.get('frame_ids',[]);times=hist.get('timestamps',[]);source_frames=list(frames);valid=[];resolution='no_supported_history'
  if times and len(frames)==len(times):
   ht=np.asarray(times);right=np.clip(np.searchsorted(ts,ht),0,N-1);left=np.maximum(right-1,0);chosen=np.where(abs(ts[right]-ht)<=abs(ts[left]-ht),right,left)
   if np.max(abs(ts[chosen]-ht))<=1e-5:
    valid=chosen.astype(int).tolist();resolution='exact_timestamp_lookup; source frame IDs are one-based' if np.all(np.asarray(source_frames)==chosen+1) else 'exact_timestamp_lookup'
  bad+=len(frames)-len(valid)
  row={'id':sid+':'+str(n.id.value),'session_id':sid,'node_id':str(n.id.value),'description':desc,'position_m':pos.tolist(),'dimensions_m':dim.tolist(),'frame_ids':valid,'source_frame_ids':source_frames,'frame_index_resolution':resolution,'observation_timestamps':times,'first_observed_unix_s':min(times) if times else None,'last_observed_unix_s':max(times) if times else None,'source_graph':str(m/'dsg.json'),'position_supported':bool(np.isfinite(pos).all()),'static_candidate':bool(STATIC.search(desc) and not DYNAMIC.search(desc)),'evidence_status':'not_selected'};objects.append(row)
 ranked=sorted([r for r in objects if r['static_candidate'] and r['position_supported'] and len(r['frame_ids'])>=3 and max(r['dimensions_m'])<6],key=lambda r:-len(r['frame_ids']))
 for row in ranked[:180]:
  pos=np.array(row['position_m']);dim=np.array(row['dimensions_m']);best=None
  for i in np.unique(np.linspace(0,len(row['frame_ids'])-1,min(7,len(row['frame_ids'])),dtype=int)):
   idx=row['frame_ids'][i];q=(pos-T[idx,:3,3])@T[idx,:3,:3];z=q[2]
   if z<.4 or z>8:continue
   u,v=K[0,0]*q[0]/z+K[0,2],K[1,1]*q[1]/z+K[1,2];h,w=cam['height'],cam['width'];x,y=int(round(u)),int(round(v))
   if not (5<=x<w-5 and 5<=y<h-5):continue
   depth=np.load(data/'depth'/f'{idx:06d}.npy');local=depth[y-3:y+4,x-3:x+4];local=local[np.isfinite(local)&(local>.25)&(local<8)]
   if len(local)<20:continue
   residual=float(abs(np.median(local)-z));tol=min(.45,max(.18,float(np.linalg.norm(dim))*.25))
   if residual>tol:continue
   half=int(np.clip(K[0,0]*max(dim)/z*.6,25,140));box=[max(0,x-half),max(0,y-half),min(w,x+half),min(h,y+half)]
   if best is None or residual<best[0]:best=(residual,idx,box)
  if best:
   res,idx,box=best;rgb=cv2.imread(str(data/'rgb'/f'{idx:06d}.png'));x0,y0,x1,y1=box;name='crop-'+row['node_id']+'.jpg';cv2.imwrite(str(out/name),rgb[y0:y1,x0:x1]);row.update(evidence_status='depth_supported_context_crop',frame_index=int(idx),timestamp=float(ts[idx]),source_rgb=str(data/'rgb'/f'{idx:06d}.png'),crop_path=str(out/name),box=box,depth_residual_m=res,crop_is_segmentation=False);evidence.append(row)
 dt=np.diff(ts);speed=np.linalg.norm(np.diff(T[:,:3,3],axis=0),axis=1)/dt;ortho=float(np.max(np.abs(T[:,:3,:3].transpose(0,2,1)@T[:,:3,:3]-np.eye(3))));validdepth=float(np.median([x['valid_fraction'] for x in dep]));short=[r['median_m'] for r in proj if r['j']==r['i']+1 and r['support']>=100];long=[r['median_m'] for r in proj if r['j']==r['i']+5 and r['support']>=100];result=json.loads((run/'result.json').read_text()) if (run/'result.json').exists() else {};integrity=bool(len(T)==N and np.isfinite(T).all() and np.all(dt>0) and ortho<1e-4 and not any(missing.values()) and all(r['shape_matches'] for r in dep));counts=bool(result.get('frame_counts_passed') and result.get('native_fused_inputs')==N);adj=float(np.median(short)) if short else None;lag=float(np.median(long)) if long else None;geogate=bool(validdepth>=.3 and adj is not None and adj<=.10 and lag is not None and lag<=.20 and speed.max()<=5)
 report={'session_id':sid,'map_run':str(run),'source_dataset':str(data),'frames':N,'input_integrity_passed':integrity,'full_mapping_exit_and_counts_passed':counts,'sampled_depth_valid_fraction_median':validdepth,'adjacent_projection_median_m':adj,'half_second_projection_median_m':lag,'speed_max_mps':float(speed.max()),'speed_p99_mps':float(np.percentile(speed,99)),'rotation_orthogonality_error':ortho,'endpoint_distance_m':float(np.linalg.norm(T[-1,:3,3]-T[0,:3,3])),'geometry_consistency_screen_passed':geogate,'objects':len(objects),'described_objects':sum(bool(r['description']) for r in objects),'invalid_history_frame_ids':bad,'depth_supported_memory_candidates':len(evidence),'status':'consistency_screen_passed_review_pending' if integrity and counts and geogate else 'needs_review','thresholds':{'valid_depth_fraction':.3,'adjacent_depth_m':.1,'half_second_depth_m':.2,'max_speed_mps':5},'absolute_accuracy_accepted':False,'physical_identity_accepted':False,'limits':['Deterministic 64-frame stratified sample; not every depth pixel inspected','Depth projection is self-consistency and affected by moving people/occlusion; not surveyed pose accuracy','Endpoint distance is not a ground-truth error','Crops preserve context and are not validated object segmentation','Semantic correctness and global drift require independent reference/manual review']}
 atomic(out/'objects.json',objects);atomic(out/'projection-samples.json',proj);atomic(out/'depth-samples.json',dep);atomic(out/'report.json',report)
 return report
rows=[]
for sid in sorted(json.loads((B/'plan.json').read_text())['sessions']):
 try:r=audit(sid);rows.append(r);print(sid,r['status'],r['adjacent_projection_median_m'],r['depth_supported_memory_candidates'],flush=True)
 except Exception as e:rows.append({'session_id':sid,'status':'audit_failed','error':str(e)});print(sid,'audit_failed',str(e),flush=True)
 atomic(a.output/'summary.json',{'recordings':len(rows),'sessions':rows,'scope':'Input and internal consistency screen; full independent quality acceptance remains pending','completed_at':__import__('datetime').datetime.now().isoformat()})
