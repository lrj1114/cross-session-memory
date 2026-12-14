"""Combine aligned per-session semantic records without claiming cross-date identity matches."""
import json,yaml
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import spark_dsg as sd
from scipy.spatial import cKDTree
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');names=['20260827_151638','20260911_151539','20260914_111154'];records=[];vectors=[];sessions=[]
combined_ids=json.loads((R/'merged/node-id-map.json').read_text()) if (R/'merged/node-id-map.json').exists() else {}
def local(t):return datetime.fromtimestamp(t,ZoneInfo('Asia/Shanghai')).isoformat()
for name in names:
 folder=R/'semantics'/name;graph=sd.DynamicSceneGraph.load(str(folder/'clustered_dsg_with_summaries.json'));descs=json.loads((folder/'descriptions.json').read_text());features=graph.metadata.get()['features'];manifest=json.loads((R/'datasets'/name/'manifest.json').read_text());ts=np.array(json.loads((R/'datasets'/name/'timestamps.json').read_text()));a,b=ts[[0,-1]];session_records=0
 corrections=yaml.load((R/'maps'/name/'corrections.yaml').read_text(),Loader=yaml.CSafeLoader);histories={str(x['label']):x.get('temporal_history',{}) for x in corrections['label_names']};background={str(x['semantic_id']):x for x in yaml.load((R/'maps'/name/'background_objects.yaml').read_text(),Loader=yaml.CSafeLoader).get('objects',[])}
 place_region={int(c):str(room.id) for room in graph.get_layer('ROOMS').nodes for c in room.children()};places=[n for n in graph.get_layer('TRAVERSABILITY').nodes if n.id.value in place_region];tree=cKDTree([np.asarray(n.attributes.position)[:2] for n in places]) if places else None
 for layer in ['OBJECTS','BACKGROUND_OBJECTS']:
  for node in graph.get_layer(layer).nodes:
   attrs=node.attributes;key=str(attrs.semantic_label);text=descs.get(key,'');vec=features.get(key,{}).get('clip_feature')
   if not vec or sum(c.isalpha() for c in text)<8 or text.lower()=='unknown':continue
   intervals=[]
   for start,end in zip(getattr(attrs,'first_observed_ns',[]),getattr(attrs,'last_observed_ns',[])):
    start,end=int(start)/1e9,int(end)/1e9
    if a-.2<=start<=end<=b+.2:intervals.append(dict(start_unix_s=start,end_unix_s=end,start_local=local(start),end_local=local(end)))
   native_intervals=intervals.copy();observed=sorted(set(float(t) for t in histories.get(key,{}).get('timestamps',[]) if a-1e-5<=float(t)<=b+1e-5))
   if observed:
    groups=np.split(np.asarray(observed),np.where(np.diff(observed)>.25)[0]+1);intervals=[dict(start_unix_s=float(g[0]),end_unix_s=float(g[-1]),start_local=local(float(g[0])),end_local=local(float(g[-1]))) for g in groups]
   seen=min([x['start_unix_s'] for x in intervals],default=None);last=max([x['end_unix_s'] for x in intervals],default=None);near=int(np.argmin(np.abs(ts-seen))) if seen is not None else None
   row=dict(id=name+':'+str(node.id),source_node_id=str(node.id),session_id=name,capture_date=name[:4]+'-'+name[4:6]+'-'+name[6:8],is_latest_recording=name==names[-1],description=text,position_m=np.asarray(attrs.position).tolist(),layer=layer,semantic_id=int(attrs.semantic_label),observation_intervals=intervals,first_observed_unix_s=seen,last_observed_unix_s=last,timestamp_precision='native Khronos intervals' if intervals else 'recording date only; object interval unavailable',nearby_frame_index=near,nearby_frame_timestamp_s=float(ts[near]) if near is not None else None,nearby_frame_note='Nearby observed-time RGB frame, not necessarily the exact caption mask evidence')
   row.update(native_observation_intervals=native_intervals,observation_source='tracked_image_samples' if observed else 'native_Khronos_intervals' if native_intervals else 'recording_date_only',observed_image_samples=len(observed),timestamp_precision='exact tracked image samples grouped with max 0.25s gap' if observed else 'native intervals' if native_intervals else 'recording date only',nearby_frame_index=near,nearby_frame_timestamp_s=float(ts[near]) if near is not None else None)
   bg=background.get(key,{});depth=bg.get('median_depth');supported=layer=='OBJECTS' or isinstance(depth,(int,float)) and .25<=depth<=8
   row.update(position_supported=bool(supported),position_source='Hydra reconstructed geometry' if layer=='OBJECTS' else '2D track depth estimate, not a reconstructed mesh object' if supported else 'Depth outside mapping range or unavailable; no reliable localization',source_median_depth_m=depth)
   if row['id'] in combined_ids:row['combined_graph_node']=combined_ids[row['id']]
   if tree and supported:
    distance,i=tree.query(np.asarray(attrs.position)[:2]);row['nearest_semantic_region']=name+':'+place_region[places[i].id.value] if distance<=5 else None;row['distance_to_region_place_xy_m']=float(distance);row['region_association_assumption']='Projected XY proximity on the stated single ground level; not a validated room boundary'
   records.append(row);vectors.append(vec);session_records+=1
 summaries=json.loads((folder/'region_summaries.json').read_text());sessions.append(dict(session_id=name,capture_date=name[:4]+'-'+name[4:6]+'-'+name[6:8],is_latest_recording=name==names[-1],start_unix_s=float(a),end_unix_s=float(b),start_local=local(a),end_local=local(b),frames=len(ts),described_fragments=session_records,fragments_with_native_time_intervals=sum(bool(x['native_observation_intervals']) for x in records if x['session_id']==name),fragments_with_tracked_time_samples=sum(x['observation_source']=='tracked_image_samples' for x in records if x['session_id']==name),regions=summaries,camera_height_span_m=manifest['camera_z_after_floor_span_m']))
(R/'temporal-index').mkdir(exist_ok=True);(R/'temporal-index/records.json').write_text(json.dumps(records,ensure_ascii=False));(R/'temporal-index/sessions.json').write_text(json.dumps(sessions,ensure_ascii=False,indent=2));V=np.array(vectors,dtype=np.float32);V/=np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-10);np.save(R/'temporal-index/embeddings.npy',V)
report=dict(sessions=[dict(session_id=s['session_id'],fragments=s['described_fragments'],native_time_intervals=s['fragments_with_native_time_intervals'],tracked_time_samples=s['fragments_with_tracked_time_samples']) for s in sessions],records=len(records),embedding_dimension=V.shape[1],cross_session_object_identity='Not merged: per-session unique IDs and observations are preserved; nearby lookalikes do not prove same identity',latest_means='latest recorded session, not a live current view',coordinate_frame='2026-08-27 LiDAR reference with measured flat-ground drift correction and rigid cross-session registration');(R/'temporal-index/report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,indent=2))
