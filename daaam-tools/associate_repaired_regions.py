"""Attach the same bounded XY-nearest-place region proposals to new repair records."""
from pathlib import Path
import json,numpy as np,spark_dsg as sd
from scipy.spatial import cKDTree
R=Path('/home/jialianzheng/daaam-runtime/improvements-20261102');B=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');path=R/'multimodal-index/records.json';rows=json.loads(path.read_text());counts={}
for session in sorted({r['session_id'] for r in rows}):
 g=sd.DynamicSceneGraph.load(str(B/'semantics'/session/'clustered_dsg_with_summaries.json'));mapping={int(c):str(room.id) for room in g.get_layer('ROOMS').nodes for c in room.children()};places=[n for n in g.get_layer('TRAVERSABILITY').nodes if n.id.value in mapping];tree=cKDTree([np.asarray(n.attributes.position)[:2] for n in places]);count=0
 for r in rows:
  if r['session_id']!=session or r.get('semantic_repair_status')!='generated_unreviewed':continue
  distance,i=tree.query(np.asarray(r['position_m'])[:2]);r['nearest_semantic_region']=session+':'+mapping[places[int(i)].id.value] if distance<=5 else None;r['distance_to_region_place_xy_m']=float(distance);r['region_association_assumption']='Projected XY nearest-place within 5m on a single ground level; not a validated room boundary';count+=bool(r['nearest_semantic_region'])
 counts[session]=count
path.write_text(json.dumps(rows,ensure_ascii=False));(R/'multimodal-index/repaired-region-associations.json').write_text(json.dumps(dict(associated_by_session=counts,method='Same bounded XY nearest-place rule as baseline index; no new verified rooms'),indent=2));print(counts)
