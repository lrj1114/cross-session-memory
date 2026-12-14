from pathlib import Path
import os,json,hashlib,shutil
import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree

ROOT=Path('/home/jialianzheng/park-memory');OUT=ROOT/'artifacts/online/static-campus-departure-signs-20261117'
LIVE=Path('/home/jialianzheng/daaam-runtime/unified-safety-20261114')
load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
base=load(ROOT/'artifacts/online/static-campus-20261117/before-unified-safety-data.json')
quality=load(LIVE/'unified-quality-decisions.json');entries=load(OUT/'registry-sources.json')
scene='main-entrance-outbound-a-signs';bboxes=[[104,177,133,229],[141,187,177,245],[191,201,231,259]]
frame=241;rgb=Path('/home/jialianzheng/daaam-runtime/all-sessions-20261106/20260914_111154/droid-dataset/rgb/000241.png')
image=Image.open(rgb).convert('RGB');marked=image.copy();draw=ImageDraw.Draw(marked)
cell_points=[];labels=[]
for region in base['regions']:
 for point in region.get('cells',[]):cell_points.append(point[:2]);labels.append(region['id'])
tree=cKDTree(cell_points);names={r['id']:r['name'] for r in base['regions']}
records=[];crops=[]
native=[[],['entity-77cb0fd19dd47927ac7652ca'],['entity-0e73ad65bfb43c7bac1fe81a']]
# Read the actual native entity ID instead of assuming its prefix.
import sqlite3
with sqlite3.connect('file:'+str(ROOT/'artifacts/online/raw-stream/run-20261116-031307-27e40d/live.sqlite3')+'?mode=ro',uri=True) as db:
 native_ids=[r[0] for r in db.execute('select entity_id from online_entities')]
for i,suffix in ((1,'ac7652ca'),(2,'ac1fe81a')):native[i]=[e for e in native_ids if e.endswith(suffix)]
for index,(entry,bbox,label) in enumerate(zip(entries,bboxes,['左侧','中间','右侧'])):
 r,location=entry['source'],entry['location'];oid=r['id'];draw.rectangle(bbox,outline='cyan',width=1);draw.text((bbox[0],bbox[1]-12),str(index+1),fill='cyan')
 crop=OUT/(oid+'.jpg');image.crop(bbox).save(crop,quality=96);crops.append(crop)
 distance,nearest=tree.query(location['shared_position'][:2]);rid=labels[nearest] if distance<=8 else None
 title='门厅外A字牌·'+label
 row=dict(id=oid,source_id=r['source_id'],entity_id=r['entity_id'],session_id=r['session_id'],
  category='交通与警示标识',name_zh=title,description=r['description'],description_zh='出发时门厅外一排三块A字立式牌中的'+label+'牌；保留真实背面外观，不猜测看不清的文字。',
  reviewed=False,first=r['first'],last=r['last'],representative_frame=r['representative_frame'],representative_time=r.get('representative_time'),
  shared_position=location['shared_position'],location={k:v for k,v in location.items() if k not in ('provenance','shared_position')},
  region_id=rid,region_name=(rid+' · '+names[rid]) if rid else '最新期参考分区覆盖外',source_region_name=r.get('region_name'),source_position=r['position'],
  evidence_file='park-memory-'+oid+'.json',source_map=r['map_version'],source_coordinate_frame=r['coordinate_frame'],
  state_zh='本期原帧可见，未观测时段状态未知')
 assert oid not in {o['id'] for o in base['observations']}
 base['observations'].append(row);base['entities'].append(dict(id=r['entity_id'],name_zh=title,category=row['category'],reviewed=False,entity_scope='individual',identity_status='candidate',observation_ids=[oid]))
 admission=dict(source_id=r['source_id'],source_frame=frame,source_rgb=str(rgb),source_rgb_sha256=sha(rgb),thumbnail_bbox=bbox)
 record=dict(observation_id=oid,source_id=r['source_id'],source_entity_id=r['entity_id'],accepted=True,
  name_zh=title,derived_name_zh=title,derived_category=row['category'],description_zh=row['description_zh'],
  thumbnail_path=str(crop),source_frame=frame,quality_score=.85,visual_subtype='freestanding-parking-warning',
  scene=scene,visual_instance_key=['left','middle','right'][index],
  visual_instance_authority='same_frame_reviewed_distinct_objects',visual_instance_basis='Three different boards visible in RGB frame241; not the row by the glass doors in return frame5257.',
  co_visible_sign_bboxes=bboxes,co_visible_sign_count=3,inventory_admission=admission,
  related_native_entity_ids=native[index],review_status='reviewed_accepted',
  reason_codes=['explicit_source_rgb_review_complete_a_frame_sign','caption_keyword_inventory_false_negative'],
  review_provenance=dict(scope='supplemental_source_image_review',file=str(OUT/'source-reviews.json'),
   note='Review admits a registry source previously missed before the quality stage; original registry is unchanged.'))
 records.append(record)
quality['records'].extend(records)
base['meta']['counts']['observations']=len(base['observations']);base['meta']['counts']['entities']=len(base['entities'])
for key in ('latest_observations','latest_entities','located_observations'):base['meta']['counts'][key]+=3
base['meta']['counts']['by_category']['交通与警示标识']+=3;base['meta']['counts']['location_quality']['stable_local']+=3
base['meta']['session_coordinate_provenance']['20260914_111154']=entries[0]['location']['provenance']
(OUT/'source-reviews.json').write_text(json.dumps(dict(records=records,scene=scene,distinct_visible_objects=3),ensure_ascii=False,indent=2))
(OUT/'extended-source-data.json').write_text(json.dumps(base,ensure_ascii=False))
marked.save(OUT/'three-signs-source-review.jpg',quality=96)
# Existing vectors still encode exactly the same previous reviewed crops.
old=np.load(LIVE/'unified-safety-appearance.npz',allow_pickle=False)
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import torch
from daaam.utils.embedding import CLIPHandler
torch.set_num_threads(2)
model=CLIPHandler(model_name='ViT-B-16',pretrained='/home/jialianzheng/daaam-runtime/models/clip-verified/ViT-B-16-state.pt',device='cpu')
vectors=model.extract_image_features([Image.open(p).convert('RGB') for p in crops],batch_size=3)
features=OUT/'accepted-features.npz'
np.savez_compressed(features,source_ids=np.concatenate([old['source_ids'],np.array([r['source_id'] for r in records])]),
 observation_ids=np.concatenate([old['observation_ids'],np.array([r['observation_id'] for r in records])]),
 embeddings=np.concatenate([old['embeddings'],np.asarray(vectors,dtype='float32')]),
 crop_paths=np.concatenate([old['crop_paths'],np.array([str(p) for p in crops])]))
quality['accepted_features']=str(features);quality['accepted_features_sha256']=sha(features)
quality['inventory_admission_note']='Three explicitly reviewed registry sources bypass caption-keyword preselection; quality and source hash checks remain required.'
(OUT/'quality-decisions.json').write_text(json.dumps(quality,ensure_ascii=False,indent=2))
for name in ('unified-safety-data.json','unified-safety-merge.sqlite3','unified-safety-validation.json'):
 if not (OUT/('before-'+name)).exists():shutil.copyfile(LIVE/name,OUT/('before-'+name))
print(json.dumps(dict(additions=3,source_observations=len(base['observations']),feature_rows=len(old['source_ids'])+3),ensure_ascii=False))
