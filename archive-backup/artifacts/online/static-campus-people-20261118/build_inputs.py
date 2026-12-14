from pathlib import Path
import os,json,hashlib,shutil
import numpy as np
from PIL import Image
ROOT=Path('/home/jialianzheng/park-memory');OUT=ROOT/'artifacts/online/static-campus-people-20261118';LIVE=Path('/home/jialianzheng/daaam-runtime/unified-safety-20261114')
load=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=load(OUT/'review-candidates.json');q=load(LIVE/'unified-quality-decisions.json');by={r['observation_id']:r for r in q['records']}
# Full-source-frame visual review: the person, not the erroneous depth fragment.
specs={3:([145,102,197,236],True),15:([481,55,583,282],True),35:([74,20,201,346],True),68:([327,65,395,224],True),76:([54,45,161,326],True),79:([387,35,576,354],False),89:([13,85,117,246],False),98:([371,117,439,293],True),113:([284,140,338,274],True),116:([366,123,443,357],True),134:([315,134,370,284],True),136:([419,70,550,341],False),157:([380,16,500,245],True),168:([528,124,581,221],False),173:([458,63,606,359],False)}
records=[];crops=[]
for index,(bbox,gate) in specs.items():
 o=rows[index-1];a=o['appearance'];rgb=Path(a['source_rgb']);image=Image.open(rgb).convert('RGB');path=OUT/(o['id']+'.jpg');image.crop(bbox).save(path,quality=96);crops.append(path)
 r=by[o['id']];prior={k:r.get(k) for k in ('reason_codes','review_status','source_frame')}
 name='门岗人员（疑似保安）' if gate else '行人／人员'
 description=('门厅岗位附近可见穿白色衬衫、深色长裤的人员；保安为依据着装与场景的待核实角色标签，未确认职业或个人身份。' if gate else '原始画面中可辨认的人员；记录巡检时的观测位置摘要，不代表当前实时位置。')
 review=dict(observation_id=o['id'],source_id=o['source_id'],source_rgb=str(rgb),source_rgb_sha256=sha(rgb),source_frame=a['source_frame'],thumbnail_bbox=bbox,
  accepted=True,review_scope='recognizable person in actual full source frame; corrected bbox rather than source depth fragment',previous_screen=prior,
  role='possible_gate_staff' if gate else 'person',role_confirmed=False,identity_confirmed=False)
 r.update(accepted=True,name_zh=name,derived_name_zh=name,derived_category='人员',description_zh=description,
  thumbnail_path=str(path),source_frame=a['source_frame'],quality_score=.86,visual_subtype='person',
  visual_review=review,review_status='reviewed_accepted',reason_codes=['explicit_source_rgb_review_person'],
  review_provenance=dict(scope='supplemental_source_image_review',file=str(OUT/'person-source-reviews.json')),
  thumbnail_caption='原帧复核的人员局部图；职业与跨期身份未确认')
 records.append(r)
newids={r['observation_id'] for r in records}
for o in rows:
 r=by[o['id']]
 if not r['accepted'] and 'explicit_visual_review_rejected' not in r.get('reason_codes',[]):
  r['previous_screen_reason_codes']=r.get('reason_codes',[])
  r['reason_codes']=['pending_visual_review'];r['review_status']='pending_person_source_review'
(OUT/'person-source-reviews.json').write_text(json.dumps(dict(records=[r['visual_review'] for r in records],candidate_count=175,restored_count=len(records)),ensure_ascii=False,indent=2))
old=np.load(LIVE/'unified-safety-appearance.npz',allow_pickle=False)
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import torch
from daaam.utils.embedding import CLIPHandler
torch.set_num_threads(2);model=CLIPHandler(model_name='ViT-B-16',pretrained='/home/jialianzheng/daaam-runtime/models/clip-verified/ViT-B-16-state.pt',device='cpu')
vectors=model.extract_image_features([Image.open(p).convert('RGB') for p in crops],batch_size=15)
features=OUT/'accepted-features.npz';np.savez_compressed(features,source_ids=np.concatenate([old['source_ids'],[r['source_id'] for r in records]]),observation_ids=np.concatenate([old['observation_ids'],[r['observation_id'] for r in records]]),embeddings=np.concatenate([old['embeddings'],np.asarray(vectors,dtype='float32')]),crop_paths=np.concatenate([old['crop_paths'],[str(p) for p in crops]]))
q['accepted_features']=str(features);q['accepted_features_sha256']=sha(features)
(OUT/'quality-decisions.json').write_text(json.dumps(q,ensure_ascii=False,indent=2))
for name in ('unified-safety-data.json','unified-safety-merge.sqlite3','unified-safety-validation.json'):
 target=OUT/('before-'+name)
 if not target.exists():shutil.copyfile(LIVE/name,target)
print('Restored',len(records),'reviewed person source observations')
