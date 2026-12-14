from pathlib import Path
from collections import Counter
import hashlib,json,shutil
from PIL import Image,ImageDraw
import numpy as np

ROOT=Path('/home/jialianzheng/park-memory')
OUT=ROOT/'artifacts/online/static-campus-fire-group-20261117'
source=json.loads((ROOT/'artifacts/online/static-campus-20261117/before-unified-safety-data.json').read_text())
rows=json.loads((OUT/'entrance-fire-records.json').read_text())
members=[r for r in rows if r['session_id'] in ('20260911_151539','20260914_111154')]
assert len(members)==27
points=json.loads((OUT/'count-point-proposals.json').read_text())
points[0]['points']=points[0]['points'][:28]
counts=[]
ids={'20260911_151539':'obs-d9dabf5076624c4d4f3793b4','20260914_111154':'obs-2cbe94a38e08ba215395ba78'}
for scene in points:
 session,frame=scene['session_id'],scene['frame'];oid=ids[session]
 row=next(r for r in members if r['id']==oid)
 objs=json.loads((Path('/home/jialianzheng/daaam-runtime/pose-repair-20261111/quality')/session/'objects.json').read_text())
 obj=next(o for o in objs if o['id']==row['source_id'])
 at=obj['observation_timestamps'][obj['frame_ids'].index(frame)]
 rgb=Path('/home/jialianzheng/daaam-runtime/all-sessions-20261106')/session/'droid-dataset/rgb'/f'{frame:06d}.png'
 image=Image.open(rgb).convert('RGB');base=OUT/(session+'-count-source.jpg');image.save(base,quality=96)
 annotated=image.copy();draw=ImageDraw.Draw(annotated)
 for i,(x,y) in enumerate(scene['points'],1):
  draw.ellipse((x-2,y-2,x+2,y+2),fill='cyan',outline='black')
  draw.text((x-3,y+3 if i%2 else y-13),str(i),fill='cyan',stroke_width=1,stroke_fill='black')
 annotated_path=OUT/(session+'-count-proof.jpg');annotated.save(annotated_path,quality=96)
 counts.append(dict(observation_id=oid,session_id=session,source_frame=frame,observed_at=at,
  status='lower_bound',value=len(scene['points']),complete_group_visible=False,
  marked_centers=scene['points'],source_rgb=str(rgb),source_rgb_sha256=hashlib.sha256(rgb.read_bytes()).hexdigest(),
  image_path=str(base),annotated_image_path=str(annotated_path),
  note_zh='只计当前原帧中逐个标出的真实灭火器，不计玻璃倒影，不累加不同帧；遮挡与分辨率限制下的可见下限。'))
thumb=OUT/'entrance-fire-group-overview.jpg'
image=Image.open(counts[0]['source_rgb']).convert('RGB');image.crop((268,118,632,204)).save(thumb,quality=96)
old_manifest=json.loads(Path('/home/jialianzheng/daaam-runtime/unified-safety-20261114/unified-facility-definition.json').read_text())
group=dict(id='group-entrance-fire-extinguishers',name_zh='门口灭火器存放组',category='消防设施',
 entity_scope='equipment_group',identity_authority='user_defined_storage_group_scope',
 identity_label='按同一门厅存放区域整合跨期历史；组内灭火器不逐只确认身份。',
 description_zh='主玻璃门厅外沿墙存放的灭火器组，包含紧邻门边的器材；按存放区域记录为一组，数量按各期同帧可辨认个体记录。',
 observation_ids=[r['id'] for r in members],position=np.median([r['shared_position'] for r in members],axis=0).round(5).tolist(),
 thumbnail_path=str(thumb),thumbnail_source_observation_id=ids['20260911_151539'],thumbnail_source_frame=5580,
 thumbnail_caption='门口灭火器存放组整体；数量下限见逐期原帧标注',
 count_observations=counts,membership_rule=dict(
  scope='Same entrance-front storage area reviewed in source RGB; includes the adjacent row and near-door cylinders.',
  source_registry=source['meta'].get('source_registry'),
  source_observation_count=27,recordings=2,position_method='median of reviewed member source coordinates; original coordinates unchanged',
  individual_identity_confirmed=False,excluded='Indoor fire cabinet/alarm at [2.5,-3,0.6], hydrants, other storage sites, and reflections are excluded.'),
 member_reviews=[dict(observation_id=r['id'],source_entity_id=r['entity_id'],session_id=r['session_id'],source_frame=r['representative_frame'],
  original_crop=r['appearance_record']['crop_path'],review='Visible cylinders or adjacent part of the same entrance-front storage group; not an independently counted member.') for r in members])
manifest={**old_manifest,'equipment_groups':[group]}
(OUT/'facilities-and-equipment-groups.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
(OUT/'group-review-summary.json').write_text(json.dumps(dict(id=group['id'],source_observations=len(members),by_session=dict(Counter(r['session_id'] for r in members)),
 count_facts=[{k:f[k] for k in ('session_id','value','status','source_frame')} for f in counts],
 original_positions_preserved=True,other_fire_sites_excluded=True),ensure_ascii=False,indent=2))
for name in ['unified-safety-data.json','unified-safety-merge.sqlite3','unified-safety-validation.json']:
 dst=OUT/('before-'+name)
 if not dst.exists():shutil.copyfile(Path('/home/jialianzheng/daaam-runtime/unified-safety-20261114')/name,dst)
print(json.dumps(dict(observations=27,sessions=2,counts=[(f['session_id'],f['value'],f['status']) for f in counts]),ensure_ascii=False))
