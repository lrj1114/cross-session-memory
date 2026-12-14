"""Read-only source frame audit; writes only entrance-* review artifacts."""
import json,math
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path('/home/jialianzheng/park-memory/artifacts/online/static-campus-cleanup-20261117')
DATA=Path('/home/jialianzheng/daaam-runtime/unified-safety-20261114/unified-safety-data.json')
D=json.loads(DATA.read_text());door=[o for o in D['observations'] if o['category']=='门与出入口']
near=[o for o in door if o['shared_position'] and math.hypot(*o['shared_position'][:2])<12]
near.sort(key=lambda o:(o['session_id'],o['representative_frame']))
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12)
for page in range(math.ceil(len(near)/48)):
 rows=near[page*48:(page+1)*48];im=Image.new('RGB',(1920,6*177),(245,247,247));draw=ImageDraw.Draw(im)
 for j,o in enumerate(rows):
  source=Path('/home/jialianzheng/daaam-runtime/all-sessions-20261106')/o['session_id']/'droid-dataset/rgb'/f'{o["representative_frame"]:06d}.png'
  try:
   rgb=Image.open(source).convert('RGB');rgb.thumbnail((236,133));x=(j%8)*240;y=(j//8)*177;im.paste(rgb,(x,y));txt=f'{page*48+j:03d} {o["id"][-8:]} F{o["representative_frame"]}\n{o["session_id"]}\n'+','.join(f'{v:.1f}' for v in o['shared_position']);draw.multiline_text((x+2,y+133),txt,fill=(15,40,45),font=font)
  except Exception as e:draw.text(((j%8)*240,(j//8)*177),str(e)[:50],fill='red',font=font)
 im.save(ROOT/f'entrance-contact-{page+1}.jpg',quality=90)
(ROOT/'entrance-near-door-index.json').write_text(json.dumps(near,ensure_ascii=False,indent=2))
print(len(near), 'door source frames contact pages',math.ceil(len(near)/48))

# These decisions follow visual review of all four contact sheets, not a rule
# that every door keyword or every object near the origin is the same facility.
from collections import Counter
import hashlib,sqlite3
import numpy as np
excluded_indices={0:'原描述为冰箱，画面主要为门厅闸机，不作为玻璃门本体来源',21:'白色柜体/接待台误分类为门',26:'白色独立柜体误分类为门',64:'白色柜体误分类为门',99:'接待台/柜体误分类为门',125:'黑色垃圾桶摆动盖误分类为门',165:'仅见接待台及室内植物，未清楚拍到入口门主体'}
accepted=[o for i,o in enumerate(near) if i not in excluded_indices]
unlocated_id='obs-cf86fc1fdfbe5a239ab71ebf'
accepted.append(next(o for o in door if o['id']==unlocated_id))
accepted.sort(key=lambda o:(o['session_id'],o['representative_frame'],o['id']))
source_db=Path(D['meta']['source_registry']);conn=sqlite3.connect(source_db.as_uri()+'?mode=ro',uri=True)
source_rows={r['id']:r for payload, in conn.execute('SELECT payload FROM observations') if (r:=json.loads(payload))['id'] in {o['id'] for o in accepted}}
conn.close()
representative=next(o for o in accepted if o['session_id']=='20260911_151539' and o['representative_frame']==5533)
source_path=Path(source_rows[representative['id']]['rgb_path']);image=Image.open(source_path).convert('RGB');bbox=[198,56,527,239]
thumb=ROOT/'entrance-thumbnail.jpg';image.crop(bbox).save(thumb,quality=96)
context=ROOT/'entrance-context.jpg';image.save(context,quality=96)
positions=[o['shared_position'] for o in accepted if o['shared_position'] is not None]
position=np.median(np.asarray(positions),axis=0).round(5).tolist()
index={s['id']:i+1 for i,s in enumerate(sorted(D['sessions'],key=lambda s:s['first']))}
sessions=sorted({o['session_id'] for o in accepted})
coverage=[]
for sid in sessions:
 items=[o for o in accepted if o['session_id']==sid]
 coverage.append({'session_id':sid,'episode_number':index[sid],'observation_ids':[o['id'] for o in items],
                  'record_count':len(items),'frames':sorted({o['representative_frame'] for o in items}),
                  'coverage_reason':'已检查源RGB，入口旋转玻璃门、相邻门扇或固定门框可辨认；属于同一巡检起点门厅，不以轨迹碎片数计次数。'})
near_excluded=[{'observation_id':near[i]['id'],'entity_id':near[i]['entity_id'],'source_frame':near[i]['representative_frame'],'session_id':near[i]['session_id'],'reason':reason} for i,reason in sorted(excluded_indices.items())]
other_building=next(o for o in door if o['id']=='obs-4eafd1119836bd98652eca1a')
car=next(o for o in door if o['id']=='obs-1353656555b6b2d3754bbae0')
bad=next(o for o in D['observations'] if o['id']=='obs-c46bfa80b694fda2efd19ce3')
members=[]
for o in accepted:
 raw=source_rows[o['id']]
 members.append({'observation_id':o['id'],'entity_id':o['entity_id'],'source_id':o['source_id'],'session_id':o['session_id'],
                 'source_graph':raw['source_graph'],'native_object_id':raw.get('native_object_id'),'source_rgb':raw['rgb_path'],
                 'source_frame':o['representative_frame'],'shared_position':o['shared_position'],'shared_region_id':o['region_id'],
                 'source_region_name':o['source_region_name'],
                 'membership_reason':'原RGB核对为同一入口整体的门扇/旋转门/门框/把手来源；设施整体合并，无需声称每个碎片是同一门扇。' if o['shared_position'] is not None else '原RGB清楚显示同一入口，但此条原坐标不可靠；仅作设施历史照片，不用于计算位置。'})
manifest={'id':'facility-start-entrance','name_zh':'起点门厅入口（整体）',
          'description_zh':'巡检起点的主楼玻璃门厅入口，包含旋转玻璃门、相邻玻璃门扇及固定门框，作为一处完整设施记录。不同门扇、把手与重复轨迹归入整体历史，不再作为大量独立门实体。',
          'category':'门与出入口','entity_scope':'facility','identity_status':'user_authorized_facility_group',
          'observation_ids':[o['id'] for o in accepted],'source_entity_ids':sorted({o['entity_id'] for o in accepted}),
          'session_ids':sessions,'session_count':len(sessions),'position':position,'coordinate_frame':D['meta']['coordinate_frame'],
          'thumbnail_path':str(thumb),'thumbnail_source_observation_id':representative['id'],
          'thumbnail_source_frame':representative['representative_frame'],'thumbnail_pixel_bbox':bbox,
          'thumbnail_source_rgb':str(source_path),'thumbnail_source_size':list(image.size),'context_path':str(context),
          'thumbnail_note':'原RGB手工核对的整个玻璃门厅入口裁剪；正面、无人员遮挡、不使用灰底/碎片3D框图。',
          'coverage':coverage,'members':members,
          'audit':{'source_data':str(DATA),'source_registry':str(source_db),'source_observation_count':len(D['observations']),
                   'source_door_count':len(door),'reviewed_near_origin_door_count':len(near),'accepted_located_count':len(positions),
                   'accepted_unlocated_count':1,'independent_recording_count':len(sessions),
                   'coordinate_review':'共享坐标原点12米内的候选逐帧核对；此空间门槛仅用于本次审阅，不作为今后自动合并规则。R01/R09等参考区有覆盖交叠，不能据区域名判定所有门为同一入口。',
                   'position_method':'已核对入口成员中有原始共享坐标的159条来源坐标中位数，近似设施标记；未定位来源不参加计算，原记录及坐标不回写。',
                   'position_bounds':{'min':np.min(positions,axis=0).tolist(),'max':np.max(positions,axis=0).tolist()},
                   'inclusion_decision':'用户明确要求起点门按完整门厅设施合并；此为人工核对的设施级归属，允许同一帧看到多个门扇，不声称其为同一门扇实例。',
                   'near_origin_excluded':near_excluded,
                   'other_door_observation_ids_not_in_this_facility':[o['id'] for o in door if o['id'] not in {x['id'] for x in accepted}],
                   'do_not_merge_examples':[
                       {'observation_id':other_building['id'],'reason':'R03另一栋沿路建筑的蓝横条玻璃门，距起点较远，源图已核对为独立真实门，不归本门厅。','source_frame':other_building['representative_frame'],'session_id':other_building['session_id']},
                       {'observation_id':car['id'],'reason':'R04停车路段白色轿车车门把手，虽未描述vehicle仍非建筑入口。','source_frame':car['representative_frame'],'session_id':car['session_id']},
                       {'observation_id':bad['id'],'reason':'用户坏例：入口内侧闸机/隔离设施，源图人物遮挡，投影碎片不能当作整扇门缩略图；本次不纳入玻璃门本体，供质量层剔除/上下文留档。','source_frame':bad['representative_frame'],'session_id':bad['session_id']}],
                   'all_source_graphs_exist':all(Path(r['source_graph']).exists() for r in members),
                   'source_rgb_sha256':hashlib.sha256(source_path.read_bytes()).hexdigest(),
                   'source_rgb_unchanged':True}}
(ROOT/'entrance-records.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print('canonical',manifest['id'],'accepted',len(accepted),'sessions',len(sessions),'position',position,'representative',representative['id'])
