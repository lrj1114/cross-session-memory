"""Source RGB reviewed side-building facility; original memory remains read-only."""
from pathlib import Path
import json,sqlite3,hashlib
from PIL import Image
import numpy as np
ROOT=Path('/home/jialianzheng/park-memory/artifacts/online/static-campus-cleanup-20261117')
rows=json.loads((ROOT/'entrance-other-building-index.json').read_text())
# Three nearby captions target moving vehicles / unsupported wooden-door detail,
# rather than the fixed glass entry frontage seen elsewhere in the same frame.
excluded={3:'模型描述的主体是minivan，不能作为建筑入口',10:'描述木门但原图是停车与远处建筑，没有对应木门主体',44:'模型主体是white caravan，不是建筑入口'}
accepted=[o for i,o in enumerate(rows) if i not in excluded]
D=json.load(open('/home/jialianzheng/daaam-runtime/unified-safety-20261114/unified-safety-data.json'))
source_db=Path(D['meta']['source_registry']);db=sqlite3.connect(source_db.as_uri()+'?mode=ro',uri=True)
wanted={o['id'] for o in accepted};raws={r['id']:r for payload, in db.execute('SELECT payload FROM observations') if (r:=json.loads(payload))['id'] in wanted};db.close()
representative=rows[41];source=Path(raws[representative['id']]['rgb_path']);image=Image.open(source).convert('RGB');bbox=[266,0,450,188]
thumb=ROOT/'entrance-other-building-thumbnail.jpg';image.crop(bbox).save(thumb,quality=97)
context=ROOT/'entrance-other-building-context.jpg';image.save(context,quality=96)
# These source views show the actual central entry aperture, rather than using the
# more numerous adjacent fixed-window centroids to displace its marker by ~8 m.
position_indices=[21,22,29,30,31,38,39,41,45,48,49]
position_members=[rows[i] for i in position_indices];position=np.median([o['shared_position'] for o in position_members],axis=0).round(5).tolist()
index={s['id']:i+1 for i,s in enumerate(sorted(D['sessions'],key=lambda s:s['first']))};sessions=sorted({o['session_id'] for o in accepted})
coverage=[]
for sid in sessions:
 items=[o for o in accepted if o['session_id']==sid]
 coverage.append({'session_id':sid,'episode_number':index[sid],'observation_ids':[o['id'] for o in items],
                  'source_frames':sorted({o['representative_frame'] for o in items}),
                  'coverage_reason':'原RGB中同一低层侧楼的屋檐、白色立柱、蓝条玻璃立面/中央入口与前方草坪路缘能相互对照；与巡检起点旋转门建筑不同。'})
facility={'id':'facility-side-building-glass-entrance','name_zh':'R03侧楼玻璃入口立面（整体）',
          'description_zh':'路线另一侧低层建筑的蓝条玻璃入口立面，中央入口及相邻固定玻璃门窗/门框按一个设施整体展示。这不是起点的旋转玻璃门厅，也不表示每块蓝条玻璃都是可开关的门扇。',
          'category':'门与出入口','entity_scope':'facility','identity_status':'source_rgb_reviewed_facility_group',
          'observation_ids':[o['id'] for o in accepted],'source_entity_ids':sorted({o['entity_id'] for o in accepted}),
          'session_ids':sessions,'session_count':len(sessions),'position':position,'coordinate_frame':D['meta']['coordinate_frame'],
          'thumbnail_path':str(thumb),'thumbnail_source_observation_id':representative['id'],
          'thumbnail_source_frame':representative['representative_frame'],'thumbnail_pixel_bbox':bbox,
          'thumbnail_source_rgb':str(source),'thumbnail_source_size':list(image.size),'context_path':str(context),
          'thumbnail_note':'原RGB中央玻璃入口整体裁剪，避开左侧行人；原图上下文保留蓝条门窗、立柱和屋檐供复核。',
          'coverage':coverage,
          'members':[{'observation_id':o['id'],'entity_id':o['entity_id'],'source_id':o['source_id'],'session_id':o['session_id'],
                      'source_graph':raws[o['id']]['source_graph'],'native_object_id':raws[o['id']].get('native_object_id'),
                      'source_rgb':raws[o['id']]['rgb_path'],'source_frame':o['representative_frame'],
                      'shared_position':o['shared_position'],'shared_region_id':o['region_id'],
                      'membership_reason':'核对为同一侧楼蓝条玻璃入口立面整体的来源；相邻固定玻璃片不再单列成门实体。'} for o in accepted],
          'audit':{'candidate_near_side_building_count':len(rows),'accepted_count':len(accepted),'source_registry':str(source_db),
                   'independent_recording_count':len(sessions),'automatic_global_door_merge':False,
                   'scope':'仅此低层建筑的中央玻璃入口及紧邻固定玻璃立面；不包含所有门、停车车门、远处其他建筑。',
                   'position_method':'11条完整原图显示中央真实入口的成员坐标中位数；其余立面片段保留为整体证据，不用窗片偏移整体门位置。',
                   'position_observation_ids':[o['id'] for o in position_members],
                   'excluded_nearby_records':[{'observation_id':rows[i]['id'],'reason':reason} for i,reason in excluded.items()],
                   'source_rgb_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                   'all_source_graphs_exist':all(Path(raws[o['id']]['source_graph']).exists() for o in accepted),
                   'coverage_warning':'仅记录20期源图支持的入口立面覆盖，不为凑满26期补关联；成员是设施级上下文，不等同于49次不同实物。'}}
(ROOT/'entrance-other-facilities.json').write_text(json.dumps({'facilities':[facility]},ensure_ascii=False,indent=2))
print('other accepted',len(accepted),'sessions',len(sessions),'position',position,'source',representative['id'])
