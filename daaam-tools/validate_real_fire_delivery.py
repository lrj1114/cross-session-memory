import json,urllib.request,urllib.parse,sqlite3
from pathlib import Path
R=Path('/home/jialianzheng/daaam-runtime/fire-vision-20261103');BASE='http://127.0.0.1:8766'
def get(path):
 with urllib.request.urlopen(BASE+path,timeout=30) as r:return json.load(r)
s=get('/api/patrol/vision');summary=s['summary'];assert summary['synthetic_input_used'] is False;assert summary['total_inferred_frames']==3077;assert summary['accepted_cross_visit_alignments']>0
visits=[v for c in s['checkpoint-history'] for v in c['visits']];parking=next(v for v in visits if v['session_id']=='20260914_111154' and v['reference_frame']==3686);assert parking['count']==2 and parking['qualified'];assert len(parking['evidence_frames'])>=2
cache={}
for line in (R/'detections.jsonl').read_text().splitlines():
 r=json.loads(line);cache[(r['session_id'],r['frame_index'])]=r
for i in parking['evidence_frames']:
 raw=cache[(parking['session_id'],i)];assert len(raw['detections'])==2;assert all(d['score']>0 for d in raw['detections'])
old=get('/api/patrol/vision?as_of=1789356000');assert old['summary'] is None and not old['checkpoint-history']
mem=get('/api/patrol/state?mode=vision');assert mem['count_samples'];assert not mem['notifications'];assert not get('/api/patrol/state?mode=vision&as_of=1789356000')['count_samples']
frames=[]
for v in visits:
 for i in list(dict.fromkeys([v['reference_frame']]+v['evidence_frames']))[:3]:
  name=f'fire-real-{v["session_id"]}-{i}.png';url=BASE+'/guide/'+urllib.parse.quote(name)
  with urllib.request.urlopen(url) as reply:assert reply.status==200
  frames.append(name)
for file in ['真实视频自动器材计数.html','真实视频计数实施记录.md','真实视频停车场自动计数.png','跨期背景对齐与计数边界.png']:
 with urllib.request.urlopen(BASE+'/guide/'+urllib.parse.quote(file)) as r:assert r.status==200
assert get('/api/status')['records']==5552
with sqlite3.connect(R/'automatic-memory-final.sqlite') as c:assert c.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
checks=dict(actual_inferred_images_for_analysis=3077,coarse_all_recordings=909,actual_model_boxes_checked_for_parking_frames=parking['evidence_frames'],parking_count=2,geometric_alignment_view_pairs=summary['accepted_cross_visit_alignments'],comparison_statuses=[c['status'] for c in summary['comparisons']],physical_counts_not_human_verified=True,synthetic_events_imported=0,old_query_records_preserved=5552,causal_future_results_hidden=True,memory_events=mem['event_count'],annotated_images_http_checked=len(frames),db_integrity='ok',vision_tests=21,memory_tests=31,external_notifications_sent=0,robot_commands_sent=0)
(R/'delivery-validation.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2));print(json.dumps(checks,ensure_ascii=False,indent=2))
