"""Finite 40-minute status mirror for the two actual comparison jobs."""
from pathlib import Path
import json,time
O=Path('/home/jialianzheng/daaam-runtime/odometry-comparison-20261106');G=O.parent/'multi-session-20261031/technical-guide';deadline=time.monotonic()+2400
while time.monotonic()<deadline:
 rows=[]
 for name in ['rgbd-full-v1','rgbdi-full-v1']:
  p=O/name/'status.json'
  try:rows.append(json.loads(p.read_text()))
  except Exception:rows.append({'label':name,'stage':'waiting'})
 d={'runs':rows,'no_ground_prior':True,'same_rgbd_frames':5997,'same_resolution':[640,360],'same_playback_pace':1.,'performance_note':'按原始录制节奏回放；墙钟含等待，不作为最大处理FPS','updated_unix':time.time()};p=O/'comparison.json'
 if p.exists():d['comparison']=json.loads(p.read_text())
 q=G/'成熟里程计对照状态.json';tmp=q.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2));tmp.replace(q)
 if all(r['stage'] in ['complete','failed'] for r in rows) and 'comparison' in d:break
 time.sleep(10)
