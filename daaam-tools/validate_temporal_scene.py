"""Behavioral checks for actual dated maps, source timestamps, and viewer/video endpoints."""
import argparse,json,time,subprocess,tempfile
from pathlib import Path
import requests
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8768);args=p.parse_args();base='http://127.0.0.1:'+str(args.port);checks=[]
status=requests.get(base+'/api/status',timeout=5).json();names=['20260827_151638','20260911_151539','20260914_111154'];assert status['sessions']==names and status['local_llm_ready'];checks.append(dict(kind='health',passed=True))
sessions=requests.get(base+'/api/sessions',timeout=10).json();index=json.loads((R/'temporal-index/records.json').read_text());by_id={r['id']:r for r in index};assert len(by_id)==len(index)
for row in index:
 for span in row['observation_intervals']:assert span['start_local'].startswith(row['capture_date']) and span['end_local'].startswith(row['capture_date'])
checks.append(dict(kind='recorded_interval_dates_and_unique_source_ids',passed=True,records=len(index),records_with_intervals=sum(bool(x['observation_intervals']) for x in index)))
cases=[('最新录制中玻璃门在哪里？',[names[-1]]),('8月27日的玻璃门在哪里？',[names[0]]),('9月11日什么时候看到棕榈树？',[names[1]]),('对比历史和最新录制中的花盆',names),('9月14日之前的玻璃门在哪里？',names[:-1]),('最新录制里有哪些区域？',[names[-1]]),('最新录制中玻璃门在第几层？',[names[-1]]),('最新录制中的紫色独角兽雕像在哪里？',[names[-1]])]
for question,expected in cases:
 started=time.monotonic();response=requests.post(base+'/api/query',json={'question':question},timeout=180);response.raise_for_status();answer=response.json();passed=answer['selected_sessions']==expected and all(o['session_id'] in expected for o in answer['candidates']);ids=answer.get('selected_evidence_ids',[]);passed&=all(i in by_id and by_id[i]['session_id'] in expected for i in ids)
 for o in answer['candidates']:assert o['position_m']==by_id[o['id']]['position_m'] and o['observation_intervals']==by_id[o['id']]['observation_intervals']
 if question=='最新录制中玻璃门在哪里？':passed&=bool(ids)
 if question=='最新录制中的紫色独角兽雕像在哪里？':passed&=not ids
 checks.append(dict(kind='question',question=question,passed=bool(passed),elapsed_s=time.monotonic()-started,response=answer));print(question,passed,ids,flush=True)
for question in ['昨天的玻璃门在哪里？','9月10日的玻璃门在哪里？']:
 response=requests.post(base+'/api/query',json={'question':question},timeout=15);checks.append(dict(kind='unsupported_date',question=question,passed=response.status_code==400,response=response.json()))
row=next(r for r in index if r['session_id']==names[-1] and r['nearby_frame_index'] is not None);img=requests.get(base+'/frame',params={'session':row['session_id'],'index':row['nearby_frame_index']},timeout=10);checks.append(dict(kind='source_frame',passed=img.status_code==200 and img.content.startswith(b'\x89PNG')))
vid=requests.get(base+'/video/'+names[-1]+'.mp4',headers={'Range':'bytes=0-1023'},timeout=10);checks.append(dict(kind='video_byte_range',passed=vid.status_code==206 and len(vid.content)==1024 and vid.content[4:8]==b'ftyp'))
page=requests.get(base+'/',timeout=10);mesh=requests.get(base+'/map.html',timeout=20);checks.append(dict(kind='viewer_and_ui',passed=page.status_code==200 and '最新' in page.text and mesh.status_code==200 and all(s['capture_date'] in mesh.text for s in sessions)))
script=page.text.split('<script>')[1].split('</script>')[0]
with tempfile.NamedTemporaryFile(mode='w',suffix='.js') as f:
 f.write(script);f.flush();checked=subprocess.run(['node','--check',f.name],capture_output=True,text=True);checks.append(dict(kind='browser_script_syntax',passed=checked.returncode==0,error=checked.stderr))
merged=json.loads((R/'merged/merge-report.json').read_text());checks.append(dict(kind='native_merged_graph',passed=merged['native_loader_valid'] and merged['all_edge_endpoints_valid'] and merged['node_ids_unique']))
report=dict(checks=checks,passed=all(x['passed'] for x in checks),scope='Functional/date/source integrity checks only; not identity/change-detection ground truth or paper QA benchmark');(R/'temporal-validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print('checks',len(checks),'passed',report['passed'],flush=True);assert report['passed'],'Inspect temporal-validation.json'
