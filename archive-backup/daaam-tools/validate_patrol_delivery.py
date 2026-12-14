"""Validate deployed causal endpoints without modifying real review records."""
import json,time,urllib.request,urllib.parse,urllib.error
from pathlib import Path
ROOT=Path('/home/jialianzheng/daaam-runtime/patrol-memory-20261102');BASE='http://127.0.0.1:8766'
def get(path):
 with urllib.request.urlopen(BASE+path,timeout=30) as r:return json.load(r)
checks={};state=get('/api/patrol/state?mode=real');assert state['observation_count']==5552;assert len(state['notifications'])==0;checks['real_observations']=5552;checks['real_false_missing_alerts']=0
states={}
for t,notices in [(9,0),(11,0),(12,0),(21,0),(22,1),(32,1),(72,1)]:
 s=get('/api/patrol/state?mode=controls&as_of='+str(t));assert len(s['notifications'])==notices;assert all(r['event_time']<=t and r['available_at']<=t for name in ['rules','count_samples','state_history','notifications','robot_tasks'] for r in s[name]);states[str(t)]=dict(events=s['event_count'],notifications=len(s['notifications']))
 if t==9:assert s['event_count']==1
 if t==11:assert not s['state_history']
checks['causal_controls']=states
s=get('/api/patrol/search?mode=real&as_of=1&q=fire');assert not s['matches'];checks['future_search_rejected']=True
s=get('/api/patrol/search?mode=real&q=fire');assert s['matches'];checks['current_search_matches']=len(s['matches'])
q=urllib.parse.urlencode(dict(mode='real',checkpoint='parking_fire_candidate',visit='20260914_111154'));d=get('/api/patrol/decision?'+q);assert d['status']=='needs_rule_confirmation';checks['real_decision_status']=d['status']
for path in ['/api/patrol/state?mode=bad','/api/patrol/state?mode=real&as_of=nan']:
 try:get(path);raise AssertionError('invalid request accepted')
 except urllib.error.HTTPError as e:assert e.code==400
req=urllib.request.Request(BASE+'/api/patrol/review',data=b'{}',headers={'Content-Type':'application/json'},method='POST')
try:urllib.request.urlopen(req);raise AssertionError('implicit review accepted')
except urllib.error.HTTPError as e:assert e.code==400
checks['invalid_requests_rejected']=3
for name in ['巡检记忆与异常回放.html']:
 with urllib.request.urlopen(BASE+'/guide/'+urllib.parse.quote(name)) as r:assert r.status==200
assert '巡检记忆' in urllib.request.urlopen(BASE).read().decode();checks['ui_link_and_page']=True
# Production temporal retrieval and the old names still load.
old=get('/api/status');assert old['records']==5552 and old['agent_available'];checks['existing_query_service_preserved']=True
(ROOT/'http-validation.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2));print(json.dumps(checks,ensure_ascii=False,indent=2))
