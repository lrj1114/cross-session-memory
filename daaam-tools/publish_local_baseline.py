"""Publish a finite run's concise read-only status; stops when the experiment ends."""
import json,time
from pathlib import Path
ROOT=Path('/home/jialianzheng/daaam-runtime/local-baseline-20261105');OUT=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/technical-guide/小模型基线进度与结果.json')
for _ in range(3600):
 s=json.loads((ROOT/'status.json').read_text())
 if (ROOT/'retry-status.json').exists():s.update(json.loads((ROOT/'retry-status.json').read_text()))
 result={'status':s,'rows':[]}
 p=ROOT/('local-navqa-seq0-final.json' if (ROOT/'local-navqa-seq0-final.json').exists() else 'local-navqa-seq0.json')
 if p.exists():
  q=json.loads(p.read_text());result['questions_attempted']=q['questions_attempted'];result['questions_answered']=q['questions_answered'];result['metrics']=q.get('metrics',{});result['first_pass_answered']=q.get('first_pass_answered',q['questions_answered']);result['retry_attempts']=q.get('retry_attempts',0);result['rows']=[{k:v for k,v in r.items() if k in ['id','type','length_category','question','status','prediction','errors','error','wall_seconds']} for r in q['rows']]
 p=ROOT/'semantic-audit.json'
 if p.exists():result['semantic_audit']=json.loads(p.read_text())
 tmp=OUT.with_suffix('.tmp');tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2));tmp.replace(OUT)
 if s['stage'] in ['finished','failed']:break
 time.sleep(2)
