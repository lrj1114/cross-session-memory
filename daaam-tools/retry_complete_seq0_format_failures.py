"""One bounded retry of first-pass format failures, preserving all original attempts."""
import json,os,subprocess,time,signal,shlex,math,traceback
from pathlib import Path
import requests
B=Path('/home/jialianzheng');R=B/'daaam-runtime/reproduction-20261104';O=B/'daaam-runtime/local-baseline-20261105';T=B/'daaam-tools';jobs=[];state={'stage':'retry_failed_questions','completed':False,'started_unix':time.time(),'maximum_retries_per_failed_question':1,'pid':os.getpid()}
def save(**kw):
 state.update(kw,updated_unix=time.time());p=O/'retry-status.tmp';p.write_text(json.dumps(state,ensure_ascii=False,indent=2));p.replace(O/'retry-status.json')
try:
 q=json.loads((O/'local-navqa-seq0.json').read_text());ids=[r['id'] for r in q['rows'] if r['status']=='failed'];assert len(q['rows'])==30;state['first_pass_attempted']=30;state['first_pass_answered']=q['questions_answered'];state['retry_ids']=ids;save()
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='5'
 cmd=[str(B/'daaam-runtime/llama.cpp/build-cuda/bin/llama-server'),'-m',str(B/'daaam-runtime/models/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf'),'--host','127.0.0.1','--port','18767','--alias','Qwen3-4B-Q4_K_M','-ngl','99','-c','32768','--parallel','1','--jinja','--chat-template-kwargs','{"enable_thinking":false}','--flash-attn','on','-t','8','-b','512','-ub','256']
 with (O/'retry-local-model.log').open('w') as f:server=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
 jobs.append(server);s=requests.Session();s.trust_env=False;deadline=time.monotonic()+120
 while True:
  if server.poll() is not None:raise RuntimeError('retry server exited')
  try:
   if s.get('http://127.0.0.1:18767/health',timeout=2).status_code==200:break
  except requests.RequestException:pass
  if time.monotonic()>deadline:raise TimeoutError('retry server readiness')
  time.sleep(1)
 prefix='source '+str(R/'ros-runtime-env.sh')+'; export CUDA_VISIBLE_DEVICES=4; export DAAAM_LOCAL_ENDPOINT=http://127.0.0.1:18767/v1; export DAAAM_LOCAL_BOUND_FORMAT=1; export DAAAM_LOCAL_MAX_TOKENS=3072; '
 command='python3 '+str(T/'evaluate_clean_daaam_local.py')+' --graph '+str(O/'map/clustered_dsg_with_summaries.json')+' --output '+str(O/'local-navqa-failed-retry.json')+' --only-ids '+shlex.quote(','.join(ids))
 with (O/'retry-questions.log').open('w') as f:p=subprocess.Popen([str(R/'ros-shell.sh'),'-c',prefix+command],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
 jobs.append(p);code=p.wait(timeout=900)
 if code:raise RuntimeError('retry evaluation exited '+str(code))
 retry=json.loads((O/'local-navqa-failed-retry.json').read_text());lookup={r['id']:r for r in retry['rows']};rows=[]
 for first in q['rows']:
  if first['id'] in lookup:
   row=dict(lookup[first['id']]);row['first_pass_status']=first['status'];row['first_pass_error']=first.get('error');row['retried_after_format_adapter_fix']=True
  else:row=dict(first);row['retried_after_format_adapter_fix']=False
  rows.append(row)
 metrics={}
 for cat in ['ALL','SHORT','MEDIUM','LONG']:
  group=[r for r in rows if cat=='ALL' or r['length_category']==cat];e={'attempted':len(group),'answered':sum(r['status']=='answered' for r in group)};binary=[r for r in group if r['type']=='binary'];e['binary_questions']=len(binary)
  if binary:e['binary_accuracy_failures_count_wrong']=sum(r.get('errors',{}).get('binary_iscorrect',0) for r in binary)/len(binary)
  for label,keys in [('position_error_m',['position_error']),('temporal_error_min',['time_error','duration_error'])]:
   values=[float(r['errors'][k]) for r in group for k in keys if k in r.get('errors',{}) and math.isfinite(float(r['errors'][k]))];e[label+'_valid_answers']=len(values)
   if values:e[label+'_mean_on_valid_answers']=sum(values)/len(values)
  metrics[cat]=e
 final={**q,'rows':rows,'metrics':metrics,'questions_attempted':30,'questions_answered':sum(r['status']=='answered' for r in rows),'first_pass_answered':q['questions_answered'],'retry_attempts':len(ids),'first_pass_file':'local-navqa-seq0.json','retry_file':'local-navqa-failed-retry.json','position_reference_note':'Observer position of public caption segments; not measured object centroid. Not a surveyed localization accuracy.','format_repair':'Append explicit final user turn to avoid assistant-prefill grammar failure; bound JSON strings to1200characters. Only failed questions retried once.'}
 (O/'local-navqa-seq0-final.json').write_text(json.dumps(final,ensure_ascii=False,indent=2));save(stage='finished',completed=True,questions_attempted=30,questions_answered=final['questions_answered'],metrics=metrics,finished_unix=time.time())
except Exception as e:save(stage='failed',error=repr(e),traceback=traceback.format_exc());print(traceback.format_exc(),flush=True)
finally:
 for p in jobs:
  if p.poll() is None:
   try:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=20)
   except ProcessLookupError:pass
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
 print(json.dumps(state,ensure_ascii=False),flush=True)
