"""Finite offline baseline on the NEW complete seq0 graph; no downloads or API keys."""
import json,os,subprocess,time,traceback,shlex,signal,shutil,hashlib
from pathlib import Path
import psutil,requests
BASE=Path('/home/jialianzheng');R=BASE/'daaam-runtime/reproduction-20261104';O=BASE/'daaam-runtime/local-baseline-20261105';O.mkdir(exist_ok=True);WORK=O/'map';WORK.mkdir(exist_ok=True);TOOLS=BASE/'daaam-tools';SOURCE=BASE/'daaam-runtime/integrity-fix-20261105/full8213/map/out_20261105_012348';status={'pid':os.getpid(),'started_unix':time.time(),'stage':'preparing','completed':False,'model':'Qwen3-4B-Q4_K_M','source_complete_frames':8213,'paper_equivalent':False,'new_network_downloads':False,'embedding_gpu':4,'llm_gpu':5};children=[];peaks={}
def save(**kw):
 status.update(kw,updated_unix=time.time());p=O/'status.tmp';p.write_text(json.dumps(status,ensure_ascii=False,indent=2));p.replace(O/'status.json')
def sample():
 for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True).splitlines():
  i,m=map(int,line.split(','))
  if i in (4,5):peaks[str(i)]=max(peaks.get(str(i),0),m)
 status['sampled_total_gpu_peak_mib']=peaks.copy()
def wait(p,timeout):
 end=time.monotonic()+timeout
 while p.poll() is None:
  if time.monotonic()>end:raise TimeoutError('stage deadline')
  sample();save();time.sleep(2)
 if p.returncode:raise RuntimeError('stage process exit '+str(p.returncode))
def ros(name,command,timeout=1200):
 save(stage=name)
 with (O/(name+'.log')).open('w') as f:
  cmd='source '+str(R/'ros-runtime-env.sh')+'; export CUDA_VISIBLE_DEVICES=4; export DAAAM_LOCAL_ENDPOINT=http://127.0.0.1:18767/v1; export DAAAM_LOCAL_MAX_TOKENS=3072; export DAAAM_LOCAL_FORMAT_NOTE='+shlex.quote(' Provide a concise evidence summary in reasoning, at most 120 words. Do not repeat the question or list the whole map. Do not invent facts.')+'; '+command
  p=subprocess.Popen([str(R/'ros-shell.sh'),'-c',cmd],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
 children.append(p);wait(p,timeout)
try:
 if (O/'local-navqa-seq0.json').exists():raise RuntimeError('Refuse to overwrite existing baseline')
 audit=json.loads((BASE/'daaam-runtime/integrity-fix-20261105/full8213/frame-integrity-report.json').read_text());assert audit['passed'] and audit['expected_count']==8213
 save()
 for n in ['dsg.json','corrections.yaml','background_objects.yaml','pipeline_config.yaml','keyframe_annotations.yaml','performance_statistics.csv']:
  shutil.copy2(SOURCE/n,WORK/n)
 (O/'input-provenance.json').write_text(json.dumps({'source':str(SOURCE),'source_dsg_sha256':hashlib.sha256((SOURCE/'dsg.json').read_bytes()).hexdigest(),'input_frames':8213,'original_not_modified':True,'qa_reference':'public reconstructed seq0; not author-provided complete references'},indent=2))
 # Isolated larger-context local runtime; production8767 is unchanged.
 save(stage='starting_isolated_local_model')
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='5'
 with (O/'local-model.log').open('w') as f:
  llm=subprocess.Popen([str(BASE/'daaam-runtime/llama.cpp/build-cuda/bin/llama-server'),'-m',str(BASE/'daaam-runtime/models/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf'),'--host','127.0.0.1','--port','18767','--alias','Qwen3-4B-Q4_K_M','-ngl','99','-c','32768','--parallel','1','--jinja','--chat-template-kwargs','{"enable_thinking":false}','--flash-attn','on','-t','8','-b','512','-ub','256'],env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
 children.append(llm);session=requests.Session();session.trust_env=False;deadline=time.monotonic()+120
 while True:
  if llm.poll() is not None:raise RuntimeError('local model exited')
  try:
   if session.get('http://127.0.0.1:18767/health',timeout=2).status_code==200:break
  except requests.RequestException:pass
  if time.monotonic()>deadline:raise TimeoutError('model readiness')
  time.sleep(1)
 ros('sentence_embeddings','python3 '+str(R/'ros-ws/src/daaam/scripts/postprocess_scene_graph.py')+' --data-dir '+str(WORK)+' --sentence-model-name /home/jialianzheng/daaam-runtime/models/sentence-t5-xl')
 ros('region_clustering','ros2 launch daaam_ros cluster_places.launch.yaml interactive:=false data_dir:='+str(WORK),600)
 ros('local_region_summaries','python3 '+str(TOOLS/'summarize_clean_daaam_local.py')+' --data-dir '+str(WORK),1200)
 ros('local_30_questions','python3 '+str(TOOLS/'evaluate_clean_daaam_local.py')+' --graph '+str(WORK/'clustered_dsg_with_summaries.json')+' --output '+str(O/'local-navqa-seq0.json'),3600)
 q=json.loads((O/'local-navqa-seq0.json').read_text());save(stage='finished',completed=True,questions_attempted=q['questions_attempted'],questions_answered=q['questions_answered'],metrics=q['metrics'],finished_unix=time.time())
except Exception as e:save(stage='failed',error=repr(e),traceback=traceback.format_exc());print(traceback.format_exc(),flush=True)
finally:
 for p in children:
  if p.poll() is None:
   try:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=20)
   except ProcessLookupError:pass
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
 (O/'RESULTS.md').write_text('# 新完整seq0的小模型对照结果\n\n'+json.dumps(status,ensure_ascii=False,indent=2)+'\n\n仅本地4B量化模型、单序列、公开重建参考；可解析不等于正确，文字题仍需人工评分，非论文同协议成绩。\n')
 print(json.dumps(status,ensure_ascii=False),flush=True)
