"""Finite, detached official ROS seq0 mapping -> embeddings -> regions -> local QA.
Checkpointed logs/status survive client disconnect. No network dataset download here.
"""
import csv,json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
import psutil
R=Path('/home/jialianzheng/daaam-runtime/reproduction-20261104'); TOOLS=Path('/home/jialianzheng/daaam-tools'); RUN=R/'runs/ros-seq0-pe-full-reliable'; RUN.mkdir(parents=True,exist_ok=True)
status={'stage':'waiting_verified_pe_weights','started_unix':time.time(),'completed':False,'strict_single_gpu':False,'gpu_devices':[0,1],'qa_embedding_gpu':4,'local_llm_gpu':3,'transport_config':'reliable bag topics + TF max_tries50 + clock tail5s','playback_rate':0.5,'input_frames':8213,'paper_table1_equivalent':False,'exact_gpt_evaluation':'not attempted; user has no API service','questions_scored':0,'pid':os.getpid()}
children=[];peak={}; started=time.monotonic()
def save(**kwargs):
 status.update(kwargs,updated_unix=time.time());p=R/'status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(status,ensure_ascii=False,indent=2));t.replace(p)
def sample():
 try:
  lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=5).splitlines()
  records=[]
  for line in lines:
   idx,mem,util=[int(x.strip()) for x in line.split(',')]
   if idx not in (0,1,3,4):continue
   peak[str(idx)]=max(peak.get(str(idx),0),mem);records.append({'gpu':idx,'used_mib':mem,'util_percent':util})
  with (R/'logs/full-gpu-samples.jsonl').open('a') as f:f.write(json.dumps({'unix':time.time(),'stage':status['stage'],'gpus':records})+'\n')
 except Exception:pass
 status['gpu_peak_total_used_mib']=dict(peak)
def spawn(name,cmd):
 f=(R/'logs'/name).open('w');p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);f.close();children.append(p);return p
def ros(command,name,timeout=1800):
 p=spawn(name,[str(R/'ros-shell.sh'),'-c','source '+str(R/'ros-runtime-env.sh')+'; '+command]);wait(p,timeout);return p.returncode
def wait(p,timeout):
 end=time.monotonic()+timeout
 while p.poll() is None:
  if time.monotonic()>end:raise TimeoutError('Process deadline exceeded '+str(p.pid))
  sample();save();time.sleep(2)
 if p.returncode:raise RuntimeError('Process failed '+str(p.pid)+' code '+str(p.returncode))
try:
 save()
 proof=R/'models/PE-Core-L14-336/verification.json'
 end=time.monotonic()+3600
 while not proof.exists():
  if time.monotonic()>end:raise TimeoutError('PE download did not verify within one hour')
  save();time.sleep(5)
 # The downloader has verified the exact SHA256 before writing this file.
 status['pe_weight_verification']=json.loads(proof.read_text())
 cfg=(R/'config/coda-pt-smoke.launch.yaml').read_text().replace('/runs/ros-smoke300','/runs/ros-seq0-pe-full-reliable')
 (R/'config/coda-pe-full-reliable.launch.yaml').write_text(cfg)
 config=(R/'config/clean-smoke.yaml').read_text().replace('selectframe_clip_model_name: ViT-B-16','selectframe_clip_model_name: PE-Core-L14-336').replace('selectframe_clip_backend: openclip','selectframe_clip_backend: pe').replace('selectframe_clip_model_dataset: /home/jialianzheng/daaam-runtime/models/clip-verified/ViT-B-16-state.pt','selectframe_clip_model_dataset: openai')
 (R/'config/clean-pe-full-reliable.yaml').write_text(config)
 command=(R/'run-ros-smoke.sh').read_text().split('ros2 launch ',1)[1].strip().replace('coda-pt-smoke.launch.yaml','coda-pe-full-reliable.launch.yaml').replace('coda_seq0_smoke300','coda_seq0_pe_full').replace('selectframe_clip_backend:=openclip','selectframe_clip_backend:=pe').replace('selectframe_clip_model_name:=ViT-B-16','selectframe_clip_model_name:=PE-Core-L14-336').replace('clean-smoke.yaml','clean-pe-full-reliable.yaml').replace('/runs/ros-smoke300','/runs/ros-seq0-pe-full-reliable')
 command += ' input_config_path:='+str(R/'config/coda-input-wait.yaml')
 save(stage='initializing_full_ros_mapping',mapping_started_unix=time.time())
 mapper=spawn('ros-pe-full-reliable.log',[str(R/'ros-shell.sh'),'-c','source '+str(R/'ros-runtime-env.sh')+'; cd '+str(R/'ros-ws/src/daaam')+'; ros2 launch '+command])
 # Wait for frontend readiness, without sending /clock (clock silence means end-of-bag).
 deadline=time.monotonic()+180
 while 'ROS components initialized' not in (R/'logs/ros-pe-full-reliable.log').read_text(errors='replace'):
  if mapper.poll() is not None:raise RuntimeError('Mapper exited before ROS subscriptions ready')
  if time.monotonic()>deadline:raise TimeoutError('Frontend startup deadline')
  sample();save();time.sleep(2)
 bag=next((R/'bags').glob('seq0-full_*'))
 ros('python3 '+str(TOOLS/'warmup_ros_bag_calibration.py')+' '+str(bag)+' --seconds 15','full-calibration-warmup.log',60)
 save(stage='mapping_full_seq0',replay_started_unix=time.time())
 player=spawn('ros-pe-full-reliable-play.log',[str(R/'ros-shell.sh'),'-c','source '+str(R/'ros-runtime-env.sh')+'; ros2 bag play '+str(bag)+' --delay 5 --clock 10 --rate 0.5 --qos-profile-overrides-path '+str(R/'config/reliable-bag.yaml')])
 clockholder=spawn('full-clock-tail-reliable.log',[str(R/'ros-shell.sh'),'-c','source '+str(R/'ros-runtime-env.sh')+'; python3 '+str(TOOLS/'hold_ros_clock_tail.py')+' --player-pid '+str(player.pid)])
 while player.poll() is None:
  if mapper.poll() is not None:raise RuntimeError('Mapper exited before complete replay')
  if time.monotonic()-started>6000:raise TimeoutError('Full replay deadline')
  log=(R/'logs/ros-pe-full-reliable.log').read_text(errors='replace');status['cv_frames_logged']=log.count('process_frame - execution time:')
  sample();save();time.sleep(5)
 if player.returncode:raise RuntimeError('Replay failed')
 save(stage='draining_and_saving',replay_finished_unix=time.time());wait(mapper,300)
 save(mapping_finished_unix=time.time())
 out=next(RUN.glob('out_*'));status['map_output_dir']=str(out)
 perf=list(csv.DictReader((out/'performance_statistics.csv').open()));status['frontend_statistics']=next(x for x in perf if x['operation']=='process_frame')
 native=list(csv.DictReader((RUN/'hydra/timing/active_window_all_timing_raw.csv').open()));status['native_geometry_timing_entries']=len(native)
 status['mesh_bytes']=(RUN/'hydra/backend/mesh.ply').stat().st_size
 # Measure map outputs before postprocessing. Numbers are fragment nodes, not verified physical instances.
 data=json.loads((out/'dsg.json').read_text());from collections import Counter
 counts=Counter(chr(int(n['id'])>>56) for n in data['nodes']);status['map_node_prefix_counts']=dict(counts);del data
 save(stage='sentence_embedding_postprocess')
 ros('export CUDA_VISIBLE_DEVICES=4; python3 '+str(R/'ros-ws/src/daaam/scripts/postprocess_scene_graph.py')+' --data-dir '+str(out)+' --sentence-model-name /home/jialianzheng/daaam-runtime/models/sentence-t5-xl','full-postprocess.log',1200)
 save(stage='official_region_clustering')
 ros('ros2 launch daaam_ros cluster_places.launch.yaml interactive:=false data_dir:='+str(out),'full-cluster.log',600)
 save(stage='local_region_summaries')
 ros('python3 '+str(TOOLS/'summarize_clean_daaam_local.py')+' --data-dir '+str(out),'full-local-region-summaries.log',600)
 save(stage='local_original_navqa_seq0_comparison')
 result=R/'local-navqa-seq0.json'
 ros('export CUDA_VISIBLE_DEVICES=4; python3 '+str(TOOLS/'evaluate_clean_daaam_local.py')+' --graph '+str(out/'clustered_dsg_with_summaries.json')+' --output '+str(result),'full-local-navqa.log',3600)
 qa=json.loads(result.read_text());status['questions_attempted']=qa['questions_attempted'];status['questions_answered']=qa['questions_answered'];status['questions_scored']=sum(bool(x.get('errors')) for x in qa['rows'])
 save(stage='seq0_mapping_and_local_comparison_finished',seq0_pipeline_completed=True,completed=False,finished_unix=time.time(),remaining=['Other six benchmark sequences not downloaded','Exact GPT-5-mini scores unavailable','Paper-matched depth, TensorRT, dependency and single-GPU runtime evaluation pending','Text answers require manual grading; reconstructed references need verification'])
 # Write a reviewable completion artifact; whole-paper status remains false.
 result_text='# CODa seq0官方路径：本轮结果\n\n'+json.dumps(status,ensure_ascii=False,indent=2)+'\n\n本地问答分类指标（不是论文表1）：\n\n'+json.dumps(qa.get('metrics',{}),ensure_ascii=False,indent=2)+'\n'
 (R/'RESULTS.md').write_text(result_text)
 with (R/'README.md').open('a') as f:f.write('\n\n## 后台任务结果\n\n本轮seq0有限任务已结束；实际帧覆盖、显存、时长及本地指标见[RESULTS.md](RESULTS.md)。完整论文复现仍未完成，见该文件剩余项。\n')
except Exception as e:
 save(stage='failed_requires_diagnosis',error=repr(e),traceback=traceback.format_exc())
 print(traceback.format_exc(),flush=True)
finally:
 for p in children:
  if p.poll() is None:
   try:os.killpg(p.pid,signal.SIGINT)
   except ProcessLookupError:pass
 print(json.dumps(status,ensure_ascii=False,indent=2),flush=True)
