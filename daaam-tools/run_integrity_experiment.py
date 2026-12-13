"""Bounded offline integrity experiment. Separate results; original baseline preserved."""
import argparse,csv,json,os,shlex,signal,subprocess,time,traceback
from collections import Counter,defaultdict
from pathlib import Path
import psutil,yaml
p=argparse.ArgumentParser();p.add_argument('--frames',type=int,default=300);p.add_argument('--output',required=True);p.add_argument('--dynamic',action='store_true');p.add_argument('--reconcile',action='store_true');a=p.parse_args()
R=Path('/home/jialianzheng/daaam-runtime/reproduction-20261104');O=Path(a.output).resolve();O.mkdir(parents=True,exist_ok=True);F=O/'frames';F.mkdir(exist_ok=True)
if (F/'played.csv').exists():raise RuntimeError('Refuse to overwrite an existing experiment')
status={'stage':'configuring','input_frames_requested':a.frames,'completed':False,'started_unix':time.time(),'dynamic_config_experiment':a.dynamic,'real_time_benchmark':False,'pid':os.getpid()};jobs=[];peaks={}
def save(**kw):
 status.update(kw,updated_unix=time.time());t=O/'status.tmp';t.write_text(json.dumps(status,ensure_ascii=False,indent=2));t.replace(O/'status.json')
def sample():
 try:
  for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True,timeout=5).splitlines():
   i,m=map(int,line.split(','))
   if i in (0,1):peaks[str(i)]=max(peaks.get(str(i),0),m)
 except Exception:pass
 status['mapping_gpu_sample_peak_mib']=peaks.copy()
exports={'ROS_DOMAIN_ID':'67','DAAAM_INPUT_QUEUE_SIZE':'100','DAAAM_EXACT_RGBD_SYNC':'1','DAAAM_FRONTEND_AUDIT':str(F/'frontend.jsonl'),'DAAAM_GEOMETRY_AUDIT':str(F/'geometry-receiver.csv'),'DAAAM_GEOMETRY_REJECT_AUDIT':str(F/'geometry-rejected.csv'),'DAAAM_ACTIVE_WINDOW_AUDIT':str(F/'active-window.csv')}
def start(name,command):
 prefix='source '+str(R/'ros-runtime-env.sh')+'; export '+' '.join(k+'='+shlex.quote(v) for k,v in exports.items())+'; '
 with (O/name).open('w') as f:job=subprocess.Popen([str(R/'ros-shell.sh'),'-c',prefix+command],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
 jobs.append(job);return job
def wait(job,timeout):
 deadline=time.monotonic()+timeout
 while job.poll() is None:
  if time.monotonic()>deadline:raise TimeoutError('Experiment stage deadline')
  sample();save();time.sleep(2)
 if job.returncode:raise RuntimeError(str(job.pid)+' exit '+str(job.returncode))
try:
 save()
 launch=(R/'config/coda-pe-full-reliable.launch.yaml').read_text().replace('/home/jialianzheng/daaam-runtime/reproduction-20261104/runs/ros-seq0-pe-full-reliable',str(O/'map'))
 (O/'launch.yaml').write_text(launch)
 inp=yaml.safe_load((R/'config/coda-input-wait.yaml').read_text());inp['input']['inputs']['left_cam']['receiver']['queue_size']=100;(O/'input.yaml').write_text(yaml.safe_dump(inp,sort_keys=False))
 hydra=yaml.safe_load((R/'ros-ws/src/daaam_ros/config/hydra_config/coda_dataset_khronos.yaml').read_text())
 if a.dynamic:
  hydra['active_window']['motion_detector']={'type':'FreeSpaceMotionDetector','min_cluster_size':500,'min_separation_distance':2,'num_threads':4,'max_range':20.0}
  hydra['active_window']['tracker']={'type':'MaxIouTracker','track_by':'voxels','min_semantic_iou':0.25,'min_cross_iou':0.1,'voxel_size':0.2,'temporal_window':10.0,'min_num_observations':15}
  hydra['active_window']['volumetric_map']['with_tracking']=True
 if a.reconcile:
  native=yaml.safe_load((R/'ros-ws/src/khronos/khronos_ros/config/mapper/uHumans2.yaml').read_text())['backend']
  for key in ['type','max_dt_merge_proposal','optimize_on_new_merge','add_merge_factor','pose_object_covariance','object_merge_covariance','pose_object_consistency_threshold','fix_input_pose_variance','fix_input_poses','change_detection','reconciler']:
   hydra['backend'][key]=native[key]
  hydra['backend']['change_detection']['run_every_n_frames']=10
  hydra['backend']['change_detection']['ray_verificator']['active_window_duration']=10.0
  hydra['backend']['change_detection']['objects']['time_filtering_threshold']=10.0
  hydra['backend']['update_functors'].pop('objects',None)
  hydra['backend']['update_functors']['khronos_objects']=native['update_functors']['khronos_objects']
  status['native_change_backend_experiment']=True
 (O/'hydra.yaml').write_text(yaml.safe_dump(hydra,sort_keys=False))
 cmd=(R/'run-ros-smoke.sh').read_text().split('ros2 launch ',1)[1].strip()
 cmd=cmd.replace(str(R/'config/coda-pt-smoke.launch.yaml'),str(O/'launch.yaml')).replace('selectframe_clip_backend:=openclip','selectframe_clip_backend:=pe').replace('selectframe_clip_model_name:=ViT-B-16','selectframe_clip_model_name:=PE-Core-L14-336').replace('clean-smoke.yaml','clean-pe-full-reliable.yaml').replace('/runs/ros-smoke300/hydra','/runs/unused/hydra')
 # Override any old logging argument explicitly with this experiment path.
 args=shlex.split(cmd);args=[x for x in args if not x.startswith('log_path:=')];args += ['log_path:='+str(O/'map/hydra'),'input_config_path:='+str(O/'input.yaml'),'hydra_config_path:='+str(O/'hydra.yaml')]
 mapper=start('mapper.log','cd '+str(R/'ros-ws/src/daaam')+'; ros2 launch '+shlex.join(args));save(stage='initializing')
 deadline=time.monotonic()+180
 while 'ROS components initialized' not in (O/'mapper.log').read_text(errors='replace'):
  if mapper.poll() is not None:raise RuntimeError('Mapper exited during initialization')
  if time.monotonic()>deadline:raise TimeoutError('ROS initialization')
  time.sleep(1)
 bag=next((R/'bags').glob('seq0-full_*'))
 player=start('replay.log','python3 /home/jialianzheng/daaam-tools/replay_rgbd_with_completion.py --bag '+str(bag)+' --run-dir '+str(F)+' --max-frames '+str(a.frames))
 save(stage='offline_acknowledged_replay')
 deadline=time.monotonic()+max(600,a.frames*3)
 while player.poll() is None:
  if mapper.poll() is not None:raise RuntimeError('Mapper exited before replay completion')
  if time.monotonic()>deadline:raise TimeoutError('Whole replay')
  q=F/'replay-status.json'
  if q.exists():status['replay']=json.loads(q.read_text())
  sample();save();time.sleep(2)
 if player.returncode:raise RuntimeError('Frame replay failed; inspect replay-status.json')
 save(stage='saving_mapping');wait(mapper,600)
 expected=[int(row['timestamp_ns']) for row in csv.DictReader((F/'played.csv').open())];expected_set=set(expected)
 stages=defaultdict(list)
 for line in (F/'frontend.jsonl').open():
  row=json.loads(line);stages[row['event']].append(int(row['timestamp_ns']))
 for name,event in [('geometry-receiver.csv','geometry_paired'),('active-window.csv','active_window_integrated')]:
  for row in csv.reader((F/name).open()):stages[event].append(int(row[0]))
 report={'expected_count':len(expected),'expected_unique_count':len(expected_set),'requested':a.frames,'stages':{},'passed':len(expected)==a.frames,'offline_mode':True}
 for stage in ['rgb_received','depth_received','rgbd_paired','frontend_started','frontend_completed','labels_published','geometry_paired','active_window_integrated']:
  values=stages[stage];missing=sorted(expected_set-set(values));extra=sorted(set(values)-expected_set);duplicates=len(values)-len(set(values));report['stages'][stage]={'count':len(values),'unique':len(set(values)),'missing':missing,'unexpected':extra,'duplicates':duplicates};report['passed'] &= not(missing or extra or duplicates)
 report['geometry_stamp_mismatches']=[row for row in csv.reader((F/'geometry-receiver.csv').open()) if int(row[0])!=int(row[2]) or int(row[0])!=int(row[3])]
 report['passed'] &= not report['geometry_stamp_mismatches']
 report['frontend_failed']=len(stages['frontend_failed']);report['tf_unavailable']=len(stages['tf_unavailable']);report['passed'] &= report['frontend_failed']==0 and report['tf_unavailable']==0
 report['dynamic_frame_counts']=[{'stamp':int(row[0]),'dynamic_clusters':int(row[2]),'dynamic_tracks':int(row[3])} for row in csv.reader((F/'active-window.csv').open())]
 (O/'frame-integrity-report.json').write_text(json.dumps(report,indent=2))
 save(stage='finished',completed=True,integrity_passed=bool(report['passed']),finished_unix=time.time())
 outdir=next((O/'map').glob('out_*'))
 statistics=outdir/'performance_statistics.csv'
 if statistics.exists():
  rows=list(csv.DictReader(statistics.open()));status['frontend_statistics']=next((x for x in rows if x['operation']=='process_frame'),{})
 native=O/'map/hydra/timing/active_window_all_timing_raw.csv'
 if native.exists():status['native_geometry_timing_entries']=len(list(csv.DictReader(native.open())))
 mesh=O/'map/hydra/backend/mesh.ply'
 if mesh.exists():status['mesh_bytes']=mesh.stat().st_size
 status['map_output_dir']=str(outdir);save()
 summary='# 实验结果\n\n'+json.dumps(status,ensure_ascii=False,indent=2)+'\n\n逐级帧对应：frame-integrity-report.json。离线模式，不能当作10Hz性能或动态准确率成绩。\n'
 (O/'RESULTS.md').write_text(summary)

except Exception as e:
 save(stage='failed',error=repr(e),traceback=traceback.format_exc());print(traceback.format_exc(),flush=True)
finally:
 for job in jobs:
  if job.poll() is None:
   try:
    root=psutil.Process(job.pid);procs=root.children(recursive=True)+[root]
    for proc in procs:
     try:proc.send_signal(signal.SIGINT)
     except psutil.Error:pass
   except psutil.Error:pass
 print(json.dumps(status,indent=2),flush=True)
