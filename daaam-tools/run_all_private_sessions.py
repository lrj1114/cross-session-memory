"""Finite, resumable 26-recording experiment. Never replaces production maps or remote data."""
from pathlib import Path
import os,sys,json,csv,time,subprocess,traceback,shutil,signal,fcntl,math
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np,yaml,psutil
from scipy.spatial.transform import Rotation
B=Path('/home/jialianzheng');R=B/'daaam-runtime';T=B/'daaam-tools';W=R/'all-sessions-20261106';G=R/'multi-session-20261031/technical-guide';SSH=['ssh','-S',str(B/'.ssh/daaam-batch.sock'),'-p','2222'];REMOTE='baorui@10.208.40.14:/mnt/raid5-01/baorui/g1/demo-l3';inventory=json.loads((W/'remote-inventory.json').read_text())['sessions'];items={x['session']:x for x in inventory}
lock=(W/'worker.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);lock.write(str(os.getpid()));lock.flush();active=None
def atomic(path,d):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False));tmp.replace(path)
existing={'20260820_151939','20260827_151638','20260911_151539','20260914_111154'}
order=['20260814_094002','20260821_151407']+sorted([s for s in items if s not in existing and s not in ['20260814_094002','20260821_151407']],key=lambda s:next((f['size'] for f in items[s]['files'] if f['path']=='realsense.bag'),0))+sorted(existing)
order=[s for s in order if s in items];assert len(order)==len(items)==26
if not (W/'plan.json').exists():atomic(W/'plan.json',{'sessions':order,'count':len(order),'raw_bag_bytes':sum(next((f['size'] for f in items[s]['files'] if f['path']=='realsense.bag'),0) for s in order),'selection':'Per-recording candidate eligibility and shared non-ground temporal consistency; not global optimum or surveyed accuracy','created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()})
def publish():
 rows=[]
 for sid in order:
  p=W/sid/'status.json';d=json.loads(p.read_text()) if p.exists() else {'session_id':sid,'stage':'queued'}
  try:
   if d['stage'].startswith('droid_'):
    paths=sorted((W/sid).glob('droid-*/status.json'))
    if paths:d['pose_progress']=json.loads(paths[-1].read_text())
   if d['stage']=='daaam_mapping':
    paths=sorted((W/sid).glob('mapping-*/map/progress.json'))
    if paths:d['mapping_progress']=json.loads(paths[-1].read_text())
   if d['stage']=='export_rgbd' and (W/sid/'rgbd/progress.json').exists():d['export_progress']=json.loads((W/sid/'rgbd/progress.json').read_text())
  except (OSError,ValueError):pass
  for part in ['result','mapping_result']:d.pop(part,None)
  rows.append(d)
 out={'updated_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'worker_pid':os.getpid(),'worker_running':True,'recordings':len(rows),'complete':sum(x['stage']=='complete' for x in rows),'failed':sum(x['stage']=='failed' for x in rows),'running':sum(x['stage'] not in ['complete','failed','queued'] for x in rows),'rows':rows,'production_maps_replaced':False,'independent_quality_acceptance':False}
 atomic(W/'summary.json',out);atomic(G/'全期批量建图状态.json',out)
def stage(sid,name,**kw):
 p=W/sid/'status.json';d=json.loads(p.read_text()) if p.exists() else {'session_id':sid};d.update(stage=name,updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),**kw);atomic(p,d);publish();print(sid,name,json.dumps(kw,ensure_ascii=False),flush=True)
def call(sid,label,cmd,env=None,timeout=7200):
 global active
 root=W/sid;root.mkdir(parents=True,exist_ok=True);atomic(root/(label+'-command.json'),{'argv':list(map(str,cmd)),'timeout_s':timeout,'CUDA_VISIBLE_DEVICES':(env or os.environ).get('CUDA_VISIBLE_DEVICES')})
 with (root/(label+'.log')).open('ab') as log:
  active=subprocess.Popen(list(map(str,cmd)),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True);started=time.monotonic();stage(sid,label,child_pid=active.pid)
  while active.poll() is None:
   if time.monotonic()-started>timeout:
    os.killpg(active.pid,signal.SIGTERM)
    try:active.wait(timeout=20)
    except subprocess.TimeoutExpired:os.killpg(active.pid,signal.SIGKILL);active.wait()
    raise TimeoutError(label+' exceeded bounded timeout')
   publish();time.sleep(10)
  code=active.returncode;active=None
 if code:raise RuntimeError(label+' exited '+str(code)+'; see '+str(root/(label+'.log')))
def gpu(sid,minimum):
 start=time.monotonic()
 while time.monotonic()-start<1800:
  text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True);free={int(x.split(',')[0]):int(x.split(',')[1]) for x in text.splitlines()}
  for i in [6,7,0,1,2,3,4,5]:
   if free.get(i,0)>=minimum:return str(i)
  stage(sid,'waiting_for_gpu',required_free_mib=minimum);time.sleep(30)
 raise RuntimeError('No GPU with sufficient currently free memory within 30 minutes')
def fresh_output(parent,name):
 for i in range(1,4):
  p=parent/(name+'-'+str(i))
  if not p.exists():return p
 raise RuntimeError(name+' exhausted three preserved attempts; inspect failures')
def trajectory_check(source):
 p=source/'lidar/trajectory.csv'
 if not p.exists():return {'candidate_allowed':False,'reason':'No saved trajectory'}
 rows=list(csv.DictReader(p.open()));valid=[r for r in rows if r.get('pose_valid','').lower()=='true'];out={'rows':len(rows),'valid_rows':len(valid),'candidate_allowed':False}
 if len(valid)<100:return out
 xyz=np.array([[float(r[k]) for k in ['x','y','z']] for r in valid]);ts=np.array([float(r['pose_host_time_s']) for r in valid]);q=np.array([[float(r[k]) for k in ['qx','qy','qz','qw']] for r in valid]);dt=np.diff(ts);speed=np.linalg.norm(np.diff(xyz,axis=0),axis=1)[dt>0]/dt[dt>0];finite=bool(np.isfinite(xyz).all() and np.isfinite(q).all());out.update(finite=finite,height_range_m=float(np.ptp(xyz[:,2])),speed_max_mps=float(speed.max()),speed_p99_mps=float(np.percentile(speed,99)),child_frames=sorted({r.get('child_frame_id','') for r in valid}),candidate_allowed=bool(finite and len(valid)==len(rows) and np.all(dt>=0) and speed.max()<5 and np.max(np.ptp(xyz,axis=0))<2000));return out
def view_dataset(dst,rgbd,poses,session,selection=None):
 dst.mkdir(parents=True,exist_ok=True);(dst/'pose').mkdir(exist_ok=True)
 for n in ['rgb','depth','camera_info.json','timestamps.json']:
  if not (dst/n).exists():(dst/n).symlink_to((rgbd/n).resolve(),target_is_directory=n in ['rgb','depth'])
 target=dst/'pose/poses.txt'
 if not target.exists():target.symlink_to(poses.resolve())
 ts=json.loads((dst/'timestamps.json').read_text());manifest={'session_id':session,'frames':len(ts),'nominal_fps':float(1/np.median(np.diff(ts))),'source_rgbd':str(rgbd),'selected_pose_method':selection,'independent_accuracy_verified':False};atomic(dst/'manifest.json',manifest)
def get_source(sid,need_bag=True):
 root=W/sid;source=W/'sources'/sid;source.mkdir(parents=True,exist_ok=True);files=[x['path'] for x in items[sid]['files'] if x['path']!='realsense.bag'];lst=root/'metadata-files.txt';lst.write_text('\n'.join(files)+'\n');call(sid,'metadata',['rsync','-az','--files-from='+str(lst),'-e',' '.join(SSH),REMOTE+'/'+sid+'/',str(source)+'/'],timeout=600)
 if not need_bag:return source,None,False
 expected=next((x['size'] for x in items[sid]['files'] if x['path']=='realsense.bag'),0);assert expected>0
 for p in [B/'demo-l3'/sid/'realsense.bag',B/sid/'realsense.bag']:
  if p.is_file() and p.stat().st_size==expected:return source,p,False
 staging=W/'staging'/sid;staging.mkdir(parents=True,exist_ok=True);atomic(staging/'owner.json',{'owner':'all-sessions-20261106','session_id':sid,'remote_source':REMOTE+'/'+sid+'/realsense.bag','temporary_download':True});bag=staging/'realsense.bag'
 if sid=='20260814_094002' and (W/'first-download-job.json').exists() and not bag.exists():
  job=json.loads((W/'first-download-job.json').read_text())
  while psutil.pid_exists(job['pid']):
   try:
    proc=psutil.Process(job['pid']);args=' '.join(proc.cmdline())
    if proc.status()==psutil.STATUS_ZOMBIE or 'rsync' not in args or sid not in args:break
   except psutil.Error:break
   partial=list(staging.glob('.realsense.bag.*'));stage(sid,'downloading',child_pid=job['pid'],expected_bytes=expected,received_bytes=max([x.stat().st_size for x in partial]+[0]));time.sleep(20)
   if bag.exists() and bag.stat().st_size==expected:break
 if bag.exists() and bag.stat().st_size==expected:
  atomic(root/'source-transfer.json',{'bag_bytes':expected,'method':'rsync whole-transfer checksum and exact size','source':REMOTE+'/'+sid,'existing_download_reused':True});return source,bag,True
 assert shutil.disk_usage(W).free>expected+100*1024**3,'Insufficient staging disk reserve'
 call(sid,'download',['rsync','-az','--partial','--info=progress2','--stats','-e',' '.join(SSH),REMOTE+'/'+sid+'/realsense.bag',str(staging)+'/'],timeout=12*3600);assert bag.stat().st_size==expected;atomic(root/'source-transfer.json',{'bag_bytes':expected,'method':'rsync whole-transfer checksum and exact size','source':REMOTE+'/'+sid});return source,bag,True
def export_check(source,rgbd,report_output):
 report=json.loads((rgbd/'export-report.json').read_text());ts=json.loads((rgbd/'timestamps.json').read_text());assert report['frames']==len(ts)>100 and report['stride']==3 and report['image_scale']==.5 and report['depth_units']=='metres';assert np.all(np.diff(ts)>0);coverage={}
 csvfile=source/'realsense.timestamps.csv'
 if csvfile.exists():
  with csvfile.open() as f:color=[r for r in csv.DictReader(f) if r.get('stream_name')=='Color']
  if color:
   expected=math.ceil(len(color)/3);coverage={'recorded_color_rows':len(color),'expected_stride3_frames':expected,'export_fraction':len(ts)/expected};assert len(ts)>=expected*.97,'RGB-D export incomplete relative to recorded Color timestamps'
 for i in np.linspace(0,len(ts)-1,45,dtype=int):
  z=np.load(rgbd/'depth'/f'{i:06d}.npy');assert np.isfinite(z).mean()>.99;assert (rgbd/'rgb'/f'{i:06d}.png').is_file()
 atomic(report_output,{'passed':True,**coverage,'note':'Completeness/format checks, not calibration accuracy'})
def run_one(sid):
 root=W/sid;root.mkdir(parents=True,exist_ok=True);stage(sid,'starting');rgbd=root/'rgbd'
 reuse=R/'new-session-20261106'/sid/'rgbd'
 if not rgbd.exists() and (reuse/'export-report.json').exists():rgbd.symlink_to(reuse.resolve(),target_is_directory=True)
 source,bag,owned=get_source(sid,need_bag=not (rgbd/'export-report.json').exists())
 if not (rgbd/'export-report.json').exists():
  if rgbd.exists():rgbd.rename(fresh_output(root,'incomplete-rgbd'))
  call(sid,'export_rgbd',[sys.executable,T/'export_realsense_rgbd.py','--bag',bag,'--output',rgbd,'--stride','3','--scale','.5'],timeout=10800)
 export_check(source,rgbd,root/'rgbd-coverage-check.json');stage(sid,'rgbd_verified',rgbd_frames=len(json.loads((rgbd/'timestamps.json').read_text())))
 if owned:
  assert bag.resolve()==(W/'staging'/sid/'realsense.bag').resolve() and (bag.parent/'owner.json').exists() and not bag.is_symlink();size=bag.stat().st_size;bag.unlink();atomic(root/'staging-cleanup.json',{'removed_task_owned_temporary_bag':str(bag),'bytes':size,'after_rgbd_coverage_check':True,'remote_and_preexisting_local_sources_unchanged':True})
 candidates={};errors={};raw=trajectory_check(source);atomic(root/'raw-trajectory-audit.json',raw)
 if raw['candidate_allowed']:
  try:
   call(sid,'lidar_transfer',['rsync','-az','--partial','-e',' '.join(SSH),REMOTE+'/'+sid+'/lidar/',str(source/'lidar')+'/'],timeout=3600)
   ground=root/'ground'
   if not (ground/'ground-report.json').exists():call(sid,'lidar_ground',[sys.executable,T/'build_lidar_ground_reference.py','--session',source,'--output',ground],timeout=3600)
   g=json.loads((ground/'ground-report.json').read_text());assert g['heldout_samples']>10 and g['heldout_ground_abs_z_after_p95_m']<.2
   data=root/'lidar-dataset'
   if not (data/'manifest.json').exists():
    if data.exists():data.rename(fresh_output(root,'incomplete-lidar-dataset'))
    call(sid,'lidar_camera_check',[sys.executable,T/'prepare_new_private_dataset.py','--source',source,'--rgbd',rgbd,'--ground',ground,'--output',data,'--audit',root/'lidar-input-audit'],timeout=3600)
   candidates['lidar_ground']=data
  except Exception as e:errors['lidar_ground']=str(e);stage(sid,'lidar_candidate_rejected',reason=str(e))
 else:errors['lidar_ground']='Saved trajectory failed sanity checks; world-frame clouds/trajectory not used as accurate camera poses'
 native=None
 for trial in range(2):
  try:
   done=[x for x in sorted(root.glob('droid-*')) if (x/'completed.json').exists()]
   if done:native=done[-1];break
   frames=len(json.loads((rgbd/'timestamps.json').read_text()));estimated_buffer=min(3072,max(1024,math.ceil(frames*.15/256)*256));out=fresh_output(root,'droid');gpu_id=gpu(sid,23000 if trial else min(23000,max(14000,estimated_buffer*6+5000)));env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=gpu_id;env['OPENBLAS_NUM_THREADS']='1';cmd=[sys.executable,T/'run_droid_dataset.py','--dataset',rgbd,'--output',out]
   if trial:cmd+=['--buffer','3072']
   call(sid,'droid_trial_'+str(trial+1),cmd,env,timeout=10800);native=out;break
  except Exception as e:errors['droid_trial_'+str(trial+1)]=str(e);stage(sid,'droid_attempt_failed',reason=str(e))
 if native:
  oriented=root/'droid-world'
  if not (oriented/'world-orientation.json').exists():
   if oriented.exists():oriented.rename(fresh_output(root,'incomplete-droid-world'))
   call(sid,'orient_visual_world',[sys.executable,T/'orient_visual_world.py','--dataset',rgbd,'--poses',native/'pose/poses.txt','--output',oriented],timeout=600)
  view_dataset(root/'droid-dataset',rgbd,oriented/'pose/poses.txt',sid,'DROID-SLAM RGB-D');candidates['droid']=root/'droid-dataset'
 selection=root/'pose-selection.json'
 def compare():
  cmd=[sys.executable,T/'evaluate_batch_pose_candidates.py','--rgbd',rgbd,'--output',selection]
  for name,data in candidates.items():cmd+=['--candidate',name+'='+str(data)]
  call(sid,'compare_pose_candidates',cmd,timeout=1200);return json.loads(selection.read_text())['selected_candidate']
 selected=compare() if candidates else None
 if not selected:
  try:
   done=[x for x in sorted(root.glob('orb-*')) if (x/'completed.json').exists()]
   if done:out=done[-1]
   else:out=fresh_output(root,'orb');call(sid,'orb_fallback',[sys.executable,T/'run_batch_orb_dataset.py','--dataset',rgbd,'--output',out],timeout=10800)
   candidates['orb_rgbd']=out/'dataset';selected=compare()
  except Exception as e:errors['orb_rgbd']=str(e)
 if not candidates:raise RuntimeError('No usable pose candidate; '+json.dumps(errors))
 if not selected:raise RuntimeError('All available candidates failed shared pose/motion/temporal consistency screen; no fictitious map generated')
 atomic(root/'candidate-errors.json',errors);data=candidates[selected];manifest=json.loads((data/'manifest.json').read_text());manifest.update(selected_pose_method=selected,pose_selection_passed=True,pose_selection_report=str(selection.resolve()));atomic(data/'manifest.json',manifest);stage(sid,'pose_selected',selected_pose_method=selected,selected_dataset=str(data),candidate_methods=list(candidates))
 map_runs=[x for x in sorted(root.glob('mapping-*')) if (x/'result.json').exists()]
 if map_runs:mapping=map_runs[-1]
 else:
  mapping=fresh_output(root,'mapping');env=os.environ.copy();env.update(DAAAM_SESSION_ID=sid,DAAAM_DATASET=str(data),DAAAM_POSE_METHOD='batch_selected',DAAAM_PHYSICAL_GPU=gpu(sid,18000),DAAAM_DRAIN_TIMEOUT='1800');call(sid,'daaam_mapping',[sys.executable,T/'run_selected_private_session.py',mapping],env,timeout=10800)
 result=json.loads((mapping/'result.json').read_text());assert result['frame_counts_passed'];assert result['semantic_drain']['finished'] and result['final_semantic_accounting']['all_prompted_ids_have_response'],'Geometry exists but semantics incomplete; not a complete DAAAM result';stage(sid,'mapping_complete',map_frames=result['input_frames'],map_root=str(mapping/'map'),main_loop_fps=result.get('main_loop_fps'))
 # Existing native hierarchy pipeline is a separate offline step, not included in mapping FPS.
 sem=root/'semantics';sem.mkdir(exist_ok=True)
 if not (sem/'features-report.json').exists():call(sid,'semantic_features',[sys.executable,T/'prepare_scene_features.py','--source',mapping/'map','--output',sem,'--device','cuda:'+gpu(sid,3000)],timeout=1800)
 old=R/'performance-completion-20261030'
 if not (sem/'clustered_dsg.json').exists():
  cfg=yaml.safe_load((old/'cluster-config.yaml').read_text());cfg.update(src_path=str(sem/'dsg_updated.json'),dst_path=str(sem/'clustered_dsg.json'));(sem/'cluster-config.yaml').write_text(yaml.safe_dump(cfg));call(sid,'region_clustering',[old/'native-build/cluster_places',sem/'cluster-config.yaml'],timeout=1800)
 if not (sem/'hierarchical_dsg.json').exists():call(sid,'hierarchy',[old/'native-build/build_hierarchy',sem/'clustered_dsg.json',sem/'hierarchical_dsg.json',old/'building-only.yaml'],timeout=1200)
 if not (sem/'hierarchy-report.json').exists():call(sid,'region_summaries',[sys.executable,T/'summarize_local_regions.py','--root',sem,'--llm'],timeout=1800)
 viewer=mapping/'map/map-viewer.html';assert viewer.exists();name='全期地图-'+sid+'.html';shutil.copy2(viewer,G/name)
 final={'session_id':sid,'selected_pose_method':selected,'map_result':result,'hierarchy':json.loads((sem/'hierarchy-report.json').read_text()),'map_url':'/guide/'+name,'input_frames':manifest['frames'],'raw_rgbd_frames':len(json.loads((rgbd/'timestamps.json').read_text())),'pose_selection_is_heuristic':True,'independent_quality_acceptance':False,'cross_session_registration_complete':False,'production_index_modified':False};atomic(root/'completed.json',final);stage(sid,'complete',map_url=final['map_url'],selected_pose_method=selected,map_frames=manifest['frames'],independent_quality_acceptance=False)
def stop(signum,frame):
 if active is not None and active.poll() is None:os.killpg(active.pid,signal.SIGTERM)
 raise SystemExit('Batch worker interrupted; durable results retained')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
publish()
for sid in order:
 if (W/sid/'completed.json').exists():continue
 if (W/sid/'status.json').exists() and json.loads((W/sid/'status.json').read_text())['stage']=='failed':continue
 try:run_one(sid)
 except Exception as e:stage(sid,'failed',error=str(e),traceback=traceback.format_exc())
publish();summary=json.loads((W/'summary.json').read_text());summary.update(worker_running=False,finished=True,all_recordings_completed=summary['complete']==len(order));atomic(W/'summary.json',summary);atomic(G/'全期批量建图状态.json',summary);print('Finite batch finished',summary['complete'],'complete',summary['failed'],'failed',flush=True)
