"""Re-run a complete, preflight-checked private recording in a fresh output.
One visible GPU; retains source datasets/production maps and separates each timer.
"""
from pathlib import Path
import os,sys,json,time,subprocess,hashlib,csv,traceback
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np,yaml
from PIL import Image,ImageDraw,ImageFont
B=Path('/home/jialianzheng');R=B/'daaam-runtime';TOOLS=B/'daaam-tools';SID=os.environ.get('DAAAM_SESSION_ID','20260911_151539');DATA=Path(os.environ.get('DAAAM_DATASET',str(R/'multi-session-20261031/datasets'/SID)))
POSE_METHOD=os.environ.get('DAAAM_POSE_METHOD','saved_trajectory');PHYSICAL_GPU=os.environ.get('DAAAM_PHYSICAL_GPU','4')
HYDRA_CONFIG=Path(os.environ.get('DAAAM_HYDRA_CONFIG',str(R/'multi-session-20261031/hydra-grounded.yaml')))
MOTION_GATE_OVERRIDE=None
# Read at process start, so the existing finite queue can adopt an explicit,
# validated configuration without interrupting a recording already running.
override_file=R/'all-sessions-20261106/runtime-overrides.json'
if POSE_METHOD=='batch_selected' and override_file.exists() and 'DAAAM_HYDRA_CONFIG' not in os.environ:
 override=json.loads(override_file.read_text())
 if override.get('native_dynamics_enabled'):
  proof=json.loads(Path(override['validation_report']).read_text())
  assert proof['frame_integrity_passed'] and proof['native_trajectory_structure_passed']
  HYDRA_CONFIG=Path(override['hydra_config'])
  assert hashlib.sha256(HYDRA_CONFIG.read_bytes()).hexdigest()==proof['hydra_config_sha256'], 'Dynamic configuration changed after validation'
  if override.get('verified_rgbd_motion_enabled'):
   assert proof['motion_evidence_gate_passed']
   assert hashlib.sha256(Path(override['plugin_path']).read_bytes()).hexdigest()==proof['plugin_sha256']
   MOTION_GATE_OVERRIDE=override
hydra_settings=yaml.safe_load(HYDRA_CONFIG.read_text())
NATIVE_DYNAMICS=(hydra_settings.get('active_window',{}).get('motion_detector',{}).get('type')=='FreeSpaceMotionDetector' and hydra_settings['active_window'].get('tracker',{}).get('type')=='MaxIouTracker' and hydra_settings['active_window'].get('volumetric_map',{}).get('with_tracking') is True)
ROOT=Path(sys.argv[1]);ROOT.mkdir(parents=True,exist_ok=False);started=time.monotonic();status_file=ROOT/'status.json';MAP=ROOT/'map'
def status(stage,**extra):
 out={'session_id':SID,'stage':stage,'updated_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'elapsed_since_launch_s':time.monotonic()-started,**extra};temp=status_file.with_suffix('.tmp');temp.write_text(json.dumps(out,ensure_ascii=False,indent=2));temp.replace(status_file);print(json.dumps(out,ensure_ascii=False),flush=True)
def run(cmd,log,env=None):
 with (ROOT/log).open('ab') as stream:
  p=subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT);return p
try:
 status('input_preflight')
 manifest=json.loads((DATA/'manifest.json').read_text());ts=np.array(json.loads((DATA/'timestamps.json').read_text()));poses=np.loadtxt(DATA/'pose/poses.txt').reshape(-1,4,4);N=manifest['frames'];assert len(ts)==len(poses)==N and N>100;assert np.isfinite(poses).all() and np.isfinite(ts).all() and np.all(np.diff(ts)>0)
 K=np.array(json.loads((DATA/'camera_info.json').read_text())['intrinsics']);resolution=json.loads((DATA/'camera_info.json').read_text());assert K[0,0]>0 and K[1,1]>0
 missing=[(i,part) for i in range(N) for part,ext in [('rgb','png'),('depth','npy')] if not (DATA/part/f'{i:06d}.{ext}').is_file()];assert not missing
 checks=[]
 for i in np.linspace(0,N-1,45,dtype=int):
  depth=np.load(DATA/'depth'/f'{i:06d}.npy');image=Image.open(DATA/'rgb'/f'{i:06d}.png');assert image.size==(resolution['width'],resolution['height']) and depth.shape==image.size[::-1]
  checks.append({'frame':int(i),'usable_depth_fraction':float((np.isfinite(depth)&(depth>.25)&(depth<8)).mean()),'zero_depth_fraction':float((depth==0).mean())})
 rot=poses[:,:3,:3];orth=float(np.max(np.abs(np.einsum('nji,njk->nik',rot,rot)-np.eye(3))));assert orth<1e-4
 row=next(r for r in csv.DictReader((R/'multi-session-20261031/session-audit.csv').open()) if r['session']==SID)
 if POSE_METHOD=='saved_trajectory':assert float(row['max_speed_mps'])<5 and float(row['z_range_m'])<3
 elif POSE_METHOD=='batch_selected':
  max_camera_speed=float(np.max(np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=1)/np.diff(ts)))
  assert max_camera_speed<5, f'Full-trajectory camera speed spike {max_camera_speed:.3f} m/s; cached selection is not sufficient'
  selection=json.loads(Path(manifest['pose_selection_report']).read_text());selected=selection['selected_candidate'];assert selected and selection['methods'][selected]['eligible_for_mapping_trial'];assert manifest['pose_selection_passed'] is True
 else:raise ValueError('Unsupported pose provenance: '+POSE_METHOD)
 audit={'session_id':SID,'scope':'Complete selected private recording in an isolated output','frames':N,'recording_span_s':float(np.ptp(ts)),'all_rgb_depth_files_present':True,'monotonic_timestamps':True,'finite_camera_poses':True,'rotation_orthogonality_max_error':orth,'camera_endpoint_distance_m':float(np.linalg.norm(poses[-1,:3,3]-poses[0,:3,3])),'raw_body_trajectory_audit':row,'sampled_depth_frames':checks,'usable_depth_fraction_median':float(np.median([r['usable_depth_fraction'] for r in checks])),'pose_sha256':hashlib.sha256((DATA/'pose/poses.txt').read_bytes()).hexdigest(),'source_manifest_sha256':hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest(),'independent_geometry_accuracy_verified':False,'notes':['No severe trajectory divergence flagged, not a guarantee of map accuracy','Camera poses from dataset manifest; no forced loop closure in this mapping stage','Source transfer/preparation is audited by the enclosing new-session job']}
 (ROOT/'input-preflight.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
 assert audit['usable_depth_fraction_median']>.3
 if MOTION_GATE_OVERRIDE:
  status('motion_evidence',frames=N)
  proc=run([sys.executable,str(TOOLS/'prepare_rgbd_motion_evidence.py'),'--dataset',str(DATA),'--output',str(ROOT/'motion-evidence')],'motion-evidence.log')
  try:code=proc.wait(timeout=max(600,N*2))
  except subprocess.TimeoutExpired:
   proc.kill();proc.wait();raise RuntimeError('RGB-D motion evidence preparation timed out')
  if code:raise RuntimeError('RGB-D motion evidence preparation failed')
  hydra_settings['active_window']['motion_detector']['verification_mask_dir']=str((ROOT/'motion-evidence').resolve())
  HYDRA_CONFIG=ROOT/'hydra-motion-verified.yaml';HYDRA_CONFIG.write_text(yaml.safe_dump(hydra_settings,sort_keys=False))
 # Real source RGB contact sheet for preflight review.
 font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',16);sheet=Image.new('RGB',(1280,3*210),'white');draw=ImageDraw.Draw(sheet)
 for j,i in enumerate(np.linspace(0,N-1,12,dtype=int)):
  im=Image.open(DATA/'rgb'/f'{i:06d}.png').convert('RGB');im.thumbnail((320,180));x=j%4*320;y=j//4*210;sheet.paste(im,(x,y));draw.text((x+5,y+182),f'原始RGB 第{i}帧',font=font,fill='black')
 sheet.save(ROOT/'input-contact.png')
 cfg=yaml.safe_load((R/'performance-completion-20261030/pipeline-single-gpu5.yaml').read_text());cfg['segmentation']['device']='cuda:0';cfg['tracking']['device']='cuda:0';cfg['grounding']['cuda_device']=PHYSICAL_GPU;cfg['grounding']['cuda_devices']=[PHYSICAL_GPU];cfg['workers']['num_grounding_workers']=1;cfg['segmentation']['min_mask_region_area']=75;cfg['workers']['assignment_config']['min_mask_region_area']=75;cfg['dataset']['fps']=manifest['nominal_fps'];(ROOT/'pipeline-single-gpu.yaml').write_text(yaml.safe_dump(cfg))
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=PHYSICAL_GPU;env['OMP_NUM_THREADS']='8';env['TOKENIZERS_PARALLELISM']='false';env['HF_HUB_OFFLINE']='1';env['TRANSFORMERS_OFFLINE']='1'
 if MOTION_GATE_OVERRIDE:env['DAAAM_KHRONOS_PLUGIN_PATH']=MOTION_GATE_OVERRIDE['plugin_path']
 command=[sys.executable,'-u',str(TOOLS/'run_realsense_daaam.py'),'--dataset',str(DATA),'--output',str(MAP),'--max-frames',str(N),'--scale','1','--parallel-hydra','--overlap-hydra','--prefetch','--pipeline-config',str(ROOT/'pipeline-single-gpu.yaml'),'--hydra-config',str(HYDRA_CONFIG),'--drain-timeout',os.environ.get('DAAAM_DRAIN_TIMEOUT','300')]
 (ROOT/'dynamic-configuration.json').write_text(json.dumps({'native_dynamics_enabled':NATIVE_DYNAMICS,'verified_rgbd_motion_enabled':bool(MOTION_GATE_OVERRIDE),'hydra_config':str(HYDRA_CONFIG),'config_sha256':hashlib.sha256(HYDRA_CONFIG.read_bytes()).hexdigest(),'motion_detector':hydra_settings['active_window'].get('motion_detector'),'tracker':hydra_settings['active_window']['tracker'],'dynamic_accuracy_validated':False},indent=2))
 (ROOT/'command.json').write_text(json.dumps({'command':command,'CUDA_VISIBLE_DEVICES':PHYSICAL_GPU,'pose_method':POSE_METHOD,'single_gpu_for_our_processes':True,'exclusive_gpu':False,'caveat':'Other users have GPU contexts on this shared server; not an exclusive performance benchmark','features':'FastSAM + BoT-SORT + native geometry + DAM captions; selected-frame CLIP/Sentence-T5 and region clustering excluded'},ensure_ascii=False,indent=2))
 t=time.monotonic();p=run(command,'mapping.log',env);status('mapping',pid=p.pid,frames=N,physical_gpu=int(PHYSICAL_GPU),preflight_passed=True)
 mon=run([sys.executable,str(TOOLS/'monitor_mapping_job.py'),'--pid',str(p.pid),'--output',str(MAP)],'monitor.log');code=p.wait();mapping_wall=time.monotonic()-t
 try:mon.wait(timeout=12)
 except subprocess.TimeoutExpired:mon.terminate()
 if code:raise RuntimeError(f'Mapping exited {code}; see mapping.log')
 report=json.loads((MAP/'end-to-end-report.json').read_text());assert report['input_frames']==report['processed_frames']==report['hydra_successful_steps']==report['native_fused_inputs']==N
 if NATIVE_DYNAMICS:
  proc=run([sys.executable,str(TOOLS/'audit_native_dynamic_trajectories.py'),str(MAP/'dsg.json'),'--output',str(ROOT/'native-dynamic-trajectories.json')],'dynamic-audit.log',env)
  if proc.wait():raise RuntimeError('Native dynamic trajectory audit failed')
 status('map_validation',mapping_process_wall_s=mapping_wall)
 for script,args in [('audit_map.py',[str(MAP)]),('view_map_html.py',[str(MAP),'--poses',str(DATA/'pose/poses.txt'),'--title','私有录制完整地图｜'+manifest.get('selected_pose_method','保存轨迹换算相机位姿')])]:
  proc=run([sys.executable,str(TOOLS/script),*args],script+'.log',env)
  if proc.wait():raise RuntimeError(f'{script} failed')
 report=json.loads((MAP/'end-to-end-report.json').read_text());samples=report.get('caption_latency_samples',[]);latencies={}
 for key in ['request_to_caption_wall_s','first_observation_to_caption_wall_s']:
  values=[s[key] for s in samples if s.get(key) is not None]
  if values:latencies[key]={'count':len(values),'mean_s':float(np.mean(values)),'p50_s':float(np.percentile(values,50)),'p95_s':float(np.percentile(values,95))}
 result={'session_id':SID,'input_frames':N,'recording_span_s':float(np.ptp(ts)),'mapping_process_wall_s_including_model_initialization':mapping_wall,'runner_elapsed_s':report['elapsed_s'],'main_loop_fps':report.get('frame_loop_timing',{}).get('steady_frames_per_second'),'frame_counts_passed':True,'native_fused_inputs':N,'final_semantic_accounting':report.get('final_semantic_accounting'),'semantic_drain':report['semantic_drain'],'caption_latency':latencies,'mesh_vertices':report.get('mesh_vertices'),'mesh_faces':report.get('mesh_faces'),'object_nodes':report.get('object_nodes'),'described_object_nodes':report.get('described_object_nodes'),'physical_gpu':int(PHYSICAL_GPU),'exclusive_gpu':False,'independent_quality_acceptance_passed':False,'runtime_notes':['One visible 4090, but shared with other user contexts','Runner timer excludes runner construction; subprocess wall timer includes process/model startup','Postprocessing CLIP/Sentence-T5, hierarchy summaries, cross-session matching and raw export not included']}
 result.update(native_dynamics_enabled=NATIVE_DYNAMICS,verified_rgbd_motion_enabled=bool(MOTION_GATE_OVERRIDE))
 if MOTION_GATE_OVERRIDE:
  result['motion_evidence_preparation_s']=json.loads((ROOT/'motion-evidence/report.json').read_text())['elapsed_s']
  result['runtime_notes'].append('RGB-D motion evidence preparation is separately timed and excluded from mapping_process_wall_s/main_loop_fps')
 (ROOT/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));status('complete',result_file=str(ROOT/'result.json'),mapping_process_wall_s=mapping_wall,main_loop_fps=result['main_loop_fps'])
except Exception as exc:
 status('failed',error=str(exc),traceback=traceback.format_exc());raise
