"""Finite new-recording workflow: wait for exact source, export, calibrate/check, map, hierarchy.
Run in a separate output. Never changes three-date production index or identity candidates.
"""
from pathlib import Path
import os,sys,json,time,subprocess,traceback,hashlib
from datetime import datetime
from zoneinfo import ZoneInfo
import yaml
B=Path('/home/jialianzheng');R=B/'daaam-runtime';T=B/'daaam-tools';SID='20260820_151939';S=B/'demo-l3'/SID;O=R/'new-session-20261106'/SID;G=R/'multi-session-20261031/technical-guide';O.mkdir(parents=True,exist_ok=True)
EXPECTED=107704668188;started=time.monotonic();stage='starting';statuspath=O/'status.json'
def status(stage,**kw):
 d={'session_id':SID,'recording_date':'2026-08-20','is_new_recording':True,'stage':stage,'updated_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'elapsed_s':time.monotonic()-started,'new_map_complete':stage=='complete','production_index_modified':False,**kw};tmp=statuspath.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2));tmp.replace(statuspath);(G/'新增一期建图状态.json').write_text(json.dumps(d,ensure_ascii=False,indent=2));print(json.dumps(d,ensure_ascii=False),flush=True)
def call(cmd,log,env=None):
 print('EXEC',log,flush=True)
 with (O/log).open('ab') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
try:
 while not (S/'realsense.bag').exists() or (S/'realsense.bag').stat().st_size!=EXPECTED:
  files=list(S.glob('.realsense.bag.*'));size=max([p.stat().st_size for p in files]+[0]);status('downloading',bag_bytes_received=size,expected_bag_bytes=EXPECTED,bag_fraction=size/EXPECTED,ground_report_ready=(O/'ground/ground-report.json').exists());time.sleep(30)
 status('source_verified_by_rsync',bag_bytes=EXPECTED)
 # rsync's verified whole-file checksum and exact expected size; SHA can be inspected later.
 assert (S/'lidar/trajectory.csv').exists()
 if not (O/'ground/ground-report.json').exists():call([sys.executable,str(T/'build_lidar_ground_reference.py'),'--session',str(S),'--output',str(O/'ground')],'ground.log')
 ground=json.loads((O/'ground/ground-report.json').read_text());assert ground['heldout_samples']>10 and ground['heldout_ground_abs_z_after_p95_m']<.2
 status('exporting_rgbd')
 call([sys.executable,str(T/'export_realsense_rgbd.py'),'--bag',str(S/'realsense.bag'),'--output',str(O/'rgbd'),'--stride','3','--scale','.5'],'export.log')
 status('checking_new_date_calibration')
 call([sys.executable,str(T/'prepare_new_private_dataset.py'),'--source',str(S),'--rgbd',str(O/'rgbd'),'--ground',str(O/'ground'),'--output',str(O/'dataset'),'--audit',str(O/'input-audit')],'prepare.log')
 manifest=json.loads((O/'dataset/manifest.json').read_text());status('mapping',frames=manifest['frames'])
 env=os.environ.copy();env['DAAAM_SESSION_ID']=SID;env['DAAAM_DATASET']=str(O/'dataset');env['HF_HUB_OFFLINE']='1';env['TRANSFORMERS_OFFLINE']='1';env['OMP_NUM_THREADS']='8';env['TOKENIZERS_PARALLELISM']='false'
 call([sys.executable,'-u',str(T/'run_selected_private_session.py'),str(O/'run')],'mapping-driver.log',env)
 result=json.loads((O/'run/result.json').read_text());assert result['frame_counts_passed'];assert result['semantic_drain']['finished'] and result['final_semantic_accounting']['all_prompted_ids_have_response'], 'Semantic requests not fully drained; inspect and retry before declaring complete';status('hierarchy_postprocess',mapping_result=result)
 old=R/'performance-completion-20261030';sem=O/'semantics';sem.mkdir()
 # Separate offline postprocessing, never included in the mapping FPS.
 call([sys.executable,str(T/'prepare_scene_features.py'),'--source',str(O/'run/map'),'--output',str(sem),'--device','cuda:4'],'features.log',env)
 cfg=yaml.safe_load((old/'cluster-config.yaml').read_text());cfg['src_path']=str(sem/'dsg_updated.json');cfg['dst_path']=str(sem/'clustered_dsg.json');(sem/'cluster-config.yaml').write_text(yaml.safe_dump(cfg))
 call([str(old/'native-build/cluster_places'),str(sem/'cluster-config.yaml')],'cluster.log',env)
 call([str(old/'native-build/build_hierarchy'),str(sem/'clustered_dsg.json'),str(sem/'hierarchical_dsg.json'),str(old/'building-only.yaml')],'hierarchy.log',env)
 call([sys.executable,str(T/'summarize_local_regions.py'),'--root',str(sem),'--llm','--planar'],'region-summaries.log',env)
 view=(O/'run/map/map.html')
 # Locate standalone exporter output rather than assuming a filename.
 candidates=list((O/'run/map').glob('*.html'));assert candidates,'No exported map HTML'
 import shutil
 shutil.copy2(candidates[0],G/'新增一期地图.html')
 status('complete',mapping_result=result,hierarchy_report=json.loads((sem/'hierarchy-report.json').read_text()),map_url='/guide/新增一期地图.html',cross_date_registration_complete=False,multidate_index_ingested=False,identity_verified=False)
except Exception as e:
 status('failed',error=str(e),traceback=traceback.format_exc());raise
