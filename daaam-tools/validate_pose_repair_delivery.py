"""Check immutable sources, mapped pose version, full counts and versioned delivery."""
from pathlib import Path
import json,hashlib,csv,urllib.request,urllib.parse
B=Path('/home/jialianzheng');R=B/'daaam-runtime/pose-repair-20261111';W=B/'daaam-runtime/all-sessions-20261106';G=B/'daaam-runtime/multi-session-20261031/technical-guide';plan=json.loads((R/'repair-plan.json').read_text());receipts=json.loads((R/'promotion-receipts.json').read_text());assert len(receipts)==5
quality=json.loads((R/'quality/summary.json').read_text());assert len(quality['sessions'])==26
rows=[]
for sid,j in plan.items():
 trial=Path(j['trial']);dataset=Path(j['dataset']);mapping=Path(j['mapping']);old=W/sid/'droid-dataset';a=json.loads((trial/'repair-report.json').read_text());d=json.loads((trial/'depth-comparison.json').read_text());result=json.loads((mapping/'result.json').read_text());preflight=json.loads((mapping/'input-preflight.json').read_text());digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 assert digest(old/'pose/poses.txt')==a['source_pose_sha256'];assert digest(dataset/'pose/poses.txt')==preflight['pose_sha256']
 for part in ['rgb','depth','camera_info.json','timestamps.json']:assert (dataset/part).resolve()==(old/part).resolve(),(sid,part)
 assert a['repair_gate_passed'] and d['independent_depth_screen_passed'];assert result['frame_counts_passed'] and result['input_frames']==result['native_fused_inputs']==a['frames'];assert result['semantic_drain']['finished'] and result['final_semantic_accounting']['all_prompted_ids_have_response'];assert (R/sid/'semantics/hierarchy-report.json').exists()
 status=json.loads((W/sid/'status.json').read_text());assert status['map_root']==str(mapping/'map') and status['selected_dataset']==str(dataset)
 for label in ['位姿修复前','位姿修复后']:assert (G/f'全期地图-{sid}-{label}.html').stat().st_size>1000
 rows.append({'session_id':sid,'frames':a['frames'],'original_pose_unchanged':True,'same_raw_rgbd_intrinsics_timestamps':True,'mapped_pose_sha256':preflight['pose_sha256'],'full_counts_and_semantic_shutdown_passed':True,'default_map_points_to_rebuilt_version':True,'absolute_accuracy_accepted':False})
assert sum(r['frames'] for r in quality['sessions'])==168987
assert all(r['input_integrity_passed'] and r['full_mapping_exit_and_counts_passed'] and r['geometry_consistency_screen_passed'] for r in quality['sessions'])
labels=list(csv.DictReader((R/'跨期变化人工核对表.csv').open(encoding='utf-8-sig')));assert len(labels)==4 and all(r['expected_event']=='UNREVIEWED' and r['identity_label']=='UNREVIEWED' for r in labels)
for name in ['五期位姿修复与变化验收.html','跨期变化人工核对.html','移动与消失怎样验收.md']:
 url='http://127.0.0.1:8766/guide/'+urllib.parse.quote(name)
 with urllib.request.urlopen(url,timeout=30) as response:assert response.status==200 and len(response.read())>100
report={'five_replacements':rows,'recordings':26,'total_input_frames':168987,'current_internal_geometry_screen_passed':26,'independent_absolute_acceptance':False,'human_confirmed_new_identity_labels':0,'real_move_disappearance_accuracy_evaluated':False,'review_pairs_initially_unreviewed':len(labels),'http_delivery_passed':True}
(R/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='five_replacements'},ensure_ascii=False,indent=2))
