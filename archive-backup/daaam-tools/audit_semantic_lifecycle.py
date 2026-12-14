"""Join request ledger, correction evidence and final DSG node outcomes."""
import argparse,json,yaml
from pathlib import Path
import spark_dsg as sd
import numpy as np

def valid(text):return bool(str(text).strip()) and str(text).strip().lower()!='unknown' and not str(text).startswith('label_')
def audit(folder):
 events=[json.loads(s) for s in (folder/'semantic-lifecycle.jsonl').read_text().splitlines()];requests={};returned={};rejected=[]
 for e in events:
  if e['event']=='prompt_submitted':
   for tid,sid in e['track_semantic_pairs']:requests[(e['request_id'],sid)]=dict(track_id=tid,**e)
  elif e['event']=='correction_stored':returned[(e['request_id'],e['semantic_id'])]=e
  elif e['event']=='prompt_rejected':rejected.append(e)
 corr=yaml.load((folder/'corrections.yaml').read_text(),Loader=yaml.CSafeLoader);labels={int(x['label']):x for x in corr['label_names']};g=sd.DynamicSceneGraph.load(str(folder/'dsg.json'));missing=[];regular=list(g.get_layer('OBJECTS').nodes);described=0
 for n in regular:
  a=n.attributes;m=a.metadata.get();text=m.get('description') or a.name or '';sid=int(a.semantic_label)
  if valid(text):described+=1;continue
  attempted=[k for k in requests if k[1]==sid];label=labels.get(sid,{});label_valid=valid(label.get('name',''))
  reason='valid_correction_not_in_saved_node' if label_valid else 'requested_without_valid_response' if attempted else 'never_submitted_for_caption'
  missing.append(dict(id=str(n.id),semantic_id=sid,reason=reason,request_ids=[k[0] for k in attempted],observations=label.get('temporal_history',{}).get('observation_count',0)))
 lat=json.loads((folder/'end-to-end-report.json').read_text());samples=lat.get('caption_latency_samples',[])
 def percentiles(key):
  v=np.array([x[key] for x in samples if isinstance(x.get(key),(int,float))]);return dict(samples=len(v),p50_s=float(np.percentile(v,50)),p95_s=float(np.percentile(v,95)),max_s=float(v.max())) if len(v) else None
 gpu=json.loads((folder/'gpu-job-summary.json').read_text()) if (folder/'gpu-job-summary.json').exists() else None
 report=dict(request_object_pairs=len(requests),returned_pairs=sum(k in returned for k in requests),valid_returned_pairs=sum(returned.get(k,{}).get('valid',False) for k in requests),missing_response_pairs=[dict(request_id=k[0],semantic_id=k[1]) for k in requests if k not in returned],unknown_response_pairs=[dict(request_id=k[0],semantic_id=k[1]) for k in requests if k in returned and not returned[k]['valid']],rejected_prompts=rejected,objects=len(regular),described_objects=described,missing_objects=len(missing),missing_node_details=missing,geometry_fused_inputs=lat.get('native_fused_inputs'),processed_frames=lat.get('processed_frames'),main_loop_fps=lat.get('frame_loop_timing',{}).get('steady_frames_per_second'),job_elapsed_s=lat['elapsed_s'],caption_latency=dict(request_to_return=percentiles('request_to_caption_wall_s'),first_observation_to_return=percentiles('first_observation_to_caption_wall_s')),gpu=gpu,native_dynamic_objects_with_nonempty_trajectory=sum(bool(len(n.attributes.trajectory_positions) and len(n.attributes.trajectory_timestamps)) for n in regular),limitations=['Valid text is not semantic accuracy','Semantic IDs can label multiple final fragments','The per-request ledger audits received corrections; final node outcomes are checked separately','Sampled GPU memory may miss brief peaks'])
 (folder/'semantic-lifecycle-audit.json').write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args();r=audit(a.folder);print(json.dumps({k:v for k,v in r.items() if not isinstance(v,list)},indent=2))
