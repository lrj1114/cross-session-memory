from pathlib import Path
import json
import spark_dsg as sd
B=Path('/home/jialianzheng/daaam-runtime');O=B/'entity-memory-20261112';V=B/'visual-review-20261111';entries=json.loads((O/'region-names/region-names.json').read_text())['regions'];by={(r['session_id'],r['region_id']):r for r in entries}
for sid in sorted(json.loads((B/'pose-repair-20261111/current-versions.json').read_text())):
 d=json.loads((V/sid/'map-evidence.json').read_text());source=Path(d['meta']['semantic_root'])/'clustered_dsg_with_summaries.json';g=sd.DynamicSceneGraph.load(str(source))
 for r in g.get_layer('ROOMS').nodes:
  e=by[sid,str(r.id.value)];meta=dict(r.attributes.metadata.get());meta.update(original_region_label=meta.get('region_label'),original_region_description=meta.get('region_description'),region_label=e['candidate_name'],region_description=e['overview'],description=e['candidate_name']+'：'+e['overview'],region_name_status=e['name_status'],candidate_region_label=e['candidate_name'],candidate_region_description=e['overview'],candidate_region_name_status=e['name_status'],official_region_name=None,region_name_source_frames=[s['frame'] for s in e['samples']],region_name_method=e['method']);r.attributes.metadata.set(meta);r.attributes.name=e['candidate_name']
 out=O/'region-names'/sid;out.mkdir(exist_ok=True);g.save(str(out/'dsg_with_candidate_region_names.json'))
print('Saved 26 separate named-candidate graph copies; original graph/geometry unchanged')
