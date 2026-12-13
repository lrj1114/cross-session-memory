"""Postprocess each finished DAAAM session independently, preserving date-specific graphs."""
import json,time,subprocess,sys
from pathlib import Path
import yaml
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');OLD=Path('/home/jialianzheng/daaam-runtime/performance-completion-20261030');TOOLS=Path('/home/jialianzheng/daaam-tools');names=['20260827_151638','20260911_151539','20260914_111154']
for name in names:
 src=R/'maps'/name;out=R/'semantics'/name
 while not (src/'end-to-end-report.json').exists():time.sleep(5)
 # A report appears only after pipeline save/stop; wait for dataset pipeline artifacts.
 out.mkdir(parents=True,exist_ok=True)
 if not (out/'features-report.json').exists():subprocess.run([sys.executable,str(TOOLS/'prepare_scene_features.py'),'--source',str(src),'--output',str(out),'--device','cuda:2'],check=True)
 config=yaml.safe_load((OLD/'cluster-config.yaml').read_text());config['src_path']=str(out/'dsg_updated.json');config['dst_path']=str(out/'clustered_dsg.json');cfg=out/'cluster-config.yaml';cfg.write_text(yaml.safe_dump(config))
 if not (out/'clustered_dsg.json').exists():subprocess.run([str(OLD/'native-build/cluster_places'),str(cfg)],check=True)
 if not (out/'hierarchical_dsg.json').exists():subprocess.run([str(OLD/'native-build/build_hierarchy'),str(out/'clustered_dsg.json'),str(out/'hierarchical_dsg.json'),str(OLD/'building-only.yaml')],check=True)
 subprocess.run([sys.executable,str(TOOLS/'summarize_local_regions.py'),'--root',str(out),'--llm','--planar'],check=True)
 print('Semantic layers ready:',name,flush=True)
(R/'semantics-ready.json').write_text(json.dumps(dict(sessions=names,method='Per-session native clustering with text CLIP features and cited local summaries; no claimed cross-session identity reconciliation'),indent=2))
