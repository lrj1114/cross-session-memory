"""Create auditable region summaries, optionally with the local instruction LLM."""
import argparse
import json
from pathlib import Path
import numpy as np
import spark_dsg as sdsg
from scipy.spatial import cKDTree

p=argparse.ArgumentParser()
p.add_argument('--llm',action='store_true')
p.add_argument('--root',type=Path,default=Path('/home/jialianzheng/daaam-runtime/performance-completion-20261030/semantics'))
p.add_argument('--planar',action='store_true',help='Use projected XY association for a validated single ground level')
args=p.parse_args()
root=args.root
graph=sdsg.DynamicSceneGraph.load(str(root/'hierarchical_dsg.json'))
features=graph.metadata.get()['features']
description_text=json.loads((root/'descriptions.json').read_text())
places=list(graph.get_layer('TRAVERSABILITY').nodes)
place_to_region={}
for room in graph.get_layer('ROOMS').nodes:
    for node_id in room.children():place_to_region[int(node_id)]=room.id.value
def association_position(p):return np.asarray(p)[:2] if args.planar else np.asarray(p)
tree=cKDTree([association_position(n.attributes.position) for n in places])
by_region={r.id.value:[] for r in graph.get_layer('ROOMS').nodes}
unassigned=0
for layer in ['OBJECTS','BACKGROUND_OBJECTS']:
    for node in graph.get_layer(layer).nodes:
        desc=description_text.get(str(node.attributes.semantic_label)) or node.attributes.metadata.get().get('description','')
        feature=features.get(str(node.attributes.semantic_label),{}).get('clip_feature')
        if not feature or desc.strip().lower() in ('','unknown'):continue
        distances,indices=tree.query(association_position(node.attributes.position),k=min(5,len(places)))
        assignment=None
        for d,i in zip(np.atleast_1d(distances),np.atleast_1d(indices)):
            rid=place_to_region.get(places[int(i)].id.value)
            if rid is not None and d<=5.0:assignment=(rid,float(d));break
        if assignment is None:unassigned+=1;continue
        rid,d=assignment
        by_region[rid].append(dict(id=str(node.id),node_id=node.id.value,description=desc,
            position_m=np.asarray(node.attributes.position).tolist(),distance_to_place_m=d,
            feature=feature,layer=layer))
reasoner=None
if args.llm:
    from local_scene_reasoner import LocalSceneReasoner
    reasoner=LocalSceneReasoner()
summaries=[]
for room in graph.get_layer('ROOMS').nodes:
    pool=by_region[room.id.value]
    # Farthest-first text-feature sampling, matching the official diversity idea.
    selected=[]
    if pool:
        v=np.asarray([o['feature'] for o in pool]);v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-10)
        selected=[int(np.argmin(v@v.mean(axis=0)))]
        while len(selected)<min(8,len(pool)):
            score=(v@v[selected].T).max(axis=1);score[selected]=np.inf
            selected.append(int(np.argmin(score)))
    evidence=[{k:v for k,v in pool[i].items() if k!='feature'} for i in selected]
    text='观测描述摘录：'+'；'.join(o['description'] for o in evidence[:5]) if evidence else '该区域暂无可关联的有效对象描述。'
    overview=None
    if reasoner and evidence:
        ids,_=reasoner.select_evidence('Select diverse observations that characterize this semantic region.',evidence,5)
        chosen=[o for o in evidence if o['id'] in ids]
        if not chosen:chosen=evidence[:5]
        text='根据区域内候选描述，代表性观测包括：'+'；'.join(o['description'] for o in chosen)
        overview=reasoner.explain_evidence('为这个自动聚类区域概括观测外观；不推断真实房间名称、建筑名称或用途。',chosen)
    meta=dict(room.attributes.metadata.get())
    meta.update(region_label=f'自动聚类区域 {room.id.category_id}',region_description=text,
        description=text,summary_method='local Qwen selects evidence IDs; summary quotes known descriptions' if reasoner else 'extractive evidence summary, not LLM',
        summary_evidence_ids=[o['id'] for o in evidence])
    if overview:meta['llm_overview_zh']=overview
    room.attributes.metadata.set(meta)
    summaries.append(dict(region_id=str(room.id),node_id=room.id.value,
        num_places=len(room.children()),num_associated_fragments=len(pool),
        **meta,evidence=evidence))
graph.save(str(root/'clustered_dsg_with_summaries.json'))
(root/'region_summaries.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2))
report=dict(places=len(places),clustered_places=len(place_to_region),regions=len(summaries),
    buildings=graph.get_layer('BUILDINGS').num_nodes(),unassigned_described_fragments=unassigned,
    assigned_fragments=sum(len(x) for x in by_region.values()),
    object_region_association=('projected XY; single-ground-level assumption' if args.planar else '3D')+' distance to nearest of 5 places with region parent, max 5m; heuristic, not ground truth',
    summary_mode='local LLM selects existing evidence; extractive summary' if reasoner else 'extractive',
    clustering_features='CLIP text description embeddings; paper BOTH features not reproduced')
(root/'hierarchy-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
