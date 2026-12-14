"""Attach locally available CLIP text-description features for offline semantics.

This explicitly uses description-text embeddings, not paper image CLIP features.
Original map and descriptions remain unchanged.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import spark_dsg as sdsg
import torch
from daaam.utils.embedding import CLIPHandler, EncoderProvenance, stamp_embedding_provenance

p=argparse.ArgumentParser()
p.add_argument('--source',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--device',default='cuda:2')
args=p.parse_args()
args.output.mkdir(parents=True,exist_ok=True)
graph=sdsg.DynamicSceneGraph.load(str(args.source/'dsg.json'))
metadata=dict(graph.metadata.get())
features=metadata.setdefault('features',{})
descriptions={}
for name in ['OBJECTS','BACKGROUND_OBJECTS']:
    if not graph.has_layer(name):continue
    for n in graph.get_layer(name).nodes:
        desc=str(n.attributes.metadata.get().get('description') or n.attributes.name or '')
        if desc.strip().lower() not in ('','unknown') and not desc.startswith('label_'):
            descriptions[str(n.attributes.semantic_label)]=desc
import yaml
for item in yaml.safe_load((args.source/'corrections.yaml').read_text())['label_names']:
    desc=item.get('name','')
    if desc.strip().lower() not in ('','unknown') and not desc.startswith('label_'):
        descriptions[str(item['label'])]=desc
handler=CLIPHandler(model_name='ViT-B-16',pretrained='/home/jialianzheng/daaam-runtime/models/clip-verified/ViT-B-16-state.pt',device=args.device)
started=time.monotonic()
ids=list(descriptions)
vec=handler.extract_text_features([descriptions[k] for k in ids],batch_size=64)
assert np.isfinite(vec).all()
for k,v in zip(ids,vec):
    features.setdefault(k,{})['clip_feature']=v.tolist()
metadata['semantic_feature_source']={
    'modality':'text descriptions, NOT image crops', 'model':'OpenAI CLIP ViT-B-16',
    'weight_path':'/home/jialianzheng/daaam-runtime/models/clip-verified/ViT-B-16.pt',
    'purpose':'offline region clustering and semantic retrieval; alternative to paper BOTH features',
}
graph.metadata.set(metadata)
for name in ['OBJECTS','BACKGROUND_OBJECTS']:
    if not graph.has_layer(name):continue
    for n in graph.get_layer(name).nodes:
        k=str(n.attributes.semantic_label)
        if k not in features:continue
        m=dict(n.attributes.metadata.get())
        m['clip_feature']=features[k].get('clip_feature',[])
        n.attributes.metadata.set(m)
stamp_embedding_provenance(graph,clip=EncoderProvenance(
    model_name='ViT-B-16',backend='openclip',dim=512,pretrained='openai'))
graph.save(str(args.output/'dsg_updated.json'))
np.savez(args.output/'retrieval-index.npz',semantic_ids=np.asarray(ids),embeddings=vec)
(args.output/'descriptions.json').write_text(json.dumps(descriptions,ensure_ascii=False,indent=2))
report=dict(descriptions=len(ids),embedding_dim=vec.shape[1],elapsed_s=time.monotonic()-started,
    feature_modality='CLIP embeddings of text descriptions; not image features',
    graph=str(args.output/'dsg_updated.json'))
(args.output/'features-report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
