"""All-current-version RGB-D evidence. All recording pairs, no time adjacency restriction."""
from pathlib import Path
import json,time,re,os
import numpy as np
from PIL import Image
from daaam.utils.embedding import CLIPHandler
B=Path('/home/jialianzheng/daaam-runtime');O=B/'entity-memory-20261112';O.mkdir(exist_ok=True)
versions=json.loads((B/'pose-repair-20261111/current-versions.json').read_text());allrows=[];rows=[]
for sid in sorted(versions):
 source=B/'pose-repair-20261111/quality'/sid/'objects.json';objects=json.loads(source.read_text());allrows+=objects;rows += [r for r in objects if r['evidence_status']=='depth_supported_context_crop']
rules=[('消防栓',r'\b(hydrant|fire hose|hose reel)\b'),('灭火器',r'\bextinguisher\b'),('标牌',r'\b(sign|poster|signboard)\b'),('门',r'\bdoor\b'),('窗',r'\bwindow\b'),('盆栽／植物',r'\b(plant|planter|tree|palm)\b'),('柱',r'\b(pillar|column|pole)\b'),('座椅',r'\b(chair|bench)\b'),('柜／垃圾桶',r'\b(cabinet|bin)\b')]
for r in rows:r['category']=next((c for c,p in rules if re.search(p,r['description'],re.I)),'其他静态候选')
(O/'observations.json').write_text(json.dumps(rows,ensure_ascii=False));(O/'all-source-observations.json').write_text(json.dumps(allrows,ensure_ascii=False));f=O/'features.npz'
if not f.exists():
 clip=CLIPHandler(model_name='ViT-B-16',pretrained=str(B/'models/clip-verified/ViT-B-16-state.pt'),device='cuda:0');T=clip.extract_text_features([r['description'] for r in rows],batch_size=64);V=[]
 for k in range(0,len(rows),48):
  V.extend(clip.extract_image_features([Image.open(r['crop_path']).convert('RGB') for r in rows[k:k+48]],batch_size=48));print('features',min(k+48,len(rows)),len(rows),flush=True)
 np.savez(f,ids=np.array([r['id'] for r in rows]),clip_image=V,clip_text=T)
f=np.load(f);assert list(f['ids'])==[r['id'] for r in rows];V=f['clip_image'];T=f['clip_text'];V/=np.linalg.norm(V,axis=1,keepdims=True);T/=np.linalg.norm(T,axis=1,keepdims=True);vi=V@V.T;tx=T@T.T;score=.55*vi+.45*tx
sids=np.array([r['session_id'] for r in rows]);cats=np.array([r['category'] for r in rows]);dims=np.maximum(np.array([r['dimensions_m'] for r in rows]),.04);allow=(sids[:,None]!=sids[None,:])&(cats[:,None]==cats[None,:])&(vi>=.88)&(tx>=.86)
for i in range(len(rows)):allow[i]&=np.maximum(dims/dims[i],dims[i]/dims).max(axis=1)<2.5
score[~allow]=-1
# Mutual top two within EACH other recording: coverage cannot be monopolized by a few dates.
neighbor=[]
for i in range(len(rows)):
 selected=set()
 for sid in versions:
  ix=np.flatnonzero((sids==sid)&allow[i]);ix=ix[np.argsort(-score[i,ix])[:2]];selected.update(ix.tolist())
 neighbor.append(selected)
pairs=[]
for i,ns in enumerate(neighbor):
 for j in sorted(ns):
  if i>=j or i not in neighbor[j]:continue
  pairs.append({'a':i,'b':j,'id':'pair-'+str(i)+'-'+str(j),'image_cosine':float(vi[i,j]),'text_cosine':float(tx[i,j]),'score':float(score[i,j]),'category':rows[i]['category'],'geometry_verified':False,'identity_verified':False})
pairs.sort(key=lambda p:-p['score']);(O/'appearance-pairs.json').write_text(json.dumps(pairs,ensure_ascii=False));(O/'retrieval-manifest.json').write_text(json.dumps({'version':'2026-11-12','current_map_versions':versions,'source_objects':len(allrows),'eligible_observations':len(rows),'appearance_pairs':len(pairs),'recording_pairs_searched':len(versions)*(len(versions)-1)//2,'mutual_neighbors_per_other_recording':2,'date_adjacency_required':False,'human_confirmed':0,'scope':'current maps including all five repaired maps; features recomputed; appearance-only pairs await RGB-D validation'},ensure_ascii=False,indent=2));print('RETRIEVAL DONE',len(rows),len(pairs),flush=True)
