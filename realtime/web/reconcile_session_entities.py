"""Conservative multi-modal cross-session association proposals.
No link is presented as a ground-truth physical identity. Keep every observation immutable.
"""
import argparse,json,hashlib,re,itertools,html,base64
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from web_paths import SCENE_ROOT, runtime_artifact
DYNAMIC=re.compile(r'\b(car|cars|motorcycle|motorbike|person|man|woman|bus|bicycle|bike|scooter|truck|vehicle|dog|cat)\b',re.I)
STATIC=re.compile(r'\b(door|pillar|column|pole|window|sign|bench|bin|extinguisher|hydrant|planter|tree|plant)\b',re.I)

def propose_pair(A,B,rows,views,visual,sentence):
 if not A or not B:return []
 ca=np.array([rows[i]['position_m'] for i in A]);cb=np.array([rows[i]['position_m'] for i in B]);distance=np.linalg.norm(ca[:,None]-cb[None,:],axis=2);vs=visual[A]@visual[B].T;ss=sentence[A]@sentence[B].T
 da=np.array([views[rows[i]['id']]['dimensions_m'] for i in A]);db=np.array([views[rows[i]['id']]['dimensions_m'] for i in B]);ratio=np.maximum(da[:,None]/np.maximum(db[None],.01),db[None]/np.maximum(da[:,None],.01)).max(2);score=.4*ss+.3*vs+.2*np.exp(-distance/.6)+.1/ratio
 def fire_type(index):
  desc=rows[index]['description'].casefold()
  return 'hydrant' if re.search(r'\bhydrant\b',desc) else 'extinguisher' if re.search(r'\bextinguisher\b',desc) else None
 types_a=[fire_type(i) for i in A];types_b=[fire_type(i) for i in B]
 compatible=np.array([[a==b if a or b else True for b in types_b] for a in types_a])
 allowed=(distance<.85)&(ratio<2.2)&(vs>.78)&(ss>.86)&compatible;cost=np.where(allowed,1-score,100)
 # Dummy unassignment avoids forcing weak pairs into links.
 N=len(A);M=len(B);mat=np.full((N,M+N),.20);mat[:,:M]=cost;rr,cc=linear_sum_assignment(mat);out=[]
 for i,j in zip(rr,cc):
  if j>=M or not allowed[i,j] or score[i,j]<.80:continue
  other_row=np.where(allowed[i],score[i],-np.inf).copy();other_row[j]=-np.inf;other_col=np.where(allowed[:,j],score[:,j],-np.inf).copy();other_col[i]=-np.inf;rowmargin=score[i,j]-other_row.max();colmargin=score[i,j]-other_col.max()
  if rowmargin<.025 or colmargin<.025:continue
  out.append(dict(source=rows[A[i]]['id'],target=rows[B[j]]['id'],distance_m=float(distance[i,j]),visual_cosine=float(vs[i,j]),sentence_cosine=float(ss[i,j]),dimension_max_ratio=float(ratio[i,j]),score=float(score[i,j]),row_margin=float(rowmargin) if np.isfinite(rowmargin) else None,column_margin=float(colmargin) if np.isfinite(colmargin) else None,status='provisional_unreviewed',human_verified=False))
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();r=a.root;out=r/'identity';out.mkdir(parents=True,exist_ok=True);rows=json.loads((r/'multimodal-index/records.json').read_text());f=np.load(r/'multimodal-index/features.npz');views={v['id']:v for v in json.loads((r/'object-views/records.json').read_text())};ids=[x['id'] for x in rows];assert ids==f['ids'].tolist();eligible=[]
 for i,row in enumerate(rows):
  v=views.get(row['id']);text=row['description']
  if row['layer']=='OBJECTS' and row.get('position_supported') and v and v['status']=='view_ready' and STATIC.search(text) and not DYNAMIC.search(text):eligible.append(i)
 names=sorted({r['session_id'] for r in rows});links=[]
 for s,t in itertools.combinations(names,2):
  A=[i for i in eligible if rows[i]['session_id']==s];B=[i for i in eligible if rows[i]['session_id']==t];links.extend(propose_pair(A,B,rows,views,f['clip_visual_or_fallback'],f['sentence']))
 # Union only when no duplicate-session observation would enter a group.
 parent={i:i for i in ids};members={i:{i} for i in ids};dates={i:{i.split(':')[0]} for i in ids}
 def find(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 accepted=[];rejected=[]
 for link in sorted(links,key=lambda l:-l['score']):
  x,y=find(link['source']),find(link['target'])
  if x==y:accepted.append(link);continue
  if dates[x]&dates[y]:rejected.append(dict(link,rejection='would_merge_multiple_observations_from_same_session'));continue
  parent[y]=x;members[x]|=members[y];dates[x]|=dates[y];accepted.append(link)
 groups={}
 for i in ids:groups.setdefault(find(i),[]).append(i)
 entities={};lookup={}
 for group in groups.values():
  if len(group)<2:continue
  group.sort();eid='E-'+hashlib.sha256('|'.join(group).encode()).hexdigest()[:14];entities[eid]=dict(observation_ids=group,links=[l for l in accepted if l['source'] in group and l['target'] in group],status='provisional_algorithmic_entity_not_human_validated')
  for i in group:lookup[i]=eid
 payload=dict(entities=entities,observation_to_entity=lookup,unmatched_observation_ids=[i for i in ids if i not in lookup],rejected_links=rejected,method='static-only, spatial + image + sentence + dimensions, assignment + ambiguity margins, no duplicate-session groups',limits=['Not human-labelled identity accuracy','Moving categories deliberately left unmatched','No observation is deleted, relocated, or marked absent','No dynamic trajectory interpolation'])
 (out/'entity-index.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2));report=dict(eligible_static_observations=len(eligible),provisional_entities=len(entities),linked_observations=len(lookup),accepted_links=len(accepted),human_verified_links=0,unmatched=len(ids)-len(lookup),evaluation='No identity precision/recall without independent labels');(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
 byid={r['id']:r for r in rows}
 def img(key):
  return '<img style="height:170px;max-width:360px" src="data:image/jpeg;base64,'+base64.b64encode(runtime_artifact(views[key]['crop_path']).read_bytes()).decode()+'">'
 cards=[]
 for n,l in enumerate(sorted(accepted,key=lambda x:-x['score'])[:50]):
  cards.append('<section><h2>候选 '+str(n+1)+' · 未人工确认</h2><p>'+html.escape(json.dumps({k:v for k,v in l.items() if k not in ['source','target']},ensure_ascii=False))+'</p><div style="display:flex;gap:24px">'+''.join('<div>'+img(k)+'<p>'+html.escape(k)+'</p><p>'+html.escape(byid[k]['description'])+'</p></div>' for k in [l['source'],l['target']])+'</div></section>')
 doc='<!doctype html><meta charset="utf-8"><title>跨期身份候选核对</title><style>body{font:17px system-ui;margin:30px}section{border:1px solid #ccd;padding:18px;margin:20px 0}p{max-width:700px}</style><h1>跨期物理身份：保守匹配候选</h1><p>图像来自真实RGB-D裁剪。算法关联尚未人工确认，不能据此断定移动、出现或消失。对象碎片可能不是独立物体；没有候选不等于没有相同物体。</p>'+''.join(cards)
 (out/'identity-review.html').write_text(doc);(SCENE_ROOT/'technical-guide'/'跨期身份候选核对.html').write_text(doc)
if __name__=='__main__':main()
