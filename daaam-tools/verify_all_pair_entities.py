"""Local two-view held-out RGB-D verification across all retrieved recording pairs.
No registration is promoted to a whole-map transform. Human identity remains unknown.
"""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor,as_completed
import json,threading,time,sqlite3,hashlib
import numpy as np,cv2
B=Path('/home/jialianzheng/daaam-runtime');O=B/'entity-memory-20261112';O.mkdir(exist_ok=True);CHECK=O/'pair-checks';CHECK.mkdir(exist_ok=True);rows=json.loads((O/'observations.json').read_text());pairs=json.loads((O/'appearance-pairs.json').read_text());versions=json.loads((B/'pose-repair-20261111/current-versions.json').read_text());cv2.setNumThreads(1);local=threading.local();D={}
for sid,v in versions.items():
 p=Path(v['dataset']);D[sid]=(p,np.array(json.loads((p/'camera_info.json').read_text())['intrinsics']),np.loadtxt(p/'pose/poses.txt').reshape(-1,4,4))
@lru_cache(maxsize=1000)
def frame(sid,fi):
 if not hasattr(local,'sift'):local.sift=cv2.SIFT_create(nfeatures=2000)
 d,K,P=D[sid];im=cv2.imread(str(d/'rgb'/f'{fi:06d}.png'),0);kp,des=local.sift.detectAndCompute(im,None);uv=np.array([k.pt for k in kp]);depth=np.load(d/'depth'/f'{fi:06d}.npy');h,w=depth.shape
 if des is None or not len(uv):return None
 x=np.clip(np.rint(uv[:,0]).astype(int),0,w-1);y=np.clip(np.rint(uv[:,1]).astype(int),0,h-1);z=depth[y,x];spread=cv2.dilate(depth,np.ones((3,3),np.uint8))-cv2.erode(depth,np.ones((3,3),np.uint8));valid=np.isfinite(z)&(z>.4)&(z<8)&(spread[y,x]<.15);camera=np.c_[(uv[:,0]-K[0,2])*z/K[0,0],(uv[:,1]-K[1,2])*z/K[1,1],z];world=camera@P[fi,:3,:3].T+P[fi,:3,3];return uv,des,world,valid

def fit(A,B):
 a=A.mean(0);b=B.mean(0);u,s,v=np.linalg.svd((A-a).T@(B-b));R=v.T@u.T
 if np.linalg.det(R)<0:v[-1]*=-1;R=v.T@u.T
 T=np.eye(4);T[:3,:3]=R;T[:3,3]=b-R@a;return T

def anchor(a,b,fa,fb,seed):
 af=frame(a['session_id'],fa);bf=frame(b['session_id'],fb)
 if af is None or bf is None:return {'accepted':False,'reason':'no_features'}
 ua,da,pa,va=af;ub,db,pb,vb=bf
 # Background only. The target context crop must not certify its own identity.
 def outside(uv,box):
  x0,y0,x1,y1=box;return (uv[:,0]<x0-10)|(uv[:,0]>x1+10)|(uv[:,1]<y0-10)|(uv[:,1]>y1+10)
 va=va&outside(ua,a['box']);vb=vb&outside(ub,b['box']);matcher=cv2.BFMatcher();fw=matcher.knnMatch(da,db,k=2);rv=matcher.knnMatch(db,da,k=2);reverse={m.queryIdx:m.trainIdx for two in rv if len(two)==2 for m,n in [two] if m.distance<.75*n.distance};matches=[(m.queryIdx,m.trainIdx) for two in fw if len(two)==2 for m,n in [two] if m.distance<.75*n.distance and reverse.get(m.trainIdx)==m.queryIdx and va[m.queryIdx] and vb[m.trainIdx]]
 if len(matches)<30:return {'accepted':False,'reason':'insufficient_background_matches','matches':len(matches)}
 ia,ib=np.array(matches).T;A=pa[ia];C=pb[ib];held=np.arange(len(A))%3==0;train=~held;options=np.flatnonzero(train);rng=np.random.default_rng(seed);best=None;bestn=0
 for k in range(128):
  ix=rng.choice(options,3,False)
  if np.linalg.norm(np.cross(A[ix[1]]-A[ix[0]],A[ix[2]]-A[ix[0]]))<.02:continue
  T=fit(A[ix],C[ix]);err=np.linalg.norm(A@T[:3,:3].T+T[:3,3]-C,axis=1);n=int(np.sum((err<.12)&train))
  if n>bestn:best,bestn=T,n
 if best is None or bestn<12:return {'accepted':False,'reason':'no_rigid_background_consensus','matches':len(A)}
 for _ in range(2):
  err=np.linalg.norm(A@best[:3,:3].T+best[:3,3]-C,axis=1);mask=train&(err<.15)
  if mask.sum()<12:break
  best=fit(A[mask],C[mask])
 err=np.linalg.norm(A@best[:3,:3].T+best[:3,3]-C,axis=1);h=err[held];good=held&(err<.15);uvspan=np.ptp(ua[ia[good]],axis=0).tolist() if good.sum() else [0,0];pred=best[:3,:3]@np.array(a['position_m'])+best[:3,3];distance=float(np.linalg.norm(pred-b['position_m']));accepted=bool(len(h)>=10 and np.median(h)<.12 and np.mean(h<.15)>=.65 and good.sum()>=8 and max(uvspan)>70 and distance<.8)
 return {'accepted':accepted,'reason':'passed' if accepted else 'heldout_or_target_consistency_failed','source_frame':fa,'target_frame':fb,'T_target_source_local':best.tolist(),'heldout_count':len(h),'heldout_inliers_15cm':int(good.sum()),'heldout_median_m':float(np.median(h)),'heldout_fraction_15cm':float(np.mean(h<.15)),'background_span_px':uvspan,'predicted_source_object_target_coordinates':pred.tolist(),'object_center_distance_m':distance,'object_crop_excluded_from_fit':True}

def check(pair):
 path=CHECK/(pair['id']+'.json')
 if path.exists():return json.loads(path.read_text())
 a=rows[pair['a']];b=rows[pair['b']];fa=a['frame_index'];fb=b['frame_index'];first=anchor(a,b,fa,fb,pair['a']*10000+pair['b']);checks=[first];accepted=False;disagreement=None
 if first['accepted']:
  # A second independently fitted background frame pair at least 1.2 seconds away.
  for off in [12,-12,20,-20]:
   sa=fa+off;sb=fb+off
   if sa<0 or sb<0 or sa>=len(D[a['session_id']][2]) or sb>=len(D[b['session_id']][2]):continue
   second=anchor(a,b,sa,sb,pair['a']*10000+pair['b']+off+100);checks.append(second)
   if second['accepted']:
    disagreement=float(np.linalg.norm(np.array(first['predicted_source_object_target_coordinates'])-second['predicted_source_object_target_coordinates']))
    if disagreement<.3:accepted=True;break
 r={**pair,'source_id':a['id'],'target_id':b['id'],'source_session':a['session_id'],'target_session':b['session_id'],'geometry_verified':accepted,'identity_verified':False,'status':'local_geometry_supported_candidate' if accepted else 'appearance_only_unresolved','anchor_disagreement_m':disagreement,'anchors':checks,'scope':'local two-view internal consistency, no whole-map alignment or surveyed identity','changes_verified':False};tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False));tmp.replace(path);return r
results=[];start=time.monotonic()
with ThreadPoolExecutor(max_workers=6) as pool:
 jobs={pool.submit(check,p):p for p in pairs}
 for f in as_completed(jobs):
  try:results.append(f.result())
  except Exception as e:
   p=jobs[f];r={**p,'geometry_verified':False,'identity_verified':False,'status':'verification_error','error':repr(e)};results.append(r);(CHECK/(p['id']+'.json')).write_text(json.dumps(r))
  if len(results)%100==0:print('checked',len(results),'/',len(pairs),'supported',sum(r['geometry_verified'] for r in results),'seconds',round(time.monotonic()-start),flush=True)
results.sort(key=lambda r:-r['score']);(O/'verified-pairs.json').write_text(json.dumps(results,ensure_ascii=False))
# Unambiguous one-to-one across each pair of recordings, then conservative complete-link grouping.
accepted=[r for r in results if r['geometry_verified']];best={}
for r in accepted:
 i,j=r['a'],r['b'];si=rows[i]['session_id'];sj=rows[j]['session_id']
 for key in [(i,sj),(j,si)]:
  if key not in best or r['score']>best[key]['score']:best[key]=r
selected=[r for r in accepted if best[(r['a'],rows[r['b']]['session_id'])]['id']==r['id'] and best[(r['b'],rows[r['a']]['session_id'])]['id']==r['id']]
edge={frozenset((r['a'],r['b'])):r for r in selected};groups={i:{i} for i in range(len(rows))};owner={i:i for i in groups};merged=[]
for r in selected:
 i,j=r['a'],r['b'];gi,gj=owner[i],owner[j]
 if gi==gj:continue
 A,C=groups[gi],groups[gj]
 if set(rows[x]['session_id'] for x in A)&set(rows[x]['session_id'] for x in C):continue
 if not all(frozenset((a,b)) in edge for a in A for b in C):continue
 for x in C:owner[x]=gi
 groups[gi]=A|C;del groups[gj];merged.append(r['id'])
entities=[];observation_to_entity={};previous=O/'memory.sqlite3'
con=sqlite3.connect(previous);con.executescript('CREATE TABLE IF NOT EXISTS entities(entity_id TEXT PRIMARY KEY,status TEXT,payload TEXT); CREATE TABLE IF NOT EXISTS observations(observation_id TEXT PRIMARY KEY,entity_id TEXT,session_id TEXT,payload TEXT); CREATE TABLE IF NOT EXISTS associations(pair_id TEXT PRIMARY KEY,source_id TEXT,target_id TEXT,status TEXT,payload TEXT); CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT);')
with con:
 con.execute('DELETE FROM entities');con.execute('DELETE FROM observations');con.execute('DELETE FROM associations')
 for group in sorted(groups.values(),key=lambda xs:(-len(xs),min(xs))):
  ids=sorted(rows[i]['id'] for i in group);eid='entity-'+hashlib.sha256('|'.join(ids).encode()).hexdigest()[:18];observations=sorted([rows[i] for i in group],key=lambda r:(r['session_id'],r['frame_index']));e={'entity_id':eid,'category':observations[0]['category'],'status':'cross_session_candidate' if len(group)>1 else 'single_observation_candidate','identity_verified':False,'official_identity':None,'observation_ids':[r['id'] for r in observations],'sessions':[r['session_id'] for r in observations],'association_pair_ids':[p['id'] for p in selected if p['a'] in group and p['b'] in group],'coordinate_policy':'Each observation retains its own current map coordinate system. Local transforms on edges only.','appearance_or_disappearance_inferred':False,'first_observed_session':observations[0]['session_id'],'last_observed_session':observations[-1]['session_id']};entities.append(e);con.execute('INSERT INTO entities VALUES(?,?,?)',(eid,e['status'],json.dumps(e,ensure_ascii=False)))
  for r in observations:observation_to_entity[r['id']]=eid;con.execute('INSERT INTO observations VALUES(?,?,?,?)',(r['id'],eid,r['session_id'],json.dumps(r,ensure_ascii=False)))
 for r in results:con.execute('INSERT INTO associations VALUES(?,?,?,?,?)',(r['id'],r.get('source_id',rows[r['a']]['id']),r.get('target_id',rows[r['b']]['id']),r['status'],json.dumps(r,ensure_ascii=False)))
manifest={**json.loads((O/'retrieval-manifest.json').read_text()),'checked_pairs':len(results),'geometry_supported_pairs':len(accepted),'one_to_one_supported_pairs':len(selected),'candidate_entities':len(entities),'cross_session_candidate_entities':sum(len(e['sessions'])>1 for e in entities),'cross_session_observations':sum(len(e['sessions']) for e in entities if len(e['sessions'])>1),'errors':sum(r['status']=='verification_error' for r in results),'storage':'memory.sqlite3 entities / observations / associations / metadata','human_confirmed_identities':0,'complete_link_grouping':True,'native_ltmem_core_reexecuted_this_version':False,'ltmem_integration':'Persistent upstream candidate-entity registry for native LT-Mem; no new native MATCH or movement/disappearance claim','geometry_runtime_s':time.monotonic()-start}
with con:con.execute('INSERT OR REPLACE INTO metadata VALUES(?,?)',('manifest',json.dumps(manifest,ensure_ascii=False)))
con.close();(O/'entities.json').write_text(json.dumps({'manifest':manifest,'entities':entities,'observation_to_entity':observation_to_entity},ensure_ascii=False));(O/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2));print('DONE',json.dumps(manifest,ensure_ascii=False),flush=True)
