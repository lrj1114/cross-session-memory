"""Read-only patrol API attached to the existing local map service."""
import json,time
from patrol_memory import MemoryStore,ROOT,stamp

def patrol_get(path,query):
 if path=='/api/patrol/vision':
  folder=ROOT.parent/'fire-vision-20261103';result={}
  for name in ['status','summary','checkpoint-history']:
   p=folder/(name+'.json');result[name]=json.loads(p.read_text()) if p.exists() else None
  # Completed offline comparison becomes available only after computation, not on capture day.
  cutoff=stamp(query['as_of'][0]) if query.get('as_of') else time.time()
  known=(result.get('status') or {}).get('finished_unix_s',float('inf'))
  if cutoff<known:result['checkpoint-history']=[];result['summary']=None
  if result.get('checkpoint-history'):
   for cp in result['checkpoint-history']:
    for visit in cp['visits']:
     visit['frame_summaries']=[{k:f[k] for k in ['frame_index','count','quality','qualified']} for f in visit.pop('frames',[])]
  result['as_of']=cutoff;return result
 if path=='/api/patrol/report':
  files={}
  for name in ['status','metrics','control-results']:
   p=ROOT/(name+'.json');files[name]=json.loads(p.read_text()) if p.exists() else None
  files['background_scope']='Finite import/replay job can survive terminal closure; AI coding does not continue independently.'
  return files
 mode=query.get('mode',['real'])[0]
 if mode not in ['real','controls','vision']:raise ValueError('mode must be real, controls or vision')
 db=ROOT.parent/'fire-vision-20261103/automatic-memory-final.sqlite' if mode=='vision' else ROOT/('real-memory.sqlite' if mode=='real' else 'controls-memory.sqlite')
 if not db.exists():raise ValueError('memory import is not ready')
 store=MemoryStore(db);raw=query.get('as_of',[''])[0];t=stamp(raw) if raw else (100 if mode=='controls' else time.time());cp=query.get('checkpoint',[''])[0] or None
 if path=='/api/patrol/state':return dict(mode=mode,**store.state(t,cp))
 if path=='/api/patrol/search':return dict(mode=mode,as_of=t,matches=store.search(query.get('q',[''])[0],t,cp,limit=12),search='causal keyword evidence lookup; separate from multimodal LLM search')
 if path=='/api/patrol/decision':
  if not cp:raise ValueError('checkpoint required')
  return dict(mode=mode,**store.decide(cp,query.get('visit',[''])[0],t))
 raise ValueError('unknown patrol endpoint')
