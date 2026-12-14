"""Portable native LT-Mem snapshot adapter, extracted from the tested local bridge.
Requires official LT-Mem importable in PYTHONPATH; no bundled copy or cloud calls.
"""
from dataclasses import asdict
import numpy as np
from ltmem.models import TrackState, LocationHypothesis, HypothesisSupport, DeltaEvent
from ltmem.memory_system import MemorySystem, MetaMemory

def serial(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if hasattr(x,'__dataclass_fields__'):return serial(asdict(x))
 if isinstance(x,dict):return {str(k):serial(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [serial(v) for v in x]
 return x

def export_native_state(memory):
 return serial({'tracks':memory.live.tracks,'structural_anchor_centers':memory.live.structural_anchor_centers,'events':memory.delta.events,'meta':asdict(memory.meta),'parameters':{k:getattr(memory,k) for k in ['hypothesis_merge_distance','hypothesis_promotion_margin','hypothesis_evidence_alpha','hypothesis_promotion_sessions']}})

def restore_native_state(state):
 memory=MemorySystem(**state['parameters']);memory.meta=MetaMemory(**state['meta']);memory.live.structural_anchor_centers={k:np.asarray(v,float) for k,v in state.get('structural_anchor_centers',{}).items()}
 for key,data in state['tracks'].items():
  data=dict(data);data['current_location']=tuple(data['current_location']);data['embedding']=None if data['embedding'] is None else np.asarray(data['embedding'],float);data['center_point']=None if data['center_point'] is None else np.asarray(data['center_point'],float);hypotheses=[]
  for raw in data.get('hypotheses',[]):
   raw=dict(raw);raw['location']=tuple(raw['location']);raw['support_start']=HypothesisSupport(**raw['support_start']) if raw.get('support_start') else None;hypotheses.append(LocationHypothesis(**raw))
  data['hypotheses']=hypotheses;memory.live.tracks[key]=TrackState(**data)
 for raw in state['events']:
  raw=dict(raw)
  for field in ['from_location','to_location']:
   if raw.get(field) is not None:raw[field]=tuple(raw[field])
  memory.delta.events.append(DeltaEvent(**raw))
 return memory
