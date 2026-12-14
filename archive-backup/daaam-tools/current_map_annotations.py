"""Attach version-checked persisted region names and candidate entity IDs to display exports."""
from pathlib import Path
import json,hashlib,sqlite3
from functools import lru_cache
ROOT=Path('/home/jialianzheng/daaam-runtime');MEMORY=ROOT/'entity-memory-20261112'
@lru_cache(maxsize=1)
def registry():
 m=json.loads((MEMORY/'manifest.json').read_text());names=json.loads((MEMORY/'region-names/region-names.json').read_text())['regions'];byregion={(r['session_id'],r['region_id']):r for r in names};con=sqlite3.connect('file:'+str(MEMORY/'memory.sqlite3')+'?mode=ro',uri=True);entities={r[0]:json.loads(r[1]) for r in con.execute('SELECT entity_id,payload FROM entities')};objects={}
 for eid,raw in con.execute('SELECT entity_id,payload FROM observations'):
  o=json.loads(raw);objects[o['session_id'],str(o['node_id'])]=entities[eid]
 con.close();return m,byregion,objects

def attach_annotations(payload):
 if not (MEMORY/'manifest.json').exists():return False
 m,names,objects=registry();sid=payload['meta']['session_id'];v=m['current_map_versions'].get(sid)
 if not v or payload['meta']['dataset']!=v['dataset'] or payload['meta']['map_root']!=v['map_root']:return False
 fingerprint=m.get('source_fingerprints',{}).get(sid)
 if fingerprint:
  for key in ['quality','graph']:
   source=Path(fingerprint[key+'_path'])
   if not source.exists() or hashlib.sha256(source.read_bytes()).hexdigest()!=fingerprint[key+'_sha256']:return False
 for r in payload['regions']:
  if (sid,r['id']) in names:r['naming']=names[sid,r['id']]
 for o in payload['objects']:
  e=objects.get((sid,str(o['id'])))
  if e:o.update(entity_id=e['entity_id'],entity_status=e['status'])
 payload['meta']['annotation_memory_version']='2026-11-12';return True
