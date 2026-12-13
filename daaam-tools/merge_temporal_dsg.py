"""Disjoint-union aligned dated Spark DSGs, retaining native temporal observations.
IDs and semantic features are remapped; physical identities are deliberately not guessed.
"""
import json,collections,copy,argparse
from pathlib import Path
import numpy as np
import spark_dsg as sd
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031')
index_path=R/'temporal-index/records.json'; index={r['id']:r for r in json.loads(index_path.read_text())} if index_path.exists() else {}; enriched=0
parser=argparse.ArgumentParser();parser.add_argument('--sessions',nargs='+',default=['20260827_151638','20260911_151539','20260914_111154']);parser.add_argument('--output',type=Path,default=R/'merged');args=parser.parse_args();names=args.sessions;out=args.output;out.mkdir(exist_ok=True);merged=None;counts=collections.defaultdict(int);label_counter=0;mapping={};vertex_offset=0;sessions=[];connection_warnings=[]
for name in names:
 path=R/'semantics'/name/'clustered_dsg_with_summaries.json';raw=json.loads(path.read_text());ids={}
 if merged is None:
  merged={k:copy.deepcopy(v) for k,v in raw.items() if k not in ['nodes','edges','metadata']};merged.update(nodes=[],edges=[],metadata={k:copy.deepcopy(v) for k,v in raw['metadata'].items() if k!='features'});merged['metadata']['features']={}
 else:assert raw['SPARK_DSG_header']==merged['SPARK_DSG_header'],'Incompatible Spark DSG versions'
 for n in raw['nodes']:
  old=int(n['id']);prefix=old>>56;fresh=(prefix<<56)|counts[prefix];counts[prefix]+=1;ids[old]=fresh
 labels={}
 for n in raw['nodes']:
  label=n['attributes'].get('semantic_label')
  if label is not None and 0<=int(label)<1000000 and int(label) not in labels:labels[int(label)]=label_counter;label_counter+=1
  for label,_ in n['attributes'].get('label_weights',[]):
   if 0<=int(label)<1000000 and int(label) not in labels:labels[int(label)]=label_counter;label_counter+=1
 for old,feature in raw['metadata'].get('features',{}).items():
  if int(old) not in labels:labels[int(old)]=label_counter;label_counter+=1
  merged['metadata']['features'][str(labels[int(old)])]=feature
 def source_symbol(value):return chr(value>>56)+'('+str(value&((1<<56)-1))+')'
 text_ids={source_symbol(k):source_symbol(v) for k,v in ids.items()}
 def rewrite(value):
  if isinstance(value,list):return [rewrite(x) for x in value]
  if isinstance(value,dict):return {k:(ids[v] if k=='node_id' and isinstance(v,int) and v in ids else rewrite(v)) for k,v in value.items()}
  if isinstance(value,str):
   import re
   return re.sub(r'[A-Za-z]\(\d+\)',lambda m:text_ids.get(m.group(),m.group()),value)
  return value
 # Backend mesh is separate from graph JSON. Preserve valid index connections.
 mesh=R/'maps'/name/'hydra_output/backend/mesh.ply'
 with mesh.open() as f:
  vertices=faces=0
  for line in f:
   if line.startswith('element vertex '):vertices=int(line.split()[-1])
   if line.startswith('element face '):faces=int(line.split()[-1])
   if line.strip()=='end_header':break
 for n in raw['nodes']:
  old=int(n['id']);attrs=n['attributes'];metadata=attrs.get('metadata',{});metadata=rewrite(metadata) if isinstance(metadata,dict) else {};metadata.update(session_id=name,source_node_id=source_symbol(old),source_node_numeric_id=old,source_graph=str(path),cross_session_identity_verified=False);attrs['metadata']=metadata
  evidence=index.get(name+':'+source_symbol(old))
  if evidence:
   metadata['position_supported']=evidence.get('position_supported',False);metadata['position_source']=evidence.get('position_source');metadata['temporal_index_record_id']=evidence['id']
   if not attrs.get('first_observed_ns') and evidence['observation_intervals']:
    attrs['first_observed_ns']=[round(i['start_unix_s']*1e9) for i in evidence['observation_intervals']];attrs['last_observed_ns']=[round(i['end_unix_s']*1e9) for i in evidence['observation_intervals']];metadata['observation_interval_source']='actual tracked image timestamps grouped at max 0.25s gap';enriched+=1
  if 'semantic_label' in attrs and int(attrs['semantic_label']) in labels:
   metadata['source_semantic_label']=int(attrs['semantic_label']);attrs['semantic_label']=labels[int(attrs['semantic_label'])]
  if attrs.get('label_weights'):attrs['label_weights']=[[labels.get(int(label),int(label)),weight] for label,weight in attrs['label_weights']]
  connections=attrs.get('mesh_connections')
  if connections:
   if all(isinstance(x,int) and 0<=x<vertices for x in connections):attrs['mesh_connections']=[x+vertex_offset for x in connections]
   else:
    metadata['source_mesh_connections']=connections;attrs['mesh_connections']=[]
    connection_warnings.append(dict(session=name,node=source_symbol(old),note='Source connections outside exported backend vertex range; retained in provenance and cleared from merged mesh links'))
  n['id']=ids[old];merged['nodes'].append(n);mapping[name+':'+source_symbol(old)]=dict(id=source_symbol(ids[old]),numeric_id=ids[old])
 for e in raw['edges']:
  e['source']=ids[int(e['source'])];e['target']=ids[int(e['target'])];merged['edges'].append(e)
 sessions.append(dict(session_id=name,source_graph=str(path),nodes=len(raw['nodes']),edges=len(raw['edges']),mesh=str(mesh),mesh_vertex_offset=vertex_offset,mesh_vertices=vertices,mesh_faces=faces));vertex_offset+=vertices
 print('Merged source',name,len(raw['nodes']),flush=True)
merged['metadata']['temporal_sessions']=sessions;merged['metadata']['session_order']=names;merged['metadata']['latest_recorded_session']=names[-1];merged['metadata']['cross_session_object_reconciliation']=False;merged['metadata']['coordinate_frame']='2026-08-27 reference, estimated camera extrinsic, measured ground prior and rigid cross-session registration';merged['metadata']['merged_mesh']=str(out/'mesh.ply')
all_ids={int(n['id']) for n in merged['nodes']};assert len(all_ids)==len(merged['nodes']);assert all(e['source'] in all_ids and e['target'] in all_ids for e in merged['edges'])
path=out/'temporal_dsg.json';path.write_text(json.dumps(merged,separators=(',',':')));(out/'node-id-map.json').write_text(json.dumps(mapping,separators=(',',':')))
# Concatenate already-aligned surfaces; never transform or flatten object geometry here.
headers=[]
for s in sessions:
 with Path(s['mesh']).open() as f:
  lines=[]
  for line in f:
   lines.append(line)
   if line.strip()=='end_header':break
  headers.append(lines)
header=headers[0].copy()
for i,line in enumerate(header):
 if line.startswith('element vertex '):header[i]='element vertex '+str(sum(s['mesh_vertices'] for s in sessions))+'\n'
 if line.startswith('element face '):header[i]='element face '+str(sum(s['mesh_faces'] for s in sessions))+'\n'
with (out/'mesh.ply').open('w') as target:
 target.writelines(header)
 for s in sessions:
  with Path(s['mesh']).open() as f:
   for line in f:
    if line.strip()=='end_header':break
   for _ in range(s['mesh_vertices']):target.write(f.readline())
 for s in sessions:
  with Path(s['mesh']).open() as f:
   for line in f:
    if line.strip()=='end_header':break
   for _ in range(s['mesh_vertices']):f.readline()
   for _ in range(s['mesh_faces']):
    fields=f.readline().split();n=int(fields[0]);assert len(fields)==n+1;target.write(str(n)+' '+' '.join(str(int(v)+s['mesh_vertex_offset']) for v in fields[1:])+'\n')
# Native loader validation catches schema/type or edge-reference mistakes.
check=sd.DynamicSceneGraph.load(str(path));assert check.has_layer('OBJECTS')
report=dict(sessions=sessions,nodes=len(merged['nodes']),edges=len(merged['edges']),semantic_features=len(merged['metadata']['features']),mesh_vertices=sum(s['mesh_vertices'] for s in sessions),mesh_faces=sum(s['mesh_faces'] for s in sessions),native_loader_valid=True,node_ids_unique=True,all_edge_endpoints_valid=True,mesh_connection_warnings=connection_warnings,cross_session_object_identity='Separate per-session identities retained; no claimed physical-instance reconciliation',source_temporal_intervals='Existing native intervals and dynamic trajectories preserved; missing described-node intervals enriched from actual tracked image samples',nodes_with_enriched_time_intervals=enriched)
(out/'merge-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['sessions','mesh_connection_warnings']},indent=2))
