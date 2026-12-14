"""Audit saved mesh, captions and scene graph; never count unknown labels as descriptions."""
import argparse
import csv
import json
from pathlib import Path
import yaml
import spark_dsg

parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
args=parser.parse_args()
p=args.output
report=json.loads((p/'end-to-end-report.json').read_text())
annotations=yaml.safe_load((p/'corrections.yaml').read_text())['label_names']
described=[x for x in annotations if x.get('name','').strip().lower() not in ('','unknown')
           and not x.get('name','').startswith('label_')]
mesh=p/'hydra_output/backend/mesh.ply'
vertices=faces=0
with mesh.open() as f:
    for line in f:
        if line.startswith('element vertex '):vertices=int(line.split()[-1])
        if line.startswith('element face '):faces=int(line.split()[-1])
        if line.strip()=='end_header':break
graph=spark_dsg.DynamicSceneGraph.load(str(p/'dsg.json'))
nodes=objects=captioned_objects=0
examples=[]
object_rows=[]
layer_counts={}
for layer in graph.layers:
    layer_counts[str(layer.id)]=layer.num_nodes()
    for node in layer.nodes:
        nodes+=1
        attrs=node.attributes
        if not isinstance(attrs,spark_dsg.KhronosObjectAttributes):continue
        objects+=1
        description=str(attrs.metadata.get().get('description') or '')
        position=attrs.position
        object_rows.append(dict(node_id=node.id.value,semantic_id=attrs.semantic_label,
                                x_m=float(position[0]),y_m=float(position[1]),z_m=float(position[2]),description=description))
        if description.strip().lower() not in ('','unknown') and not description.startswith('label_'):
            captioned_objects+=1
            if len(examples)<8:examples.append(dict(node_id=node.id.value,description=description))
report.pop('caption_entries',None)
# graph.layers enumerates default partitions only. Traversability lives at
# (layer 3, partition 2), so counting only get_layer(3) falsely reports no places.
named_layer_counts={name:graph.get_layer(name).num_nodes()
                    for name in ['OBJECTS','PLACES','TRAVERSABILITY','ROOMS','BUILDINGS']
                    if graph.has_layer(name)}
report.update(annotation_entries=len(annotations),described_semantic_ids=len(described),
              unknown_semantic_ids=len(annotations)-len(described),mesh_vertices=vertices,mesh_faces=faces,
              static_graph_nodes=nodes,object_nodes=objects,described_object_nodes=captioned_objects,
              description_examples=examples,native_layer_node_counts=layer_counts,
              named_layer_node_counts=named_layer_counts,
              traversability_place_nodes=named_layer_counts.get('TRAVERSABILITY',0))
assert report['processed_frames']==report['input_frames']==report['hydra_successful_steps']
assert vertices>0 and faces>0 and described and objects>0 and captioned_objects>0
(p/'end-to-end-report.json').write_text(json.dumps(report,indent=2))
if object_rows:
    with (p/'object-descriptions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(object_rows[0]))
        writer.writeheader()
        writer.writerows(object_rows)
print(json.dumps(report,indent=2))
