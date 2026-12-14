"""Undo rejected global registration without re-integrating or overwriting source."""
import json,numpy as np
from pathlib import Path
from audit_private_geometry_inputs import OUT
r=json.loads((OUT/'visual-alignment-refinement.json').read_text());entry=next(x for x in r['sessions'] if x['session']=='20260914_111154');D=np.array(entry['delta_selected']);U=np.linalg.inv(D);work=OUT/'full-20260914_111154';source=work/'native/backend/mesh.ply';dest=work/'registration-safe-mesh.ply'
with source.open() as f,dest.open('w') as o:
 nv=0
 for l in f:
  o.write(l)
  if l.startswith('element vertex '):nv=int(l.split()[-1])
  if l.strip()=='end_header':break
 for i in range(nv):
  row=f.readline().split();p=np.array(row[:3],float)@U[:3,:3].T+U[:3,3];o.write(' '.join([*(f'{x:.9g}' for x in p),*row[3:]])+'\n')
 for l in f:o.write(l)
evidence=OUT/'local-semantic-evidence/records.json';data=json.loads(evidence.read_text())
for rec in data['records']:
 if rec.get('coordinates','').startswith('Candidate extrinsic, original'):continue
 rec['previous_experimental_aligned_position_m']=rec['position_m'];rec['position_m']=(np.array(rec['position_m'])@U[:3,:3].T+U[:3,3]).tolist();lo,hi=rec['depth_supported_bounds_m'];from itertools import product
 corners=np.array(list(product(*zip(lo,hi))))@U[:3,:3].T+U[:3,3];rec['depth_supported_bounds_m']=[corners.min(0).tolist(),corners.max(0).tolist()];rec['coordinates']='Candidate extrinsic, original cross-date registration; rejected new registration rolled back'
data['limits']=[x for x in data['limits'] if not x.startswith('Two views')]+['One selected frame produced an accepted mask; second requested view had no accepted proposal']
evidence.write_text(json.dumps(data,ensure_ascii=False,indent=2))
for sid in ['20260827_151638','20260911_151539','20260914_111154']:
 p=OUT/'candidate-data'/sid/'pose/poses.txt';T=np.loadtxt(p);np.savetxt(OUT/'candidate-data'/sid/'pose/poses-registration-safe.txt',T)
(OUT/'alignment-adoption-decision.json').write_text(json.dumps(dict(new_registration_adopted=False,reason='Sep14 frozen new-frame correspondences worsened; do not promote validation-only improvement',source_mesh_unchanged=True,output=str(dest),undo_transform=U.tolist(),semantic_index_changed=False),indent=2));print(dest)
