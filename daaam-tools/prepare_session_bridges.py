"""Prepare reproducible bridge searches from a versioned registration baseline.
Search selection uses appearance only; no geometric acceptance is implied.
"""
import argparse,json,shutil
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--features',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--neighbors',type=int,default=6);a=p.parse_args()
m=json.loads((a.baseline/'input-manifest.json').read_text());val=json.loads((a.baseline/'joint/validation.json').read_text())['sessions'];accepted=sorted((s for s in val if s['passed']),key=lambda s:s['max_m'])
if not accepted:raise SystemExit('No verified second reference; choose additional data before bridge search.')
bridge_ref=accepted[0]['session_id'];a.output.mkdir(parents=True,exist_ok=True)
manifest=a.output/'input-manifest.json'
if manifest.exists():assert json.loads(manifest.read_text())==m
else:manifest.write_text(json.dumps(m,indent=2))
for sid in m['sessions']:
 path=a.output/(sid+'.json')
 if sid!=m['reference'] and not path.exists():shutil.copy2(a.baseline/(sid+'.json'),path)
def folder(name,reference,sids):
 out=a.output/'bridges'/name;out.mkdir(parents=True,exist_ok=True);manifest={**m,'reference':reference,'sessions':{s:m['sessions'][s] for s in sids}};mp=out/'input-manifest.json'
 if mp.exists():assert json.loads(mp.read_text())==manifest
 else:mp.write_text(json.dumps(manifest,indent=2))
 if not (out/'features').exists():(out/'features').symlink_to(a.features.resolve(),target_is_directory=True)
 return out
folder(bridge_ref,bridge_ref,[s for s in m['sessions'] if s!=m['reference']]);features={}
for sid in m['sessions']:
 data=np.load(a.features/(sid+'.npz'));assert str(data['dataset'])==m['sessions'][sid]['dataset'];f=data['features'];features[sid]=f/np.linalg.norm(f,axis=1,keepdims=True)
plan=[]
for s in sorted((s for s in val if not s['passed']),key=lambda s:s.get('max_m') or float('inf'),reverse=True)[:a.neighbors]:
 sid=s['session_id'];score,reference=max((float(np.median(np.max(features[sid]@f.T,axis=1))),other) for other,f in features.items() if other not in [sid,m['reference'],bridge_ref]);out=folder('neighbor-'+sid,reference,[reference,sid]);plan.append({'target':sid,'reference':reference,'median_best_clip_cosine':score,'folder':str(out.resolve()),'selection':'appearance retrieval only; not accepted geometry'})
(a.output/'neighbor-plan.json').write_text(json.dumps(plan,indent=2));print(json.dumps({'bridge_reference':bridge_ref,'extra_neighbors':plan},indent=2))
