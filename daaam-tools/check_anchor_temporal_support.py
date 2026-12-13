"""Independent local sequence consistency audit, without selecting by global fit residual."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from anchor_support import supported_indices
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--component-support',action='store_true');a=p.parse_args();m=json.loads((a.root/'input-manifest.json').read_text());rp=Path(m['sessions'][m['reference']]['dataset']);R=np.loadtxt(rp/'pose/poses.txt').reshape(-1,4,4);rt=np.array(json.loads((rp/'timestamps.json').read_text()))
for path in a.root.glob('202*.json'):
 if path.stem not in m['sessions']:continue
 d=json.loads(path.read_text());sid=d['session_id'];rp=Path(m['sessions'][d.get('reference',m['reference'])]['dataset']);R=np.loadtxt(rp/'pose/poses.txt').reshape(-1,4,4);rt=np.array(json.loads((rp/'timestamps.json').read_text()));tp=Path(m['sessions'][sid]['dataset']);P=np.loadtxt(tp/'pose/poses.txt').reshape(-1,4,4);tt=np.array(json.loads((tp/'timestamps.json').read_text()));es=d['anchors'];supported=[]
 keep,neighbors=supported_indices(es,R,P,rt,tt,a.component_support)
 supported=[{**es[n],'temporal_support_target_frames':sorted({es[v]['target_frame'] for v in neighbors[n]})} for n in keep]
 criterion='Connected measured-motion chain with >=3 distinct target AND reference frames; pairwise links within 12s, <0.3m / 3deg' if a.component_support else 'Two other target frames within 12 s and reference within 12 s; measured local-motion agreement <0.3m / 3deg'
 out={'session_id':sid,'reference':d.get('reference',m['reference']),'input_pairs':len(es),'supported_pairs':len(supported),'supported_target_frames':len({e['target_frame'] for e in supported}),'anchors':supported,'criterion':criterion,'limits':['Local sequence consistency is not global map alignment','No selection using global registration residual']};(a.root/(sid+'-temporal-support.json')).write_text(json.dumps(out,indent=2));print(sid,len(es),len(supported),flush=True)
