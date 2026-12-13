"""Audit frame 555 and route breaks using original completed-run evidence."""
import hashlib
import json
from pathlib import Path
import numpy as np
from park_memory.raw_comparison import RawComparison

ROOT=Path(__file__).resolve().parents[1]
v=RawComparison(ROOT/'artifacts/online');v.status();archive=v.archives['new']
paths=[archive.folder/name for name in ['timeline.ndjson','frames.ndjson','live.sqlite3']]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
before={str(p):sha(p) for p in paths}
m=v.playback_manifest();state=v.state(m['timeline'][555]['time']+.000001)['runs']['new']
records={}
for suffix in ['17284b3c','bd31bbe4']:
    annotation=next(a for a in state['frame']['annotations'] if a['entity_id'].endswith(suffix))
    obs=[o for o in v.history('new',annotation['entity_id'])['observations'] if int(o['frame_id'])<=555]
    records[suffix]=dict(annotation=annotation,observations_through_frame=len(obs),
        with_saved_camera_depth=sum(o.get('evidence',{}).get('camera_position') is not None for o in obs),
        with_saved_world_position=sum(o.get('position') is not None for o in obs))
assert records['17284b3c']['annotation']['map_status']=='located'
assert records['bd31bbe4']['annotation']['position'] is None
assert records['bd31bbe4']['observations_through_frame']==22
assert records['bd31bbe4']['with_saved_camera_depth']==0
root=Path(v.config['source_dataset']);depth=np.load(root/'depth/000555.npy',allow_pickle=False)
x0,y0,x1,y1=map(int,records['bd31bbe4']['annotation']['bbox']);region=depth[y0:y1,x0:x1]
valid=region[np.isfinite(region)&(region>0)]
depth_summary=dict(source=str(root/'depth/000555.npy'),sha256=sha(root/'depth/000555.npy'),
    bbox=[x0,y0,x1,y1],pixels=int(region.size),nonzero_pixels=int(valid.size),
    depth_quantiles_m=np.quantile(valid,[0,.5,1]).tolist(),
    accepted_depth_pixels=int(np.sum(np.isfinite(region)&(region>.3)&(region<12))),
    note='Bounding-box audit; source mask is not reconstructed. The entire box is beyond the original 12 m acceptance limit.')
assert depth_summary['accepted_depth_pixels']==0
assert before=={str(p):sha(p) for p in paths}
result=dict(frame_id=555,source_time_s=m['timeline'][555]['time'],records=records,bench_depth=depth_summary,
    trajectory_discontinuities=m['runs']['new']['trajectory_discontinuities'],
    source_sha256=before,source_unchanged=True,models_run=False,
    note='Map corrections are not observed motion. Missing depth and missing world pose are reported separately. No coordinates or walking segments were invented.')
out=ROOT/'artifacts/map-review/entities-route/source-audit.json';out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print('read-only evidence audit passed:',out)
