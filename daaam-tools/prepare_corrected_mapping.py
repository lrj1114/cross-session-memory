"""Reuse unchanged rectified RGB-D, replace only calibrated camera poses."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--trajectory',type=Path,required=True)
p.add_argument('--base-data',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
args=p.parse_args()
base=args.base_data
manifest=json.loads((base/'manifest.json').read_text())
metadata=json.loads((args.trajectory/'trajectory_metadata.json').read_text())
source_times=np.array(json.loads((args.trajectory/'timestamps.json').read_text()))
base_times=np.array(json.loads((base/'timestamps.json').read_text()))
poses=np.loadtxt(args.trajectory/'pose/poses.txt').reshape(-1,4,4)[::manifest['stride']]
assert len(poses)==len(base_times) and np.allclose(source_times[::manifest['stride']],base_times,atol=1e-6,rtol=0)
world=np.array(manifest['world_change'])
poses=world@poses
args.output.mkdir(exist_ok=False,parents=True);(args.output/'pose').mkdir()
for name in ('rgb','depth'):(args.output/name).symlink_to((base/name).resolve(),target_is_directory=True)
for name in ('camera_info.json','timestamps.json'):shutil.copy2(base/name,args.output/name)
np.savetxt(args.output/'pose/poses.txt',poses.reshape(-1,16))
manifest.update(source=str(args.trajectory),pose_source=metadata['pose_source'],
                trajectory_metadata=str(args.trajectory/'trajectory_metadata.json'),
                loop_constraints_used=metadata['loops_used'],
                uses_endpoint_identity_prior=metadata['uses_endpoint_identity_prior'],
                rgbd_reused_from=str(base))
(args.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2))
