"""Map saved production camera poses onto historical RGB-D timestamps for evaluation only."""
from pathlib import Path
import ast,json
import numpy as np
from scipy.spatial.transform import Rotation
O=Path('/home/jialianzheng/daaam-runtime/odometry-comparison-20261106');B=O.parent;D=B/'trajectory-fix-20261030/data';L=B/'multi-session-20261031/datasets/20260827_151638'
ts=np.array(json.loads((D/'timestamps.json').read_text()));lt=np.array(json.loads((L/'timestamps.json').read_text()));raw=np.loadtxt(L/'pose/poses.txt').reshape(-1,4,4);N=len(ts);ix=np.clip(np.searchsorted(lt,ts),1,len(lt)-1);ix=np.where(abs(lt[ix]-ts)<abs(lt[ix-1]-ts),ix,ix-1);err=abs(lt[ix]-ts);valid=err<.005;P=np.full((N,4,4),np.nan);P[valid]=raw[ix[valid]]
obs=json.loads((B/'visual-height-20261106/rgbd-ground-v1/floor-observations.json').read_text());train=[m for m in obs if not m['holdout']];held=[m for m in obs if m['holdout']]
for node in ast.parse((Path(__file__).parent/'evaluate_orb_odometry_comparison.py').read_text()).body:
 if isinstance(node,ast.FunctionDef) and node.name in ['align_gauge','metrics']:exec(compile(ast.Module(body=[node],type_ignores=[]),'shared','exec'))
P,align=align_gauge(P,valid);m=metrics(P,valid,held);r={'method':'Saved LiDAR-inertial body trajectory + estimated camera transform/time offset + LiDAR ground correction + date alignment','source':str(L),'source_frames':len(raw),'matched_visual_frames':int(valid.sum()),'max_match_error_s':float(err[valid].max()),'source_endpoint_distance_m':float(np.linalg.norm(raw[-1,:3,3]-raw[0,:3,3])),'source_first_last_times':list(map(float,lt[[0,-1]])),'gauge_alignment':align,'heldout_floor':m,'limits':['Same depth-plane observations, not surveyed accuracy','Flat LiDAR ground correction was used in trajectory preparation','No extrapolation outside saved support','First-ten-second leveling is not the same metric as mesh ground range or all-training fixed plane residual']}
(O/'lidar-common-floor-comparison.json').write_text(json.dumps(r,indent=2));np.savez_compressed(O/'lidar-production-evaluated.npz',poses=P,valid=valid)
dst=O/'lidar-common-evaluated-dataset';(dst/'pose').mkdir(parents=True,exist_ok=True);np.savetxt(dst/'pose/poses.txt',P.reshape(-1,16))
for n in ['rgb','depth','camera_info.json','timestamps.json']:
 if not (dst/n).exists():(dst/n).symlink_to((D/n).resolve(),target_is_directory=n in ['rgb','depth'])
print('Saved',valid.sum(),'matched camera poses;',m['observations'],'held-out floor observations')
