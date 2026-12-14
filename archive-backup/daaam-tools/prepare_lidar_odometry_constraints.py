"""Recover measured body-relative motion at RGB-D timestamps, without a floor prior."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    m=json.loads((a.root/'input-manifest.json').read_text())
    calpath=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/calibration/handeye-report.json')
    cal=json.loads(calpath.read_text());X=np.array(cal['T_body_camera']);lag=cal['time_offset_s'];report=[]
    for sid,e in m['sessions'].items():
        source=Path('/home/jialianzheng/daaam-runtime/all-sessions-20261106/sources')/sid/'lidar/trajectory.csv'
        rows=[r for r in csv.DictReader(source.open()) if r['pose_valid']=='true']
        t=np.array([float(r['pose_host_time_s']) for r in rows]);xyz=np.array([[float(r[k]) for k in ['x','y','z']] for r in rows]);q=np.array([[float(r[k]) for k in ['qx','qy','qz','qw']] for r in rows])
        good=np.isfinite(t)&np.isfinite(xyz).all(1)&np.isfinite(q).all(1)&(np.linalg.norm(q,axis=1)>.5)
        t,xyz,q=t[good],xyz[good],q[good];keep=np.r_[True,np.diff(t)>1e-6];t,xyz,q=t[keep],xyz[keep],q[keep]
        assert np.all(np.diff(t)>0)
        data=Path(e['dataset']);ts=np.array(json.loads((data/'timestamps.json').read_text()))+lag
        k=np.clip(np.searchsorted(t,ts),1,len(t)-1);valid=(ts>=t[0])&(ts<=t[-1])&((t[k]-t[k-1])<=.5)
        P=np.repeat(np.eye(4)[None],len(ts),axis=0);P[valid,:3,:3]=Slerp(t,Rotation.from_quat(q))(ts[valid]).as_matrix()
        P[valid,:3,3]=np.column_stack([np.interp(ts[valid],t,xyz[:,j]) for j in range(3)])
        P[valid]=P[valid]@X
        supported_pairs=valid[:-1]&valid[1:]
        speeds=np.linalg.norm(np.diff(P[:,:3,3],axis=0),axis=1)/np.diff(ts)
        angular=Rotation.from_matrix(np.transpose(P[:-1,:3,:3],(0,2,1))@P[1:,:3,:3]).magnitude()/np.diff(ts)
        max_speed=float(speeds[supported_pairs].max()) if supported_pairs.any() else None
        max_angular=float(angular[supported_pairs].max()) if supported_pairs.any() else None
        # Conservative whole-session rejection: a producer's pose_valid flag
        # does not guarantee tracking success. Do not clip, rescale or flatten.
        healthy=bool(supported_pairs.any() and max_speed<5 and max_angular<2*np.pi)
        if not healthy:valid[:]=False
        np.savez_compressed(a.output/(sid+'.npz'),poses=P,valid=valid,timestamps=ts-lag)
        scanroot=source.parent/'frames'
        if not any(scanroot.glob('*.npz')):scanroot=Path('/home/jialianzheng/demo-l3')/sid/'lidar/frames'
        report.append(dict(session_id=sid,valid_frames=int(valid.sum()),frames=len(ts),unsupported_frames=np.flatnonzero(~valid).tolist(),
                           accepted_for_trial=healthy,max_speed_m_s=max_speed,max_angular_rad_s=max_angular,
                           source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),scan_root=str(scanroot),scan_files=len(list(scanroot.glob('*.npz')))))
    result=dict(calibration=str(calpath),calibration_sha256=hashlib.sha256(calpath.read_bytes()).hexdigest(),sessions=report,
                method='Saved FastLIO body poses interpolated only inside support and gaps <=0.5s; T_world_camera=T_world_body(t+offset)@T_body_camera',
                limits=['Estimated hand-eye calibration, not factory truth','No floor flattening or endpoint constraint','Unsupported intervals retain previous visual odometry in the graph','Saved LiDAR odometry can drift; requires reserved-image and surface validation'])
    (a.output/'manifest.json').write_text(json.dumps(result,indent=2));print(json.dumps({r['session_id']:r['valid_frames'] for r in report}))

if __name__=='__main__':main()
