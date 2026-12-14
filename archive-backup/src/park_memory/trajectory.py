"""Traceable trajectory diagnostics; never alters poses or forces closure."""
from pathlib import Path
import base64, hashlib, io, json
import numpy as np
from PIL import Image


def prepare_trajectories(sessions, output, guide=None):
    folder=Path(output)/'trajectory-evidence';folder.mkdir(parents=True,exist_ok=True)
    for s in sessions:
        source=Path(s['dataset']);posefile=source/'pose/poses.txt'
        poses=np.loadtxt(posefile).reshape(-1,4,4);p=poses[:,:3,3]
        t=np.array(json.loads((source/'timestamps.json').read_text()))
        if len(p)!=len(t) or not np.isfinite(p).all() or np.any(np.diff(t)<=0):
            raise ValueError('Invalid trajectory/time correspondence: '+s['id'])
        speed=np.linalg.norm(np.diff(p,axis=0),axis=1)/np.diff(t)
        gap=float(np.linalg.norm(p[-1]-p[0]));zr=float(np.ptp(p[:,2]));peak=int(np.argmax(speed))
        issues=[]
        if gap>5:issues.append('首尾距离较大：需核对是否同一位置，不能直接当定位误差')
        if zr>5:issues.append('地图Z范围较大：需区分真实高差、坐标倾斜与漂移')
        if speed.max()>3:issues.append('有较快位姿变化：需核对对应原帧')
        ids=np.unique(np.r_[np.arange(0,len(p),max(1,len(p)//600)),len(p)-1]).astype(int)
        s['camera']=p[ids].tolist()
        evidence_ids=np.unique(np.r_[np.linspace(0,len(p)-1,40,dtype=int),peak,peak+1]).astype(int)
        samples=[{'frame':int(i),'time':float(t[i]),'position':p[i].tolist()} for i in evidence_ids]
        name='trajectory-evidence-'+s['id']+'.json';dest=folder/name
        sha=hashlib.sha256(posefile.read_bytes()).hexdigest()
        payload={'session':s['id'],'pose_sha256':sha,'dataset':str(source),'frames':[]}
        for row in samples:
            path=source/'rgb'/f"{row['frame']:06d}.png"
            im=Image.open(path).convert('RGB');im.thumbnail((640,360));buf=io.BytesIO();im.save(buf,format='JPEG',quality=72)
            payload['frames'].append({**row,'image':'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()})
        dest.write_text(json.dumps(payload,ensure_ascii=False))
        if guide:
            target=Path(guide)/name
            if target.is_symlink():target.unlink()
            if not target.exists():target.symlink_to(dest.resolve())
        s['trajectory']={'endpoint_distance_m':gap,'path_length_m':float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()),'z_range_m':zr,'max_speed_mps':float(speed.max()),'max_speed_frame':peak,'issues':issues,'status':'重点复核' if issues else '未触发本轮粗筛；非精度验收','pose_sha256':sha,'dataset':str(source),'mapping':s['mapping'],'version':'局部RGB-D修复版本' if 'pose-repair' in str(source) else 'DROID RGB-D版本','evidence_file':name,'samples':samples,'absolute_accuracy_verified':False}
        print('Trajectory evidence',s['id'],round(gap,2),flush=True)
    (folder/'audit.json').write_text(json.dumps([{'session':s['id'],**s['trajectory']} for s in sessions],ensure_ascii=False,indent=2))
