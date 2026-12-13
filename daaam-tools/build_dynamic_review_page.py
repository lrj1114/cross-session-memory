"""Link original RGB, native trajectory samples and a top-down map for review."""
import json, shutil
from pathlib import Path
import numpy as np

R=Path('/home/jialianzheng/daaam-runtime'); O=R/'private-dynamics-20261107'
G=R/'multi-session-20261031/technical-guide'; D=O/'input600'
times=np.array(json.loads((D/'timestamps.json').read_text()))
poses=np.loadtxt(D/'pose/poses.txt').reshape(-1,4,4)
camera=json.loads((D/'camera_info.json').read_text()); K=np.array(camera['intrinsics'])
tracks=[]; projection_checks=[]
fix_file=O/'false-motion-fix-report.json'
fix=json.loads(fix_file.read_text()) if fix_file.exists() else None
graph=O/('verified600' if fix else 'dynamic600')/'dsg.json'
for node in json.loads(graph.read_text())['nodes']:
    a=node.get('attributes',{}); pts=a.get('trajectory_positions',[])
    if not pts:continue
    records=[]
    for xyz,stamp in zip(pts,a['trajectory_timestamps']):
        timestamp=int(stamp)/1e9; i=int(np.argmin(np.abs(times-timestamp)))
        assert abs(times[i]-timestamp)<.02
        pc=poses[i,:3,:3].T@(np.array(xyz)-poses[i,:3,3]); q=K@pc
        uv=(q[:2]/q[2]).tolist() if pc[2]>0 else None
        visible=bool(uv and 0<=uv[0]<camera['width'] and 0<=uv[1]<camera['height'])
        depth=None
        if visible:
            dep=np.load(D/'depth'/f'{i:06d}.npy'); x,y=np.rint(uv).astype(int)
            window=dep[max(0,y-2):min(dep.shape[0],y+3),max(0,x-2):min(dep.shape[1],x+3)]
            valid=window[np.isfinite(window)&(window>.1)]
            if len(valid):depth=float(np.median(valid))
        records.append({'frame':i,'time':float(times[i]-times[0]),'xyz':xyz,'uv':uv,
                        'in_view':visible,'camera_depth_m':float(pc[2]),'image_depth_m':depth})
        projection_checks.append({'track':str(node['id']),'frame':i,'in_view':visible,'uv':uv})
    assert len(records)==len(pts) and all(records[i]['frame']<=records[i+1]['frame'] for i in range(len(records)-1))
    tracks.append({'id':str(node['id']),'records':records,
                   'description':a.get('metadata',{}).get('description',''),
                   'review':'画面复核：同一蓝衣行人（仅此短段）' if fix else '对象身份未确认'})
assert len(tracks)==(fix['corrected_candidate_tracks'] if fix else 14)
for i in range(len(times)):
    shutil.copy2(D/'rgb'/f'{i:06d}.png',G/f'native-dynamic-frame-{i:06d}.png')
payload={'tracks':tracks,'times':(times-times[0]).tolist(),'camera':poses[:,:3,3].tolist(),
         'camera_forward':poses[:,:3,2].tolist(),'width':camera['width'],'height':camera['height']}
template=Path('/home/jialianzheng/daaam-tools/dynamic_review_template.html').read_text()
page=template.replace('__REVIEW_DATA__',json.dumps(payload,ensure_ascii=False).replace('</','<\\/'))
if fix:
    page=page.replace('整期动态验证：5,240帧','误检修正后的整期验证：5,240帧').replace('原生动态整期状态.json','原生动态修正整期状态.json')
    page=page.replace('14段候选轨迹',str(len(tracks))+'段筛选后候选轨迹')
    page=page.replace('<section class="panel">','<section class="panel"><p class="notice"><b>已切换到误检修正后的结果。</b>原门框轨迹的7个记录未通过运动证据检查；同段重跑后保留1段候选，逐帧查看支持跟随蓝衣行人。仍有漏检和位置抖动，原模型描述也有错误。<a href="原生动态跟踪原始候选.html">原14条候选（反例保留）</a> · <a href="动态误检修正-运动证据.html">查看运动证据</a></p>',1)
    page=page.replace('<tr><td>原生动态入口</td><td>600／600</td><td>14</td></tr>','<tr><td>原生动态入口（原结果）</td><td>600／600</td><td>14</td></tr><tr><td>加入RGB-D运动证据及时间关联检查</td><td>600／600</td><td>1</td></tr>')
    page=page.replace('14是轨迹片段数，不是14个真实物体。','14是原结果的轨迹片段数，修正后本段保留1段；不能把数量减少当成准确率。')
    page=page.replace('查看原始验证记录</a>','查看原始验证记录</a> · <a href="动态误检修正验证结果.json">误检修正检查记录</a>')
(G/'原生动态跟踪验证.html').write_text(page)
(O/'projection-review-validation.json').write_text(json.dumps({'trajectory_count':len(tracks),
    'trajectory_samples':len(projection_checks),'projected_inside_image':sum(x['in_view'] for x in projection_checks),
    'source_frames_published':len(times),'physical_identity_verified':False,
    'projection':'K @ inverse(T_world_camera) @ native_world_point; no estimated image bounding boxes',
    'checks':projection_checks},ensure_ascii=False,indent=2))
print('Published',len(tracks),'tracks,',len(projection_checks),'projected samples and',len(times),'unaltered RGB frames')
