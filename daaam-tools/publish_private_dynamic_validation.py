"""Publish native trajectories and source RGB evidence; never certify physical motion."""
import json, hashlib, shutil, subprocess, sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import plotly.graph_objects as go

B=Path('/home/jialianzheng'); R=B/'daaam-runtime'
O=R/'private-dynamics-20261107'; G=R/'multi-session-20261031/technical-guide'
data=O/'input600'; times=np.asarray(json.loads((data/'timestamps.json').read_text()))
checks={}; trajectories=[]
for mode in ['static','dynamic']:
    p=O/(mode+'600')
    report=json.loads((p/'end-to-end-report.json').read_text())
    count_keys=['input_frames','processed_frames','hydra_successful_steps','native_fused_inputs']
    assert all(report[k]==len(times) for k in count_keys), (mode,report)
    assert report['final_semantic_accounting']['all_prompted_ids_have_response']
    assert report['final_semantic_accounting']['all_prompted_ids_have_nonplaceholder_description']
    assert report['semantic_drain']['finished']
    subprocess.run([sys.executable,str(B/'daaam-tools/audit_native_dynamic_trajectories.py'),
                    str(p/'dsg.json'),'--output',str(O/(mode+'-trajectories.json'))],check=True)
    audit=json.loads((O/(mode+'-trajectories.json')).read_text())
    assert all(t['equal_lengths'] and t['finite_positions'] and t['timestamps_nondecreasing'] for t in audit['trajectories'])
    checks[mode]={'frames':len(times),'native_trajectories':audit['native_nodes_with_saved_trajectory'],
                  'semantic_responses_complete':True,'semantic_drain_finished':report['semantic_drain']['finished'],
                  'main_loop_fps':report['frame_loop_timing'].get('steady_frames_per_second')}
    if mode=='dynamic':
        nodes=json.loads((p/'dsg.json').read_text())['nodes']
        for n in nodes:
            a=n.get('attributes',{}); pts=a.get('trajectory_positions',[]); stamps=a.get('trajectory_timestamps',[])
            if not pts or not stamps: continue
            # Node identifiers exceed JS exact integer precision; serialize as text.
            item={'id':str(n['id']),'positions':pts,'times':[(int(s)/1e9-float(times[0])) for s in stamps],
                  'description':a.get('metadata',{}),'evidence':[]}
            for j in np.unique(np.linspace(0,len(pts)-1,min(6,len(pts)),dtype=int)):
                stamp=int(stamps[j])/1e9; idx=int(np.argmin(np.abs(times-stamp)))
                assert abs(float(times[idx])-stamp)<.02, 'Trajectory stamp outside input support'
                name=f'native-dynamic-frame-{idx:06d}.png'; shutil.copy2(data/'rgb'/f'{idx:06d}.png',G/name)
                item['evidence'].append({'frame':idx,'time_s':float(times[idx]-times[0]),'image':name,'trajectory_point':pts[j]})
            trajectories.append(item)
assert checks['static']['native_trajectories']==0, 'Static control unexpectedly contains dynamic trajectories'
assert checks['dynamic']['native_trajectories']>0, 'No native dynamic trajectories: cannot enable batch using this gate'
config=O/'hydra-native-dynamic.yaml'
proof={'checked_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'session_id':'20260814_094002',
       'frame_range':[0,600],'frame_integrity_passed':True,'native_trajectory_structure_passed':True,
       'native_dynamics_enabled':True,'dynamic_accuracy_validated':False,
       'hydra_config_sha256':hashlib.sha256(config.read_bytes()).hexdigest(),'checks':checks,
       'limits':['Native saved trajectory arrays are real outputs, not verified true motion.',
                 'Source RGB is full-frame context; it does not by itself identify which person or object generated a track.',
                 'No cross-date entity merge, disappearance verdict or surveyed trajectory accuracy accepted.']}
(O/'validation-report.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2))
(G/'原生动态验证结果.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2))
fig=go.Figure()
for item in trajectories:
    pts=np.asarray(item['positions'])
    fig.add_trace(go.Scatter3d(x=pts[:,0],y=pts[:,1],z=pts[:,2],mode='lines+markers',name='候选 '+item['id'][-5:],
        text=[f'输入起点后 {t:.2f}秒' for t in item['times']],hovertemplate='%{text}<br>x=%{x:.2f}, y=%{y:.2f}, z=%{z:.2f}<extra>%{fullData.name}</extra>'))
fig.update_layout(title='原生保存的物体候选轨迹（米）',scene={'aspectmode':'data'},margin=dict(l=0,r=0,t=50,b=0),height=550)
plot=fig.to_html(full_html=False,include_plotlyjs=True)
cards=''
for item in trajectories:
    cards+=f'<section><h2>候选轨迹 {item["id"]} · {len(item["positions"])}个位置记录</h2><div class="grid">'
    for e in item['evidence']:
        cards+=f'<figure><a href="{e["image"]}" target="_blank"><img src="{e["image"]}" loading="lazy"></a><figcaption>输入第{e["frame"]}帧 · 起点后{e["time_s"]:.2f}秒</figcaption></figure>'
    cards+='</div></section>'
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>私有数据原生动态跟踪</title><style>body{max-width:1400px;margin:30px auto;padding:0 22px;background:#f4f7fa;color:#20384a;font:17px/1.7 system-ui}section{padding:20px;background:white;border-radius:12px;margin:20px 0}.note{padding:18px;background:#fff0d6}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}figure{margin:0}img{width:100%}table{border-collapse:collapse}td,th{padding:12px;border:1px solid #ccdce5}a{color:#176794}</style><h1>私有数据：原生动态跟踪已接通</h1><p>8月14日上午前600帧；完全相同的RGB-D、内参和DROID相机位姿，分别运行静态入口与原生动态入口。</p><p class="note">这是启用与结构验证，不是运动准确率验收。轨迹来自Khronos原生输出，可能包含深度噪声、相机位姿误差产生的伪运动。原帧用于核对场景；尚未标注轨迹对应的具体实物。不据此自动判定消防器材移动或消失。</p>'''
page+='<section><table><tr><th>模式</th><th>完整输入／融合</th><th>保存的动态候选轨迹</th></tr>'
for mode,label in [('static','原静态入口'),('dynamic','原生动态入口')]:
    c=checks[mode];page+=f'<tr><td>{label}</td><td>{c["frames"]}／{c["frames"]}</td><td>{c["native_trajectories"]}</td></tr>'
page+='</table><p>动态配置：FreeSpaceMotionDetector → MaxIouTracker → 带tracking层的地图 → MeshObjectExtractor保存时间与三维位置。没有只把静态标志强行改成动态。</p></section>'+plot+cards
page+='<p><a href="原生动态验证结果.json">完整验证记录</a> · <a href="全期批量建图.html">26期任务</a></p></html>'
(G/'原生动态跟踪验证.html').write_text(page)
# The linked frame-by-frame review supersedes the diagnostic all-tracks plot.
subprocess.run([sys.executable,str(B/'daaam-tools/build_dynamic_review_page.py')],check=True)
print(json.dumps(proof,ensure_ascii=False,indent=2))
