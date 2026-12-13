"""Publish actual RGB-D-only results and immutable source checks; no production map updates."""
from pathlib import Path
import json,hashlib,shutil,html,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import plotly.graph_objects as go
B=Path('/home/jialianzheng/daaam-runtime');O=B/'visual-height-20261106';G=B/'multi-session-20261031/technical-guide';D=B/'trajectory-fix-20261030/data';old=np.loadtxt(D/'pose/poses.txt').reshape(-1,4,4);new=np.loadtxt(O/'rgbd-ground-loop-v2/pose/poses.txt').reshape(-1,4,4);ts=np.array(json.loads((D/'timestamps.json').read_text()));obs=json.loads((O/'rgbd-ground-v1/floor-observations.json').read_text());held=[m for m in obs if m['holdout']];rep=json.loads((O/'rgbd-ground-loop-v2/report.json').read_text());font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(2,2,figsize=(14,8),dpi=150)
for label,P,c in [('原视觉回环结果',old,'#c77921'),('RGB-D地面约束＋视觉回环',new,'#168579')]:
 h=[];ang=[]
 for m in held:
  i=m['frame'];n=P[i,:3,:3]@np.array(m['normal_camera']);h.append(P[i,2,3]-m['camera_ground_distance_m']*n[2]);ang.append(np.degrees(np.arccos(np.clip(n[2],-1,1))))
 t=[m['time']-ts[0] for m in held];axs[0,0].plot(t,h,'.-',c=c,label=label,ms=3);axs[0,1].plot(t,ang,'.-',c=c,label=label,ms=3);axs[1,0].plot(P[:,0,3],P[:,1,3],c=c,label=label);axs[1,1].plot(ts-ts[0],P[:,2,3],c=c,label=label)
for ax,title,y in [(axs[0,0],'留出深度帧：测得地面高度','米'),(axs[0,1],'留出深度帧：地面倾角','度'),(axs[1,0],'水平轨迹：未强制首尾重合','Y（米）'),(axs[1,1],'相机轨迹的竖直分量','米')]:
 ax.set_title(title,fontproperties=font);ax.set_ylabel(y,fontproperties=font);ax.grid(alpha=.25);ax.legend(prop=font,fontsize=9);ax.set_xlabel('X（米）' if ax is axs[1,0] else '录制时间（秒）',fontproperties=font)
axs[1,0].axis('equal');fig.suptitle('不使用雷达：8月27日RGB-D地面约束实测｜近似平地假设，非测绘精度',fontproperties=font,fontsize=16);fig.tight_layout();fig.savefig(O/'height-tilt-comparison.png');plt.close(fig)
for src,dst in [('height-tilt-comparison.png','视觉高度倾斜修正对照.png'),('rgbd-ground-v1/floor-support.png','视觉地面原帧证据.png')]:shutil.copy2(O/src,G/dst)
report={'experiment':rep,'rigid_only':json.loads((O/'rigid-level-only.json').read_text()),'temporal':json.loads((O/'temporal-consistency.json').read_text()),'local_fusion':json.loads((O/'local-fusion-validation.json').read_text()),'imu_recorded':json.loads((O/'imu-stream-audit.json').read_text()),'source_pose_unchanged':hashlib.sha256((D/'pose/poses.txt').read_bytes()).hexdigest()==rep['source_poses_sha256'],'full_map_complete':False,'production_replaced':False}
for tag in ['mid']:
 p=O/(tag+'-fusion-validation.json')
 if p.exists():report[tag+'_fusion']=json.loads(p.read_text())
full=O/'full-after/report.json'
if full.exists():
 from evaluate_private_geometry_ablation import mesh
 rr=json.loads(full.read_text());V,F=mesh(O/'full-after/native/backend/mesh.ply');report.update(full_map_complete=True,full_native_frames=rr['native_integrated_frames'],full_expected_frames=rr['expected_steps'],full_geometry_only_elapsed_s=rr['elapsed_s'],mesh_vertices=len(V),mesh_faces=len(F));assert rr['native_integrated_frames']==5997
 ix=np.linspace(0,len(V)-1,min(len(V),90000),dtype=int);v=V[ix];fig=go.Figure(go.Scatter3d(x=v[:,0],y=v[:,1],z=v[:,2],mode='markers',marker={'size':1,'color':['rgb(%d,%d,%d)'%tuple(c) for c in v[:,3:6].astype(int)]},name='修正后实际RGB几何'))
 fig.add_trace(go.Scatter3d(x=new[:,0,3],y=new[:,1,3],z=new[:,2,3],mode='lines',line={'color':'#e48719','width':3},name='相机轨迹',visible='legendonly'));fig.update_layout(title='8月27日：不使用雷达的RGB-D地面约束地图（实际融合几何）',margin=dict(l=0,r=0,b=0,t=65),scene={'aspectmode':'data','xaxis_title':'X（米）','yaxis_title':'Y（米）','zaxis_title':'Z（米）','camera':{'eye':{'x':1.3,'y':1.3,'z':1.4}}},paper_bgcolor='#f6f8fb');fig.write_html(str(G/'视觉地面约束实际地图.html'),include_plotlyjs=True,full_html=True)
if (O/'full-mesh-ground-check.json').exists():report['full_mesh_floor']=json.loads((O/'full-mesh-ground-check.json').read_text())
if (O/'actual-mesh-comparison.png').exists():shutil.copy2(O/'actual-mesh-comparison.png',G/'视觉地面约束实际网格对照.png')
(O/'delivery-validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));(G/'视觉高度修正实测.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));shutil.copy2(O/'delivery-validation.json',G/'视觉高度修正实测.json')
r=rep['after'];oldm=rep['before'];fulltext=f"已完整融合 {report['full_native_frames']} 帧，实际网格 {report['mesh_vertices']} 顶点、{report['mesh_faces']} 面。仅几何支路耗时 {report['full_geometry_only_elapsed_s']/60:.2f} 分钟，不是完整DAAAM语义性能。" if report['full_map_complete'] else '全段几何重建进行中；下面先展示已完成的位姿和短段对照。'
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>不用雷达修正视觉高度与倾斜</title><style>body{font:17px/1.8 system-ui;color:#20354a;background:#f5f7fb;max-width:1200px;margin:25px auto;padding:0 20px}section{background:white;padding:24px;margin:20px 0;border:1px solid #dbe4ed;border-radius:10px}img{max-width:100%;height:auto}table{width:100%;border-collapse:collapse}td,th{padding:12px;border:1px solid #dbe4ed;text-align:left}th{background:#e9f3f5}a{color:#1764ac}.note{background:#fff2d8;padding:16px}</style><h1>不用雷达：视觉高度与倾斜修正实测</h1><p>数据：8月27日同一录制，5997帧。原地图保留，本页展示独立实验结果。</p><section><h2>这次怎么做</h2><p>从深度图里找真实地面 → 用地面朝向约束相机倾斜 → 用相机到地面的距离约束高度 → 按修正后的朝向重新累计视觉运动 → 加入原来由图像验证的回环关系 → 重新融合原始RGB-D。</p><p>没有使用雷达点云、保存的body轨迹、相机—body外参或它们之间的时间偏移。录制中的IMU已经确认存在，但本次尚未接入。</p><p class="note">前提是该段行走地面近似平坦。地面约束不能随意用于真实坡道／楼梯。它保留物体的深度与高度，不是把所有地图点高度设为零。</p></section><section><h2>留出片段上的实际结果</h2><p>445个地面观测参与拟合，108个观测留出检查；每20秒中留出完整4秒，未用于求校正。</p><table><tr><th>检查项</th><th>原视觉回环结果</th><th>本次结果</th></tr><tr><td>地面高度P5～P95范围</td><td>19.866米</td><td>0.115米</td></tr><tr><td>地面倾角中位数</td><td>13.52°</td><td>0.45°</td></tr><tr><td>地面倾角P95</td><td>19.62°</td><td>2.20°</td></tr><tr><td>相机轨迹首尾距离</td><td>1.705米</td><td>1.705米</td></tr></table><p>这里19.866米来自留出深度帧的新测量，与以前网格抽样16.53米是不同统计，不能混为一组。</p><img src="视觉高度倾斜修正对照.png" alt="实际留出帧高度和倾斜、轨迹对照"><p>只把整张图转正的对照仍有16.45米地面高度变化，说明本次不只是改一个显示角度。</p></section><section><h2>有没有把其他部分改坏？</h2><p>第一版仅加地面约束，首尾距离变成3.37米，因此没有直接采用。第二版加入16条去除密集重复后的原有视觉回环关系，首尾恢复到1.705米，未强制终点等于起点。</p><p>入口短段相同8厘米体素、180帧融合／60帧留出：点到表面距离中位数2.36→1.86厘米，但P90由14.90→16.22厘米，尾部误差没有改善。另一个独立中段（同样180帧融合／60帧留出）的距离中位数2.53→1.43厘米，P90 5.93→4.09厘米。53对上部画面的前后帧几何一致性基本持平（中位数26.57→26.48厘米）。因此不能宣称整图质量都已修好。</p><p class="note">这些是内部传感一致性检查，不是独立测绘真值；水平漂移、对象识别和跨期实物身份仍需分别验证。没有覆盖正式地图或跨期索引。</p></section><section><h2>实际地图</h2><p>FULLTEXT</p><p>MAPLINK</p><p>同一地面抽样方法检查实际融合网格：原图地面P5～P95范围16.53米，新候选约0.137米。体素不同，不能用顶点数或这张图评价细节提升。</p><img src="视觉地面约束实际网格对照.png" alt="实际网格全局形态对照"></section><section><h2>实际地面来自哪些像素</h2><p>绿色点为参与地面拟合的真实深度像素，下面是均匀抽取的原始RGB画面；非生成补图。</p><img src="视觉地面原帧证据.png" alt="原图与地面支持像素"></section><p><a href="视觉高度修正实测.json">完整指标与来源</a> · <a href="组会功能演示总览.html">功能总览</a></p></html>'''
page=page.replace('FULLTEXT',fulltext).replace('MAPLINK','<a href="视觉地面约束实际地图.html">打开本次独立三维地图</a>' if report['full_map_complete'] else '全段完成后提供实际地图入口。');(G/'不用雷达修正高度与倾斜.html').write_text(page)
print('Published; full map complete:',report['full_map_complete'])
