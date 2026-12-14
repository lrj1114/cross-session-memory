"""Publish only measured additional runs; unfinished runs stay unfinished."""
from pathlib import Path
import json,html,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
O=Path('/home/jialianzheng/daaam-runtime/odometry-comparison-20261106');G=O.parent/'multi-session-20261031/technical-guide'
names={'rgbd_ground_loop':'历史VO＋平地约束（参考）','rgbd-full-v1':'ORB RGB-D原试验','rgbd-loop-audit-v3':'ORB RGB-D回环审计重跑','rtab-full-v2':'RTAB-Map RGB-D','droid-full-v1':'DROID-SLAM RGB-D'}
data=json.loads((O/'additional-comparison.json').read_text()) if (O/'additional-comparison.json').exists() else {'methods':{}}
rows=[]
for name in ['rgbd-loop-audit-v3','rtab-full-v2','droid-full-v1']:
 w=O/name;completed=(w/'completed.json').exists();count=max(0,len((w/'frame-audit.csv').read_text().splitlines())-1) if (w/'frame-audit.csv').exists() else 0
 state=json.loads((w/'status.json').read_text()).get('stage','') if (w/'status.json').exists() else ''
 rows.append(f'<tr><td>{names[name]}</td><td>{"完成" if completed else html.escape(state or "运行或准备中")}</td><td>{count}/5997</td></tr>')
result=[];plot=''
if data['methods']:
 font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');fig,axes=plt.subplots(1,3,figsize=(16,5),dpi=150);ref=np.load(O/'rgbd_ground_loop-additional-evaluated.npz')['poses']
 for name,r in data['methods'].items():
  per=r['heldout_floor_common']['per_observation'];t=[x['frame']/10 for x in per];axes[0].plot(t,[x['floor_height_m'] for x in per],'.-',ms=2,label=names[name]);axes[1].plot(t,[x['tilt_deg'] for x in per],'.-',ms=2,label=names[name]);f=np.load(O/(name+'-additional-evaluated.npz'));P=f['poses'];v=f['valid'];a=P[v,:2,3];b=ref[v,:2,3];ca=a.mean(0);cb=b.mean(0);u,s,vt=np.linalg.svd((a-ca).T@(b-cb));Q=vt.T@u.T
  if np.linalg.det(Q)<0:vt[-1]*=-1;Q=vt.T@u.T
  xy=P[:,:2,3]@Q.T+cb-Q@ca;axes[2].plot(xy[:,0],xy[:,1],label=names[name])
  g=r['heldout_floor_common'];end=r['endpoint_distance_m'];loop=r.get('loop_audit');extra=('成功回环 '+str(loop['native_loop_detected_log_count'])) if loop else ('接受回环事件 '+str(r['accepted_loop_events'])+'；间隔超过30秒 '+str(r['accepted_loop_events_over_30s'])) if 'accepted_loop_events' in r else '原生全轨迹优化，非逐帧跟踪认证' if name.startswith('droid') else '历史参考'
  result.append(f'<tr><td>{names[name]}</td><td>{r["valid_frames"]}</td><td>{g["floor_height_p05_p95_span_m"]:.3f}米</td><td>{g["floor_tilt_median_deg"]:.2f}°</td><td>{end:.3f}米</td><td>{extra}</td></tr>' if end is not None else f'<tr><td>{names[name]}</td><td>{r["valid_frames"]}</td><td>{g["floor_height_p05_p95_span_m"]:.3f}米</td><td>{g["floor_tilt_median_deg"]:.2f}°</td><td>缺少原始端点</td><td>{extra}</td></tr>')
 for ax,title in zip(axes,['共同留出地面高度（非绝对误差）','共同留出地面倾角','轨迹形状：仅一次XY刚性展示对齐']):ax.set_title(title,fontproperties=font);ax.grid(alpha=.2);ax.legend(prop=font,fontsize=7)
 for ax in axes[:2]:ax.set_xlabel('录制时间（秒）',fontproperties=font)
 axes[0].set_ylabel('米',fontproperties=font);axes[1].set_ylabel('度',fontproperties=font);axes[2].set_xlabel('X / m');axes[2].set_ylabel('Y / m')
 axes[2].axis('equal');fig.tight_layout();fig.savefig(O/'additional-comparison.png');plt.close(fig);shutil.copy2(O/'additional-comparison.png',G/'无平地约束SLAM对照.png');shutil.copy2(O/'additional-comparison.json',G/'无平地约束SLAM实测.json');plot='<img src="无平地约束SLAM对照.png" alt="实际轨迹与留出地面检查">'
audit=json.loads((O/'input-and-revisit-audit.json').read_text()) if (O/'input-and-revisit-audit.json').exists() else {};audittext='内参清单与ORB配置一致；抽查10组缩图与深度单位一致。原始RGB-D对齐精度仍待独立标定验收。' if audit else '输入核查进行中。'
fusion=''
if (O/'additional-dense-comparison.json').exists():
 d=json.loads((O/'additional-dense-comparison.json').read_text());fusion='<p>相同180训练帧、60留出帧、8厘米体素、24厘米截断：'+ '；'.join(names.get(x['name'],x['name'])+f'：表面距离中位数{x["median_surface_m"]*100:.2f}厘米，P90 {x["median_p90_surface_m"]*100:.2f}厘米' for x in d['variants'])+'。这衡量局部内部一致性，不能替代全程定位真值。</p>'
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>不加平地约束的SLAM对照</title><style>body{font:17px/1.8 system-ui;color:#21384e;background:#f5f7fb;max-width:1300px;margin:30px auto;padding:0 20px}section{background:white;padding:22px;border-radius:12px;margin:18px 0}table{width:100%;border-collapse:collapse}th,td{padding:10px;border:1px solid #dce5ee;text-align:left}th{background:#e8f3f4}img{max-width:100%}.note{background:#fff0d7;padding:16px}a{color:#1763a5}</style><h1>不加平地约束：ORB核查、RTAB-Map、DROID-SLAM实际对照</h1><p class="note">ORB-SLAM3 RGB-D有能力通过三维匹配、优化和有效回环纠正高度与首尾漂移；算法能力不等于这批数据已经成功。没有强制水平或首尾重合。正式地图尚未替换。</p><section><h2>运行进度</h2><table><tr><th>方法</th><th>状态</th><th>输入帧</th></tr>PROGRESS</table><p>原试验、错误内参短暂试跑、正式审计重跑分目录保留；错误内参试跑已终止并排除。</p></section><section><h2>输入与回环检查</h2><p>AUDIT</p><p>起始画面朝大厅，结束画面朝窗边，视野重叠很少。下面为真实画面，不应把同一大厅自动当作同视角回环。16组历史首尾候选，本次独立ORB匹配加深度PnP均未通过；不代表所有其他重访片段都无法匹配。</p><img src="SLAM首尾原始画面对照.png" alt="首尾实际画面对照"></section><section><h2>已完成方法的共同留出检查</h2><p>共同留出地面观测 COMMON 条。允许一次固定方向／高度原点调整；没有逐帧压平或缩放。真实坡道会改变地面指标，因此它不是测绘误差。</p><table><tr><th>方法</th><th>有效导出帧</th><th>地面P5～P95范围</th><th>倾角中位数</th><th>原始首尾距离</th><th>说明</th></tr>RESULTS</table>PLOT FUSION</section><section><h2>怎样理解“不用平地假设”</h2><p>通过墙、柱、门等实际三维对应关系估计运动，可保留真实上下坡；成功回环可以同时修正水平和竖直方向的累计误差。纯RGB-D本身没有IMU的重力方向，地图坐标朝上可作一次固定调整，但这不能消除随路程增长的漂移。</p><p>DROID输入为同一批RGB-D，网络要求尺寸被8整除，去掉最下8行，内参不变。DROID原生非关键帧位姿优化返回全轨迹，不能据此声称每帧都有独立成功跟踪证明。全部结果都不是独立测绘精度验收，也不是DAAAM端到端速度测试。</p><p><a href="无平地约束SLAM实测.json">完整实测指标</a> · <a href="成熟里程计对照报告.html">上一轮RGB-D／IMU报告</a></p></section></html>'''
page=page.replace('PROGRESS',''.join(rows)).replace('AUDIT',audittext).replace('COMMON',str(data.get('common_heldout_floor_observations','待完成'))).replace('RESULTS',''.join(result)).replace('PLOT',plot).replace('FUSION',fusion)
(G/'无平地约束SLAM追加对照.html').write_text(page)
if (O/'revisit-raw-pairs.png').exists():shutil.copy2(O/'revisit-raw-pairs.png',G/'SLAM首尾原始画面对照.png')
prior=G/'成熟里程计对照报告.html'
if prior.exists():
 s=prior.read_text();marker='<p><a href="无平地约束SLAM追加对照.html">新增：ORB回环核查、RTAB-Map与DROID-SLAM同段对照</a></p>'
 if marker not in s:prior.write_text(s.replace('<h1>',marker+'<h1>',1))
print('Published additional comparison:',list(data['methods']))
