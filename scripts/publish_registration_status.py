"""Publish versioned registration evidence; never promote rejected transforms."""
import json,hashlib,argparse,base64
from pathlib import Path
import numpy as np
B=Path('/home/jialianzheng/daaam-runtime');parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=B/'unified-registration-20261113');parser.add_argument('--candidate-root',type=Path);parser.add_argument('--candidate-joint-name',default='joint-no-local');args=parser.parse_args();root=args.root;guide=B/'multi-session-20261031/technical-guide';m=json.loads((root/'input-manifest.json').read_text());rows=[]
for sid,s in m['sessions'].items():
 p=Path(s['dataset'])/'pose/poses.txt';assert hashlib.sha256(p.read_bytes()).hexdigest()==s['pose_sha256'];P=np.loadtxt(p).reshape(-1,4,4);ix=np.unique(np.r_[np.linspace(0,len(P)-1,400,dtype=int),len(P)-1]);r={'session_id':sid,'camera':P[ix,:3,3].tolist(),'geometry_url':s['geometry_url'],'pose_sha256':s['pose_sha256'],'status':'待处理'}
 if sid==m['reference']:r.update(status='参考期',alignment_gate_passed=True,T_reference_session=np.eye(4).tolist())
 elif (root/(sid+'.json')).exists():
  d=json.loads((root/(sid+'.json')).read_text());r.update({k:v for k,v in d.items() if k!='anchors'});r['anchor_positions']=[P[e['target_frame'],:3,3].tolist() for e in d['anchors']];r['status']='通过本轮整图对齐检查' if d['alignment_gate_passed'] else ('对应覆盖不足' if d.get('spatial_groups',0)<3 or len(d.get('heldout_errors_m',[]))<d['unique_target_frames'] else '跨区域误差超限')
 correction=root/sid/'correction-validation.json'
 if correction.exists():r['correction']=json.loads(correction.read_text())
 joint=root/'joint'/(sid+'-poses.txt')
 if joint.exists():
  Q=np.loadtxt(joint).reshape(-1,4,4);r['joint_camera']=Q[ix,:3,3].tolist()
  if (root/'joint/validation.json').exists():
   r['joint_validation']=next((x for x in json.loads((root/'joint/validation.json').read_text())['sessions'] if x['session_id']==sid),None)
 depth=root/'joint'/(sid+'-depth.json')
 if depth.exists():r['joint_depth']=json.loads(depth.read_text())['summary']
 r['accepted_joint']=bool(r.get('joint_depth',{}).get('passed') and (sid==m['reference'] or r.get('joint_validation',{}).get('passed')))
 if r['accepted_joint']:r['status']='参考期（共同优化）' if sid==m['reference'] else '通过本轮跨期与局部深度检查'
 geometry=root/'joint'/('geometry-'+sid)/'report.json'
 if geometry.exists():
  g=json.loads(geometry.read_text());r['geometry_ready']=g['native_integrated_frames']==len(P) and g['expected_steps']==len(P)
 if args.candidate_root:
  cp=args.candidate_root/args.candidate_joint_name/(sid+'-poses.txt')
  if cp.exists():
   C=np.loadtxt(cp).reshape(-1,4,4);assert C.shape==P.shape;r['bridge_camera']=C[ix,:3,3].tolist()
  cv=args.candidate_root/args.candidate_joint_name/'validation.json'
  if cv.exists():r['bridge_validation']=next((x for x in json.loads(cv.read_text())['sessions'] if x['session_id']==sid),None)
  trial=args.candidate_root/'joint/validation.json'
  if trial.exists():r['local_motion_trial']=next((x for x in json.loads(trial.read_text())['sessions'] if x['session_id']==sid),None)
  if sid!=m['reference']:r['status']='本轮通过' if (r.get('bridge_validation') or {}).get('passed') else '本轮尚未通过整图验证'
 rows.append(r)
out={'reference':m['reference'],'sessions':rows,'completed':sum(r.get('completed',False) for r in rows),'accepted_other':sum(r.get('accepted_joint',False) and r['session_id']!=m['reference'] for r in rows)}
if args.candidate_root:
 out['bridge_experiment']=json.loads((args.candidate_root/args.candidate_joint_name/'validation.json').read_text())
 out['bridge_experiment']['sessions']=[{k:v for k,v in x.items() if k!='checks'} for x in out['bridge_experiment']['sessions']]
 out['bridge_passed']=sum(s['passed'] for s in out['bridge_experiment']['sessions'])
(guide/'统一坐标检查.json').write_text(json.dumps(out,ensure_ascii=False));(root/'summary.json').write_text(json.dumps(out,ensure_ascii=False))
html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>26期统一坐标检查</title><style>body{font:16px system-ui;color:#173b45;background:#f4f7f7;margin:24px}section{background:white;padding:20px;margin:16px 0;border-radius:10px}canvas{width:100%;max-height:650px;background:#edf3f1}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ccc;text-align:left;padding:10px}button,select{padding:8px}small{display:block;color:#596c73}.warn{background:#fff2d9;padding:16px}a{color:#087e82}</style><h1>26期轨迹总览与统一坐标检查</h1><p>使用各期最新位姿，包含三期新修复版本。此页检查的是跨期背景对齐；首尾接近不等于整图对齐。</p><p id="status"></p><section><label>查看方式 <select id="mode"><option value="accepted">上一轮两期轨迹（历史对照）</option><option value="joint">26期最新优化轨迹（未通过验收）</option><option value="candidate">查看未通过的对齐候选（仅诊断）</option></select></label> <button onclick="location.reload()">刷新检查结果</button> <button onclick="document.querySelector('#mode').value='joint';draw()">把26期放在一起看</button><p class="warn" id="notice"></p><canvas id="plot" width="1400" height="650"></canvas><small>同一米制坐标、等比例俯视；只画轨迹，不代表已经融合三角网格或确认对象身份。位姿优化仍是候选，未替换当前地图。</small></section><section><h2>逐期检查</h2><p>留出残差来自“暂时移除该区域约束后重新优化”的检验；不等于当前全约束地图在现场的真实误差。过去的局部帧对检查与这里的整区域验证口径不同。</p><p>加密版按20米网格留出整片区域，训练匹配再避开10米邻域，避免相邻画面互相验证。早期稀疏版使用15米连通分组。刚性检查要求至少三个区域、覆盖30米、所有留出误差小于0.3米；联合优化还要求留出旋转误差小于3°，局部原始深度一致性没有明显退化；这是内部检查阈值，不是测绘精度声明。</p><table><thead><tr><th>录制</th><th>结果</th><th>上一轮匹配帧 / 区域</th><th>覆盖范围</th><th>拟合中位残差</th><th>整区域留出最大残差</th><th>单期优化后留出最大残差</th><th>上一轮联合优化留出中位 / 最大残差</th><th>本轮多日期连接留出中位 / 最大残差</th><th>加入局部运动的对照实验（未采用）</th></tr></thead><tbody id="rows"></tbody></table></section><script>
if(typeof location!=='undefined' && location.hash==='#joint')document.querySelector('#mode').value='joint';
let data;const fmt=x=>Number.isFinite(x)?x.toFixed(2)+' m':'—';fetch('统一坐标检查.json',{cache:'no-store'}).then(r=>r.json()).then(d=>{data=d;document.querySelector('#status').textContent=`上一轮检查 ${d.completed}/25 个非参考期；当时通过联合位姿与局部深度检查 ${d.accepted_other} 期，另有1期参考地图；不是26期全部通过。参考：${d.reference}。`+(d.bridge_experiment?` 本轮多日期连接：${d.bridge_experiment.session_pairs}组日期连接、${d.bridge_experiment.edges}条跨期约束、${d.bridge_experiment.intra_loop_edges??0}条单期回环、${d.bridge_experiment.measured_local_edges??0}条新测局部运动；本轮通过${d.bridge_passed}个非参考期。两期已重建几何仍保留上一轮版本。`:'');document.querySelector('#rows').innerHTML=d.sessions.map(s=>`<tr><td><a href="${encodeURI(s.geometry_url)}">${s.session_id}</a><small>${s.pose_sha256.slice(0,12)}</small></td><td>${s.status}</td><td>${s.unique_target_frames??'—'} / ${s.spatial_groups??'—'}</td><td>${fmt(s.spatial_span_m)}</td><td>${fmt(s.fit_median_m)}</td><td>${s.heldout_errors_m?.length?fmt(Math.max(...s.heldout_errors_m)):'未覆盖完整验证'}</td><td>${fmt(s.correction?.heldout_max_m)}</td><td>${fmt(s.joint_validation?.median_m)} / ${fmt(s.joint_validation?.max_m)}<small>${s.joint_validation?('最大旋转 '+s.joint_validation.max_rotation_deg?.toFixed(2)+'°；检查 '+s.joint_validation.checked+'/'+s.joint_validation.expected):''}</small></td><td>${fmt(s.bridge_validation?.median_m)} / ${fmt(s.bridge_validation?.max_m)}<small>${s.bridge_validation?('检查 '+s.bridge_validation.checked+'/'+s.bridge_validation.expected+'；'+(s.bridge_validation.passed?'通过本轮检查':'尚未通过')):'—'}</small></td><td>${fmt(s.local_motion_trial?.median_m)} / ${fmt(s.local_motion_trial?.max_m)}</td></tr>`).join('');draw()});document.querySelector('#mode').onchange=draw;
function draw(){let mode=document.querySelector('#mode').value,candidate=mode==='candidate',joint=mode==='joint'||mode==='accepted';document.querySelector('#notice').textContent=mode==='joint'?(data.bridge_experiment?'本轮多日期连接优化候选（含单期重访回环）：':'联合优化候选：')+'这些轨迹已进入同一估计坐标系，但尚未通过整图验收、未重建融合网格；不能据此判断物体移动。':candidate?'诊断视图：虚线是未通过检查的估计对齐，不能用于对象跨期距离、移动或消失判断。':'显示上一轮两期轨迹供历史对照；本轮扩展验证未通过，不能视为当前已验收的整图。';let ss=data.sessions.filter(s=>mode==='joint'?s.joint_camera:mode==='accepted'?s.accepted_joint&&s.joint_camera:s.T_reference_session);let trans=(p,T)=>[0,1].map(i=>T[i][0]*p[0]+T[i][1]*p[1]+T[i][2]*p[2]+T[i][3]);let paths=ss.map(s=>joint?(mode==='joint'&&s.bridge_camera?s.bridge_camera:s.joint_camera).map(p=>p.slice(0,2)):s.camera.map(p=>trans(p,s.T_reference_session))),all=paths.flat();let min=[0,1].map(i=>Math.min(...all.map(p=>p[i]))),max=[0,1].map(i=>Math.max(...all.map(p=>p[i])));let c=document.querySelector('#plot'),ctx=c.getContext('2d'),scale=Math.min(1300/Math.max(1,max[0]-min[0]),520/Math.max(1,max[1]-min[1]));let xy=p=>[(1400-(max[0]-min[0])*scale)/2+(p[0]-min[0])*scale,580-(p[1]-min[1])*scale];ctx.clearRect(0,0,1400,650);ss.forEach((s,k)=>{ctx.strokeStyle=`hsl(${k*137.5%360} 65% 38%)`;let passed=mode==='joint'&&data.bridge_experiment?s.bridge_validation?.passed:s.accepted_joint;ctx.setLineDash(passed?[]:[6,5]);ctx.lineWidth=passed?3:1.5;ctx.beginPath();paths[k].forEach((p,n)=>{let q=xy(p);n?ctx.lineTo(...q):ctx.moveTo(...q)});ctx.stroke();ctx.fillStyle=ctx.strokeStyle;ctx.fillText(s.session_id,20+k%7*195,610+Math.floor(k/7)*12)});ctx.setLineDash([]);ctx.strokeStyle='#173b45';ctx.beginPath();ctx.moveTo(70,30);ctx.lineTo(70+10*scale,30);ctx.stroke();ctx.fillStyle='#173b45';ctx.fillText('10米',70,22)}
</script></html>'''
html=html.replace('<script>','<script type="application/json" id="registration-data">'+json.dumps(out,ensure_ascii=False).replace('<','\\u003c')+'</script><script>',1).replace("fetch('统一坐标检查.json',{cache:'no-store'}).then(r=>r.json())","Promise.resolve(JSON.parse(document.querySelector('#registration-data').textContent))")
if (root/'joint/shared-geometry-manifest.json').exists():html=html.replace('<section><label>','<p><a href="两期共同坐标几何.html">打开两期共同坐标中的实际三维几何 →</a></p><section><label>',1)
if args.candidate_root:
 html=html.replace('<section><label>','<section><h2>本轮如何修复、还卡在哪里？</h2><p>新增8月20日作为第二个连接日期，并为6个较难日期检索其他日期；双侧深度和局部序列检查后进入共同位姿图。另补查单期相隔30秒以上的重访回环；6个问题日期每10帧重新测量短时RGB-D运动，并做正反向核验；该分支出现验证退化，保留为未采用对照，不混入当前叠加候选。逐期验证时移除被测期留出区域附近所有跨期连接，其他日期继续提供背景支撑，保留单期回环；加入局部测量的分支在表中另列。</p><p>新增匹配不能代替准确的单期位姿。若拟合残差很小、移除区域约束后仍偏离，说明该区域仍依赖直接匹配支撑。表中两轮使用的验证集合不同，不宜直接计算提升比例。</p><p>本轮未通过的候选不会覆盖已重建几何或物体位置；原有两期几何保留上一轮版本。</p></section><section><label>',1)
if args.candidate_root and (args.candidate_root/'difficult-background-pairs.jpg').exists():
 evidence='<section><h2>偏差较大区域的原图核对</h2><p>左右是参与留出检查的真实画面。数值表示该区域未参与优化时的预测偏差，不是现场测量误差。图像仍须核对是否为同一处背景；不能仅凭数字确定误匹配或位姿错误。</p><img style="max-width:100%" alt="四组较大留出偏差的原始画面对照" src="data:image/jpeg;base64,'+base64.b64encode((args.candidate_root/'difficult-background-pairs.jpg').read_bytes()).decode()+'"></section>'
 html=html.replace('</body>',evidence+'</body>') if '</body>' in html else html.replace('<script type="application/json"',evidence+'<script type="application/json"',1)
(guide/'26期统一坐标检查.html').write_text(html)
print(out['completed'],out['accepted_other'])
