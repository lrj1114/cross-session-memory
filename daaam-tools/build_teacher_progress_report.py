"""Build a self-contained, versioned teacher report from saved experiment evidence."""
from pathlib import Path
import json,html,base64,io,hashlib,statistics,datetime,shutil,subprocess
import numpy as np
from PIL import Image
B=Path('/home/jialianzheng');D=B/'daaam-runtime';R=D/'progress-report-20261111';G=D/'multi-session-20261031/technical-guide';R.mkdir(exist_ok=True)
def read(p):return json.loads(Path(p).read_text())
def pic(p,width=1200):
 im=Image.open(p).convert('RGB');im.thumbnail((width,900));buf=io.BytesIO();im.save(buf,format='JPEG',quality=84);return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
def link(name,label=None):return '<a class="button" target="_blank" rel="noopener" href="http://127.0.0.1:8766/guide/'+name+'">'+(label or name.removesuffix('.html'))+' ↗</a>'
def table(head,rows):return '<div class="tablewrap"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
versions=read(D/'pose-repair-20261111/current-versions.json');quality=read(D/'pose-repair-20261111/quality/summary.json');validation=read(D/'pose-repair-20261111/validation.json');assert validation['current_internal_geometry_screen_passed']==26
plan=read(D/'pose-repair-20261111/repair-plan.json');memory=read(D/'recovery-quality-20261110/ltmem/manifest.json');methods=read(D/'odometry-comparison-20261106/all-methods-comparison.json')['methods'];rows=[];trajectories={};sources=[]
for sid,v in sorted(versions.items()):
 result=read(Path(v['mapping'])/'result.json');q=next(x for x in quality['sessions'] if x['session_id']==sid);P=np.loadtxt(Path(v['dataset'])/'pose/poses.txt').reshape(-1,4,4);ts=np.asarray(read(Path(v['dataset'])/'timestamps.json'));ix=np.unique(np.linspace(0,len(P)-1,500,dtype=int));trajectories[sid]={'points':np.round(P[ix,:3,3],3).tolist(),'seconds':np.round(ts[ix]-ts[0],2).tolist(),'frames':ix.tolist()}
 rows.append({'sid':sid,'frames':result['input_frames'],'fps':result['main_loop_fps'],'wall_s':result['mapping_process_wall_s_including_model_initialization'],'motion_s':result.get('motion_evidence_preparation_s',0),'repaired':sid in plan,'objects':q['objects'],'depth_fraction':q['sampled_depth_valid_fraction_median'],'speed_max_mps':q['speed_max_mps'],'internal_screen':q['geometry_consistency_screen_passed'],'regions':read(D/('pose-repair-20261111/'+sid+'/completed.json' if sid in plan else 'all-sessions-20261106/'+sid+'/completed.json')).get('hierarchy',{}).get('regions'),'caption_p95_s':result.get('caption_latency',{}).get('request_to_caption_wall_s',{}).get('p95_s')})
 sources.append({'session_id':sid,'result':str(Path(v['mapping'])/'result.json'),'result_sha256':hashlib.sha256((Path(v['mapping'])/'result.json').read_bytes()).hexdigest(),'dataset':v['dataset'],'quality_report':str(D/'pose-repair-20261111/quality'/sid/'report.json')})
N=sum(x['frames'] for x in rows);assert len(rows)==26 and N==168987
fpsmedian=statistics.median(x['fps'] for x in rows);fpsmin=min(x['fps'] for x in rows);fpsmax=max(x['fps'] for x in rows)
repairs=[]
for sid,j in plan.items():
 a=read(Path(j['trial'])/'repair-report.json');d=read(Path(j['trial'])/'depth-comparison.json');repairs.append({'sid':sid,'before':a['old_max_speed_mps'],'after':a['new_max_speed_mps'],'frames':a['frames'],'depth_before':d['depth_projection_median_before_m'],'depth_after':d['depth_projection_median_after_m']})
manifest={'report_date':'2026-11-11','recordings':26,'total_frames':N,'current_map_object_fragments':sum(x['objects'] for x in rows),'current_internal_consistency_passed':26,'independent_absolute_accuracy_accepted':False,'current_maps':rows,'versions':versions,'pose_repairs':repairs,'ltmem_previous_version':memory,'native_dynamic_full':{'frames':5240,'candidate_tracks':2,'physical_accuracy_accepted':False},'model_audit':'模型配置核查.md','sources':sources,'source_scope':'Saved real run results; no new mapping/model/API experiment executed for report','cloud_model_calls_started_for_report':0,'visual_review':{'aggregation':read(D/'visual-review-20261111/aggregation-coverage.json'),'candidate_coverage':read(D/'visual-review-20261111/candidate-coverage.json'),'layered_map_views':26,'dynamic_inline_native_records':11}}
(R/'report-evidence.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
current_entities=read(D/'entity-memory-20261112/manifest.json')
entity_browser=read(D/'entity-memory-20261112/browser-data.json')
manifest['source_scope']='Current map artifacts plus 2026-11-12 actual CLIP features/scene classification, RGB-D pair validation and native LT-Mem replay; no new mapping or paid API calls';manifest['report_date']='2026-11-12';manifest['current_entity_memory']=current_entities;manifest['region_naming']=read(D/'entity-memory-20261112/region-names/manifest.json');(R/'report-evidence.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
manifest['dynamic_continuity']=read(D/'dynamic-continuity-20261112/validation.json')
manifest['dynamic_inventory']=read(D/'dynamic-continuity-20261112/inventory.json')
manifest['source_scope']+='; local Grounding DINO per-frame person detection and bidirectional LK continuity test on 81 frames'
(R/'report-evidence.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
park_memory=read(D/'park-memory-20261112/manifest.json')
manifest['park_memory']={k:v for k,v in park_memory.items() if k not in ['source','policy']}
(R/'report-evidence.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
inline_scripts=[]
sections=[]
def section(id,title,kicker,body,note):sections.append({'id':id,'title':title,'kicker':kicker,'body':body,'note':note})
section('overview','现在完成到哪一步？','01 / 汇报结论',f'''
<div class="hero"><p class="eyebrow">DAAAM × LT-Mem · 私有录制适配与验证</p><h2>已能生成地图、查证据，<br>正在补齐可信的跨期记忆。</h2><p>工作以自己的环保园录制为主；公开CODa实验是独立对照。</p></div>
<div class="stats"><div><b>26</b><span>期真实录制 · 已完整建图</span></div><div><b>{N:,}</b><span>帧完成融合及语义收尾</span></div><div><b>5 / 5</b><span>位姿跳变修复后完整重建</span></div><div><b>{current_entities["cross_session_candidate_entities"]} / 0</b><span>新版跨期候选实体 / 人工确认实体</span></div></div>
<div class="card"><h3>新增：26期园区实体与事件记忆</h3><p>联合索引已建立：6859条筛选观测、6842个候选实体、14组跨期候选、1561个安全相关观测片段。原坐标和证据逐条保存；整图统一坐标融合与真实风险事件验收尚未完成。</p><p><a class="button" href="http://127.0.0.1:8766/guide/园区实体与事件记忆.html" target="_blank">打开园区联合记忆</a></p><p class="muted">14组是本版按园区描述类别筛选后的范围；下文25组是原先静态优选样本的范围，口径不同。通用核心已整理到park-memory/。</p></div><div class="columns"><div class="card good"><h3>可以展示</h3><p>逐期地图、对象描述与原始画面、观测时间查询、区域聚合、动态短段、消防器材检测及记忆更新链。</p></div><div class="card amber"><h3>尚不能报告</h3><p>整段绝对定位精度、可靠的跨期移动／消失准确率，或已复现两篇论文的完整基准成绩。</p></div></div>
<p class="muted">版本：地图采用11月11日修复后结果；新版实体记忆已于11月12日使用当前地图重建，旧版记忆单独保留。26期是26次录制，不是26个不同日期，也不是26期已统一合图。</p>
''','开场建议：我完成了从私有RGB-D到地图、语义和记忆查询的工程链路，同时保留了失败与质量检查。现在主要瓶颈已转向位姿、对象身份和真实变化的验证。')
section('work','这段时间具体做了什么？','02 / 工作主线','''
<div class="steps"><div><b>① 整理真实输入</b><p>核对26期目录；整理彩色、对齐深度、内参和真实时间戳；检查尺寸、单位、帧与位姿对应。</p></div><div><b>② 准备可用位姿</b><p>先做RGB-D VO与回环；后来试保存雷达惯性轨迹；又比较ORB、RTAB、DROID及IMU方案。</p></div><div><b>③ 跑通DAAAM</b><p>分割／跟踪、选帧、DAM描述、原生几何融合、语义收尾、场景图和区域后处理。</p></div><div><b>④ 接记忆与应用</b><p>实际导入LT-Mem核心；加入日期查询与原帧证据，尝试消防检测、计数和巡检状态回放。</p></div><div><b>⑤ 查错并重建</b><p>修复两期退出崩溃、动态门框误检和五期位姿跳变；补齐版本与验收记录。</p></div></div>
<div class="card"><h3>DAAAM真正需要什么？</h3><div class="flow"><span>彩色图＋对应深度＋内参</span><i>＋</i><span>各帧相机位置与朝向＋正确时间对应</span><i>→</i><span>DAAAM地图与描述</span></div><p>雷达与相机安装外参是早期准备相机位姿的手段，并非RGB-D入口强制要求的额外输入。当前26期主线使用DROID RGB-D相机位姿。</p></div>
''','不要把保存轨迹路线与DROID叠成一套方法，也不要把早期VO优化成绩归给当前地图。私有数据补位姿属于本地额外工作，论文实验提供输入位姿。')
models_a=[
['分割／跟踪','FastSAM＋BoT-SORT；通用代码TensorRT engine','FastSAM-x.pt＋BoT-SORT／ReID .pt','同家族，后端有差异；TensorRT迁移尚未完成'],
['物体描述','DAM-3B','DAM-3B实际推理','核心描述模型家族一致；掩码和描述仍可能错'],
['语义特征','论文CLIP-L/14＋Sentence-T5-xl','当前26期：离线CLIP-B/16描述文本向量做区域聚类','在线图像／句向量关闭，属于简化配置'],
['区域摘要','论文E用LLM，该段未单列型号','本地Qwen3-4B-Q4_K_M，选证据与摘要','先复用可运行的本地服务；非同模型／同摘要流程'],
['问答推理','论文主实验GPT-5-mini','本地Qwen3-4B量化；公开seq0用官方工具适配','当时GPT服务未就绪，先建立可复查本地基线']]
models_b=[
['感知／对齐','MASt3R-SLAM多会话＋SAM3','DROID RGB-D＋DAAAM观测／局部背景匹配','已有实测深度和DAAAM观测；未完整部署LT前端'],
['检索特征／存储','BGE-small＋ChromaDB','CLIP-B/16图像＋描述文本；SQLite归档','复用现有感知与特征，不是BGE/Chroma同配置'],
['仲裁／先验','论文Gemini2.5Pro；小模型对照Qwen2.5-3B','本地Qwen3-4B-Q4_K_M','复用本地选择接口，模型与解码接口有差异'],
['记忆核心','Live／Delta／Meta、ReID、变化与更新规则','官方6个核心模块实际导入执行','核心接入，候选、可见性与页面是本地适配']]
section('models','论文模型与我们现在的模型一样吗？','03 / 模型核查',
'<p class="lead">部分一致，部分替换。不能把“装了同一框架”说成“相同配置复现”。</p><h3>DAAAM</h3>'+table(['环节','论文／官方参考','当前私有26期','不同原因／影响'],models_a)+'<h3>LT-Mem</h3>'+table(['环节','论文／官方参考','当前集成','不同原因／影响'],models_b)+'''
<div class="note"><b>两个容易误读的地方：</b>LT-Mem论文主实验是Gemini2.5Pro，但开源建记忆默认Qwen2.5-3B，问答另用Gemini（先前核查代码示例为gemini-3.8-flash）。DAAAM通用配置的Sentence-T5字段为空，也不等于论文两路特征已经启用。</div>
<details><summary>历史分支与当前26期要分开</summary><p>早期三期检索曾用CLIP-B/16＋Sentence-T5-xl；公开seq0基线用PE-Core-L14-336＋Sentence-T5-xl。Sentence-T5完整权重已有且实际运行过，但当前26期批处理并未整体采用这两套配置。配置文件保留gpt-5-mini字样不能证明实际调用了GPT。</p></details>
<p class="sources">依据：<a href="https://arxiv.org/html/2512.00565v1" target="_blank" rel="noopener">DAAAM论文</a> · <a href="https://github.com/MIT-SPARK/DAAAM/blob/main/config/pipeline_config.yaml" target="_blank" rel="noopener">DAAAM配置</a> · <a href="https://arxiv.org/html/2608.19059v1" target="_blank" rel="noopener">LT-Mem论文</a> · <a href="https://github.com/yumin1102/LT-Mem" target="_blank" rel="noopener">LT-Mem官方README</a></p>
'''+link('模型配置核查-20261111.md','完整模型核查与恢复条件'),
'最关键的区别：DAM一致，但语言模型和部分特征不同；LT-Mem实际用了原生记忆规则，同时替换了感知和模型接口。这是集成复现，不能声称原始全套端到端复现。')
section('maps','26期地图：现在可以逐期查看','04 / 当前成果',f'''
<div class="columns"><div class="card"><h3>这张地图怎么读、能做什么？</h3><p>先看彩色几何与路线，再按区域浏览对象，点选候选检查原始画面与观测时间。可用于回溯证据、检查覆盖与对象候选；尚不是已验收的导航或自动缺失判断系统。</p><p>当前地图共{sum(x['objects'] for x in rows):,}个对象片段节点，<b>不是相同数量的独立实物</b>。</p><label>选择录制 <select id="map-select"></select></label><p id="map-detail"></p><a id="open-map" class="button primary" target="_blank" rel="noopener">打开有图层与原图辅助的完整地图 ↗</a></div><div class="card"><h3>路线索引预览（不是完整地图）</h3><svg id="trajectory" viewBox="0 0 520 330" role="img" aria-label="所选录制的相机轨迹俯视图"><path id="traj-path" fill="none" stroke="#167f84" stroke-width="2.5"/><circle id="traj-point" r="5" fill="#dc7849"/><text id="traj-scale" x="30" y="323" fill="#536d74" font-size="13"></text></svg><label>轨迹抽样时间 <input type="range" id="traj-time" min="0" max="499" value="0"></label><p id="traj-caption"></p><small>这里只是路线索引。完整地图入口现提供二维俯视／三维彩色面、地点聚合、对象框、原图和质量解释。各期仍是独立坐标。</small></div></div>
<div class="note"><b>为什么之前不像论文图？</b>旧页面把网格顶点抽样和所有调试点叠在一起，并没有画清物体框和层级关系。论文图同时组织彩色几何、对象和区域关系。现在补上这些读图层，但展示改善不代表几何质量已提高。</div><div class="note"><b>当前26/26通过的是内部筛查。</b>检查全量输入与位姿、融合计数，以及每期64帧深度和相邻／约半秒投影。可用深度比例的逐期中位数约41.9%～56.0%，会受拍摄环境和当前融合范围影响；远景、玻璃等仍可能缺面。</div>
<h3>新版实际地图界面：9月14日示例</h3><img class="figure" src="{pic(D/'visual-review-20261111/新版地图二维预览.png',1400)}" alt="9月14日实际地图的新二维彩色表面视图、路线与图层开关"><p class="caption">真实输出的彩色网格俯视投影，默认关闭遮挡几何的调试点。图上留白可能是未拍摄、无有效深度或没有融合，并不是自动判定为空地。</p><div class="card"><h3>看好坏，按这三步核对</h3><p>① 环境：固定墙、柱、门有没有重影或断裂；绕回原处时是否对上。② 对象：打开对象框并点原图，看框、描述和实际物体是否对应。③ 数字：质量页看深度覆盖和投影一致性；首尾接近不能证明整条路线准确。要报告绝对精度仍需独立地标或真值。</p></div>
<details><summary>展开26期地图与检查清单</summary><div id="map-table"></div></details>
<div class="buttons">{link('全期批量建图.html','26期地图总入口')}{link('五期位姿修复与变化验收.html','最新质量检查与修复对照')}</div>
''','26期都是实际录制，原始远端清单限定demo-l3。初筛11期保存轨迹异常不代表11期全部原始传感数据坏；其余15期也不是全项质量合格。当前选择是候选内部一致性筛查，不是所有SLAM在26期都穷举后证明最优。')
pose_table=[]
for key in ['rgbd_ground_loop','rgbd-loop-audit-v3','rtab-full-v2','droid-full-v1','lidar-production']:
 m=methods[key];pose_table.append([m['name_zh'],f"{m['heldout_planarity_p05_p95_span_m']:.3f} m",f"{m['source_endpoint_distance_m']:.2f} m",'是' if m['uses_approximate_flat_ground_input_prior'] else '否'])
repair_table=[[x['sid'],f"{x['before']:.2f} → {x['after']:.2f} m/s",f"{x['frames']:,}"] for x in repairs]
section('poses','位姿问题：做过对照，也修过具体异常','05 / 技术排查',
'<h3>11月6日历史对照：同一8月27日录制</h3>'+table(['方案','留出地面残差P5～P95跨度','首尾距离','平地输入先验'],pose_table)+'''
<p class="muted">445条训练、108条留出地面观测；只移除一次固定全局倾斜。平整度和首尾距离都不是测绘定位误差，真实坡度也会影响指标；不能据此宣布一种方法全场景最好。</p>
<p>ORB回环审计未成功接受整圈回环；RTAB有短时间回环但未连接整圈；RGB-D＋IMU也实际试过，初始化／位置发散尚未解决。DROID本次整段一致性较好，因此进入批量候选；它同样会出错。</p>
<h3>11月11日：五期局部跳变已修复并完整重建</h3>'''+table(['录制','整段最大瞬时速度：修复前→后','重建全部帧数'],repair_table)+'''
<p>重新从原RGB-D匹配局部运动，做局部位姿图优化；必要时放宽冲突关键帧先验，并刚性传递末端修正。没有插值抹平，也没有加平地或强迫首尾相等。</p><p class="note">最大速度只是异常门槛。8月19日剩余4.57m/s峰值未独立确认；9月14日部分较差帧对投影残差略增。全程漂移和跨期配准仍需固定地标或外部真值检查。</p>
<details><summary>早期闭环与高度改进：保留的历史工作</summary><p>早期RGB-D VO加入视觉重访约束，首尾26.67→1.70m；后来当前主轨迹已更换，不能把旧VO成绩归给当前DROID。早期保存轨迹路线用雷达局部地面修正高度／倾斜。视觉平地约束也尝试过，但近似平地是假设，不适合直接推广到坡道、楼梯。</p></details>
<div class="buttons">'''+link('所有位姿方案对比.html','同口径方案对照')+link('五期位姿修复与变化验收.html','五期原图与修复前后地图')+'</div>',
'这些数字不是定位精度排行榜。我们通过真实RGB-D修掉了发现的跳变，但绝对精度、整圈闭合与跨日期对应仍是不同检查项。')
section('geometry','地图破碎：检查了输入和融合，不只改网页','06 / 几何与语义',f'''
<div class="columns"><div><img class="figure" src="{pic(D/'geometry-improvement-20261105/入口原始RGB与深度.png')}" alt="实际入口彩色图、深度和有效深度区域"><p class="caption">原始入口：看得清楚，不等于所有像素都有可融合深度。</p></div><div class="card"><h3>真实执行的检查</h3><p>三期入口各240帧检查尺寸与投影；抽样全段深度；检查外参、时间偏移、雷达一致性；用180帧融合、60帧留出，比较重建参数。</p><p>9月14日入口表面距离中位数6.44→4.45cm；未参与选参的中段3.78→2.66cm。仍有缺面、较大尾部残差，不能称重建已全面修好。</p></div></div>
<div class="columns"><div class="card"><h3>被拒绝的“改善”也保留</h3><p>跨日期精配准在旧验证对应上改善，但新帧43.9→51.6cm退化，因此没有采用。没有靠增加ICP次数强行合图。</p></div><div class="card"><h3>区域聚合已经跑过</h3><p>所有26期都有离线区域后处理；自动区域来自语义／地点聚类，不等于人工确认的真实房间。当前26期采用文本CLIP特征与启发式对象归属，仍不同于论文完整表征。</p></div></div>
<div class="buttons">{link('重建改进与验证.html','重建对照与原帧')}{link('区域命名与画面核对.html','早期三期区域与原帧核对')}</div>
''','局部留出重建有改善，但不能以一处中位数下降证明整段地图准确。早期三期页面保留历史；下一节直接展示当前26期实际聚合，版本要区分。')
aggregation=read(D/'visual-review-20261111/aggregation-inline.json');inline_scripts.append(aggregation['script'])
section('aggregation','小地点怎样汇成大区域？26期实际聚合','07 / 语义与层次',
 '<p class="lead">26期都已聚合，共212个自动区域。下面直接看实际的小地点归属、语义摘要和原图支持的对象片段。</p>'+aggregation['markup']+'<div class="buttons">'+link('26期语义与地点聚合.html','独立打开26期聚合演示')+'</div>',
 '以9月14日为例：2412个小地点中，2309个汇聚成9个区域，103个未归入。区域是语义聚类，不是人工确认房间；不同日期没有自动统一的区域身份。')
dynamic=read(D/'visual-review-20261111/dynamic-inline.json');inline_scripts.append(dynamic['script'])
section('dynamics','人物跟踪：二维接续与三维记录分开看','07 / 动态能力',dynamic['markup']+f'''
<div class="stats"><div><b>59 / 81</b><span>本片段人物二维接续帧；开头仍断轨</span></div><div><b>11</b><span>此前核对过的原生三维记录</span></div><div><b>204</b><span>26期当前地图保存的动态候选，未全面核验</span></div><div><b>11 / 26</b><span>当前版本有原生轨迹的录制数</span></div></div>
<div class="columns"><div class="card"><h3>本次改了什么</h3><p>新增Grounding DINO逐帧人员检测，从第146帧已核对目标用双向光流接续二维检测框；没有新造三维轨迹。81帧均有人物检测，人物 A 接续59帧，开头22帧身份未接上。59帧中28帧框内旧运动证据像素为零，这是检测可见但原生运动记录缺失的一项原因。</p><p>此前在原生FreeSpaceMotionDetector＋MaxIouTracker基础上，加入独立RGB-D运动证据、光流往返检查、深度边缘排除与跟踪间隔约束。</p><p>原门框记录缺少运动支持。新短段的11个投影逐帧落在同一蓝衣行人上，但点簇中心仍抖动，模型还错写成树。</p></div><div class="card amber"><h3>还没证明什么</h3><p>14变1不是准确率，可能增加漏检。整段两条候选未全部逐帧核验；全场景召回、断轨、ID切换未有标注评测。</p><p>连续视频运动与隔天器材移动／缺失是两类任务，不能相互替代验收。</p></div></div>
<details><summary>展开该短段的原始画面</summary><img class="figure" src="{pic(D/'all-sessions-20261106/20260814_094002/droid-dataset/rgb/000146.png',900)}" alt="动态短段中的真实原始RGB，含蓝衣行人"><p class="caption">8月14日上午原始RGB；目标对应与运动投影请打开联动演示核对，不把整张图当作轨迹真值。</p></details>
<div class="buttons">{link('原生动态跟踪验证.html','播放核对过的短段')}{link('动态误检修正-运动证据.html','查看运动支持证据')}{link('原生动态修正整期地图.html','整期动态地图')}</div>
''','先播放真实画面和投影，再看俯视位置。框或十字不是已识别正确的人物真值。新增核验门槛是本地改进，不宣称原始DAAAM无需修改就有同样效果。')
coverage=read(D/'visual-review-20261111/candidate-coverage.json')
entity_preview=''
for entity in [e for e in entity_browser['entities'] if len(e['sessions'])>1][:3]:
 entity_preview+='<div class="card"><h3>'+html.escape(entity['category'])+' · '+str(len(entity['sessions']))+'期观测</h3><p>'+entity['entity_id']+'</p><div class="columns">'
 for rid in entity['observation_ids']:
  ob=entity_browser['observations'][rid];entity_preview+='<div><p>'+ob['session_id']+'</p><img style="max-width:180px;width:100%" src="'+ob['crop']+'" alt="未确认身份的原图局部"></div>'
 entity_preview+='</div>'+link('实体记忆与跨期历史.html#'+entity['entity_id'],'打开这个实体的完整历史与原图')+'</div>'
section('memory','跨期实体记忆：全录制组合匹配，按实体保存历史','09 / 长期记忆',f'''
<div class="stats"><div><b>{current_entities['cross_session_candidate_entities']}</b><span>跨期候选实体 · 0人工确认</span></div><div><b>{current_entities['cross_session_observations']}</b><span>归入这些实体的实际观测</span></div><div><b>{current_entities['candidate_entities']}</b><span>持久化候选实体（包含单期）</span></div><div><b>{current_entities['geometry_supported_pairs']}</b><span>局部几何支持的观测对</span></div></div>
<p class="lead">跨期不要求相邻日期。新版覆盖26期全部325种录制组合，使用当前五期修复地图，重新计算2109条深度支持样本的特征。</p>
<div class="columns"><div class="card"><h3>此次实际做了什么？</h3><p>生成{current_entities['appearance_pairs']}对外观候选，逐对用目标裁剪外的背景做RGB-D匹配；训练点拟合、留出点验证，再用另一组画面检查局部变换是否一致。</p><p>68对通过局部几何，67对通过一对一筛选；实体组内任意两条观测都要有支持，每个录制最多一条。没有把弱连接整串合并。</p></div><div class="card"><h3>不是临时页面编号</h3><p>SQLite持久化实体ID、各期观测、原图、全部关联证据和原生LT-Mem状态。官方核心实际产生2079条NEW_TRACK、30条MATCH；变化未知，30条更新保留PENDING／HOLD。</p><p>候选身份未人工确认；APPEAR是首次录入，HOLD是保留不确定，不代表真实物体出现或移动。各期原始坐标独立保留，局部变换不升级成整图对齐。</p></div></div>
<div class="buttons">{link('实体记忆与跨期历史.html','查看25组候选实体、各期原图与保存的历史')}</div>
<h3>直接看几组实际候选（身份待核对）</h3>{entity_preview}
<details><summary>为什么以前只有两组？旧版还在吗？</summary><p>11月10日旧版主要围绕8月27日参考期，2132样本中只有25条非参考观测获得双背景锚点支持，4次关联形成2组。相邻日期只是展示取法，不是匹配要求。11月11日曾从旧缓存检索1147对外观相似。以上都是保留的历史版本，不能与新版直接相加或把数量增长当准确率提升。</p>{link('26期质量验收与跨期记忆.html','11月10日旧记忆')}{link('26期对象证据与候选检索.html','11月11日旧缓存检索')}</details>
<p class="note">全部20865条当前对象片段归档到SQLite；只有2109条达到本轮静态深度支持门槛并进入实体关联。25个候选包含柱、座椅、标牌、植物和门等，不是全场景所有重复物体。实体归组、名称和真实移动／消失准确率仍待核对；未看到不等于消失。</p>
''','这次已真正扩大不同录制间匹配并把历史持久化，不只是增加截图。官方记忆核心有实际执行；感知、候选与局部验证仍是本地适配，不能声称完整原始前端或物理身份已验收。')
section('inspection','巡检与消防器材：实际视觉链和规则链都有','09 / 应用尝试',
'<div class="columns"><div class="card"><h3>真实视频专项检测</h3>'+table(['产物','当前结果'],[['分析图像','三期3077帧'],['定位后的器材轨迹提议','73条；非73件实物'],['观测组／场景候选','7组／6个候选检查点'],['重复计数条件通过','1组：9月14日停车场，候选数2'],['跨期数量比较','1条，结论不确定']])+'''</div><div class="card"><h3>巡检状态与历史回放</h3><p>可保存规则、实物数量核对、观测和判定，按“观测时间＋信息可用时间”回放。</p><p>真实分支缺确认规则／视野时保持待核对。合成闭环已覆盖3→2、遮挡、未巡到、恢复等情形，但不是实景真的发生过这些变化。</p><p>没有外发通知、没有实际控制机器人；本地通知和模拟回访不冒充实机部署。</p></div></div>
<p class="note">专项检测采用Grounding DINO、DAM、CLIP与几何核验，是本地应用扩展。真实计数／跨期身份未全面验收，且该应用链没有自动并入当前26期LT-Mem目录。</p><div class="buttons">'''+link('真实视频自动器材计数.html','真实检测框、计数与证据')+link('巡检记忆与异常回放.html','巡检状态与规则回放')+'</div>',
'应用不是没做，而是要区分实景自动候选与合成规则测试。检测框数、轨迹片段数和物理器材数不能混在一起；消防栓和灭火器类别也分开保留。')
section('benchmark','公开CODa与问答对照：有结果，尚非论文分数','10 / 独立基线',
'<div class="columns"><div class="card"><h3>官方路径与环境</h3><p>另建隔离ROS2 Jazzy环境，编译22个ROS包；完成CODa seq0的8213帧完整输入／建图检查；保留独立官方源码和ROS兼容补丁。</p><p>公开基线用DAM-3B、PE-Core-L14-336和Sentence-T5-xl；语言接口接本地Qwen3-4B，实际调用过官方工具。</p></div><div class="card"><h3>30题本地基线</h3>'+table(['项目','结果'],[['结构化输出','30/30可解析（首轮28，失败2题重试）'],['是非题','2/4正确'],['位置差','12题平均29.42m，重建观察者参考'],['时间／时长误差','9题平均2.59分钟'],['文字描述题','5题尚待人工评分']])+'''</div></div>
<div class="note">这是单序列、单seed、本地量化模型、公开重建参考的对照。位置参考不等于实物中心测绘真值；完整图按截止时间过滤也不等于严格因果建图。未完成全部7序列、原始NaVQA同协议评分、OC-NaVQA与SG3D评测，不能与论文表1直接宣布胜负。</div>
<div class="buttons">'''+link('小模型基线结果.html','30题答案、工具调用与失败记录')+link('官方基线重建与验收.md','官方路径实验记录')+'</div>',
'公开基线是额外对照，不是拿别人数据代替私有建图。30题可解析不等于30题全对；位置差的参考定义也与物体真实定位误差不同。')
perf_rows=[[x['sid'],f"{x['fps']:.2f}",f"{x['motion_s']/60:.1f} min",f"{x['wall_s']/60:.1f} min",f"{x['frames']/(x['wall_s']+x['motion_s']):.2f}"] for x in rows if x['repaired']]
section('speed','速度和显存：已能批量跑，仍需统一口径','11 / 性能与资源',f'''
<div class="stats"><div><b>{fpsmedian:.2f}</b><span>当前26期主循环FPS中位数</span></div><div><b>{fpsmin:.2f}–{fpsmax:.2f}</b><span>当前26期主循环范围</span></div><div><b>11.6</b><span>DAAAM论文表6整体FPS</span></div><div><b>24 GB</b><span>本机每张4090显存，工作站共8张</span></div></div>
<p>每个建图作业使用指定单张卡，多期可分卡并行；同一作业没有合并8张显存。共享机器上的计时不是独占硬件基准。</p>
<h3>五期新图：把额外运动证据准备时间单列</h3>{table(['录制','主循环FPS','运动证据预计算','建图进程墙钟','帧数÷两阶段总时长'],perf_rows)}
<p class="muted">最后一列仍不含里程计、数据整理与区域后处理；不是完整端到端FPS。建图墙钟含模型初始化、语义等待及保存。9月1日描述请求到返回P95约37.8秒，首次观测到返回P95约45.0秒，不能把9.73FPS理解成描述0.1秒就返回。</p>
<div class="note">论文运行时使用单RTX5090；本地4090、数据、分辨率、特征开关、异步收尾口径不同。当前私有26期在线CLIP／Sentence-T5未启用，区域后处理另算，因此“已经和论文一样快”的结论不成立。</div>
<details><summary>显存总结如何讲才准确？</summary><p>论文硬件是已使用配置，不能当最低要求。5090标准桌面32GB、5070Ti 16GB；LT-Mem的64GB是主机内存。DAM、CLIP、句向量、SLAM和本地LLM是否同时驻留会改变峰值。我们已实跑24GB4090，但未做原配置最低显存测量。用户列出的单模型8～10GB、12～16GB等仍是估算。</p><p><a href="https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/" target="_blank" rel="noopener">NVIDIA5090规格</a> · <a href="https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/" target="_blank" rel="noopener">NVIDIA5070系列规格</a></p></details>
''','先说主循环，再说预处理和语义延迟，不把吞吐、延迟和端到端耗时混为一谈。当前尚不能证明完整论文配置的同条件实时性能。')
section('changes','代码改在哪里，哪些仍是原方法？','12 / 贡献与边界',
 table(['层次','本地实际工作','归属／限制'],[
 ['输入适配','真实时间戳读取与一致性；RGB-D尺寸／单位／内参与相机位姿准备','本地数据工程；不是DAAAM自行估计真值位姿'],
 ['流水线与计数','预取、批量ReID、视觉与几何重叠、队列收尾／原生计数检查','工程优化与可靠性修复；不当作新研究算法'],
 ['原生故障修复','ObjectWorkerPool停止／join生命周期竞态；两期重新完整建图正常退出','原退出崩溃不直接归咎原始数据损坏'],
 ['动态核验','RGB-D运动证据、动态簇核验与跟踪间隔；隔离插件实际加载核对','本地扩展，原有核心来自Khronos'],
 ['语言与记忆适配','本地Qwen接口、官方工具协议、LT-Mem观测／候选／可见性与存储桥','官方记忆核心复用，前后端有本地替换'],
 ['位姿修复与验收','五期局部RGB-D位姿图重估、完整重建和留出检查；原始版本保留','修复已知跳变，不等于全程漂移或物理身份已验收']])+
 '<div class="note">复用FastSAM、BoT-SORT、DAM、CLIP、Sentence-T5、DROID、Hydra、Khronos及LT-Mem等开源组件。本轮没有训练新的基础模型，也没有获得新的研究方法优越性结论。</div>',
 '可以把贡献讲成：把复杂开源系统接到自己的数据、追到真实失败原因、做可追溯修复与应用尝试。不要把所有上游模型和模块称为自己提出。')
section('next','接下来怎么把“跑通”推进到“可靠”？','13 / 下一步',
 table(['优先级','要做的事','验收交付'],[
 ['1','核对标牌／器材等真实身份；补齐未变、移动、移除、遮挡、未覆盖的实景样本','冻结人工答案；身份错误、事件误报／漏报及未知比例'],
 ['2','在分散固定结构上验单期漂移与跨期对应；失败时保留独立地图','不参与拟合的地标残差，可靠局部再扩展'],
 ['3','建立论文模型对照分支：DAAAM图像CLIP-L/14＋Sentence-T5；LLM切论文模型','相同问题／观测、锁定权重与提示词，报告质量和峰值显存'],
 ['4','单独部署LT-Mem原始SAM3、BGE/Chroma与多会话前端，或明确维持DAAAM融合路线','分别报告官方基线和集成扩展，避免混为一个配置'],
 ['5','统一实际输入到可查询语义的端到端计时，扩大动态与公开QA评测','有标注样本数、同协议分母、实际工具调用与失败留档']])+
 '''<div class="columns"><div class="card"><h3>能换成相同模型吗？</h3><p>可以做独立分支：DAM已经使用；Sentence-T5已有权重；给当前地图重算论文表征，再接论文问答模型。LT-Mem可复现Gemini2.5Pro主配置或Qwen2.5-3B消融。</p></div><div class="card amber"><h3>前提是什么？</h3><p>SAM3需相应权重访问，开源模型需锁定修订；云模型需对应版本仍可用、账号权限和预算。只改模型名不能算复现，换模型也不会自动修好深度、位姿和错裁剪。</p></div></div>
<p>11月12日新增当前观测CLIP特征重算、多视角场景分类、全组合局部RGB-D验证及本地LT-Mem重放；没有重新建图或发起收费API调用。</p>
''','向老师建议先定验收标准和一小组可靠的变化样本，再决定官方配置对照与融合路线的投入比例，避免一直增加页面和候选却没有真实变化真值。')
section('appendix','证据入口与版本说明','14 / 汇报备查',
 '<div class="buttons">'+link('五期位姿修复与变化验收.html','当前五期修复／26期筛查')+link('全期批量建图.html','当前26期地图')+link('26期质量验收与跨期记忆.html','11月10日LT-Mem候选')+link('动态跟踪直观演示.html','动态原图联动播放')+link('26期语义与地点聚合.html','26期地点聚合')+link('实体记忆与跨期历史.html','当前实体记忆与跨期历史')+link('26期对象证据与候选检索.html','旧版静态证据与外观检索')+link('真实视频自动器材计数.html','消防检测')+link('巡检记忆与异常回放.html','巡检应用')+link('小模型基线结果.html','公开seq0问答')+link('所有位姿方案对比.html','SLAM对照')+'</div>'+'''
<h3>这份汇报的数字来自哪里？</h3><p>逐期result.json、current-versions.json、质量summary.json与修复validation.json；11月10日LT-Mem manifest；动态原生轨迹文件；消防、巡检、SLAM与公开问答的实际结果记录。</p>
<p>当前地图共20,865对象片段；旧记忆源观测20,992来自旧地图版本，二者不应合并统计。旧三期23组候选、11月10日26期2组候选和11月11日修复地图分别保留。</p>
<h3>原论文与官方配置</h3><ul><li><a href="https://arxiv.org/html/2512.00565v1" target="_blank" rel="noopener">DAAAM论文</a> · <a href="https://github.com/MIT-SPARK/DAAAM/blob/main/config/pipeline_config.yaml" target="_blank" rel="noopener">通用模型配置</a></li><li><a href="https://arxiv.org/html/2608.19059v1" target="_blank" rel="noopener">LT-Mem论文</a> · <a href="https://github.com/yumin1102/LT-Mem" target="_blank" rel="noopener">官方README</a> · <a href="https://github.com/yumin1102/LT-Mem/blob/main/ltmem/model_runtime.py" target="_blank" rel="noopener">运行时默认模型</a></li></ul>
<details><summary>现场演示说明</summary><p>本HTML的文字、数字、图片与轨迹预览已内嵌，可离线打开。演示按钮指向现有8766服务，需要电脑的SSH端口转发保持连接；未连接时仍可讲本页内容。页面未预加载26张大型地图，点击才打开，减少浏览器占用。</p><p>顶部“汇报模式”按章节展示，左右键翻页；退出后恢复总览。打印／保存PDF显示全部章节。讲稿备注可按需展开。</p></details>
'''+link('汇报证据清单-20261111.json','机器可读证据清单'),
 '备查时强调日期和版本。需要具体例子就打开对应页面，不把地图、独立专项检测和记忆候选混成一个已验收的全自动系统。')
nav=''.join(f'<button data-go="{s["id"]}">{i+1:02d} {s["title"]}</button>' for i,s in enumerate(sections))
content=''.join(f'<section class="page" id="{s["id"]}"><p class="eyebrow">{i+1:02d} / {s["kicker"].split("/ ",1)[-1]}</p><h1>{s["title"]}</h1>{s["body"]}<details class="speaker"><summary>讲稿提示</summary><p>{s["note"]}</p></details></section>' for i,s in enumerate(sections))
css='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f4f4ef;color:#1b3444;font:17px/1.7 system-ui,-apple-system,"Microsoft YaHei",sans-serif}header{position:sticky;top:0;z-index:4;background:#18323e;color:#fff;padding:14px 26px;display:flex;gap:18px;justify-content:space-between;align-items:center}header span{font-size:14px;color:#cadbdf}button,.button{font:inherit;border:1px solid #c6d6d8;border-radius:7px;background:#fff;padding:9px 14px;color:#1b5963;cursor:pointer;text-decoration:none;display:inline-block}header button{padding:7px 11px}.layout{display:grid;grid-template-columns:235px minmax(0,1fr);max-width:1640px;margin:auto}nav{position:sticky;top:76px;align-self:start;height:calc(100vh - 95px);overflow:auto;padding:20px 10px}nav button{display:block;width:100%;text-align:left;font-size:14px;background:transparent;border:0;margin-bottom:4px;line-height:1.45}nav button.active{background:#dcebe7;color:#11676b;font-weight:700}main{min-width:0;padding:0 34px 70px}.page{padding:35px 0 22px;border-bottom:1px solid #d4dedb;scroll-margin-top:85px}h1{font-size:clamp(27px,2.4vw,40px);line-height:1.3;margin:8px 0 24px;letter-spacing:-.6px}h2{font-size:clamp(28px,2.8vw,43px);line-height:1.35;margin:10px 0}h3{font-size:21px;margin:0 0 12px}.eyebrow{color:#177e80;font-size:13px;font-weight:750;letter-spacing:1.4px;margin:0}.hero{padding:32px;background:#183c46;color:white;border-radius:16px}.hero .eyebrow{color:#9dd7d0}.hero p{margin-bottom:4px}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:20px 0}.stats div{background:white;border:1px solid #dce2dd;padding:18px;border-radius:10px}.stats b{display:block;font-size:32px;line-height:1.3;color:#14777a}.stats span{font-size:14px;color:#506774}.columns{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin:20px 0}.card{background:white;border:1px solid #dee3df;border-radius:12px;padding:23px}.good{border-top:4px solid #23887c}.amber{border-top:4px solid #d18d3d}.note{background:#fff0d8;border-left:4px solid #cf9241;padding:16px 20px;margin:20px 0}.muted,small,.caption{color:#5b7079;font-size:14px}.lead{font-size:21px}.flow{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.flow span{background:#e7f0ed;border-radius:6px;padding:10px 13px}.flow i{font-style:normal;color:#157b7b}.tablewrap{overflow:auto;margin:18px 0;background:white;border-radius:9px}table{width:100%;border-collapse:collapse;font-size:15px}td,th{text-align:left;padding:12px 13px;border-bottom:1px solid #e1e7e3;vertical-align:top;min-width:105px}th{background:#e0ebe7;color:#244f59}tbody tr:last-child td{border-bottom:0}.steps{display:grid;grid-template-columns:repeat(5,1fr);gap:12px}.steps>div{background:white;padding:18px;border-radius:10px;border-top:4px solid #2a8886}.steps p{font-size:15px}.buttons{display:flex;gap:10px;flex-wrap:wrap;margin:18px 0}.primary{background:#197c7c;color:white}.figure{max-width:100%;border-radius:8px}details{margin:15px 0;padding:13px 17px;background:#eaf0ed;border-radius:8px}summary{cursor:pointer;color:#25656b}.speaker{background:transparent;border:1px dashed #c4d2cd;font-size:15px}.sources{font-size:14px}a{color:#176e86}select,input{font:inherit;max-width:100%}select{padding:8px;border:1px solid #c3d3d1;border-radius:6px;background:white}input[type=range]{width:100%;accent-color:#1a8381}#trajectory{width:100%;background:#f2f6f3;border-radius:8px}#controls{display:none;position:fixed;bottom:12px;right:18px;background:#18323e;color:white;padding:7px;border-radius:9px;z-index:6}#controls button{padding:5px 12px;margin:0 3px}body.present .page{display:none;min-height:calc(100vh - 100px);border:0}body.present .page.selected{display:block}body.present #controls{display:flex;align-items:center}body.present .speaker{display:none}body.present main{padding-bottom:65px}body.present .page{scroll-margin-top:76px}@media(max-width:1100px){.layout{grid-template-columns:190px minmax(0,1fr)}main{padding:0 18px 50px}.steps{grid-template-columns:1fr 1fr}.stats{grid-template-columns:1fr 1fr}}@media(max-width:780px){header{align-items:flex-start;padding:12px;flex-wrap:wrap}.layout{display:block}nav{position:static;height:auto;display:flex;overflow:auto;padding:10px}nav button{min-width:170px;margin:0}.columns{grid-template-columns:1fr}.page{padding-top:23px}.hero{padding:22px}main{padding:0 16px 60px}.steps{grid-template-columns:1fr}.stats b{font-size:27px}}@media print{header,nav,#controls,.speaker{display:none!important}.layout{display:block}main{padding:0}body{background:white;font-size:11pt}.page,body.present .page{display:block!important;page-break-before:always;padding:10mm 0}.page:first-child{page-break-before:avoid}h1{font-size:25pt}.card,.stats div,.tablewrap{break-inside:avoid}details{display:block}details>*{display:block}.buttons{font-size:10pt}.hero{color:#18323e;background:#e2efeb}.hero .eyebrow{color:#14777a}}'''
js='''const REPORT=__DATA__;const items=[...document.querySelectorAll('.page')],nav=[...document.querySelectorAll('[data-go]')];let active=0,present=false;function activate(i){active=Math.max(0,Math.min(items.length-1,i));items.forEach((p,k)=>p.classList.toggle('selected',k===active));nav.forEach((b,k)=>b.classList.toggle('active',k===active));document.getElementById('counter').textContent=(active+1)+' / '+items.length;if(present)window.scrollTo({top:0,behavior:'instant'});else items[active].scrollIntoView({behavior:'smooth'});history.replaceState(null,'','#'+items[active].id)}nav.forEach((b,i)=>b.onclick=()=>activate(i));document.getElementById('mode').onclick=()=>{present=!present;document.body.classList.toggle('present',present);document.getElementById('mode').textContent=present?'退出汇报模式':'汇报模式';activate(active)};document.getElementById('prev').onclick=()=>activate(active-1);document.getElementById('next').onclick=()=>activate(active+1);document.getElementById('print').onclick=()=>window.print();document.addEventListener('keydown',e=>{if(!present||/INPUT|SELECT|TEXTAREA/.test(e.target.tagName))return;if(e.key==='ArrowRight'||e.key==='PageDown'){e.preventDefault();activate(active+1)}if(e.key==='ArrowLeft'||e.key==='PageUp'){e.preventDefault();activate(active-1)}if(e.key==='Escape')document.getElementById('mode').click()});
const choose=document.getElementById('map-select'),time=document.getElementById('traj-time');for(const r of REPORT.maps){const o=document.createElement('option');o.value=r.sid;o.textContent=r.sid+(r.repaired?' · 位姿修复版':'');choose.append(o)}choose.value='20260827_151638';let selected=null,points=[];function draw(){const d=REPORT.trajectories[choose.value],xs=d.points.map(p=>p[0]),ys=d.points.map(p=>p[1]),xmin=Math.min(...xs),ymin=Math.min(...ys),span=Math.max(Math.max(...xs)-xmin,Math.max(...ys)-ymin,1),scale=270/span;points=d.points.map(p=>[35+(p[0]-xmin)*scale,295-(p[1]-ymin)*scale]);document.getElementById('traj-path').setAttribute('d',points.map((p,i)=>(i?'L':'M')+p[0].toFixed(1)+','+p[1].toFixed(1)).join(' '));document.getElementById('traj-scale').textContent='图示主跨度约 '+span.toFixed(1)+' 米；各期独立坐标';time.max=points.length-1;time.value=0;selected=REPORT.maps.find(r=>r.sid===choose.value);document.getElementById('open-map').href='http://127.0.0.1:8766/guide/全期地图-'+selected.sid+'.html';document.getElementById('map-detail').textContent=selected.frames.toLocaleString()+'帧 · 主循环 '+selected.fps.toFixed(2)+' FPS · '+(selected.repaired?'已采用局部位姿修复版':'保留批量原版本')+'；内部筛查通过，独立精度待验收。';move()}function move(){const n=+time.value,p=points[n],d=REPORT.trajectories[choose.value];document.getElementById('traj-point').setAttribute('cx',p[0]);document.getElementById('traj-point').setAttribute('cy',p[1]);document.getElementById('traj-caption').textContent='输入第'+d.frames[n]+'帧（0起始） · 相对开始 '+d.seconds[n].toFixed(2)+'秒';}choose.onchange=draw;time.oninput=move;draw();document.getElementById('map-table').innerHTML='<div class="tablewrap"><table><tr><th>录制</th><th>帧数</th><th>主循环FPS</th><th>版本</th><th>内部筛查</th></tr>'+REPORT.maps.map(r=>'<tr><td><a target="_blank" rel="noopener" href="http://127.0.0.1:8766/guide/全期地图-'+r.sid+'.html">'+r.sid+'</a></td><td>'+r.frames+'</td><td>'+r.fps.toFixed(2)+'</td><td>'+(r.repaired?'11月11日修复版':'原批量版')+'</td><td>通过；独立验收待完成</td></tr>').join('')+'</table></div>';const initial=items.findIndex(p=>'#'+p.id===location.hash);if(initial>=0){active=initial;nav[active].classList.add('active')}else nav[0].classList.add('active');'''
js=js.replace('__DATA__',json.dumps({'maps':rows,'trajectories':trajectories},ensure_ascii=False).replace('<','\\u003c'))
js+='\n'+'\n'.join(inline_scripts)
page=f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DAAAM与LT-Mem复现进展 · 2026-11-12</title><style>{css}</style></head><body><header><div><b>DAAAM × LT-Mem｜阶段汇报</b><br><span>截至2026-11-12 · 原始结果、当前限制与下一步</span></div><div><button id="mode">汇报模式</button> <button id="print">打印／保存PDF</button></div></header><div class="layout"><nav aria-label="汇报目录">{nav}</nav><main>{content}</main></div><div id="controls"><button id="prev">← 上一节</button><span id="counter">1 / {len(sections)}</span><button id="next">下一节 →</button></div><script>{js}</script></body></html>'
(R/'DAAAM与LT-Mem当前进展汇报.html').write_text(page)
for name,target in [('DAAAM与LT-Mem当前进展汇报.html',R/'DAAAM与LT-Mem当前进展汇报.html'),('模型配置核查-20261111.md',R/'模型配置核查.md'),('汇报证据清单-20261111.json',R/'report-evidence.json'),('官方基线重建与验收.md',D/'reproduction-20261104/README.md')]:
 p=G/name
 if p.is_symlink():p.unlink()
 elif p.exists():shutil.copy2(p,R/('previous-'+name));p.unlink()
 p.symlink_to(target)
(R/'README.md').write_text('''# DAAAM与LT-Mem阶段汇报（截至2026-11-12）\n\n主报告为自包含HTML：DAAAM与LT-Mem当前进展汇报.html，可离线打开。文字、图像、数据和轨迹预览均已内嵌；演示按钮需要8766服务及原有SSH隧道。顶部切换汇报模式，用左右键翻页；打印显示全部15节。\n\n浏览器入口：http://127.0.0.1:8766/guide/DAAAM与LT-Mem当前进展汇报.html\n\n模型细节见模型配置核查.md；机器可读数字及各期结果来源见report-evidence.json。地图采用11月11日当前版本；11月12日重建了当前版实体候选记忆，11月10日旧记忆单独保留。新执行CLIP、本地LT-Mem及RGB-D验证，无收费API调用；不当作准确率实验。\n\n生成脚本：/home/jialianzheng/daaam-tools/build_teacher_progress_report.py。\n''')
print(json.dumps({'sections':len(sections),'recordings':len(rows),'frames':N,'current_object_fragments':sum(x['objects'] for x in rows),'html_bytes':len(page.encode()),'report':str(R/'DAAAM与LT-Mem当前进展汇报.html')},ensure_ascii=False))
