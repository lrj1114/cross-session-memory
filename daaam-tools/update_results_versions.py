"""Single source of truth for three recording dates and distinct derivative versions."""
from pathlib import Path
import json,re,shutil,hashlib
B=Path('/home/jialianzheng');R=B/'daaam-runtime';G=R/'multi-session-20261031/technical-guide';O=R/'group-meeting-20261106';P=R/'private-recheck-20261106';run=Path(json.loads((P/'current-run.json').read_text())['run_dir']);d=json.loads((run/'result.json').read_text());backup=O/'backups/20261106-results-version-sync';backup.mkdir(parents=True,exist_ok=True)
sessions=[]
for sid,date in [('20260827_151638','2026-08-27'),('20260911_151539','2026-09-11'),('20260914_111154','2026-09-14')]:
 m=json.loads((R/'multi-session-20261031/datasets'/sid/'manifest.json').read_text());h=json.loads((R/'multi-session-20261031/semantics'/sid/'hierarchy-report.json').read_text());sessions.append({'session_id':sid,'date':date,'frames':m['frames'],'regions':h['regions'],'places':h['places'],'version':'原三期基线／现有多期索引'})
life=json.loads((R/'ltmem-integration-20261105/current/manifest.json').read_text());index=json.loads((R/'improvements-20261102/multimodal-index/records.json').read_text())
state={'updated_date':'2026-11-06','recording_dates':3,'unique_recorded_frames':sum(s['frames'] for s in sessions),'sessions':sessions,'rerun':{'session_id':d['session_id'],'new_recording_date':False,'run_directory':str(run),'frames':d['input_frames'],'native_fused_inputs':d['native_fused_inputs'],'main_loop_fps':d['main_loop_fps'],'process_wall_s':d['mapping_process_wall_s_including_model_initialization'],'semantic_request_mean_s':d['caption_latency']['request_to_caption_wall_s']['mean_s'],'semantic_request_p95_s':d['caption_latency']['request_to_caption_wall_s']['p95_s'],'all_current_prompted_ids_returned':d['final_semantic_accounting']['all_prompted_ids_have_response'],'one_gpu_used':4,'gpu_exclusive':False,'has_new_region_postprocess':False,'ingested_into_production_multidate_index':False,'identity_proposals_recomputed_from_rerun':False},'production_index':{'observations':len(index),'version':'三期基线＋已有描述修补；没有并入9月11日重跑对象ID'},'identity':{'eligible_static_observations':life['eligible_static_fragments'],'cross_date_candidates':life['multi_session_identity_candidates'],'verified':life['human_verified_identities'],'fire_eligible':61,'fire_source_description_records':72},'paper_reference':{'sensor_hz':10,'table6_fps':11.6,'same_hardware_or_dataset_comparison':False},'version_policy':'日期按原始录制计数；重跑和几何改进是同日期不同版本，不重复累计帧数或伪造跨期实物身份。'}
assert state['unique_recorded_frames']==18141 and state['production_index']['observations']==5552
(G/'成果与版本状态.json').write_text(json.dumps(state,ensure_ascii=False,indent=2));(O/'成果与版本状态.json').write_text(json.dumps(state,ensure_ascii=False,indent=2))
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>成果日期与版本说明</title><style>body{font:17px/1.8 system-ui;color:#20354a;max-width:1250px;margin:28px auto;padding:0 20px;background:#f6f8fb}section{padding:22px;background:white;border:1px solid #dbe4ed;border-radius:9px;margin:18px 0}table{width:100%;border-collapse:collapse}td,th{padding:12px;border:1px solid #dbe4ed;text-align:left}th{background:#eaf2fa}a{color:#1764ac}.note{background:#fff3de;padding:14px}pre{white-space:pre-wrap}</style><h1>三个录制日期，多个建图版本</h1><p><a href="组会功能演示总览.html">功能演示总览</a> · <a href="正常录制重跑.html">本轮重跑实测</a> · <a href="论文式层次地图.html">三期层次图</a></p><section><h2>没有新增第四期数据</h2><p>原始录制仍为8月27日、9月11日、9月14日，共18,141帧。本轮完整处理的6,223帧就是9月11日已有录制，重新生成一个版本；不能重复算作新日期或新增6,223帧数据。</p><table><tr><th>版本</th><th>包含什么</th><th>哪些页面使用</th></tr><tr><td>原三期基线</td><td>三期几何、对象描述、8／9／7个区域与多期索引</td><td>主地图、日期检索、时间切片、跨期候选、三期层次图</td></tr><tr><td>三期几何改进候选</td><td>8厘米几何网格和局部对照，未整体更新语义索引</td><td>重建改进与验证页</td></tr><tr><td>9月11日本轮完整重跑</td><td>新几何、对象描述与性能实测；6,223帧融合完整</td><td>正常录制重跑页与独立新地图；尚未重做区域／特征后处理或替换多期索引</td></tr></table></section><section><h2>速度现在怎么说</h2><p>本轮主链9.79 FPS，含初始化、语义收尾和保存约13分32秒；详细描述请求→返回平均32.28秒，P95 56.58秒。作业只使用一张4090，但不是独占卡测试。</p><p>9.79接近10Hz输入目标（吞吐约低2.1%），与论文表6的11.6 FPS相比，数值约低15.6%；论文用5090／CODa，数据、硬件、配置和语义计时口径不同，不能说已同条件复现。</p><p>旧600帧7.80 FPS仍保留为历史测试。不能把不同输入实验的差异直接归为算法提速；也不能把几何-only的9～11分钟当完整系统性能。</p></section><section><h2>层次图为何原来只有9月14日</h2><p>展示脚本当时固定读取这一期。其余两期早已有层次结果：8月27日8区，9月11日9区，9月14日7区。现在同一页面可选日期和区域，并查看代表原帧。区域编号各期独立，不能跨期直接按R编号对齐；抬高节点只是画图布局。</p><p>本轮重跑的对象ID与旧图不同，且尚未重新做区域聚合。因此保留旧基线层次版本，并明确标注来源，不把两个版本混拼。</p></section><section><h2>跨期与消防器材</h2><p>基线多期索引仍是5,552条观测片段；跨期身份23组候选、0组人工确认。消防栓类别已补，候选目录可查4条消防栓和57条灭火器单期观测；完整源描述清单72条。新重跑对象没有强行写进旧候选身份。</p><p class="note">页面同步更新，是更新状态、入口和版本说明；不是声称所有后台索引都被本轮新地图替换。独立几何精度和识别准确率仍待验收。</p></section><section><details><summary>结构化状态与来源</summary><pre id="state">读取中…</pre></details></section><script>fetch('成果与版本状态.json').then(r=>r.json()).then(d=>document.getElementById('state').textContent=JSON.stringify(d,null,2));</script></html>'''
(G/'成果与版本说明.html').write_text(page)
# Scoped version badges on visible entry pages; keep historical experimental results intact.
page_scopes={
'4D时间切片演示.html':'本页使用三期基线观测记录；背景是整期静态几何，不是本轮重跑的动态网格。',
'跨期实体记忆.html':'本页使用基线索引和消防类别修复后的候选目录；尚未并入本轮重跑对象ID。',
'真实视频自动器材计数.html':'本页仍展示已有专项检测结果；本轮建图重跑没有重新运行器材检测。',
'巡检记忆与异常回放.html':'本页为已有独立巡检事件库与规则回放；新重跑地图未自动转为确认的实物历史。',
'重建改进与验证.html':'本页是此前三期8厘米几何改进候选；与本轮9月11日完整语义建图重跑分开。',
'私有地图成果与待解决问题.html':'以下保留已有质量诊断；最新性能与版本说明见上方入口。',
'当前输入数据处理流程.html':'输入适配流程不因同一期重跑改变；仍是三个原始录制日期。',
'从一张照片看懂输入与跨期记忆.html':'仍是三个录制日期；本轮是9月11日重新建图，不是第四期数据。',
'区域命名与画面核对.html':'本页专门核对9月14日七区名称；三个日期的层次图已另行支持切换。',
'老师汇报与流程图.html':'以下较早阶段报告保留追溯；最新版组会PDF已同步当前实测。',
'对象图片质量诊断.html':'以下为已有裁剪与分割诊断；本轮重跑没有自动替换跨期候选图片。',
'位姿与输入数据说明.html':'三个日期的位姿准备方法未改变；本轮重跑复用9月11日估计相机位姿。',
'论文式层次地图.html':'本页现在可切换三期基线层次图；新重跑的区域后处理尚未生成。',
'消防器材单期证据.html':'本页是基线源记录与消防类别修复的单期证据；不是本轮重跑的新器材检测。'}
updates=[]
for name,scope in page_scopes.items():
 p=G/name
 if not p.exists():continue
 if not (backup/name).exists():shutil.copy2(p,backup/name)
 s=p.read_text();s=re.sub(r'<!-- RESULTS_VERSION_BEGIN -->.*?<!-- RESULTS_VERSION_END -->','',s,flags=re.S)
 banner='<!-- RESULTS_VERSION_BEGIN --><div style="font:14px/1.7 system-ui;color:#24465c;background:#eaf4f6;border:1px solid #c8e0e3;border-radius:8px;padding:12px 16px;margin:12px 0"><b>2026-11-06更新：仍为3个录制日期；9月11日新增重跑版本。</b> 本轮9.79 FPS、约13分32秒。<br>'+scope+' <a href="/guide/成果与版本说明.html">版本与速度说明</a> · <a href="/guide/正常录制重跑.html">重跑实测</a></div><!-- RESULTS_VERSION_END -->'
 m=re.search(r'<body[^>]*>',s)
 if m:s=s[:m.end()]+banner+s[m.end():]
 else:
  i=s.index('</style>')+len('</style>');s=s[:i]+banner+s[i:]
 p.write_text(s);updates.append(name)
# Main map has a fixed-height layout; place the note in its scrollable sidebar.
p=R/'multi-session-20261031/temporal-map.html'
if not (backup/'temporal-map.html').exists():shutil.copy2(p,backup/'temporal-map.html')
s=re.sub(r'<!-- RESULTS_VERSION_BEGIN -->.*?<!-- RESULTS_VERSION_END -->','',p.read_text(),flags=re.S);banner='<!-- RESULTS_VERSION_BEGIN --><details><summary>3期录制与重跑版本</summary><p>本图是原三期基线。9月11日新重跑9.79 FPS、13分32秒，未自动替换本图与索引。</p><a href="/guide/正常录制重跑.html">看新重跑</a> · <a href="/guide/成果与版本说明.html">版本说明</a></details><!-- RESULTS_VERSION_END -->';assert '<aside>' in s;s=s.replace('<aside>','<aside>'+banner,1);p.write_text(s)
(G/'页面版本同步核对.json').write_text(json.dumps({'updated_pages':updates+['/map.html'],'recording_dates':3,'rerun_is_new_date':False,'source_state':'成果与版本状态.json','no_map_or_index_replaced':True},ensure_ascii=False,indent=2));print('Version manifest and badges published:',len(updates)+1)
