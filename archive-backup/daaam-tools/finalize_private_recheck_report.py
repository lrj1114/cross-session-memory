"""Verify a completed recheck and publish a concise human-readable record."""
from pathlib import Path
import json,hashlib,urllib.request,urllib.parse,subprocess
B=Path('/home/jialianzheng');R=B/'daaam-runtime';P=R/'private-recheck-20261106';O=Path(json.loads((P/'current-run.json').read_text())['run_dir']);G=R/'multi-session-20261031/technical-guide';d=json.loads((O/'result.json').read_text());a=json.loads((O/'input-preflight.json').read_text());status=json.loads((O/'status.json').read_text());assert status['stage']=='complete'
source=R/'multi-session-20261031/datasets'/d['session_id'];assert hashlib.sha256((source/'pose/poses.txt').read_bytes()).hexdigest()==a['pose_sha256'];assert hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest()==a['source_manifest_sha256']
assert d['input_frames']==d['native_fused_inputs']==6223 and d['frame_counts_passed'];assert d['final_semantic_accounting']['all_prompted_ids_have_nonplaceholder_description']
acc=d['final_semantic_accounting'];records=[json.loads(line) for line in (O/'map/gpu-job-samples.jsonl').read_text().splitlines()];seen={key for row in records for key,value in row.get('job_process_vram_mib',{}).items() if value>0};assert seen=={'4'},seen
http_checks=[]
for name in ['正常录制重跑.html','正常录制重跑状态.json','正常录制重跑地图.html','正常录制重跑输入.png']:
 with urllib.request.urlopen('http://127.0.0.1:8766/guide/'+urllib.parse.quote(name),timeout=30) as response:assert response.status==200;http_checks.append(name)
state=json.loads((G/'正常录制重跑状态.json').read_text());assert state['status']['stage']=='complete' and state['viewer_ready']
page=(G/'正常录制重跑.html').read_text();Path('/tmp/normal-recheck-status.js').write_text(page.split('<script>')[1].split('</script>')[0]);subprocess.run(['node','--check','/tmp/normal-recheck-status.js'],check=True)
peak=json.loads((O/'map/gpu-job-summary.json').read_text())['sampled_job_process_peak_vram_mib'];elapsed=d['mapping_process_wall_s_including_model_initialization'];mins=int(elapsed//60);secs=round(elapsed%60);caption=d['caption_latency']['request_to_caption_wall_s'];first=d['caption_latency']['first_observation_to_caption_wall_s']
report=f'''# 正常轨迹录制完整重跑实测

完成日期：2026-11-06。选用2026-09-11录制重新运行；是已有正常候选数据的复跑，不是新增第四日期。其余日期完整RGB-D尚未下载，远端当前认证不可用；本次没有新下载数据或经VPN传输大文件。

## 本轮实际结果

| 项目 | 结果 |
|---|---|
| 录制长度 | {d['recording_span_s']/60:.2f}分钟 |
| 输入／前端／几何调用／原生融合 | 6,223／6,223／6,223／6,223帧 |
| 主链处理速度，含几何队列收尾 | {d['main_loop_fps']:.2f} FPS |
| 建图进程墙钟，含模型初始化、语义收尾和保存 | {mins}分{secs:02d}秒（{elapsed:.2f}秒） |
| runner.run计时，排除runner构造 | {d['runner_elapsed_s']:.2f}秒 |
| 额外输出核对与网页导出 | 约{status['elapsed_since_launch_s']-elapsed:.1f}秒（还含输入检查等少量开销） |
| 语义请求→返回 | 均值{caption['mean_s']:.2f}秒，P95 {caption['p95_s']:.2f}秒 |
| 首次观测→描述返回 | 均值{first['mean_s']:.2f}秒，P95 {first['p95_s']:.2f}秒 |
| 最终活动请求映射 | {acc['prompted_semantic_id_count']}个语义ID均有非空／非占位描述返回 |
| 语义尾部等待检查 | finished=true，待返回0 |
| 网格 | {d['mesh_vertices']:,}个顶点、{d['mesh_faces']:,}个面 |
| 对象节点 | {d['object_nodes']}个节点，其中{d['described_object_nodes']}个有描述；非实物计数／识别准确率 |
| 作业采样显存峰值 | GPU4：{peak['4']:,} MiB |

## 为什么选这期

原轨迹审计未触发明显速度或高度跨度异常：最大估计速度约2.01米/秒，原高度跨度约2.05米。再次核对全部RGB与深度文件存在、时间递增、位姿有限且旋转矩阵有效；45帧抽样中0.25～8米可用深度像素比例中位数约{100*a['usable_depth_fraction_median']:.1f}%。当前相机轨迹首尾约0.81米，不等于独立定位误差。以上为可运行性检查，不将输入称为完全无误。

## 本次计时包含和不包含什么

包含FastSAM、BoT-SORT、原生几何融合、DAM描述、语义等待及地图保存。使用已经准备好的RGB-D和估计相机位姿，不重做数据导出／标定。selected-frame CLIP、Sentence-T5特征与区域聚类、跨期匹配属于后续步骤，本次未重新计算。配置和命令保存在pipeline-single-gpu.yaml、command.json。

进程采样确认本次作业只占用物理GPU4；其他用户在这张卡上已有上下文，所以是单卡作业，不是独占卡测试。不能将本次9.79与旧600帧7.80的差异归因为算法提速，两次输入片段、调度与资源条件不同。与10Hz输入比略慢；与论文5090／CODa 11.6Hz也非同条件。

起初两次启动试跑发现DAM进程因设备环境重写落到GPU0，均已停止并标为无效单卡试跑，保留在同级早期目录；本表只使用{O.name}。最终配置给语义进程显式物理GPU4，前端使用其逻辑cuda:0，不改原DAAAM源码、轨迹或正式三期索引。

请求映射已清空，只说明活动请求有返回，不证明每个历史请求均成功应用到图、每个描述正确、5个未描述对象都已处理或地图质量合格。语义延迟为请求／对象样本加权，不能与论文整批lifting延迟直接算倍数。

## 查看

- [本轮状态与结果](http://127.0.0.1:8766/guide/正常录制重跑.html)
- [本轮实际地图](http://127.0.0.1:8766/guide/正常录制重跑地图.html)
- 地图源文件：{O}/map/hydra_output/backend/mesh.ply
- 审计数据：result.json、input-preflight.json、map/end-to-end-report.json、map/semantic-request-accounting.json及GPU采样。

本轮没有覆盖原三期地图。HTTP、脚本语法、输入哈希、帧计数和进程GPU采样核对通过；不冒称完整浏览器交互验收或独立几何／语义准确率验收。
'''
(O/'README.md').write_text(report);(P/'README.md').write_text(report);(G/'正常录制重跑实测.md').write_text(report)
validation={'frame_counts_all_equal_6223':True,'input_pose_and_manifest_hashes_unchanged':True,'all_current_prompted_ids_have_nonplaceholder_response':True,'only_physical_gpu_seen':sorted(seen),'gpu_exclusive':False,'http_files_checked':http_checks,'status_script_syntax':'passed','independent_geometric_or_semantic_accuracy_accepted':False,'browser_ui_test':'not performed'}
(O/'delivery-validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2));print(json.dumps(validation,ensure_ascii=False,indent=2))
