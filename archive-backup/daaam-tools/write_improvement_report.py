"""Render one dated implementation report from measured artifacts, never synthetic metrics."""
from pathlib import Path
import json,datetime,subprocess
R=Path('/home/jialianzheng/daaam-runtime/improvements-20261102');BASE=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');G=BASE/'technical-guide'
def load(rel):return json.loads((R/rel).read_text())
repair=load('semantic-repair/report.json');features=load('multimodal-index/report.json');identity=load('identity/report.json');geom=load('geometry/refinement-report.json');mesh=load('geometry/mesh-ground-comparison.json');qa=load('agent-combined-results.json');native=load('refined-full/native-feature-coverage.json')
s='''# 五类差距：本轮实现与验证记录

更新：2026-11-02（北京时间）。用户指令：“做吧开始”。本轮实际修改代码、补齐模型、运行三期语义修补和多个建图实验，并更新8766服务。原三期基线、原始数据和原地图均保留。

## 1. 现在能用什么

原SSH隧道继续可用：

```bash
ssh -p 2222 -N -L 8766:127.0.0.1:8766 jialianzheng@10.29.0.54
```

浏览器刷新 `http://127.0.0.1:8766/`。查询模式可选“多步工具查询”或“固定检索查询（对照）”。展开“本次实际工具调用记录”可以检查工具名、参数、返回证据、错误及耗时。当前位置和时间由程序读取源记录生成，模型自由文本不作为坐标依据。固定检索对照也共享新版组合索引；旧的文本CLIP基线仍在原temporal-index中保存，不能把两种查询控制流的对照当作特征质量评测。

当前线上检索使用**原三期地图的修补描述与新版组合索引**；主三维地图仍是此前三期几何结果。新标定的9月14日全段图是独立实验分支，尚未替换主地图，也没有把新旧版本同编号对象混在一起。

页面入口：

- [跨期身份候选核对](../multi-session-20261031/technical-guide/跨期身份候选核对.html)：真实图像对及匹配证据，仍待核验。
- [新标定全段实验地图](../multi-session-20261031/technical-guide/新版标定全段地图.html)：可旋转查看；不是已通过几何验收的新主图。
- [网格地面比较图](geometry/mesh-ground-comparison.png)。
- [本轮状态JSON](status.json)。

## 2. 语义缺口：代码修复与实际补跑

发现并修复：

1. 分配任务经过JSON后，`object_labels`和`corrections`键变成字符串，而选择器以整数ID查询；现在恢复整数键，已有描述能正确参与过滤，ID=0也保留。
2. 新增分配完成回执，空结果/选择失败也能释放待处理标记；分配任务在途时锁定其引用帧，防止提前删除快照。
3. 请求ID随DAM返回传递，输出 `semantic-lifecycle.jsonl`，按“请求ID+语义ID”核对返回，并另查最终保存对象是否真的有描述。当前映射统计不再冒充全历史账本。
4. 收尾触发最后不足一个查询周期的分配；计数器改为一次遍历，减少重复扫描历史。
5. 增加CUDA显存不足时递归拆小批重试；单掩码也失败时返回带原因的unknown，避免静默丢失整批请求。

四项回归测试覆盖整数ID/已有描述过滤、空任务释放、快照保留及OOM拆批后请求与语义ID不丢失，均通过。测试日志：[semantic-regression-tests.log](logs/semantic-regression-tests.log)。

对旧三期中缺描述对象，使用已有相机位姿、深度、保存的三维包围框恢复可见表面掩码，再实际调用DAM-3B。**这些掩码是几何恢复提案，不是原始跟踪掩码，描述仍是未人工确认的模型输出。** 没有可靠视图的节点保持缺失，没有编造描述。

| 录制 | 原缺描述节点 | 补生成描述 | 剩余缺描述 |
| --- | ---: | ---: | ---: |
'''
for x in repair['sessions']:s+=f"| {x['session']} | {x['missing_before']} | {x['retry_generated']} | {x['missing_after']} |\n"
s+=f'''
所有271条恢复记录也按与旧索引相同的5米内XY最近地点规则补上区域候选关系，仍不等于真实房间归属。

共补生成{repair['attempted']}条，DAM修补阶段耗时约{repair['elapsed_s']:.1f}秒；前置恢复视图约179秒。原图未改，修补图写在 [semantic-repair](semantic-repair/report.json) 下。共2,833个普通对象获得可用视图，处理3,056个原普通对象。恢复失败、过大框、遮挡或无深度支持仍会导致缺口。

[描述核对缩略图](semantic-repair/repair-contact-sheet.jpg)只用于抽查，不能把“有文字”当作语义准确率。新全段运行还保存了真正送入DAM的图像、语义掩码和逐图注释，便于后续精确重放。

## 3. 检索特征：已从单一文本CLIP扩展到组合表征

完整Sentence-T5-XL编码器权重（约2.48GB文件）已经下载，固定revision，SHA256与仓库LFS摘要一致，并实际加载编码。模型目录位于 `daaam-runtime/models/sentence-t5-xl`。先前只有配置/分词器和部分权重的状态已经改变。

- 索引{features['records']}条记录，其中{features['actual_image_features']}条使用实际RGB-D恢复裁剪的图像CLIP；其余{features['text_clip_fallbacks']}条没有可靠图像，以描述CLIP明确回退，不冒称图像特征。
- 图像/回退CLIP为512维，句向量为768维，组合为1280维；两路各L2归一化，按0.5/0.5权重开方拼接，再归一化，调用上游 `get_combined_embedding`。
- 当前CLIP是OpenAI ViT-B-16，仍不同于上游CODa的PE配置或通用ViT-L-14。恢复裁剪也不同于论文原始选帧掩码，因此属于已跑通组合方法的本地适配，不能称完全同配置复现。
- 索引构建阶段约{features['elapsed_s']:.1f}秒，记录了每条图像来源、掩码和回退方式。见[特征报告](multimodal-index/report.json)。
- 新标定全段直接在原生流程里启用选帧图像CLIP和句向量：{native.get('objects')}个普通对象中，{native.get('selectframe_clip_feature_512')}个保存了512维选帧视觉特征，{native.get('sentence_embedding_feature_768')}个保存了768维句向量。这一分支使用运行时真实跟踪框/掩码，与旧图恢复提案分开保存。

也修复了SentenceEmbeddingHandler忽略 `cuda:2` 等显式设备的错误。原实现未把设备参数传给SentenceTransformer，可能自动占用GPU0；现在设备分配有实际检查。

## 4. 跨期实体：已实现保守关联，但不是身份准确率验收

在统一坐标后，对静态对象联合空间距离、图像特征、句向量和尺寸作候选评分；用一对一分配和歧义间隔拒绝弱关联。合并组禁止包含同一期的多个节点，原观测ID、位置、时间均不改写。汽车、行人等移动类别暂不按静态位置合并。

当前{identity['eligible_static_observations']}个可用静态候选观测中，形成{identity['provisional_entities']}个候选实体组、{identity['accepted_links']}条候选关联，涉及{identity['linked_observations']}条分期观测。全部状态为provisional/unreviewed，**没有宣称已经人工确认同一物体，也没有精确率/召回率数据**。见[实体索引](identity/entity-index.json)和[图像核对页](../multi-session-20261031/technical-guide/跨期身份候选核对.html)。

`get_entity_history`工具已能返回候选实体的独立分期观测及关联证据。未匹配不等于不同物体；某期未观察到不等于物体消失。仍未完成移动物体身份和连续动态轨迹验证；新全段原生动态轨迹字段也仍为空。不能用静态坐标插值冒充运动轨迹。

## 5. 多步工具代理：已接通并上线

本地Qwen3-4B在自动工具选择模式下访问以下只读工具：列出期次、语义检索、读取对象、读取区域、半径查询、相机轨迹、候选实体历史；最后通过finish_answer提交已有证据。它已经不是只做一次固定检索的接口。

实现了参数schema、期次边界、绝对时间与相对录制秒数转换、限定轮数、重复搜索限制、上下文压缩、证据ID校验，以及完整JSON调用记录。相机轨迹工具返回相机的估计轨迹，不冒充物体运动或真实房间停留时长。中文检索词会转换成英文对象词组，以适配当前编码器。

反例测试曾出现把白线当作“紫色独角兽”的错误。已加入保守的主体/指定属性描述支持检查：相似度高本身不能证明对象存在；拒绝错误主体及没有描述支持的glass等必要属性。这个检查可能降低同义/隐含问法的召回率，仍需扩大测试。

| 实测问题 | 行为与调用链 | 服务端耗时 |
| --- | --- | ---: |
'''
for x in qa:
 tools=' → '.join(t.get('tool',t.get('kind','')) for t in x['tool_trace']);state='有证据完成' if x['agent_supported'] else '证据不足拒答' if x['agent_completed'] else '未完成'
 s+=f"| {x['question']} | {state}；{tools} | {x['answer_elapsed_s']:.2f}秒 |\n"
s+='''
上述是少量功能控制案例，不是问答准确率或论文基准；没有把模型自述当作推理正确率。所有位置、原描述、观测区间由程序读源记录输出，跨期关系仍标候选。原始响应见[组合索引代理测试](agent-combined-results.json)、[HTTP控制案例](http-agent-validation.json)。

## 6. 几何：标定改进通过传感器一致性检查，但地图高度验收未通过

在9月14日训练帧上对相机—本体外参和时间偏差作小范围优化，并用留出帧、另外两期数据检查。深度点到附近雷达表面的最近邻距离变化如下：

| 数据划分 | 微调前距离中位数 | 微调后距离中位数 | 相对下降 |
| --- | ---: | ---: | ---: |
'''
for session,part in [('20260914_111154','heldout_frame'),('20260827_151638','heldout_date'),('20260911_151539','heldout_date')]:
 x=geom['metrics'][session][part];s+=f"| {session} / {part} | {x['before_median_nn_m']:.4f}米 | {x['after_median_nn_m']:.4f}米 | {100*x['relative_improvement']:.1f}% |\n"
b=mesh['mesh_ground']['previous'];n=mesh['mesh_ground']['refined']
s+=f'''
微调后时差约{geom['time_offset_s']:.5f}秒。此指标是跨传感器表面一致性，雷达与深度变换可能共享里程计误差，**不是独立测量的绝对定位精度**。

使用微调外参重建完整5,929帧后，按相同方法在80处实际网格局部平面测量：地面高度5～95%宽度由{b['local_floor_z_p95_range_m']:.4f}米变为{n['local_floor_z_p95_range_m']:.4f}米，反而略差；相机Z跨度由{b['camera_z_span_m']:.4f}米变为{n['camera_z_span_m']:.4f}米。不能只挑传感器距离变好就说地图整体更准。

因此新标定图保留作实验分支，**未替换三期主图，没有强制把所有Z清零、强制首尾相等或扭曲已有网格**。仍需要检查平地先验、深度偏差、局部平面选取、闭环和独立测量；路沿/实际地形变化也不能在没有证据时一概当漂移。详见[标定报告](geometry/refinement-report.json)、[实际网格对比](geometry/mesh-ground-comparison.json)。

## 7. 吞吐、显存、时延：按不同口径分别记录

所有主循环FPS均指从首帧回调到几何收尾完成；总作业时间还包含初始化、语义等待和保存。短序列启动/收尾占比较大。CSV进度中的“CV回调FPS”不等于包含几何收尾的主循环FPS，也不等于问答频率。

| 实验 | 输入 | 主循环FPS（含几何收尾） | 总作业时间 | 自身进程采样显存峰值 | 语义请求→返回P95 |
| --- | ---: | ---: | ---: | --- | ---: |
'''
for label,folder in [('300帧初测，不含组合特征','single-gpu-pilot'),('新标定全段，含组合特征','refined-full'),('隔离单卡600帧，含组合特征','isolated-single-gpu-600')]:
 x=load(folder+'/semantic-lifecycle-audit.json');g=x['gpu']['sampled_job_process_peak_vram_mib'];v='；'.join('GPU'+k+': '+f'{value/1024:.2f} GiB' for k,value in g.items());s+=f"| {label} | {x['processed_frames']}帧 | {x['main_loop_fps']:.2f} | {x['job_elapsed_s']:.1f}秒 | {v} | {x['caption_latency']['request_to_return']['p95_s']:.2f}秒 |\n"
s+='''
- 新标定全段2,253个请求—对象对全部返回，最终1,019个普通对象中981个有描述、38个仍缺描述；有些对象从未满足提交条件，所以“请求全返回”并不表示“所有对象有描述”。
- 新标定全段的模型在GPU5运行，但旧主进程还在GPU0建立了约1GiB辅助CUDA上下文，因此这一轮不能标严格单卡。后来增加显式当前设备并隔离CUDA_VISIBLE_DEVICES，600帧复测自身GPU占用只有GPU6，213个请求对全部返回。
- 600帧复测进度的CV回调约10.18 FPS；包含几何收尾后为表中约7.80 FPS。300帧初测CV回调9.25 FPS，包含几何收尾后实际约5.53 FPS。本轮早期进度消息将9.25口径简称建图FPS，此处明确更正。
- 一轮原外参全段实验受到设备选择错误引发的额外GPU0占用，发生OOM，留下271个请求—对象对没有返回；保留在 `single-gpu-full` 作失败证据，**不用于证明性能达标**。当前映射计数的194是不同集合，不能与271混算。
- 采样间隔2秒，不是CUDA allocator精确瞬时峰值；每个任务的 `gpu-job-samples.jsonl` 和 `gpu-job-summary.json` 区分本任务与其他进程。
- 当前全段语义P95超过论文约10秒目标，尚未达到同条件实时性能。新模型、私有数据、RTX4090、分辨率/体素与论文协议仍有差别；没有同协议基准准确率，不给完成百分比。

### 同一密集片段的延迟调优对照

使用9月14日原帧1400～1999共600帧，两组采用相同RGB-D、位姿、640×360和0.2米体素。参考组为查询间隔30帧、16掩码组、128输出token、FP32句向量；候选组改为10帧间隔、8掩码组、DAM推理批8、96输出token、FP16句向量。两组各用一张隔离4090，CPU共享。这里同时改了多个因素，属于配置对照，不能归因为单一优化，也没有完整描述质量真值。

'''
rows=[]
for name in ['reference','candidate','wide','fast']:
 p=R/'latency-compare'/name/'semantic-lifecycle-audit.json'
 if p.exists():
  x=json.loads(p.read_text());rows.append((name,x))
if len(rows)>=2:
 s+='| 组 | 主循环FPS | 总作业秒 | 请求→返回P95秒 | 首次观测→返回P95秒 | 未返回请求对 |\n| --- | ---: | ---: | ---: | ---: | ---: |\n'
 for name,x in rows:s+=f"| {name} | {x['main_loop_fps']:.2f} | {x['job_elapsed_s']:.1f} | {x['caption_latency']['request_to_return']['p95_s']:.2f} | {x['caption_latency']['first_observation_to_return']['p95_s']:.2f} | {len(x['missing_response_pairs'])} |\n"
 s+='\n小批候选组的延迟和描述覆盖均变差，拒绝采用；wide为32掩码聚合/推理批32、FP16句向量、112输出token；fast为16掩码/推理批16、FP16句向量、64输出token。后两组单独运行，参考/小批两组曾共享CPU并行运行，因此吞吐差异不能严格归因于GPU配置。即使短片段某一指标达到目标，也不能当作完整录制或论文同协议复现。缩短描述可能损失细节，需要质量验收；没有自动替换完整任务配置。\n'
else:s+='本对照仍在运行，最终数据以 `latency-compare/*/semantic-lifecycle-audit.json` 为准，不填预计值。\n'
s+='''
四组密集片段均没有达到约10秒语义P95门槛，fast限制64个token也未获时延收益，未作为默认配置。调参不能替代对推理、队列与选帧调度的进一步分析。

实验作业现已全部结束。当前查询与模型服务常驻等待请求：最终整卡快照GPU2约5.71GiB（CLIP与Sentence-T5查询服务），GPU3约3.97GiB（Qwen3服务），利用率均为0%；这不是运行时峰值。原始记录见[驻留显存快照](resident-gpu-snapshot.json)。

本轮产物目录磁盘占用约5.0GiB，另有下载到公共模型目录的句向量权重及范围缓存；没有再复制原始bag。

## 8. 还没有解决的部分与下一步验收

- 剩余78个旧图缺描述节点，以及新全段38个缺描述节点，需要进一步处理短轨迹、过滤和无可靠视图；分母不同，不合并计数。
- 组合特征方法已实现，但模型版本、恢复掩码与论文并非完全相同；检索质量需要独立标注问题集。
- 23组跨期实体关联待核验；动态物体和连续轨迹尚未验证。
- 多步代理功能已上线，但小模型仍可能选错证据，保守文字检查也可能漏掉同义表达；需要扩大空间关系、多步、否定和无答案测试集。
- 几何整体验收未通过，不能宣传高度误差已清零或绝对精度达标。
- 单卡全段与语义约10秒延迟仍未同协议复现；NaVQA/OC-NaVQA/SG3D等基准需要相应数据、问题与真值。现有功能测试不替代这些评测。

## 9. 文件组织与复现入口

本轮全部产物放在 `daaam-runtime/improvements-20261102/`，避免散落更多顶层目录：

| 目录 | 用途 |
| --- | --- |
| object-views | 原三期的恢复RGB-D裁剪、掩码、来源和覆盖统计 |
| semantic-repair | 三期补跑描述、修补版独立DSG、核对缩略图 |
| multimodal-index | 5552条记录、组合向量、各模态特征和来源 |
| identity | 候选物理实体、原观测映射和核对页 |
| agent-traces | 每次真实模型工具调用和结构化证据 |
| geometry | 外参/时差微调、留出验证和网格地面对比 |
| datasets | 引用现有RGB-D的符号链接及独立位姿；未复制原始bag |
| refined-full | 新标定全段实验图，保留未通过整体几何门槛的证据 |
| isolated-single-gpu-600 | 隔离单卡组合特征复测 |
| single-gpu-pilot | 最初300帧试跑 |
| single-gpu-full | 被设备抢占/OOM污染的失败全段实验，不作达标依据 |
| latency-compare | 同一密集片段两组配置对照 |
| logs | 下载、修补、运行、测试、服务日志 |

主要代码在 `daaam-tools/`：`build_object_view_bank.py`、`repair_missing_descriptions.py`、`build_multimodal_index.py`、`reconcile_session_entities.py`、`temporal_tool_agent.py`、`refine_depth_lidar_calibration.py`、`compare_refined_mesh_height.py`、`audit_semantic_lifecycle.py`、`validate_improvement_tools.py`。上游源码同时修复了任务ID/回执/快照、语义生命周期、显存重试和模型设备选择；保留此前已有修改。

标准环境：`source /home/jialianzheng/daaam-runtime/activate.sh`。每个 `*-job.json` 保存实际命令、PID、GPU和配置；全段任务使用新的输出目录，运行器拒绝覆盖已有目录。新增依赖jsonschema==4.25.1，安装记录在logs中。

验证记录：[功能不变量](validation.json)、[实际HTTP响应](http-agent-validation.json)、[代理原始响应](agent-combined-results.json)、[最终交付检查](delivery-validation.json)。这些只验证工程行为和数据来源，不填写不存在的论文质量分数。
'''
(R/'README.md').write_text(s)
# Copy the same report to the statically served technical guide, adapting local links.
import re,posixpath
copy=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',lambda m:m.group(0) if m.group(2).startswith(('http:','https:','/','#')) else '['+m.group(1)+']('+posixpath.normpath('../../improvements-20261102/'+m.group(2))+')',s)
(G/'本轮实现与验证记录.md').write_text(copy)
print('Implementation report regenerated from measured artifacts')
