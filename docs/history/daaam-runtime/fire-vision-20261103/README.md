# 真实视频消防器材检测、跟踪、视野对齐与跨次计数

更新：2026-11-03。对应用户要求：“检测每个器材→跟踪去重→对齐检查点和视野→统计实物数量→与历史基线比较，补上”。本轮实际下载并运行视觉模型，读取三期原始RGB与深度、估计相机位姿，不使用合成计数输入。

## 1. 现在看什么

原8766 SSH隧道不变，打开[真实视频自动器材计数](http://127.0.0.1:8766/guide/真实视频自动器材计数.html)。原首页和巡检记忆页面均有入口。页面提供每个观测组的自动数量候选、检测框、轨迹编号、来源帧、几何条件、跨次匹配和比较结论。

[巡检记忆与回放](http://127.0.0.1:8766/guide/巡检记忆与异常回放.html)新增“真实视频自动计数记忆（新）”数据区，读取独立的`automatic-memory-final.sqlite`。原人工核对分支、合成测试分支和原三期地图不改写。

**已经从“只有规则测试”推进到真实视觉模型的端到端离线处理。当前仍是自动计数候选，未完成全面真值准确率验收；不是全自动实机巡检已验收。**

## 2. 实际结果，避免把候选说成真值

| 项目 | 结果 |
|---|---|
| 输入录制 | 20260827_151638、20260911_151539、20260914_111154 |
| 全段粗扫 | 909帧，约每2秒1帧 |
| 纳入主分析的实际检测图像 | 3077帧（粗扫+候选附近加密） |
| 开发期间累计唯一图像推理缓存 | 4481帧，额外扫描不纳入主分析口径 |
| 原始检测候选框 | 主分析4228框，含误检，不能当实物数 |
| 原始轨迹片段 | 1660，不能累计当器材数量 |
| DAM及独立裁剪复核后、有位置的轨迹提议 | 73条，不代表73个已确认实体 |
| 真实计数观测组 | 7组，归入6个背景场景/检查点候选 |
| 跨期几何匹配 | 187个视图对中57对通过几何条件；不是57个地点 |
| 具有重复计数及几何可见性条件的组 | 1组：9月14日停车场，自动计数2 |
| 跨期比较 | 1条，结论为“不确定”；没有伪造3→2 |
| 新GPU推理 | Grounding DINO、DAM、CLIP、SuperPoint/LightGlue实际运行 |
| 外发通知/真实机器人命令 | 均为0 |

### 停车场：真实检测得到两个

![真实视频停车场多帧自动计数2](../../../../daaam-runtime/multi-session-20261031/technical-guide/真实视频停车场自动计数.png)

帧3686、3675、3669均由模型输出两个器材框；这些“2”不是前一轮人工填写的count=2，也没有读取旧地图的文字来决定数量。原始检测框、分数、深度定位、跟踪与复核文本均保存。实物类型由跨帧外观复核支持为灭火器；模型判断仍待人工真值抽查。

### 入口：背景能对齐，但不能贸然报数量减少

![跨期共同背景与检查边界](../../../../daaam-runtime/multi-session-20261031/technical-guide/跨期背景对齐与计数边界.png)

9月11日与9月14日的入口画面，有一对得到139个RGB-D内点，残差中位数约0.090米。说明共同背景可以几何配准。器材区域却出现位置/视野边界不一致，密集成排器材还有遮挡和漏检；程序输出的“16”和“3”只是各自观测组内模型候选框计数，**不能写成已确认的实物从16变3**。因此比较状态为`uncertain`，保留原图和检查边界不一致的证据。

8月27日没有产生通过本轮复核条件的器材计数组，不能因此推断器材为0或消失。当前也没有验证出停车场同一检查点的真实3→2事件。

## 3. 五个环节具体怎样运行

### ① 检测每个候选器材

使用[Transformers官方Grounding DINO用法](https://huggingface.co/docs/transformers/model_doc/grounding-dino)，本地权重`IDEA-Research/grounding-dino-tiny`，固定revision `a2bb814dd30d776dcf7e30523b00659f4f141c71`。提示词为`fire extinguisher. fire hydrant.`，阈值0.25，文字阈值0.22。

权重689,359,096字节；SHA256为`1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3`，与仓库LFS摘要一致，见[校验记录](../../../../daaam-runtime/models/grounding-dino-tiny/download-verification.json)。单连接下载中断后使用分块下载并验证，没有把下载成功当成模型运行成功。

先按导出数据每20帧扫描，再对真实检测候选和旧描述提示的位置附近每2帧扫描。旧描述只辅助选择扫描窗口，**不会提供数量答案**。没有逐一处理所有原始30Hz相机帧，也不宣称所有可见器材都已检出。

### ② 跟踪并去掉重复观测

同一帧采用跨类别NMS，避免一个红色器材同时被“灭火器/消防栓”两个框重复计数。使用深度、相机内参、已保存相机位姿定位，再联合三维距离、重投影和相邻帧重叠率做一对一关联。

同时出现的相邻器材保留不同轨迹；同一轨迹重复出现不累加成多个实物。跟踪预测本身不计作当前检测。远近视角的类别翻转不会直接新增物体；类型再由实际框的外观复核。

轨迹片段不等于已验收的跨期物理实体ID，长时间重访仍可能形成新片段。本轮计数采用同帧共同出现的框，不采用全程轨迹数求和。

### ③ 对齐同一背景场景与检查视野

先尝试SIFT+RGB-D；单参考帧不足时，实际运行已有本地SuperPoint/LightGlue，对每组多个真实视图进行匹配。检测到的器材区域从背景匹配中排除。

背景对应点通过深度反投影、三维刚体RANSAC检查，条件包括至少12个内点、内点比例≥0.3、中位残差≤0.16米及空间覆盖面积条件。通过背景配准后，还单独比较器材空间位置与检查范围。

**共同背景对齐不等于器材检查边界一致。** 器材位置偏差超过阈值时记录`checkpoint_scope_consistent=false`；它可能来自物体布局改变、原轨迹/深度误差或检查范围不同，不能仅凭它确定原因，数量比较保留不确定。

视野检查会拒绝投影在相机后面/画外、缺深度或存在明显前景遮挡的参考位置。几何检查只覆盖已经观测到的锚点，不保证不存在尚未发现的器材。

### ④ 统计每次实际观测数量

读取同帧、同观测组中的复核框，统计共同可见的数量，要求不同时间有重复支持，并检查图像截断、检测大小/分数、深度支持与投影视野。计数候选与该组曾观测到的更大数量冲突时，不判为完整视图可靠计数。

发现“单个裁剪的弱CLIP分歧直接删掉真实器材”会造成低估，已经修正：只有两个独立视图都支持路桩/垃圾桶等非器材类别时才执行该否决；一张图的弱分歧保留复查。规则是本轮开发校准，不是独立测试集准确率证明。

### ⑤ 与历史观测基线比较并写入记忆

选择最早真实观测组作为经验基线，比较后续组。最早一组不可靠时不会偷换成未来某次观测来解释过去；不会自动把“见过最多几个”当作永久正常数量。

背景配准、检查范围、计数重复性任一不充分，状态为`uncertain`。满足条件时，代码支持`same_count`、`count_decrease_candidate`、`count_increase_candidate`，后两者仍需异常准确率验收。

最终7组真实模型结果和跨期比较写入独立SQLite；`physical_count_verified=false`明确表示还未人工验收，绝没有把模型一致意见伪装成人工核对。原合成场景不会进入该库。历史视频的推理结果在本轮计算完成后才可用，不回填成拍摄当天已知信息。

## 4. 实际资源、失败例子与验收

- 首轮完整检测、DAM复核和初次几何处理耗时约578.87秒（9.65分钟），其中Grounding DINO批量前向累计232.05秒。下载、开发调试、后续复核不包含在9.65分钟内。
- 后续使用检测/描述缓存重算13.67秒；最终多视图匹配约15.40秒，独立CLIP裁剪复核另行运行。这些阶段不能拼成一条未经实测的“全流程实时FPS”。
- 首轮进程CUDA分配峰值约7832MiB（7.65GiB）；期间对自身进程的部分采样观察到8518MiB（8.32GiB），采样从粗扫后开始，并非完整无间断监控。主要GPU使用物理0号卡，原查询模型仍在2/3号卡。
- CPU峰值首轮约6664MiB；缓存重算约7421MiB。小模型不代表总CPU内存很小。
- 两种视觉模型曾一致把远处路桩描述为消防栓，后由独立裁剪类别比较排除。说明“模型都同意”仍不是真值。
- 入口密集器材漏检、玻璃反射、深度偏差、轨迹分段及跨次检查边界不一致仍是实测限制，不会用放宽告警门槛掩盖。

[21项视觉/几何回归测试](../../../../daaam-runtime/fire-vision-20261103/tests.log)通过，包括重复框抑制、相邻物体分离、跨帧去重、类别翻转、预测不计实物数、无深度/遮挡/画外拒绝、弱分类分歧、未来基线拒绝等。[既有31项记忆回归](../../../../daaam-runtime/fire-vision-20261103/memory-regression.log)也通过。它们不代表真实视频检测精确率/召回率已经测完。

开发期间一次恢复扫描发现会递归扩展加密窗口，已修正为由固定粗扫决定窗口，并校验复核缓存与当前轨迹的帧/框对应，防止恢复后轨迹编号改变却套用旧描述。累计4481个唯一推理缓存中，仅固定主窗口3077帧纳入最终分析。初始结果保存在`initial/`，不与最终结果混称。

## 5. 文件、恢复与未完成项

- [summary.json](../../../../daaam-runtime/fire-vision-20261103/summary.json)：实际指标和最终比较；`cached_reprocess_elapsed_s`是缓存重算时间，首轮时间另列。
- [checkpoint-history.json](../../../../daaam-runtime/fire-vision-20261103/checkpoint-history.json)：背景对齐后的跨次历史。
- [counted-visits.json](../../../../daaam-runtime/fire-vision-20261103/counted-visits.json)：每个观测组逐帧框、数量、视野条件。
- [detections.jsonl](../../../../daaam-runtime/fire-vision-20261103/detections.jsonl)、[tracks-raw.json](../../../../daaam-runtime/fire-vision-20261103/tracks-raw.json)、[tracks-verified.json](../../../../daaam-runtime/fire-vision-20261103/tracks-verified.json)：真实模型输出及跟踪来源。
- [verification.json](../../../../daaam-runtime/fire-vision-20261103/verification.json)、[classification-crosscheck.json](../../../../daaam-runtime/fire-vision-20261103/classification-crosscheck.json)：DAM实际描述与独立裁剪特征。
- [learned-alignment-attempts.json](../../../../daaam-runtime/fire-vision-20261103/learned-alignment-attempts.json)：视图配准指标，包含未通过/范围不一致的情况。
- [memory-export.json](../../../../daaam-runtime/fire-vision-20261103/memory-export.json)：写入最终真实视觉记忆的数量和来源；数据库`automatic-memory-final.sqlite`。
- [status.json](../../../../daaam-runtime/fire-vision-20261103/status.json)、[job.log](../../../../daaam-runtime/fire-vision-20261103/job.log)：实际阶段、错误和后台日志。

恢复同一固定数据版本的第一阶段：

```bash
source /home/jialianzheng/daaam-runtime/activate.sh
python /home/jialianzheng/daaam-tools/start_fire_vision_job.py
```

该命令仅恢复检测/跟踪/初次处理；最终跨次匹配与记忆导出还需依次执行`refine_fire_classification.py`、重新生成计数组、`refine_fire_alignment.py`、`finalize_fire_memory.py`及展示导出。开发中的中间版本数据库不作为最终结果入口，不建议为保持后台运行反复重跑已完成作业。

已经启动的有界计算可脱离窗口继续运行；本轮任务已完成，GPU模型进程退出。查询服务继续后台运行。AI不会因为有这个脚本就关闭窗口后无限自主开发。

后续仍需：独立人工标注样本的检测/计数准确率；同一检查点的统一覆盖边界；真实缺失/遮挡对照；三期完整物理实体一致性；真正的常态学习与实机接口。当前进展是**真实模型已有检测、计数和跨期配准结果**，而非又一轮只填写合成数量；但不能据此宣称老师视频的真实数量异常已复现。

## 6. 部署验收与完整重算顺序

[部署验收JSON](../../../../daaam-runtime/fire-vision-20261103/delivery-validation.json)已检查：停车场三张证据帧的原始模型缓存均有两个实际输出框；10张发布标注图可访问；过去截止时刻无法读取本轮后来生成的结果；新记忆库完整性正常；原5552条旧检索记录仍可访问。当前真实自动记忆17个事件，未导入合成测试事件，真实比较状态为不确定。新页面的前端脚本语法检查通过；没有宣称已完成全浏览器交互自动化。

若同一固定版本需要完整重算，按以下顺序执行；已有缓存会复用，但真实输入或标定变更时必须使用新版本目录，不应混用旧缓存：

```bash
source /home/jialianzheng/daaam-runtime/activate.sh
export CUDA_VISIBLE_DEVICES=0
python /home/jialianzheng/daaam-tools/run_fire_vision.py
python /home/jialianzheng/daaam-tools/refine_fire_classification.py
python /home/jialianzheng/daaam-tools/run_fire_vision.py
python /home/jialianzheng/daaam-tools/refine_fire_alignment.py
python /home/jialianzheng/daaam-tools/finalize_fire_memory.py
python /home/jialianzheng/daaam-tools/render_fire_evidence.py
python /home/jialianzheng/daaam-tools/build_fire_result_panels.py
```

第二次`run_fire_vision.py`复用检测/描述缓存，应用独立裁剪否决后重建计数组。`start_fire_vision_job.py`可将第一阶段脱离终端启动；如果要无人值守执行整个顺序，应把完整顺序编排成有失败即停止和逐阶段状态的作业，不能把第一阶段完成误认为所有后处理都已完成。本轮上述各阶段已实际执行完毕。

已另外补齐完整七阶段的有界后台编排，后续同版本重跑可直接使用：

```bash
source /home/jialianzheng/daaam-runtime/activate.sh
python /home/jialianzheng/daaam-tools/start_fire_workflow.py
```

它以独立进程运行全部七阶段，逐阶段日志、`workflow-status.json`记录进度，任一步失败即停止；不是只启动检测阶段。本轮各阶段已单独实际执行且结果验收通过，编排入口已做语法检查，未为验证启动器再重复跑整轮模型。关闭窗口后已启动的编排可以继续，服务器重启自动拉起未配置。

## 2026-11-06 页面说明修复

原检测／计数数据不变，页面把代表计数、单帧最大检测数和整组通过情况拆开，增加最大计数冲突图片。入口auto-fire-0的3只由1张通过单帧条件的画面支持，另有16框画面，整组未通过。中文图标题分别标单帧／整组条件。跨期记忆页面增加此独立来源摘要与链接，不声称专项组已统一为DAAAM实物ID。
