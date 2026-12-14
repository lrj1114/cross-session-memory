# 第一期底档到逐期更新：一条主线与当前完成状态

本页记录历史逐期处理状态。26期完整源包已恢复并通过传输校验，全帧原分辨率的新版连续26期重跑尚未完成。见 [进展总览](PROJECT_STATUS.md) 和 [工作区](WORKSPACE.md)。

更新：2026-11-17。原图的A/B是定位与对象感知模块，C是历史成果；它们不是三种备选方案，不需要三选一。

**已增加前25期底库接第26期已保存DAM输入的实际记忆更新测试，采用冻结离线坐标；尚未完成新版原始图像链路从第1至26期连续累积。** 实体关联具备规则，当前地图格子可轻量更新，但不能等同完整持久TSDF逐期扩张。

![单线流程图](../../../../archive-backup/docs/CURRENT_PIPELINE.svg)

## 1. 第一期：建立地图与实体底档

当前状态：已有底档。

prepare_reference只导入指定第一期的原生地图和安全对象，写入baseline.sqlite3。它提供当前测试的初始地图参考系和实体种子。

范围与限制：第一期种子来自已有归档，不代表已用新版DAM完整重做第一期全部实体。

代码：`raw_stream.py::prepare_reference`

## 2. 后续一期：带着已有底档接收新画面

当前状态：接续测试已实现。

新增cumulative_update实验从已有25期baseline.sqlite3建立独立更新库，再按第26期原观测和描述可用时间执行关联及写入。原raw worker的第一期验证分支保留。

范围与限制：25→26实验使用与旧底库一致的冻结离线坐标，未重跑定位；原始RGB-D实时入口仍为第一期验证分支。

代码：`cumulative_update.py::build`、`raw_stream.py::worker`

## 3. 先确定新画面在已有地图的什么位置

当前状态：已实现，存在失败帧。

SuperPoint提取可辨认的小图案及其数字描述，LightGlue匹配新旧画面的点；PnP结合已有三维地标估计相机位姿，DROID补充当前局部运动约束。

范围与限制：原始运行4,309/5,935帧通过定位门槛；这是可用比例，不是定位准确率。定位失败不伪造世界坐标。

代码：`online_localization.py::LearnedLandmarkLocalizer`、`online_droid_odometry.py::CausalDroidOdometry`

## 4. 找出物体、连续跟踪，并过滤坏证据

当前状态：本期处理已实现。

当前图像产生掩码、框和track ID；OnlineMemory在写入有效实体前评估像素证据。巡检展示还会筛除背景和部件。

范围与限制：质量门槛检验证据能否使用，不能保证物体类别或实物身份一定正确。

代码：`realtime_perception.py::SafetyPerception`、`evidence_quality.py::assess_crop`、`online.py::OnlineMemory.ingest`

## 5. 对照旧实体，追加本次观测和描述

当前状态：规则已实现，跨期仍待核验。

关联规则使用跟踪、类别、位置、外观和尺寸。源观测先提交到SQLite，DAM返回后绑定原track、源帧、时间、图像哈希和框；符合门槛时可解析隔离身份。

范围与限制：具备关联和别名合并代码，不等于第2至26期所有实物已经连续去重验证；候选关系不能当作确认同一实物。

代码：`online.py::OnlineMemory._associate`、`online.py::OnlineMemory.revise_semantics`、`raw_semantics.py::RawSemanticBridge`

## 6. 把本期证据加入地图与实体记忆

当前状态：轻量更新已实现。

process_rgbd采样当前深度并变换到已有坐标系；OnlineMemory更新online_map_cells及实体、观测和事件。器材组另存可重建索引。

范围与限制：26期园区共同网格来自历史数据的离线联合融合；不能用它证明在线主线已逐期扩张到26期。事后位姿修正和候选组分析另有标注。

代码：`raw_stream.py::process_rgbd`、`online.py::OnlineMemory._store_points`、`entity_groups.py::GroupIndex`

## 7. 保存并回看本期更新结果

当前状态：已实现。

当前第26期结果保存在独立live.sqlite3；图片保存在外部文件。统一工作台分别读取当前运行和历史结果，并标注来源。

范围与限制：统一网页不代表所有数据已经写回一个累计底档；新版DAM实体尚未合入旧总图的安全对象层。

代码：`raw_stream.py::worker`、`online_server.py`、`results-workspace.js`

## 8. 下一期：读取刚更新的累计底档，继续上述步骤

当前状态：原始图像逐期接力尚未贯通。

本期完成后的实体和地图版本应成为下一期输入。新实验已复用前25期累计库，按第26期保存DAM输入实际更新；原始图像worker仍从第一期种子启动。

范围与限制：已有25→26记忆更新实测，不能把它说成尚无跨期更新。尚未完成的是新版原始图像定位到记忆的第1至26期连续运行与验收。

代码：`cumulative_update.py::build`、`raw_stream.py::worker`

## SuperPoint是什么

SuperPoint从图像中找可重复辨认的局部点，并给每个点生成数字描述。可以把这些点想成画面中的小图案，例如墙角或路面纹理。新旧画面匹配这些点，结合深度和已有三维地标，帮助确定相机位置。它本身不负责把路锥或灭火器认成同一个实体。

[SuperPoint原论文](https://openaccess.thecvf.com/content_cvpr_2018_workshops/w9/html/DeTone_SuperPoint_Self-Supervised_Interest_CVPR_2018_paper.html)

## 技术明细与历史辅助结果



### 1. 输入与时间对齐

输入：第26期原始录制，以及历史26期已保存的RGB-D和原生地图归档。

相机原RGB为1280×720、约30fps；现有导出使用scale=0.5、stride=3，得到640×360、约10fps。RGB、深度、相机内参、源帧ID与时间戳保持对应。

输出：第26期5,935帧RGB-D及原图索引；历史26期采用各自的来源版本。

边界：当前处理的是已录制RGB-D，尚未连接机器人现场实时相机；网页回看不重新执行模型。

代码：`raw_stream.py::worker`、`raw_comparison.py::RawComparison._refresh`。

### 2. 第一期历史视觉地标

输入：已保存的第一期RGB-D、原生地图位姿与种子实体。

用第一期建立的地图参考系准备视觉关键帧和3D地标，提取SuperPoint特征；启动当前运行时复制独立基线分支。

输出：只含第一期的历史视觉地标索引和独立运行数据库。

边界：在线接入不把26期联合地图或本期离线位姿作为当前定位答案。第一期逐期展示页则从其归档RGB-D重建累积覆盖。

代码：`raw_stream.py::prepare_reference`、`online_localization.py::LearnedLandmarkLocalizer`。

### 3. 因果定位与目标深度

输入：当前RGB-D、相机内参和第一期视觉地标。

因果DROID估计局部运动；SuperPoint检索、LightGlue匹配和PnP-RANSAC获得地图锚点，再用当前深度与不同时刻的运动一致性验证。目标深度接受0.3–12米范围内的支持像素。

输出：通过门槛的世界位姿、相机方向与目标三维测量；失败时保留未定位原因。

边界：第26期原始运行4,309/5,935帧通过定位门槛。这是可用比例，不是位置准确率；里程计显示推算也不算定位成功。

代码：`online_droid_odometry.py::CausalDroidOdometry`、`online_localization.py::StreamingRGBDTracker`、`raw_stream.py::process_rgbd`。

### 4. 分割与逐帧跟踪

输入：当前RGB及深度。

复用DAAAM的FastSAM-X分割和BoT-SORT跟踪，原生模式启用ReID；输出当前掩码、框、track ID和深度支持。新版入口不受旧DINO八类提示词限制。

输出：具有精确源帧的对象轨迹和未命名候选。

边界：一条轨迹不必然对应一个独立实物。重叠分割、部件和跟踪中断都可能产生额外记录。

代码：`realtime_perception.py::SafetyPerception`、`perception_worker.py::SpawnSafetyPerception`。

### 5. 证据门槛与巡检范围

输入：当前框、源图像素及后续描述所引用的源图。

检查空框、越界、分辨率不足、细碎框、过暗低细节和过曝低细节。低质量输入进入deferred审计，不建立或覆盖有效实体；清晰证据到来后可继续建档。展示规则另筛除背景、部件和未命名候选。

输出：质量决定、原因和指标；有效观测与待补充证据分开。

边界：像素检查不证明类别正确。旧归档按同一规则投影，保留原始证据；暂时读取失败标为未评估。

代码：`evidence_quality.py::assess_crop`、`online.py::OnlineMemory.ingest`、`inspection_focus.py::inspection_fields`。

### 6. 先提交观测，再追加描述

输入：定位结果、合格源观测和现有实体候选。

按跟踪关系、类别、位置、外观/描述与尺寸进行关联，歧义和未定位身份隔离。SQLite事务保存源观测、实体状态、地图格子和事件。只有源观测提交后才送异步描述，描述返回时精确绑定track、frame、时间、原图哈希和框。

输出：online_entities、online_observations、online_semantic_revisions、online_events、online_map_cells；data列包含JSON文本。

边界：图片另存文件，数据库保存路径和SHA-256；历史源观测与几何不被晚到描述改写。人员、车辆身份限于本次访问。

代码：`online.py::OnlineMemory.ingest`、`online.py::OnlineMemory.revise_semantics`、`raw_semantics.py::RawSemanticBridge.apply`、`memory_storage.py::MemoryStorage`。

### 7. 原生选帧与异步 DAM

输入：已提交源观测对应的掩码轨迹和RGB。

调用DAAAM MinFramesMaxSizeAssignmentWorker原生MIP选帧，再调用DAM-3B query_multi_image_multi_mask。当前配置至少8次观测、24帧历史窗、每12帧选一次、每批最多2个对象，独立进程和有界队列。

输出：精确源帧的对象描述及修订；采集时间、描述可用时间和实际模型完成时间分别保存。中文翻译由已有Qwen服务异步缓存，翻译不参与身份确认。

边界：第26期保存1,508条描述，完整处理约3.52fps；原始5,935帧未跳过，语义输入队列另丢弃4帧。尚未达到全帧10fps实时。

代码：`native_semantics.py::NativeFrameSelector`、`native_semantics.py::NativeSemanticStream`、`raw_semantics.py::RawSemanticBridge`、`description_translations.py::DescriptionTranslations`。

### 8. 事后 RGB-D 几何修正

输入：同轮保存的DROID局部运动、当前RGB-D和地图PnP测量。

构建米制SE(3)位姿图，用局部相对运动约束和绝对PnP锚点进行稳健最小二乘优化，降权/拒绝异常锚点；缺口恢复要求实测RGB-D和端点检查。

输出：独立refined.json几何版本，当前5,906/5,935帧有重建几何；网页可切回原始在线定位。

边界：明确使用后续帧，属于事后重建。仍有29帧缺少几何，留出锚点也存在不一致；没有独立绝对位置真值，不覆盖原始记忆。

代码：`trajectory_refinement.py::refine_trajectory`、`raw_comparison.py::_RunArchive.refined_camera`、`raw_comparison.py::_RunArchive.refined_observation`。

### 9. 整体与成员的候选组

输入：同一期、同一帧的同类对象，有可用源框和近距离三维位置。

路锥距离门槛3.5m、灭火器1.8m；检查不同实体、框重叠和包含关系，排除整体框/部件冒充单只。保留成员记录，数量取同帧可区分目标，不能累计轨迹数。

输出：entity-groups.sqlite3中的entity_groups、group_members和计数证据；当前11个待核实路锥组。

边界：使用整期最终描述事后分组；时间轴仅截取当时已有源帧，不代表当时已经知道最终描述。没有逐只证据的灭火器组数量待核实，不跨期自动合并。

代码：`entity_groups.py::build_groups`、`entity_groups.py::project_group`、`entity_groups.py::GroupIndex`。

### 10. 26期历史 DAAAM 归档

输入：各期原始RGB-D、原生地图、对象节点和已保存描述。

导入全量对象，保持来源ID；通过原生轨迹或明确观测端点修复旧导出缺失来源，校验时间、原图与版本。逐期页按归档RGB-D展示累积覆盖。

输出：26期20,865条观测、20,830个实体记录，以及原图与状态历史。

边界：新版原生DAM完整处理仅第26期；原始SLAM中间快照没有保存，逐期页明确标为归档重建。

代码：`adapters.py`、`provenance_repair.py`、`episode_history.py::EpisodeHistory`。

### 11. 26期共同几何与坐标迁移

输入：26期33,805帧RGB-D和冻结版本的联合位姿。

已有跨期联合位姿优化和0.15m体素RGB-D/TSDF融合生成固定共同表面。迁移对象位置时校验地图/位姿版本、原图、时间和局部变换一致性；不足时拒绝定位。

输出：shared-mesh.ply约121万顶点、197万三角面；网页使用简化网格。总图对象层是3,389条历史安全观测、3,379个记录。

边界：共同表面仍有未通过的独立画面对照，不能当作已验收测量地图。新版DAM实体尚未合入这个安全对象层。

代码：`../daaam-tools/optimize_session_graph.py`、`../daaam-tools/fuse_shared_rgbd_map.py`、`shared_coordinates.py`、`unified_map.py`。

### 12. 跨期检索、状态与变化

输入：历史观测、状态修订、共同坐标和明确来源证据。

文本/已有图像特征、尺寸和空间提供跨期复核候选，不沿候选传递合并。比较相邻状态；移动、出现、缺席与功能变化都需要相应身份、可见性和前后证据。当前DAM记录只有满足精确同源校验才桥接历史。

输出：1,561条普通观测片段、98条后续变化线索；实体详情分开显示普通观测、变化线索和记忆写入步骤。

边界：已确认物理变化仍为0。建档、描述更新、未检测到和坐标抖动不自动算物理事件；跨期身份归一仍未完成。

代码：`cross_session.py`、`change_memory.py`、`entity_history.py::EntityHistory._bridge`、`events.py`、`layers.py`。

### 13. 统一工作台与证据回看

输入：新版DAM库、历史实体/事件库、候选组索引、地图文件与原图。

comparison.html默认沿用视频—地图—记录联动；其他结果通过页内标签按需加载。当前帧和整期历史分别标明范围；原始行按需分页读取；独立新计算须明确点击开始。

输出：一个入口查看本期巡检、26期归档、总图、跨期变化、L0–L3、几何质量、原始数据和技术流程。

边界：统一展示入口没有把旧库、新库和不同坐标系强行混成一个数据库。现成模型负责感知，规则与事务负责记忆，没有训练SFT/GRPO记忆管理策略。

代码：`comparison.html`、`results-workspace.js`、`result_catalog.py`、`online_server.py`。

## 结果入口与数据范围

| 结果 | 范围与来源 |
|---|---|
| 本期巡检 | 第26期新版原生DAM独立运行，含质量筛选、候选组和原始行 |
| 26期归档 | 历史DAAAM全量观测、每期原图、原生地图与事件 |
| 园区总地图 | 26期共同几何；对象层是旧版安全子集，未合入新版DAM实体 |
| 跨期变化 | 历史全量库的身份候选、状态与变化线索，尚未确认物理变化 |
| L0–L3 | 已有分层记忆快照，不是当前运行库的实时镜像 |
| 其他核验资料 | 保留配准、轨迹修复、图像复核与动态实验等旧成果 |

本图由 `scripts/render_current_pipeline.py` 根据 `src/park_memory/pipeline_content.py` 生成。数据指标对应现存完成运行，不是本次重新推理的性能实测。

