# 园区 4D 记忆巡检当前进展与技术架构（2026-12-08）

对应线上页面：**园区 4D 记忆巡检（08-13 + 08-27 两期 · 185 物体 / 66 事件）**
- 线上入口：`http://localhost:8766/guide/全期地图-20260813_152548-gdino-sam2版.html`
- 本地发布文件：[全期地图-20260813_152548-gdino-sam2版.html](../../../../daaam-runtime/multi-session-20261031/technical-guide/全期地图-20260813_152548-gdino-sam2版.html)
- 流程图源文件（draw.io）：[park_4d_memory_pipeline.drawio](park_4d_memory_pipeline.drawio)

---

## 一、总体架构：一次建底图，多期增量更新

系统将园区记忆拆为**空间记忆（3D 底图）**、**物体记忆（185 个静态实体）**与**事件记忆（66 段时序事件）**三层：
1. **第 1 期（`20260813_152548`，9,940 帧 / ~2.2 圈 / 823.6 m）**：跑完整上游分割 + Hydra 3D 建图 + SQLite 账本 + 事件提取，产出园区 3D 基准底图与物体目录（耗时 **48.7 分钟**）。
2. **第 2 期（`20260827_151638`，5,989 帧 / ~1.1 圈 / 431.4 m）**：**不重建 3D 底图**，通过 SE(3) 刚体 ICP 将第 2 期轨迹对齐到第 1 期地图坐标系（中位残差 **0.81 m**），只做增量物体变化检测与人物/交互事件提取（全流程仅 **~2.7 分钟**）。

---

## 二、第 1 期（`20260813_152548`）是怎么做的

### 1. 上游感知与 3D 建图（48.7 min）
- **输入数据**（[manifest.json](../../../../archive-backup/new-system/261130/dataset-1280x720/manifest.json)）：`9,940` 帧 `1280×720` RGB 图、米制深度图、相机内参及选定的 DROID-SLAM 位姿。
- **语义分割与人物剥离**（[pipeline_gdino_sam2.py](../../../../archive-backup/new-system/261202-gaijin/pipeline_gdino_sam2.py)、[object_quality.py](../../../../archive-backup/new-system/261202-gaijin/object_quality.py)）：
  - `GroundingDINO-tiny` 先按园区词表 `MAPPING_VOCABULARY`（32 个类别短语）检测整物体框，剔除 `person`（单独写入 `humans-detected.jsonl` 供事件提取，彻底不进入静态物体表）；
  - `≤ 8.5 m` 深度预门控 + 单次批量 `SAM2.1-B` 分割 + `dtype=bool` 掩码修复（建图耗时由 `GDINO+SAM2` v1 初版的 `3.66 h` 降至 **`48.7 min`**，也快于原版 `Fast-SAM` 的 `1.95 h`）；
  - 经过 DAAAM / Hydra 3D 融合后，产出场景图与 3D 彩色网格（原网格 `892,246` 顶点 / `1,229,541` 面）。
- **两级视觉复核与 SQLite 账本**（[manifest.json](../../../../archive-backup/new-system/261202-gaijin/verification/phase1-gdino-sam2/manifest.json)）：
  - 对金属柜箱（`fire_cabinet` vs `electrical_box`）和长椅（`bench`）用本地 `Qwen2.5-VL-7B` 做定向视觉二选一复核；
  - 最终入库 **`185` 个 Live 静态物体**（`85` 个不可移动 `immovable` + `100` 个可移动 `movable`，`0` 人、`0` 碎片；经两轮去重与 VLM 质检由 `208 → 199 → 185`），英文描述经本地 `Qwen3-4B` 批量翻译为中文。

#### 补充说明 A：185 个 Live 静态物体具体由哪些信息组成？
这 185 个实体持久化在 [memory.sqlite3](../../../../archive-backup/new-system/261202-gaijin/verification/phase1-gdino-sam2/memory.sqlite3) 的 `memory_records` 表中（遵循只追加 append-only 账本，查询时按 `subject` 取最新 `state` 并过滤 `merged_duplicate`），每个实体关联 `699` 条 `source` 原图帧/裁剪框证据：
- **`meta` 记录**：实体唯一 ID（`subject`，如 `entity:20260813_152548:dsg:<id>`）、观测时间区间 `valid_interval`、关联证据 `source_ids`、易变度 `volatility_vt`、规则版本等。
- **`state` 记录**：
  - **类别与可移动性**：`class_name` 共 20 类（`sign` 42、`drain_grate` 27、`traffic_cone` 25、`car` 12、`lamp_post` 11、`pillar` 11、`temporary_sign` 10、`railing` 7、`fire_cabinet` 6、`trash_can` 5、`barrier` 5、`cart` 4、`unclassified` 4、`bench` 4、`tree` 4、`electrical_box` 3、`building` 2、`shelf` 1、`furniture` 1、`door` 1）；`mobility`（`85` 不可移动 / `100` 可移动）。
  - **自然语言描述**：`DAM-3B` 生成的英文细粒度描述（中文翻译缓存在 [gdino-sam2-zh-cache.json](../../../../archive-backup/new-system/261202-gaijin/verification/gdino-sam2-zh-cache.json)）。
  - **双模态嵌入特征（199/199 全覆盖）**：`features.image`（`OpenCLIP ViT-L-14`）与 `features.text`（`Sentence-T5-XL`）。
  - **3D 坐标与原生溯源**：`position_m`（3D 世界坐标 `[x, y, z]`）、`spatial` 所属地图版本，以及 `native_objects`（对应原生 DSG `node_id`、`semantic_id`、在线合并谱系 `native_online_merge_pairs`、多帧观测历史 `history_matches`）。

#### 补充说明 B：原始 DAAAM 是怎么做的？我们具体改进了哪里、为什么要这样改？
- **原始 DAAAM 流程**：前端用 `Fast-SAM` 做全图无类别分割 + `BoT-SORT` 跟踪（人和背景碎片都会进物体表，原版 `261130` 跑 9,940 帧耗时 `1.95 h`）→ `Khronos / Hydra` 重建未标注 3D 局部地图与地点 → 慢线程通过 `Set Cover + BLP` 选关键帧并调用 Batch `DAM-3B` 生成描述与 `CLIP/T5` 特征 → 后端 `Hydra` 将语义挂回 4D 场景图（DSG）。
- **我们的第 1 期改进与动机**：
  1. **前端分割替换与提速（`GDINO+SAM2` v1 `3.66 h` / `Fast-SAM` `1.95 h` → v2 `48.7 min`）**：
     - **怎么改**：用 `GroundingDINO-tiny + SAM2.1-B` 替换 `Fast-SAM`（按 32 词园区词表 `MAPPING_VOCABULARY` 先框出整物体再单次批量分割），加入 **`≤ 8.5 m` 深度预门控**与 `dtype=bool` 掩码修复，并使用**类无关 `BoT-SORT`（`cls=0`）**。
     - **为什么**：`Fast-SAM` 只是无类别“切块”，把车灯、轮胎、衣物、灌木、墙角都切进地图；`GDINO+SAM2` v1 初版未做深度预过滤且逐框跑 SAM2 耗时 `3.66 h`；加上 `8.5 m` 深度过滤与批量分割后，既从源头消除了碎片与远距离深度漂移（最远点由 `76.4 m` 收拢至 `10.8 m`），又让下游跟踪/建图物体数大幅减少，总耗时降至 `48.7 min`（比 `Fast-SAM` 还快一倍以上）；类无关 `BoT-SORT` 则避免检测标签抖动打断同一物体的跟踪 ID。
  2. **人物掩码剥离分流（`subtract_humans=True`）**：
     - **为什么**：园区行人/保安走动频繁，直接进入静态 3D 地图会产生残影与伪静态物体；剥离后单独写入 `humans-detected.jsonl`，既保证底图“0 人”，又直接作为第 1 期事件提取的输入源。
  3. **真在线特征融合插件（`FileMetaDataSyncFunctor`）**：
     - **为什么**：若慢线程提取的 `CLIP + Sentence-T5` 特征不实时注入 Hydra C++ 后端 `UpdateObjectsFunctor`，建图时就无法利用语义相似度（`≥ 0.5`）在线合并同一物体的多视角节点；加插件并在结束前排空 100% 语义队列，确保全部物体特征参与在线合并。
  4. **后置 VLM 复核 + SQLite 账本 + 事件提取**：
     - **为什么**：弥补小模型对易混关键设施（消防柜 vs 电箱、长椅）的误判及英文描述检索不便，并通过版本化 SQLite 账本与事件表支撑后续跨期增量核查与 4D 网页检索。

#### 补充说明 C：我们是完全放弃了 DAAAM 识别出来的物体，只用自己识别的吗？
- **不是完全放弃，而是“替换了最前端分割器，完整保留了 DAAAM 的跟踪、重建、描述与融合主干”**：
  - `OpenVocabularySAM2Service` 是作为 `orchestrator.SegmentationService` 的热替换组件接入 DAAAM 的；
  - 后续的 **`BoT-SORT` 跨帧跟踪、`Set Cover + BLP` 关键帧选择、`DAM-3B` 英文描述、`CLIP/T5` 特征提取、`Khronos/Hydra` 3D 重建与在线合并、以及 `DSG` 场景图输出**，全部仍由 DAAAM 原生流水线完成；
  - 最终的 `185` 个 Live 物体均来自 DAAAM 产出的 DSG 物体节点（再经后置去碎片、VLM 复核、同类固定设施/路锥空间去重与账本入库）。

#### 补充说明 D：DAAAM 原生保存的物体 3D 形状现在还有吗？第 1 期和第 2 期都有吗？
- **第 1 期（底层有 3D 边界框与全局网格，账本/网页仅保留坐标点）**：
  - 在第 1 期底层 [dsg_updated.json](../../../../archive-backup/new-system/261202-gaijin/phase1-gdino-sam2-v2-9940/semantics/dsg_updated.json) 与 [dsg.json](../../../../archive-backup/new-system/261202-gaijin/phase1-gdino-sam2-v2-9940/map/dsg.json)（`2,669` 个原生 `OBJECTS` 节点）中，有 **`551` 个节点保存了 3D 边界框（`bounding_box`：含中心 `world_P_center`、三维尺寸 `dimensions`、旋转 `world_R_object`）**；整个园区的彩色 3D 几何保存在 `mesh.ply`（`116 MB`，`892,246` 顶点 / `1,229,541` 面）中（注：原生节点 `mesh_connections` 与单物体独立 `mesh.vertices` 字段为空，未拆成单物体独立 `.ply`）。
  - 但在 SQLite 账本与网页中为了轻量化，仅保存了 `position_m`（3D 中心点），网页端是在抽稀后的全局 3D 彩色网格（`13,293` 顶点 / `30,318` 面）上以散点标出物体位置。
- **第 2 期（没有 3D 形状）**：
  - 第 2 期**跳过了 DAAAM / Hydra 3D 建图**，只做 `SE(3)` 轨迹对齐 + 2D 重检 + 深度单帧反投影。因此第 2 期新发现的物体（如 `08-27 f=3600` 新增大巴）**只保存了 3D 中心坐标 `[x, y, z]` 与 2D 检测框**，没有重建 3D 边界框或 3D 网格形状。

### 2. 第 1 期事件提取（`41` 段，[build_rich_events.py](../../../../archive-backup/new-system/261202-gaijin/build_rich_events.py) + [build_vehicle_motion_events.py](../../../../archive-backup/new-system/261202-gaijin/build_vehicle_motion_events.py)）
- 对 `humans-detected.jsonl` 做严格过滤（`conf ≥ 0.50`、类内 NMS `IoU ≥ 0.45`、框高 `≥ 60 px`、剔除边缘残框），将连续观测聚为 `≥ 8` 帧且 `≥ 1.5 s` 的时空片段；
- 通过深度图反投影得到人物 3D 世界坐标，匹配 `5.5 m` 内（可移动物体需时间重叠 `±25 s`）的地图物体，并由 `Qwen2.5-VL-7B` 盲审生成自然语言中文描述（自动剔除 2 条无人误检）；
- 结合底层账本 `episodes.ndjson`（手推车等人工推动归入 `human_object_interaction`）与专门的 **25 m 车辆动态轨迹检测模块**（[build_vehicle_motion_events.py](../../../../archive-backup/new-system/261202-gaijin/build_vehicle_motion_events.py)，放宽深度至 `25 m` 并做 3D 跨帧跟踪与颜色直方图防跳车），产出第 1 期 **`41` 段事件**：
  - **人-物交互（`human_object_interaction`）**：`30` 段（含工作人员推蓝色手推车移动 `13.13 m`）
  - **人物活动（`human_activity`）**：`9` 段
  - **动态物体运动（`dynamic_object_motion`）**：`2` 段（`08-13 f=1040→1170` 红色工程三轮翻斗车沿主路行驶 `32.03 m`；`08-13 f=3170→3190` 灰绿色新能源 SUV 超车驶离 `7.54 m`）

---

## 三、第 2 期（`20260827_151638`）是怎么做的

### 1. 轨迹输入与 3D 对齐
- **轨迹来源**（[manifest.json](../../../../daaam-runtime/multi-session-20261031/datasets/20260827_151638/manifest.json)）：来自采集端保存的 Fast-LIO 机体里程计 + 相机手眼外参标定 + 局部地面高程校正，共 `5,989` 帧。
- **坐标系配准**（[align-0827-to-0813.json](../../../../archive-backup/new-system/261202-gaijin/verification/phase1-gdino-sam2/align-0827-to-0813.json)）：先做 360° 偏航角粗搜索，再做 40 轮刚体 SE(3) ICP 精配准，求得变换矩阵（`yaw ≈ -100.82°`，平移 `[0.13, 0.44, -1.43] m`），整段轨迹 3D 中位残差 **`0.81 m`**（`2.5 m` 内点率 `98.3%`）。

### 2. 跨期已有物体核查（`Track A + Track B`，~29 s，[build_cross_session_changes.py](../../../../archive-backup/new-system/261202-gaijin/build_cross_session_changes.py)）
- **Track A（单体物体，检查 30 个）**：
  - 左图（`08-13`）必须先由 `GroundingDINO` 真实检出目标框，右图（`08-27`）同视角帧全图重检并结合深度做 **3D 同车位距离匹配（`≤ 2.2 m`）**，通过 [change_visibility.py](../../../../archive-backup/new-system/261202-gaijin/change_visibility.py) 深度窗口过滤前景遮挡，再交由 `Qwen2.5-VL-7B` 视觉对比；
  - 产出 **`3` 段真实换车变化**（`306986`、`307028` 双车人工配对修正、`307186`）。
- **Track B（密集物体组：路锥 / 临时标牌 / 隔离围挡，检查 10 组）**：
  - 沿路线自动抽取 **头 / 中 / 尾** 多视角帧，高召回检测后反投影到 3D 坐标按 `0.85 m` 聚类去重计数，再由 VLM 看三行多视角拼图盲审，当前 `10` 组全部确认无显著群体变化（`0` 误报）。

### 3. 第 2 期 1 Hz 增量扫描（~132 s，[build_phase2_incremental.py](../../../../archive-backup/new-system/261202-gaijin/build_phase2_incremental.py)）
- 以 `step=10`（1 Hz）扫描 `599` 帧 `08-27` 图像，同时完成两件事：
  1. **新增物体检测（`appeared`）**：过滤边缘小残框，用深度窗口检查 `08-13` 同位置无遮挡且无同类物体，再由 `Qwen2.5-VL-7B` 强制核对框内类别（`box_is_target`）与空位变化，经 `8 m` 空间去重后确认 **`1` 段新增大巴/客车**（`08-13 f=3360 → 08-27 f=3600`）；
  2. **第 2 期人物与交互事件**：聚类为 `21` 段实证事件（`5` 段人-物交互 + `16` 段人物活动，VLM 剔除 1 条误检）。

---

## 四、统一网页打包与轻量化展示（[build_web_viewer_gdino_sam2.py](../../../../archive-backup/new-system/261202-gaijin/build_web_viewer_gdino_sam2.py)）

- **空间底图**：沿用一期 `261130` 彩色网格，但在导出前按 **`0.85 m` 体素聚类抽稀**至 **`13,293` 顶点 / `30,318` 三角面**（网页体积降至 `15.39 MB`），并关闭 3D 悬停射线拾取（`hovermode: false`）、切回 2D 时自动执行 `Plotly.purge()` 释放 WebGL 显存。
- **物体记忆（`185` 个）**：关联 SQLite 账本与原生 DSG 节点；无论前景还是背景节点均已补齐 `1280×720` 原图帧与检测框（其中 `89` 个原本使用估算方框或微框的节点已通过 `GDINOBoxRefiner` 升级为 `gdino_refined_crop` 真实紧致框）；2D 地图按 9 类分色显示，支持鼠标悬停右侧即时预览、点击高亮大标靶、卡片及原图弹窗放大。
- **事件记忆（`66` 段 = 一期 `41` + 二期 `21` + 跨期变化 `4`）**：按类型分色（玫红=跨期变化、橙=人-物交互、紫=人物活动、蓝=动态物体），支持地图与卡片双向联动、并排双图放大对比及审核意见直存服务器 [human-review.json](../../../../archive-backup/new-system/261202-gaijin/verification/human-review.json)。

---

## 五、与您个人总结的核对差异（最新状态修正）

您的总结整体非常准确，以下 **3 处细节** 按最新跑完的线上版本更新如下：
1. **最新事件总数已更新为 `66` 段**：`66 = 第一期 41（含 2 段 25 m 车辆动态行驶 + 30 段人-物交互 + 9 段人物活动）+ 第二期人物/交互 21 + 跨期变化 4`（在 `3` 条换车基础上新增了经过 VLM 类别复核与去重后的 `1` 条 `08-27 f=3600` 蓝白大巴新增事件）。
2. **最新网页已取消「待补证 / 重跑结果」双源切换**：上一轮您指出待补证卡片与多源展示过于杂乱后，我们已修复可见性窗口与 `trash_can` 误检源并重跑清理，当前线上页面统一展示 **`66` 段全部 `observed` 实证事件**（`待补证 = 0`）。
3. **文档路径已整理**：`CHANGELOG_AND_ANALYSIS.md`、`CROSS_SESSION_REVIEW_20261207.md`、`NEXT_STEPS.md` 已统一归档至 `new-system/261202-gaijin/docs/` 目录。

---

## 六、技术细节问答记录（2026-12-08）

### 1. 基于 DAAAM 原生方法图的改造流程图
- 新增精简版流程图源文件：[park_4d_memory_pipeline_daaam_diff.drawio](park_4d_memory_pipeline_daaam_diff.drawio)（严格对照 DAAAM 论文 Figure 2 的拓扑结构绘制，标注第 1 期哪些模块为原生保留、哪些为内部改进、哪些为外围新增）。
- 流程说明：目前系统**仅处理了两期数据**（`08-13` 第一期 + `08-27` 第二期），并不存在第三期；流程图中最后一行是**两期汇总后的统一 4D 网页打包与交互审核阶段**。

### 2. 为什么当前地图物体层看不到“以组为单位的路锥”？
- **跨期核查（`Track B`）已按组计算，但因无变化未在事件层体现**：在 [build_cross_session_changes.py](../../../../archive-backup/new-system/261202-gaijin/build_cross_session_changes.py#L500-L529) 中，`traffic_cone`、`temporary_sign`、`barrier` 已按 **2D 距离 `≤ 10 m`** 聚为 **10 个密集物体组**做两期对比；但由于这 10 组在 `08-13` 与 `08-27` 之间经 VLM 复核均无显著增减（`group_changes = 0`），因此未生成 `is_group: true` 的跨期变化事件卡片。
- **物体记忆层（`185` 实体）目前仍按单实体展示**：在 [build_web_viewer_gdino_sam2.py](../../../../archive-backup/new-system/261202-gaijin/build_web_viewer_gdino_sam2.py) 中，物体列表直接读取 185 个 SQLite Live 实体（如 `#11 路锥`、`#149 路锥`），卡片上的 `已合并 N 个节点` 为 Hydra 在线建图与后置固定设施/路锥去重时**同一物体多帧节点的合并数**（`merged_native_count`），尚未将空间邻近的不同路锥聚合成“路锥组”节点展示。

### 3. Hydra 在线建图去重合并 vs 跨期变化判断：技术是否一致？
两套技术**不一致**，分别服务于“单期建图去重”和“跨期变化判定”：

| 对比维度 | 第一期 Hydra 在线多帧去重合并 | 第二期跨期物体变化判断 |
|---|---|---|
| **目标** | 单期连续巡检（48.7 min）内，将同一静止物体的多视角重复 3D 片段合并为 1 个节点 | 相隔 14 天（`08-13` vs `08-27`）且不重跑 3D 建图，判断同位置物体是否更换、开走或新增 |
| **核心代码/配置** | [hydra.yaml](../../../../archive-backup/new-system/261202-gaijin/phase1-gdino-sam2-v2-9940/hydra.yaml#L89-L105)、[online-merge-audit.json](../../../../archive-backup/new-system/261202-gaijin/phase1-gdino-sam2-v2-9940/map/online-merge-audit.json) | [build_cross_session_changes.py](../../../../archive-backup/new-system/261202-gaijin/build_cross_session_changes.py#L332-L458)、[change_visibility.py](../../../../archive-backup/new-system/261202-gaijin/change_visibility.py) |
| **判断方法** | 1. **几何空间提议**：`UpdateObjectsFunctor` 使用 `KhronosNearestNode`（`num_merges_to_consider: 12`）寻找 3D 近邻候选；<br>2. **语义特征门控**：`FileMetaDataSyncFunctor` 在线注入 `OpenCLIP ViT-L-14`（图像）+ `Sentence-T5-XL`（文本）特征（`feature_type: BOTH`），计算**余弦相似度 `≥ 0.5`** 即执行合并 | 1. **真实重检 + 3D 同位匹配**：两期同视角帧跑 `GroundingDINO` 并反投影做 3D 距离匹配（可移 `≤ 2.2 m` / 不可移 `≤ 3.2 m`）；<br>2. **深度防遮挡**：检查深度窗口排除前景遮挡导致的假消失；<br>3. **多视角复查**：无遮挡帧二次重检；<br>4. **VLM 像素级对比**：`Qwen2.5-VL-7B` 核对同地、颜色/车型及空位（仅 `high` 置信度确认） |
| **不统一的原因** | 同天相邻视角的 CLIP/T5 向量稳定，适合高速在线去重 | 跨期存在光照、轨迹配准残差（`0.81 m`）与遮挡，且**“同车位黑车换白车”的 CLIP 向量相似度仍很高**，仅靠向量相似度会把换车误判为同一辆车，必须用 3D 重检 + 防遮挡 + VLM 视觉对比 |

### 4. `GDINO` 与 `MAPPING_VOCABULARY` 词表是什么？和 `Fast-SAM` 接口一致吗？
- **`GDINO`**：即 **`GroundingDINO-tiny`**，开放词汇目标检测模型。输入图片与 32 词园区词表 `MAPPING_VOCABULARY`（定义于 [object_quality.py](../../../../archive-backup/new-system/261202-gaijin/object_quality.py#L69-L76)：含 `person/rider` 人员剥离词，以及 `bench/fire cabinet/electrical junction box/drain grate/traffic cone/car/bus/handcart` 等设施与车辆），输出带类别和置信度的矩形框。
- **与原 `Fast-SAM` 的接口对比**：对 DAAAM 主干 `orchestrator.py` 的对外接口**完全一致**（输入单帧 RGB `frame`，输出 `(dets, masks)` 二元组，其中 `dets` 为 `(N, 6)` 数组 `[x1, y1, x2, y2, conf, cls]`，`masks` 为 `dtype=bool` 掩码列表）；区别在于内部先剥离 `person` 写入 `humans-detected.jsonl`，且输出的均为词表内的完整物体。

### 5. `BoT-SORT` 固定 `cls=0` 做类无关跟踪会不会分不清物体？
- **不会**。`BoT-SORT` 本来就是 DAAAM 自带的多目标跟踪器（原版 `Fast-SAM` 无类别，传入 `cls` 也全为 `0`）。
- `BoT-SORT` 区分“是不是同一个物体”靠的是**连续帧中框的位置重叠度（IoU）、运动轨迹预测与外观特征**，不同位置的物体会拿到各自唯一的 `track_id`；物体最终的语义类别由后续慢线程 `DAM-3B` 与后置 `Qwen2.5-VL` 确定。
- 在 [pipeline_gdino_sam2.py](../../../../archive-backup/new-system/261202-gaijin/pipeline_gdino_sam2.py#L73-L78) 中把 `cls` 统一设为 `0.0`，只是防止 `GroundingDINO` 相邻帧标签偶尔抖动（如 `car` ↔ `truck`）导致 `BoT-SORT` 把同一物体的轨迹拆断。

### 6. `≤ 8.5 m` 深度预门控是怎么计算的？`0.25` 和 `16` 是什么单位？
- 实现在 [object_quality.py](../../../../archive-backup/new-system/261202-gaijin/object_quality.py#L422-L426)：取检测框 `[x0:x1, y0:y1]` 内的深度图区域，先剔除 `NaN/Inf` 与 **`≤ 0.25 m`**（单位：**米**，代表深度盲区/零值/贴脸噪点）的无效像素；再检查剩余有效像素数量是否 **`≥ 16`**（单位：**像素个数**，凑不够说明落在深度空洞或反光面上，直接跳过）；最后取有效深度的 **35% 分位数**（避开矩形框边角露出的远景背景，锁定前景物体表面距离），若 `> 8.5 m` 则丢弃，不送入 `SAM2` 与 3D 建图。

### 7. 单次批量 `SAM2` 的“图像特征”与“像素掩码”有什么用？和逐框调用结果有区别吗？
- **原理与提速原因**：`SAM2` 分“重活（图像编码器，占 ~90% 耗时，通读整张 `1280×720` 图生成边缘与纹理特征草稿）”和“轻活（掩码解码器，按框坐标去特征草稿里查表抠出轮廓）”两步。单次批量调用 `_segment(image, boxes)` 对整张图**只算 1 遍图像特征**，所有框共用同一份特征同时抠图，省去重复计算；**数学结果与逐框调用几乎完全一致**。
- **像素掩码（`True/False` 二值图）的作用**：① 让 `Khronos/Hydra` 只把物体本身像素反投影进 3D，不带入矩形框四角的地面/天空/墙面；② 用人物掩码挖掉遮挡行人像素（`bounded &= ~human_union`）；③ 供 `DAM-3B` 定位要描述的具体目标。
- **关于 `dtype=bool` 修复**：这属于纯工程兼容性 bug 修复（满足 `combined_mask[mask] = track_id` 的 NumPy 布尔索引要求，避免报错或掩码错乱），并非算法层面改进。

### 8. 2026-12-08 线上人工复核与系统级根因改造记录
- **根因改造 1 — 前端框包含抑制 + 后置固定设施空间去重（`208 → 199`）**：
  - 在 [object_quality.py](../../../../archive-backup/new-system/261202-gaijin/object_quality.py) 新增 `suppress_contained_label_boxes`：当 `sign/warning sign` 小框被 `fire_cabinet/electrical_box/car/bus` 等容器大框包含（`IoA ≥ 0.75`）时直接抑制，从源头杜绝箱体+贴纸拆成双节点；
  - 在 [baseline.py](../../../../archive-backup/new-system/261202-gaijin/baseline.py) 新增 VLM 复核后的 `deduplicate_fixed_facility_groups`（`fire_cabinet`/`electrical_box`/`bench`/`fire_hydrant` 距离 `≤ 1.5 m` 自动合并）；回扫全库后又自动合并了 **7 个隐藏重复灭火器箱节点**（13 个收敛为 6 个独立物理消防柜）；
  - 单测已补齐至 `28/28` 通过（[test_baseline.py](../../../../archive-backup/new-system/261202-gaijin/test_baseline.py)）。
- **根因改造 2 — 非常规标牌开放 VLM 复核**：
  - 在 [object_quality.py](../../../../archive-backup/new-system/261202-gaijin/object_quality.py) 的 `BilingualVLMReviewer` 中，将含红底 2×2 贴纸特征的 `sign` 送消防柜二选一复核（`NO` 分支保留 `sign` 不误改 `electrical_box`），将含 `tripod`/`circular frame`/`fan`/`solar` 等非常规特征的 `sign` 路由至开放词汇 VLM 复核（新增 `solar_fan` 类别）。
- **根因改造 3 — 上下游统一事件口径 + 新增 25 m 车辆动态轨迹模块（`64 → 66` 事件）**：
  - 上游 [baseline.py](../../../../archive-backup/new-system/261202-gaijin/baseline.py) 与下游 [build_rich_events.py](../../../../archive-backup/new-system/261202-gaijin/build_rich_events.py) 统一按驱动主体分流：`cart`/`bicycle` 人工推动归入 `human_object_interaction`（手推车移动 #5 已归入此类），`dynamic_object_motion` 专指自主行驶车辆；
  - 新增 [build_vehicle_motion_events.py](../../../../archive-backup/new-system/261202-gaijin/build_vehicle_motion_events.py)（对车辆放宽深度至 `25 m`、1 Hz 扫描两期视频、加 `person` 干扰项防误检与 HSV 颜色直方图防跳车），实测从 `08-13` 中挖出 **2 段真实车辆行驶事件**（红色工程三轮翻斗车行驶 `32.03 m` + 灰绿色新能源 SUV 超车驶离 `7.54 m`），已接入网页（`🚌 动态物体运动 (2)`）。
- **根因改造 4 — 路锥去重 + VLM 防幻觉复核 + `GDINOBoxRefiner` 精确定框（`199 → 185` 物体）**：
  - **路锥空间去重**：在 [baseline.py](../../../../archive-backup/new-system/261202-gaijin/baseline.py) 将 `traffic_cone` 纳入 `deduplicate_fixed_facility_groups`（半径 `1.0 m`），合并两圈巡检重复建出的同位路锥（`33 → 25`）；
  - **VLM 复核扩充与防复读**：在 [object_quality.py](../../../../archive-backup/new-system/261202-gaijin/object_quality.py) 中将 `drain_grate` 改为三选一 VLM 复核（区分真实金属井盖/格栅、地面油漆标线/圆圈符号、阴影/模糊路面，误检 `38 → 27`）；将 `unclassified`、`bicycle`、`cart` 纳入复核并新增 `shelf`/`background_noise`（`unclassified` 由 `21 → 4`，`lamp_post` `11`、`pillar` `11`），同时精简提示词消除 7B 模型复读“分类垃圾箱”的幻觉；
  - **网页端精确定框**：在 [build_web_viewer_gdino_sam2.py](../../../../archive-backup/new-system/261202-gaijin/build_web_viewer_gdino_sam2.py) 新增 `GDINOBoxRefiner`，对缺失真实框或框体过小（`< 32 px`）的节点在候选帧上用 `GroundingDINO-tiny` 对齐紧致检测框（限制 `drain_grate ≤ 12%`、其余 `≤ 35%`、最小边 `24~28 px`），共升级 **`89` 个 `gdino_refined_crop`**。
  - **多期演进规划**：已整理至 [NEXT_PHASE_ARCHITECTURE_AND_PLAN_20261208.md](NEXT_PHASE_ARCHITECTURE_AND_PLAN_20261208.md)。

---

## 七、第 2 期全量同构建图试跑与两期合并分析（2026-12-08）

为验证 [NEXT_PHASE_ARCHITECTURE_AND_PLAN_20261208.md](NEXT_PHASE_ARCHITECTURE_AND_PLAN_20261208.md) 中的“每期同构提取 + 跨期关联”路线，已使用与第 1 期完全相同的管线对第 2 期（`20260827_151638`，`5,989` 帧）完成独立全量 3D 建图与 SQLite 账本入库：

### 1. 第 2 期独立建图与入库实测
- **运动掩码补全**：使用 [prepare_fullres_motion.py](../../../../archive-backup/new-system/261130/scripts/prepare_fullres_motion.py)（16 进程并行，耗时 `233.9 s`）为第 2 期 `5,989` 帧生成 `1280×720` 光流运动掩码至 [phase2-motion-evidence](../../../../archive-backup/new-system/261202-gaijin/phase2-motion-evidence)（其中 `1,971` 帧含有效运动像素）。
- **全量 3D 建图与语义提取**（[phase2-gdino-sam2-5989](../../../../archive-backup/new-system/261202-gaijin/phase2-gdino-sam2-5989)）：
  - 调用 [run_phase1_gdino_sam2.py](../../../../archive-backup/new-system/261202-gaijin/run_phase1_gdino_sam2.py)（显式设置 `GDINO_DEPTH_DIR` 指向第 2 期 `depth/` 目录、独立 `--motion-evidence-dir`、GPU 4 跑 `GroundingDINO-tiny + SAM2.1-B + BoT-SORT`、GPU 5, 7 跑 `DAM-3B + CLIP/T5`），全部 `5,989` 帧完成 Hydra 融合与语义队列排空；
  - 经 [postprocess_261130.py](../../../../archive-backup/new-system/261130/scripts/postprocess_261130.py)（耗时 `6.68 s`）后处理，产出 **`302`** 个带完整英文描述及双模态特征（`OpenCLIP ViT-L-14` + `Sentence-T5-XL`，`302/302` 全覆盖）的语义 ID，合并后包含 `96` 个前景 DSG 物体节点与 `322` 个背景物体（注：`pipeline_261130.py` 末尾写统计报告时因第 2 期数据集 `manifest.json` 缺少 `width` 字段报错退出，但 `dsg.json` 与全部建图结果已完整落盘）。
- **SQLite 账本与 VLM 复核**（[memory.sqlite3](../../../../archive-backup/new-system/261202-gaijin/verification/phase2-gdino-sam2/memory.sqlite3)、[manifest.json](../../../../archive-backup/new-system/261202-gaijin/verification/phase2-gdino-sam2/manifest.json)）：
  - 运行 `run.py baseline`（`--include-background-objects`、`--evidence-root /home/jialianzheng`、本地 `Qwen2.5-VL-7B` 端点 `http://127.0.0.1:8799/v1/chat/completions`），耗时 `62 s`；
  - 最终入库 **`155`** 个 Live 静态物体（**`73`** 不可移动 `immovable` + **`82`** 可移动 `movable`，关联 **`315`** 条 `source` 证据，`155/155` 全覆盖双模态特征）；
  - **20 类细分数量**：`sign` 36、`drain_grate` 26、`traffic_cone` 18、`car` 15、`pillar` 10、`temporary_sign` 8、`fire_cabinet` 6、`trash_can` 5、`lamp_post` 4、`tree` 4、`building` 4、`bench` 3、`unclassified` 3、`electrical_box` 3、`barrier` 3、`railing` 2、`door` 2、`shelf` 1、`furniture` 1、**`bus` 1**（此前轻量扫描发现的新增大巴 `entity:20260827_151638:dsg:7998392938210001266` 已被第 2 期独立完整建出，包含 3D 坐标、描述与双模态特征）。

### 2. 第 2 期 → 第 1 期 `SE(3)` 对齐对比与合并难点
使用 [align-0827-to-0813.json](../../../../archive-backup/new-system/261202-gaijin/verification/phase1-gdino-sam2/align-0827-to-0813.json) 中的 `T_target_from_source`（中位残差 `0.81 m`）将第 2 期 `155` 个物体变换到第 1 期坐标系后，以 `XY ≤ 2.5 m` 做最近邻统计：
- **`2.5 m` 内有第 1 期近邻**：`128 / 155`（匹配到第 1 期 `92 / 185` 个物体），其中 **`76` 个同类**（如消防柜 `dxy=0.49 m, img_sim=0.963`、长椅 `dxy=0.80 m, img_sim=0.916`、同一辆车 `dxy=0.94 m, img_sim=0.936`）、**`52` 个异类**（如路边标牌/消防柜旁 `1–2 m` 有井盖或路锥）；
- **`2.5 m` 内无第 1 期近邻**：`27 / 155`（含 `car` 7、`sign` 5、`lamp_post` 2、`tree` 2、`traffic_cone` 2、`barrier` 2、`drain_grate` 2、`pillar` 2、`unclassified` 1、`bus` 1、`door` 1）。

由此验证出两期合并必须遵循的 **3 条硬约束**：
1. **必须类别门控，不能无类别最近邻硬合并**：`52` 个异类近邻的 OpenCLIP 图像相似度依然高达 `0.78–0.85`，若不限制 `class_name` 兼容，会把标牌/消防柜误合并到旁边的井盖或路锥上；
2. **匹配半径需放宽至 `3.5 m`**：局部配准残差与单帧深度波动会使同一物体的 2D 距离落在 `2.5–3.5 m`（例如第 2 期车辆 `5692549928996307053` 与第 1 期同一辆车 `5692549928996307062` 图像/文本相似度为 `0.957 / 0.948`，但 `dxy = 2.52 m`）；
3. **未覆盖物体必须保留**：第 2 期巡检里程 `431.4 m`（~1.1 圈）短于第 1 期 `823.6 m`（~2.2 圈），第 1 期未被第 2 期覆盖的约 `93` 个物体属于未复访（`unvisited`），须保持 `live`。

### 3. 拟定的两期合并流程（`reconcile_sessions.py` 设计）
以第 1 期 3D 网格为空间底图与基准账本，按 4 步将第 2 期 `155` 个同构实体并入全局 SQLite 账本：
1. **类别门控二分图匹配（`XY ≤ 3.5 m`）**：将第 2 期坐标经 `T_target_from_source` 投影至第 1 期坐标系，仅在兼容类别内做一对一最小代价匹配（坐标距离 + 特征不相似度）；
2. **按可移动性分流判定**：
   - `immovable` 同类匹配：直接延续第 1 期 `subject`，追加第 2 期 `valid_interval` 与 `source` 证据；
   - `movable`（车辆 / 路锥 / 临时标牌 / 围挡 / 推车等）匹配：调用 `Qwen2.5-VL-7B` 对比原图裁剪框，确认同车/同款则延续原实体，确认同位换新则将原实体标记 `replaced` 并将第 2 期完整实体作为新实体入库、生成跨期变化事件；
3. **第 2 期未匹配物体（`XY > 3.5 m`）**：用 [change_visibility.py](../../../../archive-backup/new-system/261202-gaijin/change_visibility.py) 反查第 1 期同视角帧，若第 1 期可见为空位（如 `bus: 1`）则标为 `appeared` 新增入库并生成事件；若第 1 期未拍到或受遮挡则作为盲区补全实体入库（标注 `first_seen_session="20260827_151638"`），不误报新增事件；
4. **第 1 期未匹配物体**：检查第 2 期轨迹是否经过且无遮挡，未复访则保留 `live`，确认已撤离/开走则标记 `departed`。
