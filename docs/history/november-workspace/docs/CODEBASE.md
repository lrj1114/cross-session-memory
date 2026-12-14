# 当前代码用途与使用证据

更新：2026-11-19（北京时间）。本次检查现有代码、页面和辅助文件共498项，未删除业务代码。静态引用、入口可达、进程正在运行是不同证据，不能互相替代。没有找到引用也不能直接判定可删：手工调用、动态导入、构建自动发现和外部脚本可能不在本轮扫描中。

## 哪些代码确定在使用

| 证据类别 | 文件数 | 含义 |
|---|---:|---|
| 包声明 | 1 | 保留对应引用和用途，详见逐文件清单。 |
| 已知入口静态可达 | 89 | 从声明或运行入口沿导入、文件名引用可达；未做全分支覆盖。 |
| 观察到运行入口 | 5 | 检查时进程命令包含相应入口；不代表每个分支都执行。 |
| 只有文档引用 | 21 | 保留对应引用和用途，详见逐文件清单。 |
| 其他代码静态引用 | 110 | 保留对应引用和用途，详见逐文件清单。 |
| 未找到直接引用 | 15 | 需逐项核对，保留，不自动删除。 |
| 只有测试引用 | 6 | 保留对应引用和用途，详见逐文件清单。 |
| 只有历史索引引用 | 152 | 历史索引提及文件；不是当前运行证据。 |
| 验证代码 | 99 | 用于单元、浏览器或工具验证，不是生产处理模块。 |

逐文件结果：[CSV清单](../../../../archive-backup/artifacts/workspace-audit/code-usage.csv)、[详细JSON](../../../../archive-backup/artifacts/workspace-audit/code-usage.json)。扫描不将608GB运行目录中的第三方依赖、构建树和模型当作自有代码逐文件评判。

## 为什么分在几个目录

| 目录 | 角色 | 整理决定 |
|---|---|---|
| `src/park_memory/` | 60个Python模块、12个页面、2个JS | 保留当前系统结构，按下文功能理解。 |
| `scripts/` | 34个操作、发布和验证工具 | 保留；手工工具不凭静态未引用就删除。 |
| `integrations/` | 2个接入脚本、2个来源/清理索引 | 保留外部接入与来源记录。 |
| `tests/` | 88个测试与验证文件 | 保留，验证行为与展示。 |
| `daaam-tools/` | 根目录285项，另有11项测试等辅助内容 | 已改为本项目内实体目录；当前工具与历史实验均标注，不全当作活跃代码。 |
| `daaam-runtime/` | 模型、环境、数据、发布页面和运行成果 | 已改为实体目录；不合并成新的算法源文件。 |
| `new-system/` | 新的自有代码入口 | 包含第一期三维DAAAM复现入口/配置、原始包检查与RGB-D适配工具、结果预览。逐文件用途见其README；复用已有位姿，不宣称原始全帧建图已完成。 |

源码、测试、启动脚本和环境承担不同职责。整合为同一项目便于管理，不意味着把它们混进同一个Python文件。

## 基础入口与存储

| 文件 | 用途 |
|---|---|
| [`__init__.py`](../../../../archive-backup/src/park_memory/__init__.py) | 声明Python软件包。 |
| [`cli.py`](../../../../archive-backup/src/park_memory/cli.py) | 命令行入口，分发导入、发布、变化记忆、在线服务和查询。 |
| [`adapters.py`](../../../../archive-backup/src/park_memory/adapters.py) | 将DAAAM/LT-Mem已有成果转换为统一观测结构。 |
| [`pipeline.py`](../../../../archive-backup/src/park_memory/pipeline.py) | 编排基础离线导入，生成实体、观测、关联候选和事件。 |
| [`core.py`](../../../../archive-backup/src/park_memory/core.py) | ID、分类、变化门槛、时间查询和记忆排序的通用规则。 |
| [`store.py`](../../../../archive-backup/src/park_memory/store.py) | 基础SQLite实体、观测、事件和复核存储。 |
| [`registry.py`](../../../../archive-backup/src/park_memory/registry.py) | 解析和切换活动历史数据库。 |
| [`query.py`](../../../../archive-backup/src/park_memory/query.py) | 查询实体历史及追加复核结果。 |
| [`association.py`](../../../../archive-backup/src/park_memory/association.py) | 提出同一期可能重复的对象记录，供复核。 |
| [`registration.py`](../../../../archive-backup/src/park_memory/registration.py) | 检查已有局部约束是否足以支持地图对齐；不是26期联合优化器。 |
| [`events.py`](../../../../archive-backup/src/park_memory/events.py) | 组织观测片段、重复观测及安全复核候选。 |

## 历史、变化与分层记忆

| 文件 | 用途 |
|---|---|
| [`provenance_repair.py`](../../../../archive-backup/src/park_memory/provenance_repair.py) | 恢复历史观测帧、时间和来源依据。 |
| [`shared_coordinates.py`](../../../../archive-backup/src/park_memory/shared_coordinates.py) | 按版本和逐观测位姿将对象迁移到共同坐标，评估局部分歧。 |
| [`cross_session.py`](../../../../archive-backup/src/park_memory/cross_session.py) | 共同坐标审查及跨期对象检索候选。 |
| [`change_memory.py`](../../../../archive-backup/src/park_memory/change_memory.py) | 比较状态并生成有证据门槛的差异、变化候选。 |
| [`evolution.py`](../../../../archive-backup/src/park_memory/evolution.py) | 编排来源、坐标、候选、状态和事件，构建历史快照及工作台数据。 |
| [`layers.py`](../../../../archive-backup/src/park_memory/layers.py) | 保存并查询L0–L3追加式记忆账本。 |
| [`layer_import.py`](../../../../archive-backup/src/park_memory/layer_import.py) | 将离线档案导入分层记忆。 |
| [`ltmem.py`](../../../../archive-backup/src/park_memory/ltmem.py) | 适配外部LT-Mem原生状态的导出和恢复。 |
| [`cumulative_update.py`](../../../../archive-backup/src/park_memory/cumulative_update.py) | 以前25期已有底库接入第26期保存输入，独立验证记忆增量。 |

## 总地图与对象整理

| 文件 | 用途 |
|---|---|
| [`unified_map.py`](../../../../archive-backup/src/park_memory/unified_map.py) | 组织共同网格、区域、对象和历史，导出总地图。 |
| [`safety_view.py`](../../../../archive-backup/src/park_memory/safety_view.py) | 构建经过规则和证据筛选的安全对象视图。 |
| [`static_entity_quality.py`](../../../../archive-backup/src/park_memory/static_entity_quality.py) | 图片质量预筛、模型建议和最终审查决定。 |
| [`static_campus_catalog.py`](../../../../archive-backup/src/park_memory/static_campus_catalog.py) | 构建有效设施目录、清晰代表图和排除账本。 |
| [`static_entity_merge.py`](../../../../archive-backup/src/park_memory/static_entity_merge.py) | 按位置、类别、外观和冲突约束生成静态对象合并索引。 |
| [`entity_groups.py`](../../../../archive-backup/src/park_memory/entity_groups.py) | 建立同帧证据支持的器材组及成员索引。 |
| [`static_equipment_counts.py`](../../../../archive-backup/src/park_memory/static_equipment_counts.py) | 整理器材组的画面数量依据。 |
| [`trajectory.py`](../../../../archive-backup/src/park_memory/trajectory.py) | 生成可追溯的轨迹诊断。 |
| [`trajectory_refinement.py`](../../../../archive-backup/src/park_memory/trajectory_refinement.py) | 使用实测运动和RGB-D几何进行离线轨迹优化。 |

## 原始帧处理和在线记忆

| 文件 | 用途 |
|---|---|
| [`raw_stream.py`](../../../../archive-backup/src/park_memory/raw_stream.py) | 编排当前RGB-D定位、感知、语义、写库及运行状态。 |
| [`online_localization.py`](../../../../archive-backup/src/park_memory/online_localization.py) | RGB-D运动估计、历史地标检索、匹配和跨期定位。 |
| [`online_droid_odometry.py`](../../../../archive-backup/src/park_memory/online_droid_odometry.py) | 仅消费当前与过去图像的DROID前端适配。 |
| [`realtime_perception.py`](../../../../archive-backup/src/park_memory/realtime_perception.py) | 当前图像分割、跟踪及既有定向检测配置。 |
| [`perception_worker.py`](../../../../archive-backup/src/park_memory/perception_worker.py) | 独立进程感知，并核对帧号和时间。 |
| [`native_semantics.py`](../../../../archive-backup/src/park_memory/native_semantics.py) | DAAAM原生选帧及DAM异步描述。 |
| [`raw_semantics.py`](../../../../archive-backup/src/park_memory/raw_semantics.py) | 将晚返回的描述绑定至原观测、图像和时间。 |
| [`live_bridge.py`](../../../../archive-backup/src/park_memory/live_bridge.py) | 将当前DAAAM结果转换成持久记忆输入和表面采样。 |
| [`online.py`](../../../../archive-backup/src/park_memory/online.py) | 逐帧关联和事务保存实体、观测、状态、事件及表面格子。 |
| [`online_server.py`](../../../../archive-backup/src/park_memory/online_server.py) | 提供页面、API、任务控制和历史查询。 |
| [`online_proxy.py`](../../../../realtime/web/online_proxy.py) | 将主服务中的/online请求转发到在线服务。 |

## 回看与地图显示上下文

| 文件 | 用途 |
|---|---|
| [`online_replay.py`](../../../../archive-backup/src/park_memory/online_replay.py) | 从保存的DAAAM端点准备按时间推进的历史输入。 |
| [`saved_replay.py`](../../../../archive-backup/src/park_memory/saved_replay.py) | 保存展示时间线，读取时不重新运行处理。 |
| [`raw_comparison.py`](../../../../archive-backup/src/park_memory/raw_comparison.py) | 按源帧回看已完成的处理分支。 |
| [`episode_history.py`](../../../../archive-backup/src/park_memory/episode_history.py) | 逐期读取归档、观测、事件和RGB-D覆盖。 |
| [`online_overlay.py`](../../../../archive-backup/src/park_memory/online_overlay.py) | 为对应帧提供框、观测点等叠加证据。 |
| [`raw_map_context.py`](../../../../archive-backup/src/park_memory/raw_map_context.py) | 原始模式的第一期地图预览和视野。 |
| [`replay_map_context.py`](../../../../archive-backup/src/park_memory/replay_map_context.py) | 发布园区网格的俯视背景和相机上下文。 |
| [`replay_odometry.py`](../../../../archive-backup/src/park_memory/replay_odometry.py) | 按同轮历史里程计辅助显示运动，不改写原定位。 |
| [`replay_changes.py`](../../../../archive-backup/src/park_memory/replay_changes.py) | 为回看整理变化线索和展示信息。 |

## 证据与文字展示

| 文件 | 用途 |
|---|---|
| [`entity_history.py`](../../../../archive-backup/src/park_memory/entity_history.py) | 把当前回看对象连接到历史实体、事件和原图。 |
| [`entity_labels.py`](../../../../archive-backup/src/park_memory/entity_labels.py) | 基于已有描述生成显示名称和分类。 |
| [`inspection_focus.py`](../../../../archive-backup/src/park_memory/inspection_focus.py) | 选择巡检重点对象和需记录的已有线索。 |
| [`evidence_quality.py`](../../../../archive-backup/src/park_memory/evidence_quality.py) | 检查目标裁剪的可用性，不确认语义正确。 |
| [`evidence_thumbnail.py`](../../../../archive-backup/src/park_memory/evidence_thumbnail.py) | 生成证据缩略图。 |
| [`description_translations.py`](../../../../archive-backup/src/park_memory/description_translations.py) | 异步翻译已有描述并缓存中文显示。 |
| [`memory_presentation.py`](../../../../archive-backup/src/park_memory/memory_presentation.py) | 形成可读的观测时间段和事件摘要。 |
| [`memory_storage.py`](../../../../archive-backup/src/park_memory/memory_storage.py) | 只读检查真实配置库中的底层记录。 |
| [`result_catalog.py`](../../../../archive-backup/src/park_memory/result_catalog.py) | 汇总独立版本成果，供统一工作台显示。 |
| [`pipeline_content.py`](../../../../archive-backup/src/park_memory/pipeline_content.py) | 当前流程、完成状态和边界的结构化说明。 |
| [`publish.py`](../../../../archive-backup/src/park_memory/publish.py) | 从档案导出静态图集和证据文件。 |

## 页面与共享交互

| 文件 | 用途 |
|---|---|
| [`comparison.html`](../../../../archive-backup/src/park_memory/comparison.html) | 当前巡检与历史成果统一工作台。 |
| [`portal.html`](../../../../archive-backup/src/park_memory/portal.html) | 项目成果导航入口。 |
| [`realtime.html`](../../../../archive-backup/src/park_memory/realtime.html) | 原始RGB-D处理控制和展示。 |
| [`online.html`](../../../../archive-backup/src/park_memory/online.html) | 已保存历史结果回看。 |
| [`unified_map.html`](../../../../archive-backup/src/park_memory/unified_map.html) | 26期总地图、对象合并和录制历史。 |
| [`episode-history.html`](../../../../archive-backup/src/park_memory/episode-history.html) | 逐期建图覆盖、观测和事件。 |
| [`cumulative-update.html`](../../../../archive-backup/src/park_memory/cumulative-update.html) | 前25期底库接第26期的更新实验结果。 |
| [`evolution.html`](../../../../archive-backup/src/park_memory/evolution.html) | 跨期候选、状态差异与变化时间线。 |
| [`atlas.html`](../../../../archive-backup/src/park_memory/atlas.html) | 基础实体与事件档案图集。 |
| [`safety_view.html`](../../../../archive-backup/src/park_memory/safety_view.html) | 安全对象及地图、照片、历史。 |
| [`current-pipeline.html`](../../../../archive-backup/src/park_memory/current-pipeline.html) | 逐期处理流程及完成状态。 |
| [`memory-mechanism.html`](../../../../archive-backup/src/park_memory/memory-mechanism.html) | 记忆存储、更新和训练情况说明。 |
| [`entity-memory.js`](../../../../archive-backup/src/park_memory/entity-memory.js) | 多个页面共用的实体、历史和证据查看组件。 |
| [`results-workspace.js`](../../../../archive-backup/src/park_memory/results-workspace.js) | 统一工作台的成果切换和范围说明。 |

## 暂未找到直接引用的项目

这些文件只是本轮静态扫描没有找到直接引用，不是删除清单。`render_map26_detailed_flow.py`等已在本会话手工使用；`CMakeLists.txt`可由构建系统按约定发现。

- `scripts/benchmark_online_mission.py`
- `scripts/benchmark_safety_perception.py`
- `scripts/export_repaired_geometry.py`
- `scripts/prepare_comparison_video.py`
- `scripts/publish_common_geometry.py`
- `scripts/publish_registration_status.py`
- `scripts/publish_trajectory_review.py`
- `scripts/recover_dense_motion_segment.py`
- `scripts/registration_evidence_preview.py`
- `scripts/render_map26_detailed_flow.py`
- `scripts/smoke_native_dam.py`
- `scripts/summarize_raw_run.py`
- `scripts/validate_live_localization.py`
- `scripts/validate_raw_semantic_evidence.py`
- `daaam-tools/native_scene_tools/CMakeLists.txt`

## 本轮验证

实体目录迁移前后，8766与8768根页面均返回HTTP 200；26期RGB-D入口、冻结清单和旧路径兼容已检查，后台原始录制下载保持运行。证据见 [迁移记录](../../../../archive-backup/artifacts/workspace-audit/physical-consolidation.json)。

既有单元测试运行357项，356项通过，1项失败：`test_online_mission.MissionMemoryTests.test_safety_skips_association_but_retains_complete_input`。保存的证据新增了 `evidence_quality`，原测试期待与输入字典完全相等。本次未改业务代码，也未修改断言掩盖此差异；这是后续需明确原始证据与派生质量信息契约的项目。见 [测试日志](../../../../archive-backup/artifacts/workspace-audit/unit-tests.log)。
