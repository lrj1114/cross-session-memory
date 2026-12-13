# 园区记忆：地图、实体与变化历史

[原始数据文档汇总](docs/raw-data/README.md) 收录 26 期原始录制清单、轨迹和点云初筛、传感器说明及预处理文档。

先看 **[当前进展与未完成项](docs/PROJECT_STATUS.md)**、[数据来源与完整录制](docs/DATA_GUIDE.md)、[代码用途与审计](docs/CODEBASE.md)。主要工具、运行资料、26期处理成果和批处理记录保存在项目内。完整源录制存放在NVMe，26期均已完成下载和校验。见 [逐期原始数据清单](docs/ORIGINAL_RECORDINGS.md)。

新的自有代码入口为 **[new-system/](new-system/README.md)**，已收录第一期三维DAAAM复现入口、原始包输入工具及可查看的结果；基于已有RGB-D/位姿的120帧三维与DAM重跑已通过，原始30Hz全帧建图尚未完成。旧系统继续保留作对照。目录与旧路径兼容关系见 [工作区说明](docs/WORKSPACE.md)。本轮既有单元测试357项中356项通过、1项证据字段断言失败，详见当前进展，不宣称全部通过。

本项目的数据按 [完整源录制](data/original-recordings)、[26期处理成果](data/processed-recordings) 和 [批处理记录](data/processing-records) 分组；既有导出画面位于 `data/processed-recordings/<期次>/rgbd/`。[daaam-tools/](daaam-tools)与[daaam-runtime/](daaam-runtime)现在是实体目录。以下日期段落保留各阶段历史状态，最新完成范围以本页顶部总览和对应运行报告为准。

2026-11-17：**[巡检与历史成果统一工作台](http://localhost:8766/online/comparison.html)** 为当前总入口，默认保留视频与地图联动。页内可查看本期巡检、成果总览、26期归档、总地图、跨期变化、L0–L3、共同几何、存储说明和实时接入；旧核验资料集中在“成果总览与资料”。不同数据库与坐标版本分别注明，统一展示不表示已完成实体库合并。

本轮进一步将图像质量作为有效实体的必要条件：模糊、残缺、阴影/路面碎片和无目标缩略图的检测从有效 JSON、SQLite 对象与来源表移除，排除理由单独记入 `exclusions`。起点玻璃门厅的门扇/门框按一个完整设施归档，其他真实建筑入口另有独立设施范围，不把全园区的门强塞成一扇。列表、悬停与详情固定使用清晰实体代表图；历史整帧单独查看。质量候选的显式图像审阅清单和原始证据保留，不能把 CLIP 相似度或图像纹理强度当成完整目标正确性的证明。

园区总地图现在另有可重建的静态对象合并层：相同类别/子类型、可靠共同位置、目标局部 CLIP 外观共同支持后才合并；同一期同时可见的不同轨迹、人车跨期身份、组与个体、明确颜色/文字冲突均不自动合并。合并簇内任意两个来源都要满足约束，默认半径2.5米、规则阈值0.82（不是身份正确的概率），可以切换0.72/0.90或原始记录。颜色与“X期”按全部历史的独立录制ID计数；默认隐藏人员和车辆。原始实体、照片和事件保留，派生结果写入`unified-safety-data.json`的`merge`及独立`unified-safety-merge.sqlite3`。这次静态合并不改变视频增量更新链路。

**[当前技术流程（可点击）](http://localhost:8766/online/comparison.html#results=pipeline)** 默认展示一条“第一期底档→后续一期处理与更新→供下一期使用”的主线，并标明完成状态。当前实测是第一期底档接第26期的独立验证分支；第2至26期依次读取累计库的链路尚未贯通。在线地图格子为轻量表面预览，26期共同网格来自历史离线融合。技术参数和辅助结果折叠查看；另有 [流程说明](docs/CURRENT_PIPELINE.md)、[SVG 原图](docs/CURRENT_PIPELINE.svg) 与 [PNG 图](docs/CURRENT_PIPELINE.png)。

[26期总地图构建说明](docs/MAP26_BUILD.md) 单独介绍历史总图如何建成：六步简图和详细总图均标明输入与产出，正文区分原始录制、上游单期位姿与DAAAM对象档案，解释抽帧的计算取舍，以及后台XYZ几何怎样投影为当前二维俯视地图；另详解配准、融合、对象迁移与合并、原图历史和核验，包含计算示例与三块A字牌的真实记录。提供 [PDF阅读版](docs/MAP26_BUILD.pdf) 与覆盖49个节点的 [详细总流程图](docs/MAP26_BUILD_DETAILED.pdf)。

2026-11-17：已实际执行 **[前25期底库 → 第26期更新测试](http://localhost:8766/online/comparison.html#results=cumulative)**。从已有25期 `artifacts/online/baseline.sqlite3` 建立独立更新库，复用第26期原生DAM保存输入，按观测及描述可用时间执行关联和写入。5,935帧全部处理；原巡检386条记录中，10条规则复用8个旧档、180条新增、195条待核验、1条未入档；新增99,030个表面采样格子。101条描述因源观测未入本次有效库而保留在原库，另1,407条写入实验库。原底库和DAM库的SHA-256均未变化。

本实验采用与底库一致的冻结离线坐标，其位姿原先由26期联合优化产生；它验证记忆增量，不评测无未来信息的在线定位。完整结果在 `artifacts/online/cumulative25-20261117/report.json`，更新库为同目录 `after.sqlite3`。可用 `PYTHONPATH=src ../.venvs/daaam/bin/python -m park_memory.cumulative_update --help` 查看复现入口；运行使用新输出目录。

## 在线改造：原始画面处理与历史回放

2026-11-17：巡检回看实体详情新增“底层存储数据”，按需读取真实 SQLite 行（实体、逐帧观测、描述修订、事件、地图格子），保留源库路径与字段说明。实体与事件的详细字段使用数据库中的 JSON 文本列；图片、PLY 网格和网页导出另存文件。总地图仍是历史安全对象子集，新版 DAM 独立运行库尚未合入；总图默认全部26期，数字聚合改为图内可点选列表。

新增裁剪质量门槛，阻止过暗且低细节、过小、细碎与无效框晋升实体，拒绝来源进入审计表；旧归档按同一规则筛选，原始证据保留。该门槛检查证据可用性，不保证语义类别正确。近距路锥与灭火器支持候选组索引 `entity-groups.sqlite3`（`entity_groups` / `group_members`）：保存组位置、同帧数量依据和可展开成员，不把重复轨迹数当实物数量。当前自动组基于整期最终描述事后分析，未确认跨期实物身份。

更新：2026-11-16，北京时间。当前主线是**第一期建立地图与实体档案，后续从新帧估计位置、复用实体 ID、追加状态与历史**。

打开 **[原始 RGB-D 在线处理](http://localhost:8766/online/realtime.html)**，点击“开始处理原始画面”。新模式实际运行当前 RGB-D 的因果 DROID 里程计、SuperPoint + LightGlue 跨期地标定位、FastSAM / BoT-SORT 跟踪、DAAAM 原生选帧和异步 DAM-3B 描述，再更新记忆；不读取当前期预先对齐的轨迹，不依赖雷达，也不增加全库 TSDF 融合。输入来自最后一期原始录制，当前尚未连接真实机器人摄像头。

默认展示本轮已出现的对象；红色只表示已记录的变化线索（待核实），不按消防类别标红。未命名轨迹先保存，DAM 描述返回后按源帧回写，不受八类检测提示词限制。点击地图点可返回该实体原图，历史照片带目标框或原观测点与时间；地图支持滚轮缩放、拖拽平移和双指操作。原始模式每次启动建立独立验证分支，保留旧结果。

**此前 Grounding DINO 配置的完整处理链路已处理全部 5,935 帧，实际 7.95 帧/秒，4,157 帧通过世界位置门槛（70.0%），最长约 51 秒未定位。** 这不是定位准确率；稳定跨期定位和原始约 10 帧/秒的全帧实时处理仍未达标。按源时间接入的首分钟处理了 514/600 帧、跳过积压的 86 帧，源帧到服务器结果发布 p95 为 766 ms。最新配置使用两个独立进程、两张 RTX 4090；215 项单元测试和完整结果 14 项浏览器检查通过。最终实测、效果截图与未完成项见 **[最新进度与六项问题处理](docs/REALTIME_PROGRESS.md)**、**[原始处理技术流程图](docs/REALTIME_PIPELINE.svg)**。

原生 DAM 已完整处理第 26 期 5,935 帧，零原始跳帧，1,508 条描述写回；启动另计 28 分 6 秒（3.52 帧/秒），语义输入队列另丢弃 4 帧，选中的描述任务均已完成。精度、人员去重与稳定实时定位仍未完成验收。打开 [DAM 巡检回看](http://localhost:8766/online/comparison.html)，可调地图方向、聚合附近记录。原地图定位4,309帧通过；另有1,551个缺失帧可利用同轮保存的局部里程计显示橙色推算机器人与虚线视野，不改写原定位或实体记忆。局部跟踪失败时暂停并注明最后位置的来源与年龄。

新增 [逐期建图与事件](http://localhost:8766/online/episode-history.html)：可选择全部 26 期，联动源帧、本期 RGB-D 累积覆盖、归档观测和事件证据；地图支持滚轮 / 双指缩放、拖动平移、跟随、完整地图与展开大图；另可查看本期记忆进入前期共同坐标记录的情况。第一期的几何覆盖由该期 RGB-D 和冻结原生位姿重建，不冒充原始 SLAM 中间快照；共同底图是最终 26 期融合参照，不是第 25 期增量地图。早期完整逐帧语义与写入墙钟未保存，只按明确标注的事后注释或整期归档可用时间查看。新版原生 DAM 完整日志仅第 26 期。当前没有训练 BetaMem 的记忆操作模型；[记忆机制说明](http://localhost:8766/online/memory-mechanism.html) 区分了写入规则、追加账本、展示隐藏与遗忘。

[历史结果回看](http://localhost:8766/online/)只读取后台已保存的时间线，支持任意前后拖动，同步查看视频、相机位置、实体与地图。点击本期实体定位对应视频时刻，跨期原图在独立窗口打开。后台首次生成带输入指纹的 SQLite 展示记录，后续播放、拖动和回到开头均不触发处理或改写记忆。它继续使用已有轨迹与 DAAAM 观测端点，与原始实时模式的第一期原生地图分开。旧版试验和传输排障记录见[历史回放进度](docs/ONLINE_PROGRESS.md)。主服务同源代理本机 8768，远程只需转发 8766。

以下保留原离线快照的成果与运行说明，相关数量属于原离线数据口径。


更新：2026-11-15。本目录是园区记忆系统的主要开发入口。系统将26期录制的三维几何、对象观测、时间和原图来源组织为可查询的记忆。

先看 **[实体变化工作台](http://localhost:8766/#evolution)**：来源恢复、跨期身份对照、真实差异事件、实体时间线和技术流程集中展示。也可打开 [园区总地图](http://localhost:8766/#overview)、[共同几何与质量](http://localhost:8766/#fusion)、[L0–L3记忆](http://localhost:8766/#layers)。这些链接使用服务器现有8766端口，需要网页服务运行并通过SSH转发访问。

本轮实现与验收依据见 **[进度记录](docs/EVOLUTION_PROGRESS.md)**；处理方法见 [完整Pipeline](docs/PIPELINE.md)，也可直接打开 [完整技术流程图 SVG](docs/FULL_PIPELINE.svg)。

## 当前结果

| 方向 | 本轮实际产出 | 不能混淆的边界 |
|---|---|---|
| 全量来源 | 20,865条记录；原有362条来源缺失全部恢复 | 69条恢复原生逐帧轨迹，293条只恢复明确观测端点；语义描述仍可为空 |
| 实体与跨期检索 | 20,830个实体记录；102,234组检索候选，568组优先复核 | 原始全库保留；总地图另有带空间/外观约束的可重建合并索引，不把原始记录数当实物数量 |
| 状态与变化 | 20,865条状态修订；98条后续事件，另保留1,561条原观测片段 | 98条包括位移/描述差异线索及未决比较；已确认物理变化0条，不是事故统计 |
| 多属性判定 | 位置、出现、原位置缺席、外观、功能、数量及未知门槛；7类独立规则样例 | 真实功能检测、可见性负证据与独立身份依据仍不足；样例不写入真实数据库 |
| 全库共同定位 | 20,603条具有局部近似位置；262条保留未定位原因 | 19,325条稳定局部近似、1,278条不确定局部近似；不能当作已验收测量坐标 |
| 共同三维表面 | 26期33,805帧RGB-D；1,210,076顶点、1,973,782三角面 | 本轮未重跑融合；正式表面仍有6对保留画面超差，绝对精度未验收 |
| 总地图安全视图 | 3,389条安全观测、3,379个实体记录；最新一期146条观测、144个实体 | 这是安全应用子集；未新增全量检测精度验收 |
| 精选图像复核 | 原有10个对象/器材组、19条观测，覆盖9期 | 机器辅助原图复核；器材组不冒充逐只器材身份 |

98条后续事件：62条原生轨迹位移线索、27条描述差异、3条局部位置差异、2条再次观测和4条时间窗口重叠。**有工程链路和可回查证据，不等于所有真实变化已经判定。** 未拍到不能直接推断消失，首次入档不能视为出现。

## 网页怎么看

- **效果概览**：修复前后数字、全库定位比例和仍需独立验收的结论。
- **跨期身份对照**：两次观测的真实图像与对象裁剪，文本/图像相似度、近似距离及歧义提示。默认展示全部优先复核对和各类前50组其他候选，完整队列可下载。
- **变化与时间线**：真实事件筛选、前后状态、端点原图及实体时间历史；规则样例单独切换。
- **来源与技术流程**：可点击Pipeline、可导出的SVG、逐条来源恢复依据、定位拒绝原因和JSON报告。

总地图仍支持同一共同表面上的区域、安全对象、原图和跨期对照；地图俯视显示逆时针旋转45度，数据坐标不变。坐标单位为米，属于内部地图参考系；不是经纬度，图上方不一定是北。9个参考区域来自最新期覆盖与机器辅助命名，不是官方区域边界。

## 核心代码

| 功能 | 代码 |
|---|---|
| 新快照编排、复核输入与发布 | [evolution.py](src/park_memory/evolution.py) |
| 原生来源修复与逐条审计 | [provenance_repair.py](src/park_memory/provenance_repair.py) |
| 全库定位审计与跨期候选 | [cross_session.py](src/park_memory/cross_session.py) |
| 状态、位置/属性/出现/缺席事件 | [change_memory.py](src/park_memory/change_memory.py) |
| 变化工作台 | [evolution.html](src/park_memory/evolution.html) |
| 冻结版本与逐观测坐标迁移 | [shared_coordinates.py](src/park_memory/shared_coordinates.py) |
| 基础导入、实体ID与原观测片段 | [adapters.py](src/park_memory/adapters.py)、[pipeline.py](src/park_memory/pipeline.py)、[events.py](src/park_memory/events.py) |
| SQLite与截止时间查询 | [store.py](src/park_memory/store.py)、[query.py](src/park_memory/query.py) |
| 追加式L0–L3记忆与全量导入 | [layers.py](src/park_memory/layers.py)、[layer_import.py](src/park_memory/layer_import.py) |
| 总地图、区域、对象与历史 | [unified_map.py](src/park_memory/unified_map.py)、[unified_map.html](src/park_memory/unified_map.html) |
| 全量图集与精选复核 | [publish.py](src/park_memory/publish.py)、[safety_view.py](src/park_memory/safety_view.py) |

原生感知、单期建图、共同RGB-D融合继续使用项目外的已有代码：`../DAAAM/src/daaam/`、`../LT-Mem/ltmem/`、`../daaam-tools/optimize_session_graph.py`、`../daaam-tools/fuse_shared_rgbd_map.py`。本轮没有重新运行全库模型感知，没有训练BetaMem的SFT/GRPO，也没有宣称复现论文全部指标，见 [论文与实现边界](docs/REFERENCES.md)、[训练说明](docs/BetaMem训练说明.md)。

## 数据与版本

数据和模型位于 `../daaam-runtime/`，核心代码在本仓库。

| 路径 | 职责 |
|---|---|
| `memory-evolution-20261115-final/` | 本轮全量SQLite、状态、事件、来源/坐标/身份审计和验收产物 |
| `park-memory-current.json` | 活动实体库指针 |
| `park-memory-all-20261114/` | 保留的全量旧快照，用于修复前后对照 |
| `park-memory-20261112/`、`park-memory-layers-20261113/` | 旧筛选快照与旧分层记忆，非当前全量结果 |
| `unified-safety-20261114/` | 共同表面上的安全应用视图 |
| `shared-tsdf-road-26-20261113/` | 当前正式共同网格及验收结果 |
| `multi-session-20261031/technical-guide/` | 8766固定服务发布目录 |

新快照保留原始观测ID和实体ID。显式复核形成的新身份分组用于状态比较，原始ID映射仍可回查；全量历史检索保留原始身份；总地图的自动合并仅写派生索引。变化记忆的具体表与证据包接口见 [进度记录](docs/EVOLUTION_PROGRESS.md) 和 [复核输入契约](docs/EVOLUTION_REVIEW_CONTRACT.md)。

## 运行与验证

Python >=3.10，依赖NumPy、Pillow、SciPy和标准库SQLite；当前服务器使用 `../.venvs/daaam/bin/python`。

```bash
pip install -e .

# 构建变化记忆，使用新目录保护历史；可选 --evidence review.json 接入真实复核。
PYTHONPATH=src OPENBLAS_NUM_THREADS=2 ../.venvs/daaam/bin/python -m park_memory.cli evolve \
  --runtime ../daaam-runtime \
  --db ../daaam-runtime/park-memory-all-20261114/memory.sqlite3 \
  --output ../daaam-runtime/NEW_EVOLUTION_SNAPSHOT \
  --guide ../daaam-runtime/multi-session-20261031/technical-guide --activate

# 核心契约测试
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src ../.venvs/daaam/bin/python -m unittest discover -s tests -v

# 本轮真实产物验收
PYTHONPATH=src ../.venvs/daaam/bin/python tests/validate_evolution.py \
  --output ../daaam-runtime/memory-evolution-20261115-final \
  --guide ../daaam-runtime/multi-session-20261031/technical-guide
```

接入新录制需先完成上游感知和版本清单，按 [输入契约](docs/INPUT_CONTRACT.md) 创建新的基础库，再运行变化记忆流程。只重新发布网页不会修复底层SLAM、补齐漏检或获得独立身份真值。

```bash
# 基础库全量导入
park-memory build --source-root ../daaam-runtime --output ../daaam-runtime/NEW_BASE --policy configs/park.json
# 重新生成安全地图；不会重新融合RGB-D
PYTHONPATH=src ../.venvs/daaam/bin/python -m park_memory.unified_map \
  --runtime ../daaam-runtime --output ../daaam-runtime/NEW_SAFETY_VIEW \
  --guide ../daaam-runtime/multi-session-20261031/technical-guide --publish-entry

# 旧版合并实验复现；当前总地图请使用下方带质量筛选的命令
PYTHONPATH=src ../.venvs/daaam/bin/python -m park_memory.static_entity_merge \
  --data artifacts/online/static-campus-20261117/before-unified-safety-data.json \
  --features artifacts/online/static-campus-20261117/appearance-filtered.npz \
  --output artifacts/online/static-campus-20261117/merged-data.json \
  --index artifacts/online/static-campus-20261117/merged-entities.sqlite3
```

`scripts/extract_static_campus_appearance.py`从已保存目标裁剪提取外观；缺少原裁剪时使用该来源版本的3D盒与深度恢复局部提案，拒绝黑图、过小/过窄与无有效深度的目标。恢复裁剪不是原始分割mask，清单与模型权重哈希保存在`appearance-records.json`、`appearance-report.json`。`scripts/audit_static_campus_appearance.py --review-file artifacts/online/static-campus-20261117/manual-appearance-reviews.json`可复现背景/错类别与显式裁剪否决，输出`appearance-filtered.npz`。没有可用局部外观的记录不自动合并。

当前园区总地图先做目标图质量筛选，再合并。`static_campus_catalog`把无法辨认、错误目标、残缺或没有有效缩略图的记录从有效 JSON 和 SQLite 观测表中清除，另存排除清单；“清理后来源记录”也不会恢复这些对象。原始证据归档保留。完整入口按显式设施定义整合，门扇与门框只增加同一个入口的历史；两处不同的建筑入口不跨设施合并。每个有效对象必须有可读取的清晰代表图，切换历史时代表图保持不变，历史整帧单独查看。

```bash
# 使用已复核的实际 RGB 目标图及其外观向量重建当前有效库存
PYTHONPATH=src ../.venvs/daaam/bin/python -m park_memory.static_campus_catalog \
  --data artifacts/online/static-campus-departure-signs-20261117/extended-source-data.json \
  --quality artifacts/online/static-campus-people-20261118/quality-decisions.json \
  --facility artifacts/online/static-campus-fire-group-20261117/facilities-and-equipment-groups.json \
  --features artifacts/online/static-campus-people-20261118/accepted-features.npz \
  --output artifacts/online/static-campus-people-20261118/published
```

像素尺寸只用于预筛，不能把“小”直接判为无效。门外 A 字 P 警示牌已通过真实源 RGB 补充审图恢复；`scripts/curate_static_campus.py --review-files ... --supplement-review-files artifacts/online/static-campus-sign-restore-20261117/supplement-black-a-sign-reviews.json` 可将原候选池外的已核对目标纳入最终集，并对最终实际图片重新提取特征。补充项保留原筛选理由、源帧、真实裁剪范围和审图来源；同帧不同位置的牌有明确互斥约束。未召回但尚未看图的项标为 `pending_visual_review`，不称为已确认无效。

门口灭火器按同一门厅外存放区域整合为 `group-entrance-fire-extinguishers`：27 条来源覆盖 9 月 11 日和 9 月 14 日两次录制，组内个体不逐只确认身份。数量属性 `member_count`、`member_count_status`、`count_history` 同时进入 JSON 和派生 SQLite 实体载荷；目前两期分别有至少 28 只和至少 10 只的同帧可辨认证据，均为下限，不是完整库存。记录条数不计作器材只数，不累加跨帧检测，未核对时为未知而非 0，也不据可见下限变化推断器材减少。原帧 SHA、逐个编号位置和计数时间可回查，页面可并排查看原图与标注。源观测坐标与原始归档不改写，其他灭火器存放点、室内消防箱和玻璃倒影不并入这个组。复核定义、发布前备份与验证结果见 `artifacts/online/static-campus-fire-group-20261117/`。

出发画面（第 26 期源帧 241）的三块 A 字牌原本在交通标识关键词入口就被漏掉，尚未进入图片质量筛选。现在 `unified_map.reviewed_selection` 允许带有 `inventory_admission` 原帧复核依据的记录补充进入库存，核对观测/来源 ID、观测帧归属、原图 SHA 和裁剪范围；未核对的泛化 sign 描述仍不会自动进入。三块牌分别保留，位于约 `[-4.08,-6.34]`、`[-5.24,-5.03]`、`[-6.04,-3.70]` 米，和返程玻璃门旁约 `[-15,6]` 米的另一排牌不混并。“左侧/中间/右侧”是帧 241 的相对位置。新页面提供定位按钮，两个原生回看 ID 也能搜索到对应地图记录。完整复核和增量来源集见 `artifacts/online/static-campus-departure-signs-20261117/`。

总地图默认显示人员历史观测；“仅固定设施”仍可主动隐藏人员和车辆。“查看行人／门岗人员”按钮可切换到全部录制中的人员记录；选择人员类别或搜索行人、保安、门岗会解除固定设施过滤。2026-11-18 对真实原帧补充复核后恢复 15 条人员来源，和原先 1 条共 16 条可查看记录，不能当作 16 个不同的人。其余未核对的人员来源保留原筛选理由并标为待复核，不因尺寸就宣称无效。门岗着装仅提供“疑似保安”角色标签，职业和个人身份尚未确认；保留既有观测位置摘要，不当作实时位置，不按地点相同合并跨期人员。复核框、原图哈希、排除清单与验证结果见 `artifacts/online/static-campus-people-20261118/`。

发布目录中的 `unified-quality-decisions.json`、`unified-facility-definition.json`、`unified-safety-appearance.npz` 分别指向本次质量决策、设施定义和清晰代表图特征。重新生成地图会继续应用它们；遇到未覆盖的新观测会要求补齐质量决策，避免重新引入未经检查的旧碎片。

日常工作区为 `../园区记忆开发.code-workspace`；需要上游源码时使用 `../园区记忆完整源码.code-workspace`。其余目录与依赖见 [工作区说明](docs/WORKSPACE.md)。
