# 论文参考与本地实现边界

2026-11-19补充：官方安装、运行与评测指南的分工，CODa、深度估计、私有D455录制输入及全量重跑准备见 [DATA_GUIDE.md](DATA_GUIDE.md)。当前实现和未完成项见 [PROJECT_STATUS.md](PROJECT_STATUS.md)；后面的更新时间及数量属于相应历史记录。

2026-11-27 补充 SceneLM 与一期到二期的验证方案。六篇论文的 PDF、版本、来源、大小和 SHA-256 均已归档。 [参考文献目录](../../../reference/papers/) · [下载清单](../../../reference/papers/download-manifest.json) · [BetaMem 训练说明](BetaMem训练说明.md)

| 来源 | 当前实际使用 | 尚未完成 |
|---|---|---|
| [DAAAM](https://arxiv.org/html/2512.00565v1) / [官方代码](https://github.com/MIT-SPARK/DAAAM) | 26期原生单期几何、对象分割/跟踪、语义描述与时序观测；上游框架整合 Hydra/Khronos | 26期跨独立地图的可靠合图、全量身份去重不能只凭运行 DAAAM 宣称完成 |
| [SceneLM](https://arxiv.org/abs/2609.21400) | 一期到二期对象增量更新的设计参考 | 待验证二期回放和跨期更新，待评估领域微调 |
| [LT-Mem](https://github.com/yumin1102/LT-Mem) | 导入已实际运行的官方核心候选；提取快照适配器，恢复原生状态并保留关联证据 | 本轮没有重新跑全量 LLM 身份仲裁；MATCH/HOLD 输出不自动当真值 |
| [GESTO](https://arxiv.org/html/2608.10886v1) | 借鉴观测片段、事件、实体与来源的关联结构 | 未完整复现自动人—物动作识别、事件分组和事件反馈身份修正 |
| [Worth Remembering](https://arxiv.org/html/2606.03787v3) | 使用任务相关性、证据质量、文字新颖度和热/冷索引预算 | 未实现论文的 V-JEPA-2 惊讶度与事件分割训练/实验 |
| [BetaMem](https://arxiv.org/pdf/2610.26554) | 借鉴分层记忆、有效时间、版本、来源、写入检查及预算设计 | 未训练 SFT/GRPO 记忆管理策略，未复现完整自修正、L4/L5 和论文指标 |

DAAAM 本地基线提交 `159f8daf1cf508b316c813890bdc164626842ff4`；LT-Mem 基线 `197e9db54c66ddbebeb1ab8bdce7b146a3023442`。目录含本地适配，基线提交号不代表当前目录无修改。

## SceneLM 与一期到二期对象融合

Adam Lilja 等，*A Scene Language Model for Open-Vocabulary Scene Mapping*，arXiv:2609.21400，2026。 [论文全文](https://arxiv.org/html/2609.21400v1) · [作者项目页](https://goldengait.github.io/scenelm/)

SceneLM 把开放词汇 3D 对象地图的维护变成视觉语言模型（VLM）的学习任务。地图用结构化文本存储对象的标签、短描述和三维位置。每来一帧，系统用相机位姿和深度筛选当前可见的旧对象，再把这些条目和 RGB 图交给 VLM。模型输出 `ADD` 新增条目、`EDIT` 修正标签、描述或位置、`REMOVE` 移除错误或重复条目，未提及的条目默认保留。模型给出的二维锚点由相机内参、深度和位姿反投影到三维，更新后的地图供下一帧使用。 [论文 §4.1](https://arxiv.org/html/2609.21400v1#S4.SS1)

作者用 OVAL 从单张图像生成对象伪标注，再构造缺少对象、标签或位置有误、含误检或重复条目的地图，监督微调 Qwen3-VL 2B 和 4B，让模型学习补全、修正和移除。论文评测覆盖语言检索、三维定位和机器人连续建图。跨日复访时，物体真实移动或移走的判断仍需在我们自己的数据上验证。 [论文 §4.2–4.3](https://arxiv.org/html/2609.21400v1#S4.SS2) · [实验与结论](https://arxiv.org/html/2609.21400v1#S5)

**二期可以用 SceneLM 的思路试验对象级融合。** 第一期 `20260813_152548` 已有 DAAAM 场景图、对象描述和原图证据，可作为底图。第二期 `20260814_094002` 已有 5,240 组导出 RGB-D、对应标定、期内 DROID 位姿和独立建图结果。复访先把二期关键帧配准到一期坐标，再让模型判断旧对象如何更新。如果还要融合网格，继续用配准后的位姿和 RGB-D 做几何融合。 [一期地图](../../first-session/第一期DAAAM建图与地图存储说明.md) · [二期输入清单](../../../../data/processed-recordings/20260814_094002/droid-dataset/manifest.json) · [跨期定位](CAUSAL_LOCALIZATION.md) · [共同几何](shared-registration.md)

1. 冻结一期底图，保留对象 ID、描述、三维位置及历史来源。首轮可选一段两期都覆盖的路线，复用现有跨期定位和实体关联。做开放词汇试验时，从 DAAAM 场景图导入对象；现有原始流种子适配器只导入安全相关对象。 [种子适配器](../../../../archive-backup/src/park_memory/raw_stream.py#L139)
2. 将二期关键帧和该帧可见的旧条目送入 VLM，逐帧记录候选操作与证据。通过身份和几何核对的 `EDIT` 沿用原 ID。首次观测到的对象可 `ADD`，认定实物新增还需核对一期的覆盖。应用 `REMOVE` 前先核对是误检、重复条目还是旧位置缺席。旧位置缺席需要定位可靠、位置在视野内且无遮挡、深度有效，并有多视角负证据。证据不足则标记待核验。确认原位置缺席后可结束该位置状态的有效期并保留历史。判定实物移走还需异位匹配或现场记录。 [变化复核契约](EVOLUTION_REVIEW_CONTRACT.md)
3. 在相同配准和相同关键帧上，对比现有规则与 VLM 的候选操作。人工复核对象身份和真实变化，统计重复新增、误合并、漏更新与误删。若考虑微调，训练样例可用本地历史观测和人工复核构造，按路段或访问留出独立测试。通过验证后，再把二期对象地图作为三期输入。 [现有逐期更新记录](PROJECT_STATUS.md#逐轮次更新的确切状态)

一期到二期的 SceneLM 式更新尚未实测。作者项目页截至本次核对将代码与数据标为即将发布。 [SceneLM 项目页](https://goldengait.github.io/scenelm/)

## 已实现的记忆层与边界

BetaMem 的 L1、L2、L3 是共享身份和来源的并行结构，并非各自独立的一条流水线。本项目 `layers.py` 在 SQLite 中提供追加式来源、地图、状态和事件记录；原旧表仍作为导入快照保留，不能把旧表的可覆盖写入接口等同新层的追加接口。

| 层 | 当前代码与数据 | 当前边界 |
|---|---|---|
| L0 工作记忆 | `layers.py` 有限时、限条数窗口；`layer_import.py` 导入观测来源 | 目前以离线数据回放为主；未接实时感知、任务状态和动作反馈闭环 |
| L1 空间记忆 | 原生地图/区域、共同 TSDF 候选及地图版本引用 | 共同几何尚未通过全图验收，迁移必须注明版本和依据 |
| L2 实体记忆 | `entities`、`observations`、`associations`、版本化状态；安全对象中文复核 | 有候选、有局部复核结果，未全面完成跨期实物身份和消失/移动验收 |
| L3 情景记忆 | 观测事件、参与实体、时间和证据；原子状态/事件提交接口 | 已导入的主要是观测片段，未完整识别真实动作、因果顺序与结果 |
| L4 经验记忆 | `recurring_observations` 汇总重复观测 | 不等于已验证的习惯、风险规律或经验规则 |
| L5 程序记忆 | 可配置规则与可复用脚本 | 尚非自动归纳、经独立回放验证的机器人技能 |

`layers.py` 检查来源存在、证据可用时间、坐标版本、前版本与事务一致性，不能仅通过设置标志就确认身份或事故。`core.py` 的热记忆排序使用文字新颖度等规则，不是论文中训练得到的写入策略。

## 哪些代码发挥主要作用

- [`DAAAM/src/daaam/pipeline/orchestrator.py`](../../../../../DAAAM/src/daaam/pipeline/orchestrator.py)：原生感知与建图流程；分割/跟踪、关键观测选择分别在 `segmentation/`、`tracking/`、`assignment/`。
- [`DAAAM/src/daaam/scene_graph/services.py`](../../../../../DAAAM/src/daaam/scene_graph/services.py)：关键帧注释、时序字段、位置与场景图保存；底层几何还依赖 Hydra/Khronos。
- [`LT-Mem/ltmem/memory_system.py`](../../../../../LT-Mem/ltmem/memory_system.py)、[`reid.py`](../../../../../LT-Mem/ltmem/reid.py)：上游记忆和关联机制；本项目 [`ltmem.py`](../../../../archive-backup/src/park_memory/ltmem.py) 负责适配既有原生状态。
- [`layers.py`](../../../../archive-backup/src/park_memory/layers.py)、[`adapters.py`](../../../../archive-backup/src/park_memory/adapters.py)、[`pipeline.py`](../../../../archive-backup/src/park_memory/pipeline.py)：本项目版本化记忆、源数据读取和总索引构建。

DAAAM 具备识别、跟踪与对象协调代码；保存26份独立地图之后，仍需额外跨期背景配准、身份核对和不确定性处理。完整保留原始录制和历史试验，是当前离线复现的实验管理方式，不代表 DAAAM/BetaMem 自动管理了整个硬盘。

## 本地论文

- [DAAAM](../../../reference/papers/DAAAM-2512.00565v1.pdf)
- [SceneLM](../../../reference/papers/SceneLM-2609.21400v1.pdf)
- [LT-Mem](../../../reference/papers/LT-Mem-2608.19059.pdf)
- [GESTO](../../../reference/papers/GESTO-2608.10886v1.pdf)
- [Worth Remembering](../../../reference/papers/Worth-Remembering-2606.03787v3.pdf)
- [BetaMem](../../../reference/papers/BetaMem-2610.26554v1.pdf)

提取文本与早期官方仓库定位记录位于 `../../daaam-runtime/research-papers-20261113/`。先前未定位到官方代码不等于证明作者从未开源；当前训练事实以论文全文和训练说明中的核查为准。
