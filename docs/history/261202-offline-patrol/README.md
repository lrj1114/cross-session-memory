# DAAAM 园区巡检事件记忆改造

本目录实现了 [DAAAM 事件记忆设计](../261201-episode/DAAAM事件记忆设计.md) 的离线巡检流程。入口在 [run.py](../../../archive-backup/new-system/261202-gaijin/run.py)，接在 DAAAM 写盘之后。生成的全尺寸一期底库和二期实拍片段回放见 [一期发布清单](../../../archive-backup/new-system/261202-gaijin/verification/phase1/manifest.json) 与 [二期发布清单](../../../archive-backup/new-system/261202-gaijin/verification/phase2/manifest.json)。

## 1. 接入位置与数据流

```text
一期场景图、修正历史、原始 RGB-D、缩略图、检索索引
  → baseline → 冻结地图、实体与历史活动 → 一期 memory.sqlite3 + manifest.json
二期原始 RGB-D
  → localize → 逐帧位姿及接受/拒绝原因
  → prepare → 帧、来源、结构、观测、负证据及通道复核
  → propose-scenes（可选）→ 给可见对象补充视觉变更提案
  → inspect → 结构门控 → 可见性与重识别 → 私有 SQLite 备份 → 二期发布
  → query / evidence / review → 回查、留存与复核
  → suggest-policy / evaluate-policy → 独立离线规则评测
```

| 模块 | 改动 |
| --- | --- |
| [baseline.py](../../../archive-backup/new-system/261202-gaijin/baseline.py) | 读取原生 Spark-DSG、corrections、合并审计、缩略图和双特征索引。登记地图版本、观测来源、结构候选和通道区域 |
| [object_quality.py](../../../archive-backup/new-system/261202-gaijin/object_quality.py) | 统一类别，排除人物衣物与车辆局部。提供整物体检测、SAM2 掩码、双语 VLM 属性复核及严格合并 |
| [recording.py](../../../archive-backup/new-system/261202-gaijin/recording.py) | 读取实际导出帧编号和时间，复用 DROID、SuperPoint、LightGlue 和 RGB-D PnP，关联位姿、RGB、米制深度及复核像素 |
| [inspection.py](../../../archive-backup/new-system/261202-gaijin/inspection.py) | 完成结构门控、深度可见性、五维重识别、变化判定、事件追记、易变性反馈及分段事务 |
| [scene_proposals.py](../../../archive-backup/new-system/261202-gaijin/scene_proposals.py) | 从只读父库和已校验的当前 RGB-D 生成可见物体列表，调用可选的本地多模态模型并过滤提案 |
| [event_memory.py](../../../archive-backup/new-system/261202-gaijin/event_memory.py) | 扩展原仓库的 `MemoryLayers`，提供不可变的证据、状态、事件、统计和审计记录 |
| [publication.py](../../../archive-backup/new-system/261202-gaijin/publication.py) | 从已发布的上一版备份出工作库，验证后原子发布 SQLite、事件 NDJSON 和清单 |
| [policy_replay.py](../../../archive-backup/new-system/261202-gaijin/policy_replay.py) | 从已入库的人工反馈生成小范围阈值候选，在隔离的留出回放上比较规则 |

所有新增入口都在本目录。现有在线服务、已生成的 Hydra 图和早期历史数据库可继续使用原有入口。

## 2. 底图、物体与证据

- 默认读 `new-system/261130/full-9940/` 与 `new-system/261130/dataset-1280x720/`，`baseline --legacy` 切换到一期半尺寸历史档案。账本登记原生图、地图文件、检索与缩略图的可回查身份，节点 ID 用字符串保存。两套底图沿用一期世界坐标。
- 将原生观测时间与导出时间表做最近邻匹配，容差为 `10⁻⁵ s`。证据以真实导出帧索引回到对应 RGB、深度、内参与位姿。一个来源可带多个独立校验的文件。原图、裁剪图、报告和复核 JSON 分别有来源记录。
- 新的 Live 导入层过滤人员和局部碎片。可追溯的人物历史记录进入 Delta。长椅等档案对象按类别和空间复核，历史观察和原始节点合并血缘保存在新节点。配对默认双特征相似度 `0.85`，同时要求同类、可移动性一致和空间接近，长椅允许使用 `2.5 m` 的近邻半径。默认自动导入的区域标作普通区域。关键通道需指定 `zone_id` 与对应的 `traversability_node_ids`。
- `prepare --detector-weights ... --sam2-weights ...` 先在园区整物体词表运行 YOLO-World 或 GroundingDINO，再按完整框做 SAM2 掩码。车辆以整车进入物体分支，`person / rider` 分到人物观测分支。消防柜、消火栓箱、灭火器、配电箱和标牌分别入词表。原生分割器兼容入口由 `OpenVocabularySAM2.segment` 提供，现有大型地图仍由冻结导入方式读取。
- 未来重建时可用 `quality-config` 生成原生 Hydra 配置副本。配置将两个候选合并余弦门槛设为 `1.1`，保留前端对象给导入端执行类别、可移动性和空间复核，其他 Hydra 合并仍按原配置。现有 DAAAM 运行器如需在建图阶段启用新分割器，可在进程内配置 `orchestrator.segmentation_service = OpenVocabularySAM2(…)`，其 `warmup()` 和 `segment(rgb)` 使用原生接口。
- 若提供裁剪图和本地双语 VLM，保存模型给出的类别、`mobility_initial` 和理由。无本地模型的冻结档案使用带来源的历史描述与类别规则，并在状态里标明依据。通过审核确认不可移动物体实质位移后，状态修订保留初值，当前值转为 `movable` 并设 `mobility_changed=true`。同一事务写入高优先级 `immovable_object_moved` 事件与统计。

## 3. 巡检判定

1. **跨期定位与结构门控。** 对二期只读 RGB、深度、内参、时间戳。现有定位器先做局部里程计与视觉地标匹配，再检查时间一致和锚点有效期。适配器逐条核对定位地标库的历史时间戳和位姿是否与冻结一期一致。结构门控另行比较两期同名结构点。复核人员提供一期与二期对应像素时，各自使用实际深度反投影，避免用预计地图点作为自己的测量。默认至少 3 个结构锚点且平均漂移不超过 `0.30 m`。支持不足或超阈值时，本段只追加一条 `alignment_hold`，保留原始观测并暂停状态、候选和动作事件写入。
2. **视锥与深度。** 使用 `camera_to_world`、内参与与 RGB 同时采集的米制深度。区分可见表面、原位置后方净空、遮挡、无效深度和未覆盖。夹有无效值或近处遮挡的小邻域不能支持缺席。缺席要求原位置后方有足够深度、检测机会与明确负证据，还要至少两次独立观测且机位间距默认至少 `0.25 m`。否则发出 `coverage_gap`，现场状态为 `unknown`。
3. **重识别与不确定性。** E1 为位置相似性，E2 为时间联系，E3 为共享特征，E4 为运动相容性，E5 为可见与遮挡证据。易变性调制运动容忍度。决策可能为 `MATCH`、`NEW-TRACK`、`HOLD` 或 `MULTI-HYPOTHESIS`。弱证据同时保留原活跃假设和新位置候选，后续独立位置支持或有来源的复核才允许覆盖。稳定复访保存来源并压低易变性，状态变化与稳态均按实际证据更新。
4. **动作、异常与生命周期。** 人员活动保存外观描述、动作和可选物体参与关系。可移动物体的轨迹可以形成无人员的 `dynamic_object_motion`。外观破损只表达可见状态。设施第一次被拍到时先建档，首次发现与发生时间分开。通道受阻重复巡检沿同一事件修订链追记，复访恢复写 `passage_recovered` 并设 `resolved`，两次巡检之间保持 `unknown`。重复的固定设施观测用于更新证据与统计。
5. **视觉变更提案。** 本地多模态模型接收当前帧与按深度选出的实体摘要，输出 `ADD / EDIT / REMOVE`。外部复核也可直接提供同样的 JSON。三种操作都先成为候选。候选 `REMOVE` 需要后续独立缺席证据，原始记录一直保留。模型输入来自已有位姿、可见性和来源，未通过结构门控的片段不生成提案。

## 4. 账本与发布时间

`source` 保存来源和证据文件哈希，`map` 保存冻结图及版本化区域，`state`、`episode`、`meta` 分别对应 Live、Delta、Meta。写入时检查 `capture_start ≤ capture_end ≤ available`、实体与地图引用、修订头、主张区间和来源范围。实体状态、事件和 Meta 可以在同一个事务提交。状态链、事件链及证据链接都经过验证，数据库触发器拦截覆盖与删除。

八个接口位于 `EventMemoryService`。

| 类别 | 接口与用途 |
| --- | --- |
| 查询 | `read_memory` 路由三种视图并按 `available ≤ as_of` 截断，`read_evidence` 在独立字节预算下校验来源及资产 |
| 写入 | `write_observation` 登记来源，`write_execution` 写入已观测动作或经校验的事件，`write_candidate` 写入候选并保护当前活跃状态 |
| 管理 | `manage_retention` 追加成本效用审计，`manage_conflict` 记录 `merge / select / coexist / await_observation` 的显式修订 |
| 反馈 | `report_feedback` 保存纠错结果、复核人和来源，可供独立规则回放使用 |

留存档包含 `full_rgbd`、`crop`、`degraded`、`summary_only`。安全事件、冲突或对齐熔断引用的 RGB 与深度在巡检发布时加保护。普通来源可通过 `review` 提交六项效用输入和派生文件，系统校验其内容。留存是逻辑可用性及可查文件的修订，降档可以选用已提供的裁剪或降质文件。账本保存原始哈希和历史记录。

一期或多期发布先写入同目录的临时工作目录。跨期更新用 SQLite 备份复制父版，校验 SQLite 完整性、外键、修订链、所有留存证据哈希以及父版 `as_of` 指纹。最终发布目录包含 `memory.sqlite3`、同轮 `episodes.ndjson`、`audit.json` 和 `manifest.json`。清单记录冻结图、录制、配准来源、规则参数与产物散列。字节级一致的重跑返回同一发布 ID。内容不同的输入需要新发布目录，失败工作库会被清理。

Policy RSI 从反馈类型生成长度固定的局部步长。评测在独立复制的底库上重放当前、候选两套规则，留出数据的采集时间须晚于调参截点。按审核标签量化正确事件、漏报、无依据事件、数据库增量和关联证据字节数。当前判定要求目标改善、无依据变更在容忍量内，并同时满足两个预算。自定义规则由 `inspect --policy` 读取接受清单，并验证规则已在目标巡检时间之前完成评测。

## 5. 在本机复现

在仓库根目录执行。项目要求 Python 3.10+，本机使用已有 DAAAM Python 3.12 环境。

```bash
D=new-system/261202-gaijin
PY=/home/jialianzheng/.venvs/daaam/bin/python
OUT="$D/reproduction"
mkdir -p "$OUT"

"$PY" "$D/run.py" baseline "$OUT/phase1"
CUDA_VISIBLE_DEVICES=4 "$PY" "$D/run.py" localize "$OUT/localization.json" --start 780 --stop 1021
"$PY" "$D/run.py" prepare "$OUT/phase1" "$OUT/segment.json" \
  --start 780 --stop 1021 --step 5 --localization "$OUT/localization.json" \
  --annotations "$D/verification/annotations-phase2.json"
"$PY" "$D/run.py" inspect "$OUT/phase1" "$OUT/segment.json" "$OUT/phase2"
"$PY" "$D/run.py" verify "$OUT/phase2"
"$PY" "$D/run.py" query "$OUT/phase2" delta --limit 5
"$PY" "$D/run.py" evidence "$OUT/phase2" source:20260814_094002:frame-000940:rgb --budget 1048576
"$PY" "$D/run.py" quality-config new-system/261130/config/hydra.yaml "$OUT/hydra-preserve-candidates.yaml"

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="src:$D" "$PY" -m unittest discover -s "$D" -p 'test_*.py' -v
```

- 帧范围是左闭右开。 `localize` 要连续输入以维持里程计，`prepare --step` 用于对已经配准的结果抽帧。直接重放本次定位结果可改用 [localization-phase2.json](../../../archive-backup/new-system/261202-gaijin/verification/localization-phase2.json)。在没有 DROID/CUDA 的环境，`localize --odometry lk --device cpu` 可以使用原有 LK 前端与本地 SuperPoint/LightGlue 权重。
- `baseline --anchors` 接受 `[{ "anchor_id": "...", "frame_index": 123, "uv": [u, v], "reviewer_id": "..." }]`。二期注释中的 `anchors` 对应 `frame_id` 和 `pixel`。研究数据已有测量世界点时，可以直接在已校验的底图输入 JSON 指定一期 `position_m`。负证据注释位于 `absence_checks`，每个对象含 `entity_id` 和 `views`，视图需要 `frame_id`、`detector_opportunity: true`、`negative_evidence: true`。通道注释在 `passages` 中提供 `zone_id`、`status` 和关联帧或复核证据。可运行的输入见 [判定回归样例](../../../archive-backup/new-system/261202-gaijin/test_inspection.py)。
- 本地模型可通过 `prepare --detector-weights <本地权重路径> --sam2-weights <本地SAM2权重>` 启用。可追加 `--vlm-endpoint http://127.0.0.1:<port>/v1/chat/completions --vlm-model <模型>` 做中文实体复核。对已准备好的单段输入也可运行 `propose-scenes <一期发布> <输入JSON> <增强后JSON> --endpoint <本地地址> --model <模型>`。
- `review <父发布> <operations.json> <新发布> --recording-id <录制>` 接受操作数组，每项的 `operation` 为 `source / retention / conflict / feedback`，其余字段对应上述接口。人工反馈可以送入 `suggest-policy <审核发布> <候选JSON> --version <新版本>`。验证格式及资源门槛示例见 [发布与 Policy RSI 回归](../../../archive-backup/new-system/261202-gaijin/test_publication.py)。

## 6. 验收与边界

- **最新 VLM 复核正式版（2026-12-04，详见 [修改过程与错识根因全记录](docs/CHANGELOG_AND_ANALYSIS.md)）**：全尺寸一期导入保留 2,760 个可通行点和 9 个语义区域，采用「先同类空间合并 → 再取组内最佳 `1.45×` 上下文橙框图送本地 `Qwen2.5-VL-7B-Instruct-Q4_K_M` 复核」流程，建立 **179 个 Live 实体**（158 个 VLM 复核 / 21 个无框整帧兜底；不可移动 149 / 可移动 30；合并后长椅收拢为 2 把真实长椅 `307542` 与 `307617`；`003708` 纠偏为 `temporary_sign`；`011413` 与 `307277` 车门踏板已剔除）和 **71 条事件记忆**（含自动从 `307542` 拆出的人-物交互事件）。
- **交互式巡检网页与人工审核闭环**：运行 `build_web_viewer_261202.py` 发布至 `http://localhost:8766/guide/全期地图-20260813_152548-261202改进版.html`；网页内点击「正确 / 过分割 / 误识别」或填写备注会通过 `POST /api/review-261202` 实时直存至 [verification/human-review.json](../../../archive-backup/new-system/261202-gaijin/verification/human-review.json)。
- **实拍二期定位边界**：使用二期 `20260814_094002` 的第 780–1020 帧，共 241 帧。120 帧得到定位，121 帧未定位。历史地标库的 994 个关键帧均与一期冻结位姿、时间一致。账本回放按 5 帧间隔登记 49 组 RGB-D，其中 24 组带可用位姿。
- 该实拍片段未提供通过复核的独立结构对应点。因此产生一条 `alignment_hold`；现场行人的人工标注留在输入素材里，本段写入设施状态 0 条、虚假移位 0 条。实际定位和独立结构核验分别保留各自的证据及判据。
- 二期账本的 974 条留存来源和 12 项冻结图资产通过路径、尺寸及 SHA-256 核验。重复发布得到同一 SQLite 校验值和发布 ID。用一期结束时刻查询两份账本，Live、Delta、Meta 全量结果分别一致，共有 191、69 和 191 条。核验摘要保存在 [results.json](../../../archive-backup/new-system/261202-gaijin/verification/results.json)。
- 新增测试 27 项全部通过。覆盖 0.6 m 偏移熔断、静态复访易变性下降、遮挡与净空分支、不可移动物体的属性修订、人员与无人员对象运动、通道两次受阻后恢复、候选移除与事务回滚，也覆盖证据校验、父版因果截断、重复发布和规则接受与拒绝。旧版测试另有一项已存在的字段差异，`tests/test_online_mission.py:87` 预期只有 `rgb_path`，现有在线输出还包含 `evidence_quality`。
- 全尺寸一期沿用已生成的地图。导入时能纠正可重查的类目、碎片和重复节点。已被历史在线合并吸收、又缺乏独立原始观测的对象需要从原录制用新版前端重建。本次交付提供该前端适配器与真实片段定位验证，原生 Hydra 后端的 C++ 关联策略仍使用原安装版本。
- GroundingDINO 已在一期实拍第 8859 帧检出长椅和两名行人。SAM2 掩码接入通过测试替身验证，预训练权重下载未完成。SceneLM 使用注入的模型响应测试。
- 实拍验收覆盖一个重叠片段。完整二期图与已审核的跨期设施同一性、关键通道、结构锚点及功能检查尚待联合人工验收。规则改进的通过与拒绝路径由带真值的合成留出集验证，发布使用 `daaam-inspection-v1`。
