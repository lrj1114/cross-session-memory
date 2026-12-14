# DAAAM 园区巡检事件记忆设计（融合 BetaMem + LT-Mem + SceneLM）

事件记忆是**能回查证据的安全相关记录**。它回答什么事、在哪里、什么时候发生或被发现、涉及什么、证据是什么、当时配准与可见性是否可靠，以及是否还需要跟进。第一版覆盖关键设施的可见状态变化（移位、原位置缺席、外观破损），以及关键通道的受阻、恢复与巡检覆盖/配准缺口。

**保存形式是累计 SQLite 证据账本（`memory.sqlite3`）+ 发布清单（`manifest.json`）。** DAAAM 继续产出三维场景图、对象描述、可通行节点、实拍缩略图与观测历史。巡检流程在旁边维护累计底库，并系统融合三篇参考论文的核心机制：
- **Phase 1 DAAAM（默认采用全尺寸改进版）**：冻结的一期空间底图 [new-system/261130/full-9940/](../261130-full-resolution/README.md)（`1280×720` 全尺寸 RGB-D、`158` 个在线去重后的前景物体、`9` 个双特征语义区域、`2,760` 个 `TRAVERSABILITY` 地点、`768D ViT-L-14` 图像 + `768D Sentence-T5-XL` 文本双特征、`online-merge-audit.json` 与 `object-thumbnails/`），与老版 [第一期 DAAAM 建图与地图存储说明](../first-session/第一期DAAAM建图与地图存储说明.md) 共享同一世界坐标系。
- **LT-Mem**（[开源实现](https://github.com/yumin1102/LT-Mem)）：跨期静态锚点完整性门控（`SESSION_HOLD`）、五维证据重识别、**Live / Delta / Meta 三分记忆视图**、`MULTI-HYPOTHESIS` 多假设收敛与易变性 $V_t$ 反馈闭环。
- **SceneLM**：基于相机位姿与深度的**视锥可见性过滤**（同时为负证据提供前置条件），以及稀疏 `ADD / EDIT / REMOVE` 变更提案格式（**严格作为待校验提案，不直接写库，永不物理删除**）。
- **BetaMem**：共享身份与来源的不可变追加账本（L0–L5 演进）、多时间轴校验、8 个原子操作接口、成本-效用驱动的分级证据留存，以及基于离线因果回放的规则演进（Policy RSI）。 [项目参考文献与实现边界](../november-workspace/docs/REFERENCES.md)

---

## 1. 整体架构与四位一体分工

![DAAAM 园区巡检事件记忆系统架构](../../../archive-backup/new-system/261201-episode/architecture.jpg)

<details>
<summary>展开原始 Mermaid 架构图代码</summary>

```mermaid
flowchart TB
    subgraph P1["第一期 DAAAM 冻结底图（空间与初始语义底座）"]
        DSG["map/dsg.json<br/>OBJECTS / TRAVERSABILITY / 区域摘要"]
        MESH["backend/mesh.ply & corrections.yaml"]
        THUMB["object-thumbnails/ & retrieval-index.npz"]
        RAW["droid-dataset/<br/>RGB-D / 位姿 / timestamps.json"]
    end

    subgraph IN["二期及后续巡检输入（L0 工作窗口）"]
        F2["配准后关键帧 + 深度 + 局部里程计"]
    end

    subgraph GATE["门控与候选生成层（LT-Mem + SceneLM）"]
        SIC["1. 结构完整性门控<br/>静态锚点漂移 > τ_align -> SESSION_HOLD"]
        VIS["2. 视锥与深度可见性过滤<br/>仅投影当前可见且无遮挡旧对象"]
        PROP["3. 混合提案器<br/>五维证据打分 + SceneLM式 ADD/EDIT/REMOVE 提案"]
        VOL["4. 易变性感知仲裁<br/>MATCH / NEW-TRACK / HOLD / MULTI-HYPOTHESIS"]
    end

    subgraph MEM["累计 SQLite 证据账本（BetaMem L1-L4 + LT-Mem Tri-Memory）"]
        SRC["source 记录<br/>原始帧、裁剪图、复核材料、留存与可用性状态"]
        L1["L1 空间层 (kind=map)<br/>冻结地图版本、通道区域、可通行基线"]
        L2["L2 实体与现态层 (Live Memory, kind=state)<br/>不可变修订链 + 多假设集合"]
        L3["L3 情景事件层 (Delta Memory, kind=episode)<br/>状态变迁、通道受阻/恢复、对齐熔断事件"]
        META["Meta 统计层 (kind=meta / L4 底座)<br/>实体易变性 V_t、变更频次、高频堵点"]
    end

    subgraph OPS["八大原子接口与闭环演进（BetaMem）"]
        READ["Read: read_memory / read_evidence"]
        WRITE["Write: write_observation / write_execution / write_candidate"]
        MGT["Manage: manage_retention / manage_conflict"]
        RSI["Report & RSI: report_feedback -> 独立因果回放 -> 规则版本发布"]
    end

    DSG --> VIS
    RAW --> SRC
    THUMB --> SRC
    F2 --> SIC
    SIC -- "通过" --> VIS
    SIC -- "超阈熔断" --> L3
    VIS --> PROP
    META -. "易变性 V_t 反哺运动容忍度" .-> VOL
    PROP --> VOL
    VOL --> WRITE
    WRITE --> L2
    WRITE --> L3
    L3 --> META
    L1 --- L2 --- L3 --- SRC
    READ --> L2
    READ --> L3
    READ --> META
    READ --> SRC
    MGT --> SRC
    MGT --> L2
    RSI -. "发布新规则 θ_new" .-> GATE
```

</details>

---

## 2. 什么值得保留为事件

判定依据是这条记录是否会影响风险判断、处置、复核或下一次巡检。需要处理的异常可以先入库为待复核事件（`status=candidate`），保留触发画面和待补证据。

| 场景 | 触发条件与保存方式 |
| --- | --- |
| 关键设施变化 | 经核实的灭火器移位、消防箱外壳破损、格栅破损，写入状态变化事件（`episode_kind=change`）；弱证据或首次单帧先以 `MULTI-HYPOTHESIS` + `candidate` 入库。 |
| 原位置缺席 | 旧位置处于视锥内、深度有效、无遮挡（$\mathcal{O}_{\text{vis}}$）且有多视角负证据，记 `facility_absent_at_prior` 并结束该位置有效期；覆盖不足保持 `unknown`。 |
| 关键通道异常与恢复 | 已标注的关键通道（结合一期 `TRAVERSABILITY` 节点）出现稳定阻碍时，写入 `passage_blocked`；复访仍受阻在同一事件 `subject` 下追记；确认恢复畅通时追加 `lifecycle=resolved` 修订。两次复访间状态保持 `unknown`。 |
| 对齐熔断与覆盖缺口 | 静态锚点平均漂移 $\bar{d}_{\text{anchor}} > \tau_{\text{align}}$ 触发 `SESSION_HOLD` 时，记 `episode_kind=alignment_hold` 并禁止本段状态覆盖；因遮挡或未走到无法核验时，记 `episode_kind=coverage_gap`，标明现场状态 `unknown`。 |
| 普通观测及算法变化 | 行人经过、同一设施稳定重见、DAM 重写描述、轨迹微调，仅保存为 `source` 观测或运行记录，**不产生安全事件**，并驱动该实体易变性 $V_t$ 向下收敛。 |

首次在二期看见一个物体时可以建档。要判断实物何时新增，需要一期在同一位置有可比的覆盖和缺席证据。只在二期拍到异常时记录「二期首次发现」，发生时间保持未知。可见外观破损与功能故障分别记录，功能结论需要相应的功能检查或现场记录。 [现有变化复核规则](../november-workspace/docs/EVOLUTION_REVIEW_CONTRACT.md)

---

## 3. 保存形式与 SQLite 存储契约

### 3.1 数据库、底图与分级证据文件

| 数据 | 保存位置 | 作用 |
| --- | --- | --- |
| 单期地图及语义 | 全尺寸一期 `261130/full-9940/` 的 `semantics/clustered_dsg_with_summaries.json`（及 `map/dsg.json`）、`map/corrections.yaml`、`map/online-merge-audit.json`、`map/hydra_output/backend/mesh.ply`、`map/object-thumbnails/`、`semantics/retrieval-index.npz` | 提供去重后的 158 个前景对象、单期合并血缘、三维几何、2,760 个可通行地点、9 个区域摘要、768D+768D 双模态检索向量与实拍缩略图。 |
| 原始证据与分级归档 | 一期 `261130/dataset-1280x720/`、二期 `droid-dataset/` 及受控证据归档目录（`evidence-crops/` 等） | RGB、深度、帧时间、内参、位姿及裁剪/复核图。按成本-效用分级留存并记录 `retention_tier` 与 `availability_status`。 |
| 累计记忆 | 每个发布版本的 `memory.sqlite3` | 保存 `source`、`map`、`state`（Live）、`episode`（Delta）、`meta`（Meta）与证据链接。 |
| 版本清单 | 与 SQLite 同目录的 `manifest.json` | 记录底库版本、本轮录制、底图与配准版本、规则版本 $\theta$ 和输出校验值，供下轮接续。 |

需要交付或审阅时，可以从 SQLite 导出该轮事件的 NDJSON，每行一条事件修订。 [现有 DAAAM 地图文件](../first-session/第一期DAAAM建图与地图存储说明/07-地图存储与读取.md)

### 3.2 SQLite 记录类型与 Tri-Memory / L0–L5 映射

复用并扩展现有 `MemoryLayers` 的两张不可变表（`memory_records`、`memory_links`，由 SQLite 触发器禁止 `UPDATE/DELETE`）。 [现有表、来源校验和时间校验](../../../archive-backup/new-system/261201-episode/layers.py)

| `kind` | BetaMem 层次 | LT-Mem 视图 | 关键校验规则 |
| --- | --- | --- | --- |
| `source` | 共享证据索引 | Provenance | `capture_start <= capture_end <= available`；必须有 `locator`；可选 `retention_tier`、`availability_status`、`capture_ns_str`。 |
| `map` | L1 空间记忆 | Spatial Backbone | 必须有 `coordinate_frame`、`version`；登记冻结底图与版本化通道 `zone`。 |
| `state` | L2 实体记忆 | **Live Memory** | 强制校验 `previous_id` 单链与时间单调；支持 `update_action`（`HOLD / OVERWRITE / MULTI-HYPOTHESIS`）及 `hypotheses` 多假设列表。 |
| `episode` | L3 情景记忆 | **Delta Memory** | 支持 `presence / action / user_report / change / alignment_hold / coverage_gap`；强制校验 `previous_episode_id` 链（若显式启用修订链）、参与实体存在性及 `source_ids` 覆盖边界。 |
| `meta` | L4 经验底座 | **Meta Memory** | 强制校验 `previous_id` 单链与 `volatility_vt ∈ [0, 1]`；由 Delta 事件确定性聚合，单次事件不可直接形成 L4 规律。 |

### 3.3 核心记录字段示意

#### 状态记录（支持多假设 `MULTI-HYPOTHESIS`）
```json
{
  "id": "state:entity-ext01:rev-2",
  "kind": "state",
  "subject": "entity:ext01",
  "field": "location_and_condition",
  "previous_id": "state:entity-ext01:rev-1",
  "update_action": "MULTI-HYPOTHESIS",
  "active_hypothesis_id": "hyp:B",
  "hypotheses": [
    {"hypothesis_id": "hyp:A", "position_m": [1.31, 2.04, 0.41], "uncertainty_m": 0.08, "confidence": 0.35},
    {"hypothesis_id": "hyp:B", "position_m": [3.85, 2.10, 0.40], "uncertainty_m": 0.11, "confidence": 0.65}
  ],
  "spatial": {"map_id": "map:phase1-v1", "coordinate_frame": "map:20260813_152548", "zone_id": "zone:entrance-v1"},
  "valid_interval": [1786671710.0, 1786671710.0],
  "available": 1786672140.0,
  "status": "candidate",
  "source_ids": ["source:20260814:frame-1420:crop-ext01"],
  "transition_id": "episode:evt-ext01-relocated:1"
}
```

#### 事件记录（带配准上下文、五维 Re-ID 依据与冲突处置）
```json
{
  "id": "episode:demo-extinguisher-moved:1",
  "kind": "episode",
  "subject": "event:demo-extinguisher-moved",
  "previous_episode_id": null,
  "episode_kind": "change",
  "event_type": "facility_relocated",
  "label": "灭火器位置变化",
  "participants": ["entity:demo-extinguisher"],
  "spatial": {
    "map_id": "map:demo-phase1-v1",
    "coordinate_frame": "map:demo-phase1",
    "zone_id": "zone:demo-entrance"
  },
  "transition": {
    "before_state_id": "state:demo-extinguisher-A",
    "after_state_id": "state:demo-extinguisher-B",
    "before": "在 A 点可见",
    "after": "在 B 点可见",
    "rule_version": "facility_relocated_v1"
  },
  "alignment_context": {"mean_anchor_drift_m": 0.09, "tau_align_m": 0.30, "passed": true},
  "reid_evidence": {"E1_spatial": 0.25, "E2_temporal": 0.85, "E3_feature": 0.91, "E4_motion": 0.40, "E5_occlusion": 0.95, "volatility_vt": 0.05},
  "source_ids": ["source:demo-before", "source:demo-after", "source:demo-review"],
  "evidence_roles": {
    "before": ["source:demo-before"],
    "after": ["source:demo-after"],
    "review": ["source:demo-review"]
  },
  "valid_interval": [1786606100.0, 1786671710.0],
  "occurrence": {"mode": "between_observations", "after": 1786606100.0, "by": 1786671710.0},
  "first_observed_at": 1786671710.0,
  "available": 1786672140.0,
  "status": "inferred",
  "review": {"decision": "accepted", "reviewer_id": "demo-reviewer"},
  "lifecycle": "open"
}
```

时间字段统一用 Unix 秒（精确纳秒可另存为 `capture_ns_str` 十进制字符串）；原生 Spark-DSG 64 位节点 ID 用字符串保存。 [变化区间实现](../../../archive-backup/src/park_memory/change_memory.py)

---

## 4. 从第一期 DAAAM 接入二期及多期巡检

首轮将事件生成放在 DAAAM 完成写盘后的独立离线步骤，用冻结的一期地图与二期观测回放验证规则；后续接在线画面时复用同一套观测、门控与入库契约。 [现有单期建图入口](../../../archive-backup/new-system/run_first_session.py)

1. **导入一期底图与静态锚点基线**：默认读取全尺寸一期 `261130/full-9940/` 的 `semantics/clustered_dsg_with_summaries.json`、`map/corrections.yaml`、`map/online-merge-audit.json`、`semantics/retrieval-index.npz` 与 `map/object-thumbnails/`（同时兼容老版 `20260813_152548/mapping-1`），登记 L1 地图、静态结构锚点（供配准熔断）、关键安全设施（保留单期合并血缘并赋予初始易变性 $V_0$）与版本化通道区域（关联 `TRAVERSABILITY` 节点）。
2. **按时间戳连回源画面**：以 `261130/dataset-1280x720/timestamps.json` 最近邻匹配（误差 $\le 10^{-5}\,\text{s}$）回查导出帧索引、全尺寸 RGB、深度与位姿，规避跟踪帧号与导出索引的偏移。 [一期兰花的真实回查例子](../first-session/第一期DAAAM建图与地图存储说明/07-地图存储与读取.md#72-从三维对象回查一次观测)
3. **跨期定位与 LT-Mem 结构完整性门控（`SESSION_HOLD`）**：复用 DROID 局部里程计 + SuperPoint/LightGlue + PnP 将二期关键帧对齐到一期坐标。计算本段静态结构锚点平均漂移 $\bar{d}_{\text{anchor}}$；若超过 $\tau_{\text{align}}$（默认 $0.30\,\text{m}$），立即触发 `SESSION_HOLD`——拦截本段全部状态覆盖，仅写入一条 `alignment_hold` 审计事件。 [跨期定位实现](../november-workspace/docs/CAUSAL_LOCALIZATION.md)
4. **SceneLM 式可见性过滤与混合变更提案**：
   - 将一期 Live Memory 中落入二期关键帧视锥且深度无遮挡的对象筛选为 $\mathcal{O}_{\text{vis}}$；被遮挡或未覆盖的对象记入 $\mathcal{O}_{\text{occ}}$（禁止生成缺席结论）。
   - **主路径**：计算 LT-Mem 五维重识别分数 $(E_1 \dots E_5)$，简单情况走确定性硬规则，模糊情况由受约束仲裁输出 `MATCH / NEW-TRACK / HOLD`。
   - **辅助路径**：将 $\mathcal{O}_{\text{vis}}$ 文本列表与二期 RGB 交由 VLM 生成稀疏 `ADD / EDIT / REMOVE` 提案。因未微调 VLM 假修改率高（83%–91%），其输出一律作为 `write_candidate` 提案接受规则与多视角核验；`REMOVE` 永不物理删除，仅映射为「原位置缺席候选」或「重复/误检合并候选」。
5. **易变性感知写入与原子事务**：
   - 依据实体易变性 $V_t$ 调制运动容忍度与告警级别，通过 `commit_change_transition(episode, state, meta)` 在单一 SQLite 事务内原子提交状态修订、事件修订与 $V_t$ 更新；区域/熔断/覆盖缺口事件通过 `commit_standalone_episode(episode)` 提交。
   - 连续巡检按 `(event_type, participants/zone_id, lifecycle=open)` 匹配已有事件并通过 `previous_episode_id` 追记。
6. **发布二期底库**：基于一期 SQLite 备份写入，完成外键、修订链、证据指纹与重跑幂等校验后，最后原子写出 `manifest.json`。三期只接已发布版本。 [25→26 底库备份先例](../../../archive-backup/src/park_memory/cumulative_update.py)

---

## 5. 八大原子接口、证据分层留存与规则演进

### 5.1 八大原子接口（BetaMem + LT-Mem 查询路由）
由独立模块 [event_memory.py](../../../archive-backup/new-system/261201-episode/event_memory.py) 封装：
- **Read (2)**：`read_memory(query, mode, as_of, budget)` 按查询意图路由至 **Live**（现态/多假设）、**Delta**（事件历史/反事实）或 **Meta**（易变性/频次确定性统计），严格按 `available <= as_of` 防未来泄漏；`read_evidence(source_id, budget)` 独立受控读取原始画面/裁剪图并暴露 `availability_status`。
- **Write (3)**：`write_observation`、`write_execution`、`write_candidate`。
- **Manage (2)**：`manage_retention`（分级归档审计）、`manage_conflict`（显式输出 `merge / select / coexist / await_observation` 修订）。
- **Report (1)**：`report_feedback`（记录人工复核纠错轨迹，不直接篡改记忆或热更新规则）。

### 5.2 成本-效用分级证据留存
按 BetaMem 效用函数 $U_i = \alpha R_i + \beta D_i + \gamma C_i + \delta O_i - \lambda S_i - \mu A_i$ 将原始素材分层：`full_rgbd`（仅 `open` 安全事件/冲突/`SESSION_HOLD`）→ `crop`（关键设施常规复访，扩展 `object-thumbnails/`）→ `degraded`（普通静态参考）→ `summary_only`（超期无安全关联背景，保留哈希存根）。

### 5.3 失败驱动的规则演进（Policy RSI）
将阈值与权重版本化为 $\theta = (\theta_{\text{write}}, \theta_{\text{retain}}, \theta_{\text{retrieve}}, \theta_{\text{review}}, \theta_{\text{fresh}})$。人工复核通过 `report_feedback` 定位失效模块后，仅在局部邻域生成候选规则，在留出历史回归集上做**独立因果回放**，满足无依据修订不恶化（$U_{\theta'} \le U_{\theta_0} + \varepsilon_u$）、目标指标提升（$\Delta_{\theta'} \ge \delta$）与资源预算约束后才发布新规则版本。

---

## 6. 一期到二期验收清单

第一期默认取全尺寸改进版 [261130/full-9940/](../261130-full-resolution/README.md) 作冻结底图（与老版 `20260813_152548/mapping-1` 共享同一世界坐标系），第二期取 `20260814_094002` 与一期重叠路段（已有 5,240 组 RGB-D）。 [各期建图版本](../first-session/第一期DAAAM建图与地图存储说明/10-其余录制与版本.md)

1. **配准熔断**：注入 $>0.5\,\text{m}$ 位姿偏移的二期片段，必须触发 `SESSION_HOLD`，产生 0 条虚假移位事件，且精确写入 1 条 `alignment_hold` 事件。
2. **稳定复访抗噪与 $V_t$ 收敛**：同一固定设施在二期稳定复访（含描述改写、轻微定位抖动），安全事件增量为 0，实体 $V_t$ 严格下降。
3. **缺席与未知边界**：视锥内无遮挡移走样本产出 `facility_absent_at_prior`；被遮挡或未覆盖样本保持 `unknown`（或 `coverage_gap`），误判缺席率为 0。
4. **事件追记与重跑幂等**：同一通道受阻连续复访维持单一 `subject` 并沿 `previous_episode_id` 追记；相同输入与规则重跑产出完全一致的记录数与校验值；中途失败不得污染已发布版本。
5. **因果回放与证据回查**：指定 `as_of = 一期结束时间` 查询二期底库，返回与一期底库完全一致（零未来泄漏）；所有 `retained` 证据的相对路径与 `sha256` 100% 可读。
