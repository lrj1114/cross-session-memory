# 261130 全尺寸（1280×720）多显卡 DAAAM 完整复现与在线对象合并实测报告

本目录（`new-system/261130/`）使用第一期原始实采数据（`20260813_152548`，共 **9,940 帧**同步 RGB-D，采集时长 `995.43 s`），在多张 **NVIDIA GeForce RTX 4090（24 GB）** 上完成了与官方完整版 DAAAM 对齐的全尺寸重跑、在线对象合并验证以及全程显存/算力监控。

---

## 1. 本次复现相比第一期的核心升级

| 维度 | 第一期历史运行（`mapping-1`） | 本次全尺寸多卡运行（`261130/full-9940`） | 与官方完整版 DAAAM 的关系 |
| --- | --- | --- | --- |
| **输入 RGB-D 分辨率** | `640×360`（宽高减半，像素量 1/4） | **`1280×720` 完整原始分辨率**（像素量 4 倍） | **完全一致** |
| **FastSAM 分割输入尺寸** | `[384, 640]` FP16 | **`[736, 1280]` FP16** | **完全一致** |
| **伪语义标签容量** | `8,192`（全尺寸下第 6,566 帧即耗尽） | **`32,767`**（[labels-32767.yaml](../../../archive-backup/new-system/261130/config/labels-32767.yaml)） | 对齐官方 `30,000` 级大标签空间 |
| **在线选中帧图像 CLIP** | 关闭（`false`） | **开启（`true`）**：OpenCLIP `ViT-L-14` (`openai`, 768D) | **完全一致** |
| **在线描述文本句向量** | 关闭（留空 `""`，建图后离线算 ViT-B/16） | **开启**：在线 `Sentence-T5-XL`（768D, FP16） | **完全一致** |
| **特征融合模式 (`feature_type`)** | `CLIP`（仅离线 512D 文本向量） | **`BOTH`**（768D 图像 `ViT-L-14` + 768D 文本 `Sentence-T5-XL`） | **完全一致** |
| **Hydra 在线对象合并** | **0 次**（无在线特征且关联策略未生效） | **实时触发 1,047 次**（`1,205 → 158` 个前景物体节点） | **完全打通并实测生效** |
| **区域摘要大模型** | 本地 `Qwen3-4B`（GGUF） | 本地 `Qwen3-4B`（GGUF，`llama-server`） | 仅将云端 `gpt-5-nano` 本地化替换 |

---

## 2. 使用了多少张显卡？各卡显存与算力实测明细

本次全流程共使用了 **5 张物理 RTX 4090 显卡**（每张总显存 `24,564 MiB`）：
- **建图阶段（`mapping`）**：独占 **4 张完全空闲的物理显卡（GPU `1, 4, 5, 7`）**（启动前基线均为 `15 MiB`），采用「1 张前端分割追踪卡 + 3 张并行慢线程语义与双特征编码卡」架构。
- **后处理区域摘要阶段（`postprocess`）**：调用常驻在 **第 5 张显卡（物理 GPU `3`）** 上的本地 `Qwen3-4B-Q4_K_M` 服务生成 9 个区域的摘要。

![5 张 RTX 4090 显存占用时序曲线](../../../archive-backup/new-system/261130/figures/gpu_vram_telemetry_261130.png)

### 2.1 各物理显卡实测数据汇总表（1.5s 间隔连续采样 4,114 次）

数据来源：[gpu_summary_mapping.json](../../../archive-backup/new-system/261130/full-9940/telemetry/gpu_summary_mapping.json) · [gpu_summary_postprocess.json](../../../archive-backup/new-system/261130/full-9940/telemetry/gpu_summary_postprocess.json)

| 物理 GPU | 承担模块与加载模型 | 启动前基线显存 | 本任务进程峰值显存 | 整卡总峰值显存 | 峰值 GPU 利用率 | 平均 / 峰值功耗 | 峰值温度 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GPU 1** | 前端流式分割与多目标追踪：`FastSAM-x` (`736×1280` FP16) + `BoT-SORT` (`clip_general.pt` ReID) | `15 MiB` | **`3,650 MiB`** (`3.56 GiB`) | `3,668 MiB` | `41 %` | `42.5 W` / `121.4 W` | `42 °C` |
| **GPU 4** | 慢线程 `GroundingWorker-0`：`DAM-3B` + OpenCLIP `ViT-L-14` + `Sentence-T5-XL` | `15 MiB` | **`14,500 MiB`** (`14.16 GiB`) | `14,518 MiB` | `100 %` | `49.5 W` / `320.3 W` | `50 °C` |
| **GPU 5** | 慢线程 `GroundingWorker-1`：`DAM-3B` + OpenCLIP `ViT-L-14` + `Sentence-T5-XL` | `15 MiB` | **`15,246 MiB`** (`14.89 GiB`) | `15,264 MiB` | `100 %` | `41.6 W` / `298.0 W` | `51 °C` |
| **GPU 7** | 慢线程 `GroundingWorker-2`：`DAM-3B` + OpenCLIP `ViT-L-14` + `Sentence-T5-XL` | `15 MiB` | **`15,904 MiB`** (`15.53 GiB`) | `15,922 MiB` | `100 %` | `46.4 W` / `354.4 W` | `47 °C` |
| **GPU 3** | 后处理本地区域摘要服务：`llama-server` (`Qwen3-4B-Q4_K_M.gguf`, `-c 8192`) | `4,065 MiB` | **`4,030 MiB`** (`3.94 GiB`) | `4,065 MiB` | `93 %` | `53.6 W` / `279.1 W` | `41 °C` |
| **合计（5 卡）** | **全尺寸建图（4 卡）+ 本地大模型摘要（1 卡）** | — | **`53,330 MiB` (`52.08 GiB`)**<br>*(建图 4 卡合计 `49,300 MiB` = `48.14 GiB`)* | **`53,437 MiB`** (`52.18 GiB`) | — | — | — |

### 2.2 显存开销关键结论（回答“为什么第一期单卡不得不关掉在线特征”）

1. **单个在线全模型语义 Worker 峰值即达 `14.5 ~ 15.9 GiB`**：在单个 `GroundingWorker` 进程内同时加载 `DAM-3B`（视觉语言描述生成）+ OpenCLIP `ViT-L-14`（768D 图像特征）+ `Sentence-T5-XL`（768D 句向量），在多掩码批处理峰值时单进程显存高达 **`15,904 MiB`**。
2. **单张 24 GB 显卡无法兼顾全尺寸推理与实时排空**：若把前端 `FastSAM 736×1280 + BoT-SORT`（`3,650 MiB`）、单个 `GroundingWorker`（`15,904 MiB`）和本地 `Qwen3-4B`（`4,030 MiB`）全部塞进同一张 `24,564 MiB` 的显卡，仅静态加总就已达 **`23,584 MiB`（96.0% 显存）**，极易在长批次推理时触发 CUDA OOM；而且全尺寸 `1280×720` 共产生 **3,068 条提示轨迹（9,049 条总修正记录）**，靠 1 个 Worker 会产生严重队列积压，而本次用 **3 张语义卡并行** 在第 9,940 帧结束时实现了 **`0` 积压（`pending_prompted_ids: 0`）**。

---

## 3. 在线对象合并（Online Object Merging）实测验证与原理解析

### 3.1 实测结果：成功执行 **1,047 次** 在线对象合并！

审计文件：[online-merge-audit.json](../../../archive-backup/new-system/261130/full-9940/map/online-merge-audit.json)

- **Khronos 前端原始提取的前景物体节点数（`unmerged_object_nodes`）**：**`1,205` 个**
- **Hydra 后端在线合并后保留的前景物体节点数（`merged_object_nodes`）**：**`158` 个**
- **Hydra 后端实时应用的在线对象合并次数（`online_object_merges_applied`）**：**`1,047` 次**（收敛率 **86.9%**）
- **合并依据**：三维有向包围盒（OBB）空间相交 **且** `BOTH` 双特征（768D `ViT-L-14` 图像向量 + 768D `Sentence-T5-XL` 句向量）余弦相似度 $\ge 0.5$（实测合并对相似度集中在 **`0.82 ~ 0.92`**）。
- **离线二次复核零遗漏**：建图结束后，后处理 C++ `cluster_places` 对生成的场景图再次运行对象合并检查时，日志（[cluster_places.log](../../../archive-backup/new-system/261130/full-9940/semantics/cluster_places.log)）明确输出 `Merged 0 nodes (158->158)`，证明所有应当合并的重复观测物体已经在**在线建图阶段 100% 合并完毕**。

真实在线合并样例（节选自 [online-merge-audit.json](../../../archive-backup/new-system/261130/full-9940/map/online-merge-audit.json#L2-L52)）：

| 被吸收的重复节点 (`from_node`) | 合并入的主节点 (`to_node`) | 源语义 ID → 目标语义 ID | 在线双特征余弦相似度 (`BOTH`) |
| --- | --- | --- | ---: |
| `O(0)` | `O(3)` | `56 → 146` | `0.8775` |
| `O(10)` | `O(3)` | `125 → 146` | `0.8737` |
| `O(12)` | `O(3)` | `48 → 146` | `0.8591` |
| `O(1)` | `O(14)` | `12 → 140` | `0.8404` |
| `O(2)` | `O(14)` | `14 → 140` | `0.8948` |
| `O(7)` | `O(5)` | `100 → 35` | `0.8503` |
| `O(11)` | `O(5)` | `130 → 35` | `0.8921` |
| `O(13)` | `O(6)` | `5 → 66` | `0.8215` |

### 3.2 为什么此前独立 Python 模式在线合并为 0？本次如何彻底打通？

除了第一期主动关闭在线 CLIP / 句向量之外，我们在本次复现排查中还发现并修复了独立 `hydra_python` 模式下阻断在线合并的 **3 个底层机制断层**（所有修复均封装在 `261130/` 自包含插件与配置中，未污染上游仓库）：

1. **独立 `hydra_python` 缺少实时特征回传通道**：官方 ROS 版通过 `RosMetaDataListener` 订阅慢线程特征话题，而离线 `PythonPipeline` 只有在 C++ Hydra 停机落盘后才由 Python 把特征补写进 JSON，导致建图期间 C++ 后端 `DaaamLabels` 查不到任何特征（得分为 0）。本次编写了原生 C++ 插件 [file_metadata_sync.cpp](../../../archive-backup/new-system/261130/native/file_metadata_sync.cpp)（编译为 [libdaaam_metadata_sync.so](../../../archive-backup/new-system/261130/native/libdaaam_metadata_sync.so)），在每次 Hydra 后端自旋时增量同步 `live-features.json` 到 `unmerged.metadata["features"]` 与 `dsg.graph->metadata["features"]`。
2. **`hydra.yaml` 中 `VirtualConfig` 语法导致策略静默回退**：原配置写成标量 `strategy: NearestNode`，而 `config_utilities` 解析 `VirtualConfig<AssociationStrategy>` 需要字典 `{type: NearestNode}`，标量写法被静默忽略并回退到默认的 `SemanticNearestNode`（仅允许**相同**伪语义 ID 的节点合并，而 DAAAM 不同轨迹分配的是不同伪 ID，永远不会匹配）。
3. **Khronos 物体节点 `is_active` 生命周期与内置 `NearestNode` 冲突**：实测核对发现，Khronos 前端提取的 `KhronosObjectAttributes` 节点在内存中始终保持 `is_active = true`，而 Hydra 内置 `NearestNode` 硬编码只把 `!is_active` 节点放进候选 KD-Tree，导致在线候选池为空。我们在 [file_metadata_sync.cpp](../../../archive-backup/new-system/261130/native/file_metadata_sync.cpp#L22-L55) 中注册了 `KhronosNearestNode` 关联策略（检索空间近邻并将新分配的重复节点合并入更早建立的主节点），使 `UpdateObjectsFunctor` 在建图过程中实时完成全部 1,047 次合并。

---

## 4. 全量建图与区域聚类产物对比（第一期 vs 本次 `261130`）

![全尺寸 3D 彩色网格与 9 个双特征聚类区域总览](../../../archive-backup/new-system/261130/figures/map_overview_261130.png)

| 指标项 | 第一期半尺寸单卡版 (`640×360`) | 本次全尺寸多卡版 (`1280×720`, `261130`) | 说明与产物文件 |
| --- | --- | --- | --- |
| **四项帧完整性计数** | `9,940 / 9,940 / 9,940 / 9,940` | **`9,940 / 9,940 / 9,940 / 9,940`** | 输入 / Python 处理 / Hydra 接收 / 原生融合 100% 对齐（[end-to-end-report.json](../../../archive-backup/new-system/261130/full-9940/map/end-to-end-report.json)） |
| **三维表面网格 `mesh.ply`** | `864,314` 顶点 / `1,182,281` 面片 | **`892,246` 顶点 / `1,229,541` 面片**（`110.91 MB`） | 全尺寸深度投影带来更细腻的几何表面细节（[mesh.ply](../../../archive-backup/new-system/261130/full-9940/map/hydra_output/backend/mesh.ply)） |
| **提示语义轨迹完成率** | `3,028 / 3,028`（100%） | **`3,068 / 3,068`（100%，0 缺失）** | 含背景共生成 `3,456` 条有效英文描述、`3,454` 组完整 768D+768D 双特征 |
| **前景物体节点数 (`OBJECTS`)** | `1,226` 个（0 次在线合并，含大量重复框） | **`158` 个**（原始 `1,205` 个，经 **1,047 次在线合并**去重） | 同一物体多次重访不再堆叠大量冗余节点 |
| **背景语义片段 (`BACKGROUND_OBJECTS`)** | `2,174` 个 | **`3,628` 个** | 全尺寸 `1280×720` 下远景与细小设施分割更丰富 |
| **可通行路网节点 (`TRAVERSABILITY`)** | `4,312` 个地点 | **`2,760` 个地点**（其中 **`2,601` 个归入语义区域，覆盖率 94.2%**） | 连通整个园区闭环步道 |
| **相机轨迹节点 (`AGENTS`)** | `2,118` 个 | **`2,062` 个** | Layer 2 机器人/相机历史轨迹节点 |
| **高层区域节点 (`ROOMS` + `B(0)`)** | `10` 个区域（离线单特征聚类） | **`9` 个区域 `R(0)~R(8)` + `1` 个顶层建筑节点 `B(0)`** | 基于在线 `ViT-L-14 + Sentence-T5-XL` 双特征持久同调聚类 + 本地 `Qwen3-4B` 摘要（[region_summaries.json](../../../archive-backup/new-system/261130/full-9940/semantics/region_summaries.json)） |
| **最终五层场景图规模** | `328 MB` | **`240.96 MB`**（共 **`8,618` 个节点、`9,821` 条边**） | 在线合并消除了千余个冗余前景物体网格后体积更紧凑（[clustered_dsg_with_summaries.json](../../../archive-backup/new-system/261130/full-9940/semantics/clustered_dsg_with_summaries.json)） |
| **多模态检索索引** | `3,069 × 512`（仅文本 CLIP） | **`3,454 × 768` 图像向量 + `3,454 × 768` 句向量** | [retrieval-index.npz](../../../archive-backup/new-system/261130/full-9940/semantics/retrieval-index.npz) |
| **总耗时拆分** | 建图 `22.5 min`（半尺寸点云轻量） | 流式前端+语义排空 **`54.4 min`**（`3.08 FPS`）+ 全尺寸点云融合与全局 PGMO 双次保存 **`62.7 min`** + 区域聚类与 Qwen 摘要 **`1.1 min`** | 总计 `118.2 min`（[summary-261130.json](../../../archive-backup/new-system/261130/full-9940/summary-261130.json)） |

---

## 5. `new-system/261130/` 目录结构说明

```text
new-system/261130/
├── README.md                           # 本说明与实验报告文档
├── run_261130.py                       # 一键多卡建图 + 后处理 + GPU 显存采样总入口
├── config/
│   ├── pipeline.yaml                   # 全尺寸 1280×720 + 在线 ViT-L-14 + Sentence-T5-XL 多卡配置
│   ├── hydra.yaml                      # Hydra + Khronos + 在线特征同步与 KhronosNearestNode 合并配置
│   ├── cluster-both.yaml               # 双特征（BOTH）持久同调区域聚类配置
│   ├── labels-32767.csv                # 32,767 色唯一伪语义颜色映射表
│   └── labels-32767.yaml               # 32,767 伪语义标签空间定义
├── native/
│   ├── file_metadata_sync.cpp          # 在线特征同步 + KhronosNearestNode + 合并审计 C++ 插件源码
│   └── libdaaam_metadata_sync.so       # 编译好的 Hydra 动态加载插件
├── scripts/
│   ├── prepare_fullres_dataset.py      # 从 realsense.bag 导出 9,940 帧对齐去畸变 1280×720 RGB-D
│   ├── prepare_fullres_motion.py       # 生成 9,940 帧 1280×720 相机运动补偿光流掩码
│   ├── generate_labelspace.py          # 生成 32,767 唯一伪语义标签表脚本
│   ├── pipeline_261130.py              # 多卡建图与实时特征流式同步主程序
│   ├── postprocess_261130.py           # 双特征区域聚类 + 层级构建 + 本地 Qwen3-4B 区域摘要脚本
│   └── gpu_monitor.py                  # 多 GPU 显存 / 利用率 / 功耗 / 子进程 PID 连续采样器
├── figures/
│   ├── gpu_vram_telemetry_261130.png   # 5 张 RTX 4090 全程显存时序图
│   └── map_overview_261130.png         # 全尺寸三维网格与 9 个聚类区域俯视/三维总览图
├── dataset-1280x720/                   # 9,940 帧 1280×720 RGB-D + 内参 + DROID 世界系位姿
├── motion-evidence-1280x720/           # 9,940 帧 1280×720 运动掩码与统计报告
├── smoke-180/                          # 180 帧 4 卡冒烟验证完整产物与显存记录
└── full-9940/                          # 9,940 帧全尺寸 5 卡完整运行产物
    ├── summary-261130.json             # 建图 + 后处理 + 5 卡显存监控总汇总表
    ├── telemetry/                      # gpu_samples_*.jsonl 与 gpu_summary_*.json 原始监控数据
    ├── map/
    │   ├── dsg.json                    # 含在线合并结果与 9,049 条特征的场景图
    │   ├── online-merge-audit.json     # 1,047 次在线对象合并逐对明细与相似度审计
    │   ├── corrections.yaml            # DAM 物体描述与观测历史记录
    │   └── hydra_output/backend/mesh.ply # 89.2 万顶点 / 123.0 万三角面片三维彩色网格
    └── semantics/
        ├── clustered_dsg_with_summaries.json # 最终五层 4D 场景图（含 9 个区域与 Qwen 摘要）
        ├── region_summaries.json       # R(0)~R(8) 区域摘要与代表性证据物体列表
        └── retrieval-index.npz         # 3,454 条双模态（768D 图像 + 768D 文本）检索索引
```

---

## 6. 交互式地图展示网页（与第一期 `全期地图-20260813_152548.html` 同款界面）

已将本次 `1280×720` 全尺寸多卡建图产物导出为完整的四标签页交互式网页（由 [build_web_viewer_261130.py](../../../archive-backup/new-system/261130/scripts/build_web_viewer_261130.py) 生成），包含全部 **158 个去重前景物体**的双语名称、缩略图、`1280×720` 原图橙框局部放大、三维包围框、原生节点 JSON 详情，以及 **2,760 个小地点 → 9 个区域 `R(0)~R(8)`** 的多视角画面与摘要联动：

- **本地 8766 服务访问地址**：`http://localhost:8766/guide/全期地图-20260813_152548-261130全尺寸版.html`（对应文件：[全期地图-20260813_152548-261130全尺寸版.html](../../../daaam-runtime/multi-session-20261031/technical-guide/全期地图-20260813_152548-261130全尺寸版.html)）
- **`261130` 目录内独立归档副本**：[full-9940/web/全期地图-20260813_152548-261130全尺寸版.html](../../../archive-backup/new-system/261130/full-9940/web/全期地图-20260813_152548-261130全尺寸版.html)

![一眼看懂小地点是什么、有什么用](../../../archive-backup/new-system/261130/figures/small_places_explained.png)

---

## 7. 一键复跑命令

```bash
# 1. 180 帧快速多卡验证（约 2.5 分钟）
/home/jialianzheng/.venvs/daaam/bin/python -u /home/jialianzheng/park-memory/new-system/261130/run_261130.py \
  --output /home/jialianzheng/park-memory/new-system/261130/smoke-verify \
  --cv-gpu 1 \
  --grounding-gpus 4,5,7 \
  --max-frames 180 \
  --drain-timeout 180

# 2. 全部 9,940 帧全尺寸多卡复现（4 张建图卡 + GPU 3 本地 Qwen3-4B 服务）
/home/jialianzheng/.venvs/daaam/bin/python -u /home/jialianzheng/park-memory/new-system/261130/run_261130.py \
  --output /home/jialianzheng/park-memory/new-system/261130/full-run \
  --cv-gpu 1 \
  --grounding-gpus 4,5,7 \
  --drain-timeout 3600
```
