# DAAAM 园区巡检事件记忆（`261202-gaijin`）修改过程与错识根因全记录

本文档完整记录自 **2026-12-02 至 2026-12-04** 对一期全尺寸建图数据（`20260813_152548`）及 `new-system/261202-gaijin` 离线事件记忆系统的全部迭代修改过程、典型错误识别根因排查、调优结论与前后量化对比。

---

## 一、核心指标演进总览

| 阶段 / 版本 | Live 物体实体 | 事件记忆（Delta） | 合并后长椅数 | VLM 复核数 / 规则兜底 | 不可移动 / 可移动 | `unclassified` | 关键变化 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **0. `261130` 全尺寸基线** | 238（含人/碎片） | 0 | 10+（重复分裂） | 0 / 238 | 未区分 | — | 原始 FastSAM + DAM-3B，人/衣物/车灯混在物体中 |
| **1. `261202` 规则初版** | 191 | 69（全 `human_activity`） | 5（含 2 伪长椅） | 0 / 191 | 51 / 140 | 65 | 剔除人/衣物/车零件；合并长椅；引入 `mobility`（全规则兜底） |
| **2. VLM 试跑 v1（紧贴框 + 消防置顶）** | 193 | 69 | 2 | 171 / 22 | 152 / 41 | 26 | 暴露 DAM 旧描述锚定偏置 & 消防词排前导致 44 个 `fire_hydrant` 过报 |
| **3. VLM 试跑 v2（橙框上下文 + 反向规则）** | 178 | 74 | 2 | 156 / 22 | 131 / 47 | 51 | 暴露“严禁猜成消防栓”触发反向注意力偏置（粉红大象效应） |
| **4. VLM 试跑 v3（中性提示词，先 VLM 后合并）** | 183 | 71 | 4 | 161 / 22 | 149 / 34 | 42 | `003708 / 011413` 纠偏成功；但暴露“先 VLM 后合并”导致同把长椅裂回 3 点 |
| **5. 当前正式版（先合并再 VLM + 交互拆事件）** | **179** | **71**（69 活动 + 2 交互） | **2（全部真实长椅）** | **158 / 21** | **149 / 30** | **41** | 长椅彻底收拢为 2 把；`307542` 自动拆出人-物交互事件；剔除 `车门踏板` |

---

## 二、完整修改过程时间线

### 1. 规范确立与架构落地（12-02）
* 更新 [DAAAM事件记忆设计.md](../../261201-episode/DAAAM事件记忆设计.md)（第 2.1、2.2、3.3、7 节）：
  * 明确 **物体节点严格去“人”**，所有含人行为与动态可移动物体运动一律归入 **事件记忆（Delta）**；
  * 为所有物体增加 `mobility_initial / mobility / mobility_changed / mobility_reason / mobility_method` 属性；原本 `immovable` 物体若发生实质 3D 位移，更新属性并触发高优先级 `immovable_object_moved` 特殊事件；
  * 梳理一期 4 类典型物体质量问题（长椅半截过分割、同把长椅 4 点重复、车灯/衣物碎片、中式消防柜漏检）与改进路线。
* 修正 [README.md](../README.md) 中旧路径 `D=new-system/261202-codex-gaijin` → `D=new-system/261202-gaijin`，编写 [NEXT_STEPS.md](NEXT_STEPS.md)，跑通全部 27 项单元测试。

### 2. 261202 交互式巡检网页与人工审核闭环（12-03）
* 新增 [build_web_viewer_261202.py](../../../../new-system/261202-gaijin/build_web_viewer_261202.py)，发布交互式巡检网页 `全期地图-20260813_152548-261202改进版.html`（复用 `261130` 1280×720 底图网格与 60 FPS 离屏缓存，新增「⑤ 事件记忆」标签页、可移动性徽章、全宽巡检总览栏）。
* **修复合并节点缺缩略图问题**：原合并长椅 `307617` 选主节点时落在仅有整帧（`frame_context`）的第 5218 帧；现改为遍历所有合并成员，按 `mesh_projection_crop > position_projection_crop > frame_context` 优先选取带橙框高清裁剪图（自动命中兄弟节点 `307036` 第 839 帧）。
* **打通网页审核结果直存服务器**：在 [`serve_temporal_scene.py`](/home/jialianzheng/daaam-tools/serve_temporal_scene.py) 新增 `GET/POST /api/review-261202` 接口，网页点击「✅ 正确 / ✂️ 过分割 / ❌ 误识别」或填写备注回车即原子落盘到 [verification/human-review.json](../../../../new-system/261202-gaijin/verification/human-review.json)，后端可直接读取核查。
* **修复 `8766` 后台服务日志管道断开问题**：重启服务时将 stdout/stderr 重定向至 `/tmp/serve_temporal_scene_8766.log`，避免会话切换后 `RemoteDisconnected`。
* **优化页面布局**：将右侧「安全与对象详情」面板（`.panel.detail`）改为与地图齐高的独立滚动区（`align-items: start` + `overflow-y: auto`），消除左栏与地图下方的大片空白。

### 3. 本地多模态 VLM 部署与 4 轮实战调优（12-04）
* **本地模型部署**：核查本机仅有纯文本模型与英文 `DAM-3B`，无中文 VLM；从 ModelScope 下载 [`Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf` + `mmproj-F16.gguf`](../../../../daaam-runtime/models/Qwen2.5-VL-7B-Instruct-GGUF)（共 6.04 GB），通过本机支持 `--mmproj` 的 `llama-server` 部署在空闲 RTX 4090 **GPU 1（端口 `8799`）**，单张复核耗时 ~0.4–0.6 秒。
* **调优结论 1（去旧描述锚定偏置）**：第 1 轮把旧 DAM-3B 英文描述一起送进提示词，导致 VLM 在模糊帧（如 `011413`）直接顺着旧描述附和“暗色木椅”。改为**纯视觉盲测（不喂旧描述）**后，锚定幻觉立即消失。
* **调优结论 2（带 1.45× 周边上下文的橙框图）**：纯紧贴裁剪框（如 `307060` 仅 `141×54` 像素）缺乏地面/墙面上下文，VLM 难以辨认物体和固定方式。在 [baseline.py](../../../../new-system/261202-gaijin/baseline.py) `_crop()` 中改为导出带 `1.45×` 周边环境 + 3px 橙色定位框的裁剪图后，识别准确率大幅提升（`003708` 直接 OCR 读出“停车不随意 做中国好司机”）。
* **调优结论 3（消除提示词列表偏置与“粉红大象效应”）**：把 `fire_cabinet / fire_hydrant` 放类别列表最前，或写“严禁猜成消防栓”等负面规则，都会让 4-bit 7B 模型反向关注消防栓并过报 40+ 个。精简为**完全中性的先描述后分类格式（`what_i_see → name_zh → class_name → mobility → reason`）**后，偏置明显收敛。
* **调优结论 4（先合并再挑最佳图 VLM 复核 + 固定设施常识校准）**：原先在 `merge_objects` 之前对每个零碎观测单独跑 VLM，导致同一把长椅的边角帧（`006625` 第 5231 帧）被误判成灭火器、另一帧（`001596`）被判成 `movable`，从而把原本合并好的 1 把长椅重新拆成 3 个点。现调整 [baseline.py](../../../../new-system/261202-gaijin/baseline.py) 为**先同类空间合并 → 再选组内最佳高清带框成员送 VLM 复核**，并在 [object_quality.py](../../../../new-system/261202-gaijin/object_quality.py) 中对 `_FIXED` 固定设施类别强制校准 `immovable`。
* **调优结论 5（人-物共存自动一分为二 + 碎片拦截 + 严格筛选）**：
  * 当 VLM 在静态物体框内看到人（如 `307542` 第 4467 帧“坐在长椅上的女人”）时，[baseline.py](../../../../new-system/261202-gaijin/baseline.py) 保留干净的纯物体节点（标题屏蔽人称词，显示为 `园区长椅`），同时自动生成一条关联该物体 ID 的 **`human_object_interaction`** 事件写入事件记忆；
  * 在 [object_quality.py](../../../../new-system/261202-gaijin/object_quality.py) 增加 VLM 中文名车辆/衣物碎片兜底拦截（成功剔除 `#1 车门踏板 307277`）；
  * 修复 [build_web_viewer_261202.py](../../../../new-system/261202-gaijin/build_web_viewer_261202.py) 筛选按钮按旧英文描述正则匹配的问题，全部改为严格按 `o.class_name` 筛选。

---

## 三、典型错误识别案例与根因清单

| 案例 / 节点 ID（帧号） | 原错误表现 | 根本原因 | 当前状态 / 后续对策 |
| --- | --- | --- | --- |
| **`003708`（第 1860 帧）** | 旧版误识为「石制长椅 (`bench`)」 | 英文 `DAM-3B` 不识中文牌，把井盖 + 蓝色 A 字牌几何臆想成石板长椅 | **已修复**：VLM 纠偏为 `temporary_sign (movable)`（临时标牌） |
| **`011413`（第 9456 帧）** | 旧版误识为「暗色木椅 (`bench`)」 | 室内大理石前台与暗色墙角被 `FastSAM` 切块，`DAM-3B` 幻觉成长椅 | **已修复**：VLM 实看为大理石墙面，已从 Live 实体剔除 |
| **`307617 / 307036 / 006625 / 001596`** | 同把长椅裂成 3～4 个点；主节点缺缩略图 | ① 主节点 `307617` 仅保留整帧未优先借用兄弟高清图；② 先 VLM 后合并导致边角帧 `006625` 误判灭火器、`001596` 误判 `movable` 拆散聚类 | **已修复**：先合并再挑 `307036` 第 839 帧高清图复核，4 节点稳定合为 1 把 `immovable` 长椅 |
| **`307542`（第 4467 帧）** | 物体卡片标题显示为「长椅上的女人」 | 人-物共存帧中 VLM 把人写进 `name_zh`，且未同步拆出人物交互事件 | **已修复**：物体侧保留纯物体 `园区长椅 (immovable)`；事件侧自动生成 `human_object_interaction` 并关联 `307542` |
| **`307277`（第 2959 帧）** | VLM 看出是“车门踏板”却仍留在 `bench` | VLM `name_zh` 写对但 `class_name` 输出异常，且 `vehicle_fragment` 词表原缺“车门踏板” | **已修复**：新增 VLM 中文名碎片拦截并补齐词表，已剔除 |
| **`308128`（第 8830 帧）等模糊植物/杆件** | **人工已标 `wrong`**：绿色植物叶丛被 VLM 误判为「灭火器 (`fire_extinguisher`)」 | ① 上游无类别 `FastSAM` 把灌木丛/墙角/路面色块切成了伪物体节点；② `Qwen2.5-VL-7B-Q4_K_M`（4-bit 量化 7B）面对低清模糊局部图存在把竖长/红暗模糊块猜成 `fire_extinguisher` 的残余偏置 | **待根治**：① 短期结合网页 [human-review.json](../../../../new-system/261202-gaijin/verification/human-review.json) 人工标错清单做批量纠偏/过滤或换更高精度 VLM（BF16/32B）；② 根本解决需推进上游 **开放词汇检测（GroundingDINO / YOLO-World）+ SAM2** 替换无类别 `FastSAM`，从源头不再切出草丛/树枝碎片 |

---

## 四、相关文件索引

* 核心代码：[baseline.py](../../../../new-system/261202-gaijin/baseline.py)、[object_quality.py](../../../../new-system/261202-gaijin/object_quality.py)、[run.py](../../../../new-system/261202-gaijin/run.py)、[build_web_viewer_261202.py](../../../../new-system/261202-gaijin/build_web_viewer_261202.py)
* 网页服务接口：[`serve_temporal_scene.py`](/home/jialianzheng/daaam-tools/serve_temporal_scene.py)（`GET/POST /api/review-261202`）
* 数据与审计产物：
  * 当前一期正式账本：[verification/phase1/memory.sqlite3](../../../../new-system/261202-gaijin/verification/phase1/memory.sqlite3)（旧纯规则版备份：[verification/phase1-rule-only-backup](../../../../new-system/261202-gaijin/verification/phase1-rule-only-backup)）
  * VLM 逐条原始复核日志：[verification/vlm-review-phase1.jsonl](../../../../new-system/261202-gaijin/verification/vlm-review-phase1.jsonl)
  * 网页人工审核直存记录：[verification/human-review.json](../../../../new-system/261202-gaijin/verification/human-review.json)


---

## 五、上游替换 `GroundingDINO-tiny + SAM2.1-B` 与全量一期重建（12-05 ～ 12-06）

### 1. 本地 `SAM2.1-B` 部署与 5 帧难帧验证（12-05）
* 下载 `sam2.1_b.pt`（161.9 MB）至 [`daaam-runtime/models/sam2/sam2.1_b.pt`](../../../../daaam-runtime/models/sam2/sam2.1_b.pt)，通过 [verify_gdino_sam2_frames.py](../../../../new-system/261202-gaijin/verify_gdino_sam2_frames.py) 在 5 张一期典型难帧（`8859 / 8830 / 2680 / 1860 / 1546`）上实测 `OpenVocabularySAM2`，发布可视化对比页 `gdino-sam2-preview.html`。
* **4 项上游清洗优化**（[object_quality.py](../../../../new-system/261202-gaijin/object_quality.py)）：
  1. 新增 `MAPPING_VOCABULARY` 剔除占半屏的 `building / tree` 大背景框，并限制非人类最大框占比 `max_box_area_ratio = 0.45`；
  2. 置信度阈值收紧至 `0.32`，加上跨类别 NMS（`cross_class_nms_iou = 0.6`）消除同一柜体/标牌多重套框；
  3. 启用 `subtract_humans = True`，从物体掩码中扣除人物掩码，防止坐姿女士点云融进长椅网格；
  4. 新增 BoT-SORT 适配（[pipeline_gdino_sam2.py](../../../../new-system/261202-gaijin/pipeline_gdino_sam2.py)）：将通过 `0.32` 门槛的 GroundingDINO 分数映射到 `[0.75, 0.99]` 以通过 BoT-SORT 默认 `new_track_thresh = 0.7`，并设为跨类别追踪（`cls = 0`）防止相邻帧类别微抖拆断轨迹。

### 2. 全量 9,940 帧建图 v1 → 关键 Bug 定位 → v2 提速 4.5 倍重建（12-05 ～ 12-06）
* **v1 全量建图（`phase1-gdino-sam2-9940`，07:47–11:27，耗时 3.66 小时，稳态 `0.76 FPS`）**：
  * **成果**：上游实现 `0` 人类节点、`0` 车辆零件碎片，7,307 帧人物框独立分流至 `humans-detected.jsonl`。
  * **人工巡检暴露的重大 Bug**：地图上出现 `140` 个超出灰黑 8m 底图的散点（最远 `76.4 m`），且第 839 帧长椅飘偏到路外 `12.4 m`。
  * **1 行代码根因定位**：DAAAM 源码 `orchestrator.py:826` 执行 `combined_mask[mask] = track_id` 时要求 `mask` 必须为 `dtype=bool`；v1 误返回了 `dtype=np.uint8`（0/1 整数），被 NumPy 当成整数行索引（只写入第 0、1 行天空像素），导致 Hydra 前景 `OBJECTS (2,0)` 仅 7 个节点，625 个物体全掉进没有 3D 网格的 `BACKGROUND_OBJECTS (2,2)`！
* **v2 全量重建（`phase1-gdino-sam2-v2-9940`，耗时仅 `48.7 分钟`，稳态 `3.77 FPS`）**：
  * 修复 `dtype=bool` 掩码 + 新增 **`≤ 8.5 m` 深度前置门控**（跳过地图外远景框）+ **物体与人物框单次 `SAM2` 批处理**；
  * **效果**：总耗时比 v1 **提速 4.5 倍**（甚至快于旧版 `FastSAM` 的 `1.95 小时 / 3.08 FPS`）；前景 `OBJECTS (2,0)` 恢复至 **`115` 个**（含 100 张原生 `mesh_depth_crop`）；最远点距路线从 `76.4 m` 收拢至 **`10.8 m`**，第 839 帧长椅精准回归 `[22.32, -26.61, -1.10]`。

### 3. 巡检网页升级与第二轮人工审核错识根因（12-06）
* [build_web_viewer_gdino_sam2.py](../../../../new-system/261202-gaijin/build_web_viewer_gdino_sam2.py) 与 [build_web_viewer_261202.py](../../../../new-system/261202-gaijin/build_web_viewer_261202.py) 同步新增 **「📦 框选错误 (`bad_box`)」** 按钮、备注栏直存服务器、`Qwen3-4B` 全量中文译文缓存（[verification/gdino-sam2-zh-cache.json](../../../../new-system/261202-gaijin/verification/gdino-sam2-zh-cache.json)）以及 `381 / 381` 完整「场景图原生记录」详情表。
* **人工审核暴露的 2 类园区专属错识与修复**：
  1. **银色金属灭火器箱误判（`306987`，第 1657 帧）**：园区高频设施为“银色不锈钢矩形金属箱，内放灭火器，正面贴红色灭火器标识”，VLM 误称为“红色的灭火器 (`fire_extinguisher`)”；现已写入园区先验，统一归为 **`fire_cabinet`（不可移动）** 并规范中文描述；
  2. **室外双圆口金属分类垃圾箱误判（`001163` 第 2680 帧、`306985` 第 1533 帧）**：垃圾箱正面的两个圆形投口被 VLM 误看成“红色/黑色紧急按钮 (`emergency_sign`)”；现已补充 `trash_can / furniture` 词表并写入园区先验，同时将 `DAM-3B` 像素掩码英文描述作为弱参考线索，防止 `306975`（井盖）被猜成路锥、`001710`（金属护栏）被猜成长椅。
