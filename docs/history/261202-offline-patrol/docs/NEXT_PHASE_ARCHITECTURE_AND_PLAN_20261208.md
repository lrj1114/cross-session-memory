# 园区 4D 记忆多期统一提取与跨期实体关联行动指南（2026-12-08）

> **核心原则**：先把**第 1 期物体提取的现存问题**彻底修好，再让后续每一期都复用同一套高质量提取管线，最后通过 `SE(3)` 对齐与跨期实体关联（Reconciliation）统一沉淀进同一套全局物体记忆库。

---

## 一、为什么要从“轻量增量仅写事件”升级为“每期同构提取 + 跨期关联”？

当前（2026-12-08）两期流程存在以下结构性短板：
1. **物体记忆层停留在第 1 期**：网页端 `build_web_viewer_gdino_sam2.py` 的 199 个物体全部来自第 1 期 [memory.sqlite3](../../../../archive-backup/new-system/261202-gaijin/verification/phase1-gdino-sam2/memory.sqlite3)，第 2 期确认新增的大巴等仅进入事件层，未回写进物体层。
2. **第 2 期扫描词表不完整**：[build_phase2_incremental.py](../../../../archive-backup/new-system/261202-gaijin/build_phase2_incremental.py) 目前仅扫描 `person` 与 4 类目标（`car` / `bus` / `bicycle` / `cart`），未覆盖 `traffic_cone`、`temporary_sign`、`barrier`、`bench`、`trash_can`、`fire_cabinet` 等 32 词表中的其余类别。
3. **跨期特征与描述不同构**：第 2 期未跑 `SAM2`、`DAM-3B` 与 `OpenCLIP / Sentence-T5` 向量提取，长期积累多期数据后，后几期物体缺少统一描述与双模态嵌入，跨期检索会断裂。
4. **成组物体“款式/类型整体更换”易漏检**：[build_cross_session_changes.py](../../../../archive-backup/new-system/261202-gaijin/build_cross_session_changes.py) 的 Track B（路锥 / 临时标牌 / 围挡）当前仅在 `|n1 - n2| >= 2` 且 VLM 认为“数量明显增减或整排撤除”时触发，像“第 1 期黄黑三角锥 → 第 2 期红色细条状路锥”这类**数量接近但外观/款式整体替换**的变化会被漏掉。

---

## 二、目标架构：每期同构提取 + 跨期实体关联（Reconciliation）

### 1. 每期独立做完整物体提取
新来的每一期视频，统一复用第 1 期的完整提取管线（`GroundingDINO-tiny` 全 32 词表 `MAPPING_VOCABULARY` + `≤ 8.5 m` 深度预门控 + `SAM2.1-B` + `BoT-SORT` + `DAM-3B` + `OpenCLIP ViT-L-14` / `Sentence-T5-XL` + `Hydra` / 后置 VLM 复核与固定设施去重）：
- 保证**每一期产出的物体属性、类别体系、自然语言描述、双模态向量 100% 同构**；
- 解决“只扫描 4 类导致第 2 期新物体漏提”的问题，也避免第 1 期建立的提取方法在后续期次被闲置。

### 2. 对齐 + 跨期实体关联（Reconciliation）
将第 $k$ 期物体库通过 `SE(3)` 刚体变换（如 `08-27 → 08-13` 中位残差 `0.81 m`）对齐到第 1 期世界坐标系后，**不能只靠“坐标近 + CLIP/T5 余弦相似度 ≥ 0.5”直接自动合并**（同车位“黑车换白车”、同路段“黄黑三角锥换红细条锥”的语义向量相似度依然很高），必须叠加跨期核查逻辑（3D 同位匹配 + 深度防遮挡 + VLM 视觉比对是否同款/同车）：

- **确认是同一个物体**（如固定消防柜、同一辆车、同款路锥组）
  → **延续原实体 ID**，在账本中追加第 $k$ 期的 `valid_interval` 与原图帧证据。
- **确认同位换新**（如换车、黄黑三角锥换成红色细条状路锥）
  → 原实体标记退场 / 被替换（`retired` / `replaced`），同时把第 $k$ 期完整提取出的新实体作为新版本或新实体**正式写入全局物体表**，并生成跨期变化事件。
- **确认全新出现**（如第 2 期空位新增大巴）
  → 直接将第 $k$ 期完整提取的实体写入全局物体表，标注首次出现期次，并同步生成 `appeared` 事件。
- **确认消失 / 仍受遮挡**
  → 通过 [change_visibility.py](../../../../archive-backup/new-system/261202-gaijin/change_visibility.py) 深度窗口排除前景遮挡后，确认为真实离开则标记原实体退场；若存在遮挡则保留原状态或标记待复核，避免误删。

---

## 三、下一步行动顺序（Prioritized Roadmap）

### 阶段 0（当前最高优先级）：先修好第 1 期物体提取的现存问题
> 在把第 1 期管线推广到第 2 期及后续所有期次之前，先集中解决第 1 期已经暴露出的提取问题，避免把上游缺陷复制到每一期。

- [ ] 梳理并逐项修复第 1 期物体提取问题（待补充具体问题清单：如漏检/误检类别、框偏移、合并过松或过紧、成组物体如路锥的表达方式等）
- [ ] 补齐对应单测（[test_baseline.py](../../../../archive-backup/new-system/261202-gaijin/test_baseline.py)）并重跑第 1 期验证，确认 199 实体质量达标

### 阶段 1：修补 Track B 成组物体的“款式/类型更换”检测
- [ ] 在 [build_cross_session_changes.py](../../../../archive-backup/new-system/261202-gaijin/build_cross_session_changes.py) 的 Track B 中，放宽仅靠 `|n1 - n2| >= 2` 的过滤，或增加组内样式/颜色一致性检查
- [ ] 在 VLM 盲审提示词中明确加入“款式/颜色/类型整体更换（如黄黑三角锥换为红色细条状路锥）”判定，并将各组 `n1/n2` 与 VLM 判定明细落盘到 JSON

### 阶段 2：第 2 期跑通同构物体提取 + 跨期实体关联入库
- [x] 对第 2 期（`20260827_151638`，5,989 帧）运行与第 1 期一致的物体提取管线，产出同构的第 2 期实体与特征（已产出 [phase2-gdino-sam2-5989](../../../../archive-backup/new-system/261202-gaijin/phase2-gdino-sam2-5989) 与 [verification/phase2-gdino-sam2/memory.sqlite3](../../../../archive-backup/new-system/261202-gaijin/verification/phase2-gdino-sam2/memory.sqlite3)，共 `155` 个 Live 物体：`73` 不可移动 + `82` 可移动，`315` 条 `source`，`155/155` 双模态特征全覆盖，含 `bus: 1`；已完成 `SE(3)` 对齐分析）
- [ ] 编写/升级跨期关联模块（`reconcile_sessions.py`），执行 `08-27 → 08-13` 的类别门控二分图匹配、VLM 复核延续、同位换新与新增入库
- [ ] 升级 [build_web_viewer_gdino_sam2.py](../../../../archive-backup/new-system/261202-gaijin/build_web_viewer_gdino_sam2.py)，在物体层支持展示所属期次、跨期状态演变（在库 / 已退场 / 换新 / 新增）及按组聚合视图
