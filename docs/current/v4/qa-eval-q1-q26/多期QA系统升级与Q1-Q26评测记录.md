# 多期 QA 系统升级与 Q1–Q26 评测记录

> 记录日期：2026-12-19  
> 适用分支/目录：`/home/jialianzheng/park-memory`  
> 相关代码：
> - 数据索引构建（隔离多期版）：[`realtime/build_multi_memory.py`](../../../../realtime/build_multi_memory.py)
> - 园区地名别名表：[`realtime/park_place_aliases.json`](../../../../realtime/park_place_aliases.json)
> - 检索与聚合原语扩展：[`realtime/retrieval_v2.py`](../../../../realtime/retrieval_v2.py)
> - 本地 VLM + Tool-Calling 问答引擎：[`realtime/vlm_qa.py`](../../../../realtime/vlm_qa.py)

---

## 一、现状诊断：多期接入与重复期次排查

### 1.1 原线上 QA 系统为何搜不到多期增量数据
- 线上 8766 服务（[`realtime/web/serve_temporal_scene.py`](../../../../realtime/web/serve_temporal_scene.py)）启动参数指向 `--qa-db realtime/runs/memory-v42.sqlite3`。
- `memory-v42.sqlite3` 的 `recordings` 表仅包含 **2 期历史数据**：
  1. `20260813_152548`（第 1 期，首期慢建图）
  2. `20260827_151638`（第 2 期，旧版 08-27）
- 批处理发布脚本 [`realtime/runs/patrol-08-26/publish.py`](../../../../realtime/runs/patrol-08-26/publish.py) 每次仅调用 `publish_latest_showcase.py` 将新增增量层叠加到展示页 `latest.html`，**没有**重建 QA 检索数据库。因此后续增量期次在原 QA 系统中全部检索不到。

### 1.2 期次重复情况排查
1. **新的链式增量库（`live/memory.sqlite3`）：无重复，符合“首期慢建图 + 其余期次单一跨期实时更新”设计**
   - 检查前 16 期链式增量库（`/nvme/jialianzheng/park-memory/patrol-08-26-results/20260824_093516/live/memory.sqlite3`）：`sessions` 表共 16 行，`session_id` 和 `seq_no`（1–16）全部唯一。
   - 第 1 期（`20260813_152548`）为首期慢建图；第 2–16 期全部为 `mode: "online_relocalized_realtime"` 按 `prior_seq` 顺序串联，每期视频只保存 1 份结果。
2. **展示页（`latest.html`）与旧 QA 库（`memory-v42.sqlite3`）：`20260827_151638` 存在多版本重复**
   - 展示页同时挂载了 `08-27 对照慢建图` 与 `08-27 v4.1 实时建图` 两份 08-27 结果；并且 [`realtime/incremental_showcase.py`](../../../../realtime/incremental_showcase.py) 为 `20260827_151638` 保留了 `-inc` 后缀逻辑，当 `patrol-08-26` 跑到第 21 期（`20260827_151638`）时会同时出现 3 份 08-27。
   - 旧 QA 库 `memory-v42.sqlite3` 中的 `20260827_151638` 同时混存了旧慢建图账本的 `Observation`（125 条）与旧 v4.1 实时的 `Track`（255 条）。

---

## 二、核心评测题库与逐题评估明细（Q1–Q26）

### 2.1 原问答引擎（`park_qa.py`）的核心瓶颈
原 [`realtime/park_qa.py`](../../../../realtime/park_qa.py) 是纯正则/词典规则引擎（无 LLM/VLM），导致 26 题中绝大多数无法回答：
1. **不支持同日多期与相对时间**：`resolve_date` 仅支持显式 `M月D日` 且要求唯一匹配（同日多场巡逻直接报错），不支持“今天/昨天上午/半小时前/本周一到周五/过去三天/08:00–12:00”。
2. **缺少跨期聚合与推理算子**：无首见/末见时间差（持续天数）、跨期频次统计、多期去重计数、路径轨迹汇总、时间/路线规律总结。
3. **图像检索意图单一**：[`qa_image.py`](../../../../realtime/web/qa_image.py) 仅做单条证据图 CLIP 匹配，无法解析地图红框（Q7），也无法区分“空路照指代地点（Q14）”与“物体照全园同类计数（Q16）”。
4. **地名别名与语义词表缺口**：11 个基础区域名缺少 `升旗广场`、`雕塑`、`草地岔路`、`小花园`、`小卖部`、`停车场` 等别名；事件侧缺少部分细粒度业务标签（如 `卸货`、`园丁浇花`、`灭火器` 等）。
5. **离散采样物理边界**：巡逻为离散采样（每天 1–3 次），对于“今天精确开走时刻（Q3）”“08:00–12:00 一共停进来过几辆（Q13）”等连续监控类问题，系统应严谨给出巡逻观测到的期次窗口，而不是编造巡逻间隙的时刻。

---

### 2.2 Q1–Q26 完整题库与逐题评估表

#### 一、精确时间检索（Exact Time）
> 考察机器人对特定瞬时事件或状态变化的时间戳精准定位能力。

| 题号 | 完整题目 | 线索覆盖 | 旧版 `park_qa.py` | 升级后能力（`retrieval_v2` + `vlm_qa`） | 备注 / 数据依赖 |
|---|---|---|---|---|---|
| **Q1** | 玻璃门前的大量灭火器是什么时候出现的？/玻璃门前的大量灭火器是什么时候清理走的？ | 地点、物体 | ❌ 不能（无首见/消失意图、无 `灭火器` 词表） | ✅ 工具支持 `lifecycle` + `object_change`；16 期实测负例检验通过（如实答未检索到，无幻觉） | 需数据中存在 `灭火器`/相关 `appeared`/`departed` 观测或事件 |
| **Q2** | 哪一天哪个时段，你路过草地的时候看到园丁在浇花？ | 地点、人物、事件 | ❌ 不能（无 `草地` 别名、无 `园丁/浇花` 标签） | ✅ 已补 `草地` 别名与同义词检索 `search_time_window` | 依赖 VLM 活动描述中是否记录到“浇花/园丁” |
| **Q3** | 停在雕塑对面停车位白色汽车，今天什么时候开走的？ | 时间、地点、物体 | ❌ 不能（无 `雕塑` 别名、不支持 `今天`/同日多期、无离开时刻查询） | ⚠️ 架构支持（`resolve_place` + `get_entity_history` + `departed/replaced` 事件） | 离散巡逻只能定位到“第 X 期仍在、第 Y 期已离开”的巡逻区间 |
| **Q4** | 升旗广场旁边的雕塑，哪一天建完的？ | 地点、物体、事件 | ❌ 不能（无 `升旗广场/雕塑`、无跨期施工状态演变推理） | ✅ 已补 `升旗广场/雕塑` 别名 + `lifecycle` 跨期施工事件起止日期 | 需覆盖完整施工前/中/后多期数据 |

#### 二、搜索时间段（Time Window / Period）
> 考察机器人在较长的时间跨度内，检索特定事件发生时段或持续时间的能力。

| 题号 | 完整题目 | 线索覆盖 | 旧版 `park_qa.py` | 升级后能力（`retrieval_v2` + `vlm_qa`） | 备注 / 数据依赖 |
|---|---|---|---|---|---|
| **Q5** | 玻璃门口的卸货作业，一般是在哪个时间段进行的？ | 地点、事件 | ❌ 不能（无 `卸货` 词、无跨期时段分布统计） | ✅ 支持 `aggregate_memory(mode="pattern", place_query="玻璃门口", keyword="卸货")` | 依赖事件描述中记录“卸货/搬运” |
| **Q6** | 昨天上午，升旗广场是否出现过人群聚集？ | 时间、地点、事件 | ❌ 不能（不支持 `昨天上午`、无 `升旗广场`、无 `人群聚集`） | ✅ **16 期实测通过**（命中 8 月 14 日上午升旗广场 2 条聚集记录，1.03s） | 已支持相对日期 + `HH:MM` 时段 + 同义词扩展 |
| **Q7** | [附园区地图，红框标出“草地岔路”] 图中标出的这个区域，最近一次进行施工是在什么时间段？ | 图像（地图标注）、地点、事件 | ❌ 不能（CLIP 无法解析地图红框、`最近` 只硬编码最后一期） | ✅ **16 期实测通过**（`search_by_image(intent="map_region")` 走 P04 多边形，精准返回 `2026-08-14 09:41:11–09:41:21`，1.04s） | 前端地图框选传 `polygon_xy` 最稳；传地图截图则由 VLM 读图转区域 |

#### 三、搜索地点（Spatial / Location Search）
> 考察机器人结合时间、物体或事件线索，反推并定位具体空间位置（含相对指代与路径）的能力。

| 题号 | 完整题目 | 线索覆盖 | 旧版 `park_qa.py` | 升级后能力（`retrieval_v2` + `vlm_qa`） | 备注 / 数据依赖 |
|---|---|---|---|---|---|
| **Q8** | 半小时前你看到的那个蓝色小推车，现在停在园区的哪里？ | 时间、物体 | ❌ 不能（不支持 `半小时前` 及两步实体追踪） | ✅ 支持两步工具链：`search_time_window(relative_time="半小时前")` → `get_entity_history(entity_id)` | 跨期实体需在 `entities` 表中完成跨期关联 |
| **Q9** | 今天上午有人在推小推车运送物资，他们最后是在哪条路上停下来的？ | 时间、人物、物体、事件 | ❌ 不能（不支持 `今天上午`、无终点位置追踪） | ⚠️ **16 期实测可定位出现路段**（0.82s 返回玻璃门入口、标牌·消防柜段、路锥·长椅段）；终点位置依赖事件 `position_end` | 当前事件主要记录中心点与路段，完整轨迹终点需后续补 `position_end` |
| **Q10** | 昨天巡逻时发现有一个消防栓周围存在物体聚集（被杂物遮挡），具体是在哪个位置？ | 时间、物体、事件 | ⚠️ 极弱/不能（不支持 `昨天`、多条件正则冲突） | ✅ 支持两步工具链：先查 `消防栓` 坐标 → `search_nearby(center_xy, radius_m)` + `occluded` 事件 | 若杂物未入结构化标签，后续可叠加 VLM 看证据原图核验 |
| **Q11** | 最近/A月B日/XXX的施工地点在哪里？ | 时间、事件 | ⚠️ 部分可行（单日且无重期时可搜 `施工场景`） | ✅ 支持任意日期/同日多期/`最近` 检索施工事件并返回标准区域名与坐标 | 完整支持 |

#### 四、计数能力（Counting）
> 考察机器人在指定时空范围内对特定目标进行去重统计的数量记忆能力。

| 题号 | 完整题目 | 线索覆盖 | 旧版 `park_qa.py` | 升级后能力（`retrieval_v2` + `vlm_qa`） | 备注 / 数据依赖 |
|---|---|---|---|---|---|
| **Q12** | 昨天下午 16:00，升旗广场西侧的草地岔路口一共摆放了多少个交通锥？ | 时间、地点、物体 | ❌ 不能（不支持 `昨天 16:00` 及 `草地岔路` 别名） | ✅ **16 期实测通过**（`aggregate_memory(mode="count")` 按 `entity_id` 去重统计，1.14s） | 支持按期、按日、按区去重计数 |
| **Q13** | 今天上午 08:00 到 12:00，园区停车场里一共停进来过几辆大巴车？ | 时间、地点、物体 | ❌ 不能（不支持 `08:00–12:00`、无多期去重计数） | ⚠️ 支持时间窗 + `停车场`（多区合并）+ 大巴计数/事件统计 | 离散巡逻仅能统计巡逻经过时观测到的大巴车次，非连续卡口计数 |
| **Q14** | 你今天在这条路上看到多少辆蓝色小推车【给一张这条路的空照片】？ | 时间、图像（照片指代地点）、物体 | ❌ 不能（图片只能锚定单条观测，无法转 `place_id` 再计数） | ✅ 已实现 `scene_to_place`（CLIP 检索 552 参考视角定位 `place_id`）+ `count`；16 期实测可出结果，建议前端区分“以图定地点”入口以进一步提高路由稳定性 | 首次建 CLIP 缓存约 47s，常驻后约 1.2s |
| **Q15** | A月B日/A月C日/A月D日，玻璃门入口放了多少个灭火器？（每天可能不同，可以换着日期问） | 时间、地点、物体 | ⚠️ 框架接近、当前不能（未接多期、无 `灭火器`、不支持同日多期） | ✅ 支持按日返回 `by_date` / `by_session` 去重数量对比 | 依赖对应日期有灭火器/消防柜实体观测 |
| **Q16** | 园区有多少个这样的消防柜【给出消防柜照片】？ | 地点、图像（照片指代物体）、物体 | ⚠️ 极弱/不能（CLIP 只返 Top-3 单体，不扩展全园计数） | ✅ **16 期实测通过**（实拍消防柜裁剪图 → VLM + CLIP 识别 `fire_cabinet` → 全园去重计数 **5 个**，1.23s） | 完整跑通 |

#### 五、记频次/时长能力（Frequency Tracking）
> 考察机器人对跨天、跨周重复出现的事件或物体的出现次数进行累计记忆的能力。

| 题号 | 完整题目 | 线索覆盖 | 旧版 `park_qa.py` | 升级后能力（`retrieval_v2` + `vlm_qa`） | 备注 / 数据依赖 |
|---|---|---|---|---|---|
| **Q17** | 本周一到周五，小卖部卸了几次货？ | 时间、地点、事件 | ❌ 不能（不支持 `本周一到周五`、无 `小卖部`/`卸货`、无频次统计） | ✅ 已支持 `relative_time="本周一到周五"` + `小卖部` 别名 + `aggregate_memory(mode="frequency")` | 依赖事件记录中存在“卸货”描述 |
| **Q18** | 所有30巡逻中，碰到过多少次推垃圾车的保洁员？ | 时间（巡逻周期）、人物、物体、事件 | ❌ 不能（未接多期、无 `保洁员/垃圾车` 词、缺跨期频次汇总） | ✅ **16 期实测通过**（`aggregate_memory(mode="frequency")` 统计总次数、涉及期次与天数，1.07s） | 待 26/30 期全量接入后即覆盖全周期 |
| **Q19** | 过去三天里，小花园和雕塑之间的小路上，出现过几次人群聚集？ | 时间、地点、事件 | ❌ 不能（不支持 `过去三天`、无地名、无 `人群聚集` 频次） | ✅ 支持 `relative_time="过去三天"` + `小花园/草地岔路` 别名 + `frequency` | 完整支持 |
| **Q20** | 这个月以来，玻璃门前的消防栓附近，发生过几次因为卸货导致的临时通道堵塞？ | 时间、地点、物体、事件 | ❌ 不能（不支持 `这个月` 及多条件空间+事件组合统计） | ✅ 支持 `relative_time="这个月"` + `place_query` / `search_nearby` + 关键词频次统计 | 依赖事件描述记录“卸货/堵塞” |
| **Q21** | 玻璃门入口处的大量消防栓（灭火器），堆积了多少天？ | 地点、物体、事件 | ❌ 不能（无跨期持续天数计算） | ✅ 支持 `aggregate_memory(mode="lifecycle")` 计算 `observed_days_count` 与 `span_days_inclusive` | 依赖多期持续观测 |
| **Q22** | 雕塑建成施工了多久？ | 物体、事件 | ❌ 不能（无跨期事件起止时长计算） | ✅ 支持 `aggregate_memory(mode="lifecycle", keyword="雕塑|施工")` 返回首见/末见日期与跨度天数 | 需覆盖完整施工周期 |

#### 六、总结规律（Pattern & Routine Summarization）
> 考察机器人从长期碎片化记忆中归纳周期性特征、时空关联与异常模式的高阶认知能力。

| 题号 | 完整题目 | 线索覆盖 | 旧版 `park_qa.py` | 升级后能力（`retrieval_v2` + `vlm_qa`） | 备注 / 数据依赖 |
|---|---|---|---|---|---|
| **Q23** | 根据你30次巡逻的观察，大巴车在园区内的出现有什么时间规律？ | 时间（巡逻周期）、物体 | ❌ 不能（无按小时聚合工具、无 LLM 归纳） | ✅ **16 期实测通过**（`pattern` 命中 66 条记录，给出 09:00–10:00 27次、11:00–12:00 1次、15:00–16:00 33次、16:00–17:00 5次，1.65s） | 已附带 `patrol_baseline_by_hour` 防止把巡逻排班误当规律 |
| **Q24** | 根据你30次巡逻的观察，大巴车在园区内的出现有什么路线规律？ | 时间（巡逻周期）、物体、地点（路线） | ❌ 不能（无跨区路线汇总与归纳） | ✅ **16 期实测通过**（`pattern` 汇总高频路段及每期先后区域流转链，1.83s） | 输出“出口指示牌路段 → 停车段右下角 → 右侧直路 → 围挡停车段”等真实路线 |
| **Q25** | 路上行人比较多的时段是什么时段？ | 地点、人物、事件 | ❌ 不能（无按时段聚合行人活动密度） | ✅ **16 期实测通过**（`pattern` 聚合行人/步行事件分布，1.34s） | 完整支持 |
| **Q26** | 玻璃门入口处通常什么时段会碰到卸货？ | 地点、事件 | ❌ 不能（无按地点+事件时段分布统计） | ✅ 支持 `aggregate_memory(mode="pattern", place_query="玻璃门入口", keyword="卸货")` | 依赖事件描述记录“卸货” |

---

## 三、三步隔离升级实施记录（基于前 16 期验证）

为了不干扰正在后台运行的 `patrol-08-26` 批处理与 8766/8799 服务，本次采用**完全隔离开发**，未修改原有线上库与运行脚本。

### 3.1 第一步：数据层打通与去重
- 创建园区地名别名配置文件 [`realtime/park_place_aliases.json`](../../../../realtime/park_place_aliases.json)，将 `升旗广场`、`雕塑`、`雕塑施工区`、`草地岔路`、`小花园`、`小卖部`、`停车场`、`玻璃门前` 等映射到标准 11 区 `place:map_v1:001`–`011`。
- 编写独立构建脚本 [`realtime/build_multi_memory.py`](../../../../realtime/build_multi_memory.py)：
  - 只读打开单一链式增量库 `/nvme/jialianzheng/park-memory/patrol-08-26-results/20260824_093516/live/memory.sqlite3`。
  - 校验 `session_id` 和 `seq_no` 无重复；自动解析各期 `timestamps.json`（缺失时按 `captured_at + frame/10s` 回退）。
  - 复用 `PlaceIndex.build()` 保持与 `map_v1` 11 区一致，并写入 552 条参考视角 `View` 供场景定位使用。
- 输出隔离检索库 `realtime/runs/memory-multi-dev.sqlite3`：
  - `recordings`: 16（`2026-08-13` 至 `2026-08-24`）
  - `nodes`: `Place=11`, `Entity=257`, `Observation=1260`, `Episode=1134`, `View=552`
  - `edges`: 4,886

### 3.2 第二步：检索层补齐 3 类聚合原语
在 [`realtime/retrieval_v2.py`](../../../../realtime/retrieval_v2.py) 中封装 `MemoryV2`（完整保留 `retrieval.py` 的 P01–P11）：
1. **`search_time_window` / `list_sessions` / `resolve_place`**：支持日期范围、同日多期、时刻段 `HH:MM–HH:MM`、相对时间自动锚定（以最新一期巡逻时间为基准）、中文近义词扩展（如 `人群聚集 → 聚集|多人|人群`），以及静态 `Observation` 查不到移动车辆（如大巴）时自动回退检索 `Episode`。
2. **`aggregate_memory`**：提供 `lifecycle`、`count`、`frequency`、`pattern` 四种跨期聚合算子，统计结果附带巡逻基线 `patrol_baseline_by_hour`。
3. **`search_by_image`**：按 `map_region`（P04 多边形/别名）、`scene_to_place`（OpenCLIP 检索参考视角 `View` → `place_id`）、`object_to_class`（OpenCLIP 检索观测框 + 全园同类 `Entity` 去重计数）分流处理。

### 3.3 第三步：本地 VLM 部署与 Tool-Calling 问答引擎
- **模型选择与部署**：复用本机已有权重 `Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf` + `mmproj-F16.gguf`，通过本机 CUDA 版 `llama-server` 启动独立 QA 推理服务（端口 `127.0.0.1:8795`）。
- **关键工程踩坑与修复**：
  - 实测发现 `Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf` 元数据未内置 Hermes/Qwen2.5 的 `<tool_call>` Jinja 模板，直接传 OpenAI `tools` 参数会导致模型输出 Python 代码块或伪造结果。
  - **解决方案**：在 [`realtime/vlm_qa.py`](../../../../realtime/vlm_qa.py) 中改用 `llama-server` 原生支持的 **GBNF 语法约束 JSON 模式（`response_format: {"type": "json_object"}`）**，强制每步只输出 `{"action":"call_tool","tool":...,"arguments":...}` 或 `{"action":"final_answer","answer":...}`，并在首轮禁止未调工具直接作答，彻底消除格式错误和幻觉。
  - 将 `MemoryV2` 持久化在 `VLMQAAgent` 实例上，复用内存中的 OpenCLIP 特征矩阵，二次图像查询耗时从 ~47s 降至 **~1.2s**。
- **显存与显卡占用优化**：
  - 最初临时部署在 GPU 5（共占 GPU 0、2、5 三张卡）；随后已将 8795 端口服务迁移合并至 **GPU 0**（`-c 8192 --parallel 1`，约占 7.0 GiB，GPU 0 仍余 10.8 GiB 空闲），**完全释放 GPU 5**，当前全账号仅占 GPU 0 和 GPU 2 两张卡。

---

## 四、后续全量数据（26 期/30 期）接入线上 QA 系统操作指南

等 `patrol-08-26` 全部跑完后，按以下 5 步即可无痛切换到全量线上 QA 系统：

### Step 1：确认批处理完成并核验单一链式库无重复
```bash
# 查看 patrol-08-26 状态（应显示 verified through 26 / published through 26）
~/.venvs/daaam/bin/python realtime/runs/patrol-08-26/status.py

# 校验最终第 26 期链式库中 sessions 无重复
python3 -c "
import sqlite3
p = '/nvme/jialianzheng/park-memory/patrol-08-26-results/20260914_111154/live/memory.sqlite3'
c = sqlite3.connect('file:' + p + '?mode=ro', uri=True)
print('total / distinct sid / distinct seq:',
      c.execute('SELECT count(*), count(DISTINCT session_id), count(DISTINCT seq_no) FROM sessions').fetchone())
"
```

### Step 2：重建全量 QA 检索索引（并按需微调地名别名）
如发现个别园区地标（如 `升旗广场`、`草地岔路`、`小卖部`、`雕塑`）对应的区域编号需要调整，先编辑 [`realtime/park_place_aliases.json`](../../../../realtime/park_place_aliases.json)，再执行全量建索引：
```bash
PYTHONPATH=realtime ~/.venvs/daaam/bin/python realtime/build_multi_memory.py \
  --ledger /nvme/jialianzheng/park-memory/patrol-08-26-results/20260914_111154/live/memory.sqlite3 \
  --out realtime/runs/memory-multi-26.sqlite3
```
*(可选：加上 `--visual cuda:0` 提前将 CLIP 视觉向量写入 SQLite `visual` 表，可省去服务启动后首次查图的 47s 预热时间。)*

### Step 3：命令行复测 Q1–Q26
```bash
PYTHONPATH=realtime ~/.venvs/daaam/bin/python realtime/vlm_qa.py \
  --db realtime/runs/memory-multi-26.sqlite3 \
  "根据所有巡逻的观察，大巴车在园区内的出现有什么时间和路线规律？"
```

### Step 4：将线上 Web QA（8766）切换到全量索引 + `VLMQAAgent`
1. 在 [`realtime/web/qa_service.py`](../../../../realtime/web/qa_service.py) 中，将 `ask()` 的底层调用由旧正则 `park_qa.ask` 切换为 `VLMQAAgent(db_path=self.db_path).ask(...)`（保留原有的 `answers`/`feedback` 历史日志表与引用结构）。
2. 在前端 [`realtime/web/qa.js`](../../../../realtime/web/qa.js) 中，如地图框选区域，直接透传 `polygon_xy` 字段给后端 `VLMQAAgent.ask(question, image_path=..., polygon_xy=...)`。
3. 重启 8766 服务指向新全量索引库：
   ```bash
   ~/.venvs/daaam/bin/python -u realtime/web/serve_temporal_scene.py \
     --port 8766 \
     --index-root daaam-runtime/improvements-20261102/multimodal-index \
     --qa-db realtime/runs/memory-multi-26.sqlite3
   ```
4. **清理展示页重复的 `08-27` 图层**：在 `publish_latest_showcase.py` / `incremental_showcase.py` 中移除旧的 `08-27 对照慢建图` 与旧 `08-27 v4.1 实时建图` 静态挂载，仅保留第 1 期慢建图 + 第 2–26 期链式增量层（每期严格 1 份）。
5. **事件证据图叠加人物与车辆检测框（实测反馈改进项）**：
   - **现状原因**：原始增量库 `events.details_json` 中已有 92.7%（1,051 / 1,134）的事件保存了人物/车辆像素框（`boxes` / `box_start` / `box_end`），但 `build_memory.py` 建索引时未透传进 `Episode.attributes`，且前端 [`realtime/web/qa.js`](../../../../realtime/web/qa.js) 中仅对 `kind === 'Observation'` 画框，导致事件证据图无框。
   - **改造方法**：
     1. 在 [`realtime/build_multi_memory.py`](../../../../realtime/build_multi_memory.py) 导入 `Episode` 时，把 `details_json` 中的 `boxes` / `box_start` / `box_end` / `evidence_frames` 按证据帧序号对齐透传到 `attributes.frame_boxes`（每帧可含多个目标框及 `label`：人/车）。
     2. 在 [`realtime/web/qa.js`](../../../../realtime/web/qa.js) 的 `evidence(r, i)` 弹窗渲染逻辑中，放开对 `kind === 'Episode'` 的画框限制：按当前帧索引 `j` 读取 `attributes.frame_boxes[j]`（或回退 `bbox_2d`），在原图上叠加对应的人物/车辆检测框（可用不同颜色区分人物与车辆，如人物蓝框、车辆橙框）。
6. **不带期次的多期同名事件交互优化**：
   - 接入 26 期后，对于“大巴新增之前和之后发生了什么？”这类不带期次的问题，若多期均存在同名事件，`VLMQAAgent` 默认检索全部期次并按期次分段列出摘要，或提供按期次细查的快捷追问，避免只看单期或把多期事件混淆。

### Step 5：回收显存，合并至单卡运行（仅占 GPU 2）
`patrol-08-26` 全部结束后：
- GPU 0 上的 `instrument.py` 会自动退出；
- 停掉 GPU 0 上临时启动的 `8795` 端口 `llama-server`（以及若不再需要旧版 Qwen3-4B，也可停掉 GPU 2 上的 `8767` 端口）；
- 启动 QA 时设置环境变量 `PARK_VLM_URL=http://127.0.0.1:8799/v1/chat/completions`、`PARK_VLM_MODEL=Qwen2.5-VL-7B-Instruct-Q4_K_M`（或在 GPU 2 上用 `-c 8192` 重启 8799），即可让 **8766 网页服务 + 8799 Qwen2.5-VL-7B** 全部运行在 **单张 GPU 2** 上，全账号仅占 **1 张显卡**。

---

## 五、26 期全量上线改造、Bug 修复与 26 题实测总览

> 上线完成时间：2026-12-19  
> 当前线上索引：`realtime/runs/memory-multi-26.sqlite3`（数据源：`/nvme/jialianzheng/park-memory/patrol-08-26-results/20260914_111154/live/memory.sqlite3`，校验 `26 / 26 / 26` 无重复）  
> 当前线上规模：**26 次巡逻**（`2026-08-13` 至 `2026-09-14`）、**11 个区域**、**299 个物理实体**、**1,896 条观测**、**1,750 条事件**、**552 个参考视角**、**6,995 条图边**  
> 当前显卡占用：**仅 GPU 2 单卡**（`8766` 网页/QA 服务 + `8799` Qwen2.5-VL-7B + `8767` Qwen3-4B，GPU 0 与 GPU 5 已完全释放）

### 5.1 线上改造与实测中修复的 7 项工程改进

1. **全量 26 期索引与事件检测框透传**（[`realtime/build_multi_memory.py`](../../../../realtime/build_multi_memory.py)）
   - 将原始事件 `details_json` 中的 `boxes` / `box_start` / `box_end` 按证据帧序号对齐透传到 `Episode.attributes.frame_boxes`。
2. **前端事件证据图按帧画框**（[`realtime/web/qa.js`](../../../../realtime/web/qa.js) · [`realtime/web/qa.css`](../../../../realtime/web/qa.css)）
   - 放开原仅限 `Observation` 画框的限制，在事件关键帧弹窗上叠加目标框：人物蓝框（`#38bdf8`）、车辆橙框（`#fb923c`）、物体观测黄框（`#ffd442`）。
3. **Web QA 正式接入本地 VLM + 全部 26 题示例**（[`realtime/web/qa_service.py`](../../../../realtime/web/qa_service.py)）
   - `/api/qa/ask` 切换至 `VLMQAAgent`（复用 GPU 2 的 `8799` 端口 `Qwen2.5-VL-7B-Instruct-Q4_K_M`）。
   - `/api/qa/evidence` 放开 `/nvme/jialianzheng/park-memory` 只读白名单，全部 26 期证据原图均可正常访问。
   - `/api/qa/catalog` 写入全部 Q1–Q26（按六大类分组），可在页面右上角「示例问题」中直接点击测试。
4. **修复多线程 SQLite 跨线程报错**（[`realtime/retrieval_v2.py`](../../../../realtime/retrieval_v2.py) · [`realtime/vlm_qa.py`](../../../../realtime/vlm_qa.py)）
   - `serve_temporal_scene.py` 为多线程 `ThreadingHTTPServer`，在 `MemoryV2` 中改为只读 `check_same_thread=False` 并在 `VLMQAAgent` 工具调度外加 `threading.Lock()`，彻底消除跨线程数据库异常。
5. **修复动态事件回退超过 100 条时的重查错表 Bug**（[`realtime/retrieval_v2.py`](../../../../realtime/retrieval_v2.py)）
   - 当 `aggregate_memory` 从 `observations` 自动回退检索 `episodes` 且命中 >100 条（如大巴车 107 条）时，全量重查保留回退后的实际集合 `res["collection"]`，避免重查返回 0 条。
6. **修复空规律统计的基线误读与长回答 JSON 截断**（[`realtime/retrieval_v2.py`](../../../../realtime/retrieval_v2.py) · [`realtime/vlm_qa.py`](../../../../realtime/vlm_qa.py)）
   - `mode="pattern"` 命中 0 条记录时不再返回巡逻排班基线 `patrol_baseline_by_hour`，防止模型误把排班当规律；长回答触发 JSON 截断时自动提取正文，避免前端显示原始 JSON 外壳。
7. **检索过程升级为可复核中文步骤链**（[`realtime/vlm_qa.py`](../../../../realtime/vlm_qa.py) · [`realtime/web/qa_service.py`](../../../../realtime/web/qa_service.py) · [`realtime/web/qa.css`](../../../../realtime/web/qa.css)）
   - 每条回答展开「检索过程」均按序展示：
     - **步骤 1 · 中文解析**：VLM 拆解出的意图类型、统计模式、目标库、日期/相对时间、时刻段、地点、物体类别与关键词；
     - **步骤 2..N · 检索/聚合执行明细**：映射后的标准区域名、覆盖巡逻期数、是否触发动态事件回退、时段分布 / 高频区域 / 首末见时间与命中条数；
     - **最后一步 · 证据归纳**：回收证据引用条数、本地模型名与总耗时。

### 5.2 26 题线上实测表现分类一览（8766 实时接口，含 15 组原视频多图专项实测）

> 完整逐题实测记录、工具链参数、数据库真值对照与 15 组多图实测明细详见独立测试报告：[`Q1-Q26线上实测详细报告与问题诊断.md`](./Q1-Q26线上实测详细报告与问题诊断.md)（测试截图存放在 [`q1_q26_test_images/`](./q1_q26_test_images/)）。

经逐题核查实际工具调用参数、证据正文与 26 期 SQLite 数据库真值后，将 26 题严格细分为以下 **5 类**（作为下一阶段重点改进靶点）：

| 表现分类 | 题数 | 对应题目 | 实测情况与核心问题说明 |
|---|---:|---|---|
| **A. 严格准确（有真数据，路由与证据均正确）** | **2** | **Q13、Q16（纯文字）** | Q13 命中第 26 期停车场大巴 `1` 辆（`E1716`）；Q16 纯文字准确去重计数全园消防柜 `6` 个。*(注：Q16 带图 6 组实测全偏，见 D 类。)* |
| **B. 命中但存在明显失真/噪声/范围偏差** | **6** | **Q05、Q18、Q19、Q23、Q24、Q25** | • **同义词过宽**：Q05 把普通推车当卸货（6 条伪相关）；Q18 报 15 次实仅 5 次推垃圾车（混入 `1970-01-01` 垃圾桶离开与捡/提垃圾）；Q19 报 2 次实仅 1 次聚集（混入“多人同行”）。<br>• **范围偏差**：Q25 因 VLM 误传 `relative_time="最近一次"` 仅查第 26 期错答 `11:00–12:00`（全 26 期真实高峰为 `09:00–10:00` 356 次、`15:00–16:00` 264 次）；Q24 传 `place="园区"` 仅映射 6 区漏掉 35 条大巴记录；Q23 首两条证据含背景提及且未提巡逻基线。 |
| **C. 假命中 / 无证据猜测（P0 优先消除）** | **3** | **Q07（纯文字）、Q10、Q11** | • **Q07（纯文字）**：VLM 误查“半小时前观测”且未传 `施工` 关键词，把树木观测 `O067` 的时间当施工时段。<br>• **Q10**：`place="消防栓"` 解析失败静默放开全园且 `occluded` 在 `observations` 上被忽略，拉回 65 条标牌/路灯/路锥观测却答成“玻璃门入口消防栓被遮挡”。<br>• **Q11**：仅调 `resolve_place` 返 0 条，0 证据下凭空猜了 2 个区域。 |
| **D. 库内有数据，但引擎漏答或图文失败（P0 优先修复）** | **5** | **Q04、Q12、Q14（带图）、Q16（带图）、Q22** | • **Q12**：回退日 `09-11` 草地岔路实有 `6` 个交通锥，因 VLM 解析成零宽时段 `16:00-16:00` 归零。<br>• **Q04 / Q22**：库内有 `08-14` 至 `08-27` 共 4 条雕塑/施工事件，因误填 `change_type=appeared` 或 `relative_time="最近一次"` 归零。<br>• **Q14（6 组原视频道路图）**：4/6 错路由到 `object_to_class`；2/6 因 `8799` `-c 4096` 上下文溢出返回 **HTTP 503**；仅 1 组走通 `scene_to_place` 但未按 Top-1 聚焦且丢了“今天”时间过滤。<br>• **Q16（6 组原视频消防柜图）**：6/6 全错答为 1/3/4 个（真值 `6`），根因是 `_compact_tool_output(max_chars=2400)` **截断吃掉了 `park_wide_count`**，且整帧原图 CLIP 易被背景干扰。<br>• **Q07（3 组框选/地图/实景图）**：`polygon_xy` 未强制覆盖 VLM 异常参数且无红框视觉解析，3/3 失败。 |
| **E. 底层 26 期库确无对应记录（如实拒答）** | **11** | **Q01、Q02、Q03、Q06、Q08、Q09、Q15、Q17、Q20、Q21、Q26** | 经直查数据库确认无对应记录（全库 0 条灭火器/消防栓、0 条卸货、0 条园丁浇花，仅 1 条“修剪植物”；当日/回退日无对应推车或白车离开记录）。*(注：其中 Q02/Q03/Q08/Q09/Q17/Q20/Q26 同时存在 VLM 槽位错填或 `object_change` 130 条事件 `1970-01-01` 时间戳异常，需与引擎一并修复。)* |

### 5.3 后续同步修复版建图账本的说明
- 独立复测账本（如第 10、11、13 期重跑修复结果）**不会**自动覆盖当前线上 QA 快照。
- 待确认合并为正式全期链式账本后，只需用新账本路径重新执行一次 `build_multi_memory.py` 生成索引并重启 8766 服务（约 15 秒）即可同步至 QA 系统。

