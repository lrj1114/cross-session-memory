# 08-13 → 08-27 全量快照与 1 Hz 轻量扫描对照

以 `20260813_152548` 为坐标基准，比较同一条 `20260827_151638` 录制的全量物体快照和已保存的 1 Hz 运行。两个流程都使用原录制的位姿和 RGB-D，证据位置通过保存的 SE(3) 变换对齐。轨迹配准的 3D 中位残差为 `0.81 m`，75 分位为 `1.146 m`，`2.5 m` 内点率为 `98.33%`。[配准文件](../../../archive-backup/new-system/261202-gaijin/verification/phase1-gdino-sam2/align-0827-to-0813.json)

## 输入、产出与实测耗时

| 项目 | 第 2 期全量 3D 与语义提取 | 第 2 期轻量 1 Hz |
| --- | --- | --- |
| 处理范围 | 5,989 帧，建本期独立 DSG 和物体快照 | 全路线每 10 帧取一帧，共 599 张。结合第 1 期物体重检和 VLM |
| 物体输出 | 155 个 Live 实体、315 条来源、155 个实体均有 CLIP/T5。73 个不可移动、82 个可移动 | 12 月 7 日独立重跑筛出 30 个新增聚类候选。新增通过 0，垃圾桶待补证 2。12 月 8 日默认 JSON 记录大巴候选 3 |
| 已有物体变化 | 快照给出当前类别、坐标和来源，用两期关联与证据核查形成事件 | 12 月 7 日检查 31 个单体和 10 个密集组，自动标记换车 3、离开 1，离开待补证 2，密集组变化 0。12 月 8 日默认 JSON 自动标记换车 3，密集组变化 0 |
| 人物事件 | 随全量语义流程保存逐帧检测，可在统一口径下独立运行模块 G | 两次均为 21 段。12 月 7 日为 6 交互、15 活动，12 月 8 日为 5 交互、16 活动 |
| 耗时 | GPU 建图监测 `1,801.2 s`，约 30 分钟。另有运动掩码 `233.9 s`、后处理 `6.68 s`、建账本 `62 s`，这些记录合计约 35.1 分钟 | 12 月 7 日已有物体重检 `28.3 s`，全路轻扫 `137.7 s`，合计 `166.0 s`，约 2.77 分钟 |

全量建图监测时长约为轻量两段合计时长的 `10.9` 倍。各阶段耗时来自现有日志和独立重跑记录，覆盖范围与模型任务不同。全量管线处理完 `5,989/5,989` 帧并落盘 DSG，末尾编制报告时因采集 `manifest.json` 缺少 `width` 抛出 `KeyError`。之后独立运行的 SQLite 导入产出了 155 个实体。[全量 GPU 遥测](../../../archive-backup/new-system/261202-gaijin/phase2-gdino-sam2-5989/telemetry/gpu_summary_mapping.json) · [全量日志](../../../archive-backup/new-system/261202-gaijin/phase2-gdino-sam2-5989/mapping.log) · [一次性作业记录](../261202-offline-patrol/docs/PARK_4D_MEMORY_PROGRESS_20261208.md) · [轻量复跑记录](../261202-offline-patrol/docs/CROSS_SESSION_REVIEW_20261207.md)

以上是原始运行计数。它们保留了候选状态、生成时间和原事件 ID。同一实体可能对应多条轻量候选，2 期联合账本中的最终事件数应以追加事务和审计结果为准。[原始计数及输入 SHA-256](../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/comparison/existing-run-comparison.json)

## 关键事件复核

### 一辆大巴在 08-27 出现在这处停车区域

1. 全量账本唯一大巴为 `entity:20260827_151638:dsg:7998392938210001266`。将第 2 期位置 `[-56.8641, -62.3403, 1.4518] m` 变换到 `map_v1`，结果为 `[-50.4270, 67.9972, 0.0202] m`。原生观测在 `f3559–f3618`。
2. 12 月 8 日轻量文件在 `f3570`、`f3600`、`f3670` 形成三条大巴候选，中心分别距全量 DSG 位置 `1.962`、`4.673`、`2.662 m`。原图依次拍到同一蓝白大巴的前脸、侧面和车尾，前两帧直接落在原生观测中。三个框从左画面边缘截断，单独使用中心容易在不同车辆表面产生离散聚类。以 `f3570` 为主证据，`f3600` 为补充，归为一条 `appeared`。
3. 将全量实体中心投回 `08-13 f3360`、`f3350`，像素为 `(521,277)`、`(529,230)`，预计深度 `6.418/7.087 m`。现有 `change_visibility.py` 的约 `0.5 m` 窗口中，两帧有效深度比例均为 `100%`，比预期近 `0.60 m` 以上的有效像素均为 `0%`。原图能看到停车入口、路缘和远处已有的大巴。对应的近处位置在两张历史图均未停放目标大巴。
4. 用这两张历史图和 `08-27 f3570/f3600` 在本机重新调用 `Qwen2.5-VL-7B-Instruct-Q4_K_M`。模型对同一地点、目标是大巴、两张历史图可见、历史位置无目标大巴、两张后期图为同一目标均返回 `true`，置信度为 `high`。[逐帧原图拼接](../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/comparison/bus-comparison.jpg) · [模型输入](../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/comparison/bus-model-input.jpg) · [模型原始回包](../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/comparison/bus-model-review.json)

历史文档中被人工标待补证的 `new-bus-03210` 使用的是另一组对照帧，有前景遮挡。12 月 7 日独立重跑也没有通过的大巴新增候选。上述新证据的结论限定在 `f3350/f3360` 与 `f3570/f3600` 对应的目标位置。[旧批注及独立重跑](../261202-offline-patrol/docs/CROSS_SESSION_REVIEW_20261207.md) · [12 月 8 日轻量原始结果](../../../archive-backup/new-system/261202-gaijin/verification/phase1-gdino-sam2/phase2-0827-incremental.json)

### 换车与局部离开

| 原事件 | 独立复查 | 对账本状态的依据 |
| --- | --- | --- |
| `306986`，`f1554 → f1615` | 同一建筑入口车位附近，旧深绿 SUV 与新银色旅行车的形状、前后灯和车标均不同，背景停车线和入口对应 | 新车在第 2 期 DSG 有原生节点 `…306985`，距旧 `…306986` 约 `1.98 m`，有双图和快照证据支持换新 |
| `307028`，`f7260 → f2945` | 人工修正为两组框。近框内白色轿车对应红色大众，两框内核深度反投影相距约 `1.03 m`。远框为相邻位置，附近旧黑 SUV 的身份需结合后续帧 | 近位置换车有双图，红车未入全量快照。旧黑 SUV 的身份仍有第二期观测支持，远框须按局部位置判断 |
| `307186`，`f7344 → f3040` | 自动框选成临近的金色轿车。`08-27 f3120/f3130` 中后挂备胎黑色 SUV 的车体与号牌和 `08-13 f7344` 一致。`f3030–f3090` 里两辆车同时在画面内 | 同车本期在邻近路段仍被拍到。第二期手工框深度中心比历史中心远约 `5.79–5.89 m`，超出 `3.5 m` 自动关联门限，不能用邻近金色轿车结束旧 SUV 身份 |
| `307129`，`f5568 → f1130/f1120` | 原深色车在 `08-27` 的旧位置无近处遮挡。两历史位置窗口均有 `100%` 有效深度及 `0%` 近处前景。第 2 期向后约一米处的银色 MPV 是另一辆车 | 支持原目标离开这处位置。第二期银色 MPV `…306971` 与另一区域的一期车 `…307026` 在原图上有相同号牌及车体特征，二者 DSG 坐标相隔 `99.564 m` |
| `306967`、`307026` 旧离开候选 | `306967` 的两个深度合格视角没有得到原模型所需的双帧无遮挡离开确认。`307026` 的旧截图框偏，第二期同一银色 MPV 在别处可见 | 保留候选及来源。跨位置观测可用于实体延续复核，单次漏检或错误框不用于归档 |

双期页面的相邻车辆密集，单独比较 2D 框或者 3D 中心都可能把不同车位混进同一个事件。上表的独立判读使用原图、连续帧、位置窗口和快照来源，供本次对账本的逐条审计引用。[候选双图](../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/comparison/vehicle-comparison.jpg) · [黑 SUV 邻车误配](../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/comparison/307186-adjacent-suv.jpg) · [弯道银色 MPV 身份证据](../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/comparison/307129-307026-vehicle-identity.jpg) · [逐帧框和坐标 JSON](../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/comparison/additional-vehicle-review.json)

新调用的 Qwen 对 `306986` 和 `307028` 近框均确认同一具体车位、不同车辆，置信度为 `high`。其「原车是否在别处可见」字段均填 `true`，`306986` 的文字说明同时表示新画面看不到原车，`307028` 也未给出可信的同车特征。对 `307129`，新模型回包称两张图旧坐标可见且为空、银色车不是原车，同时声称原车仍可见却未给出位置。追问时又宣称车牌相同，和清晰原图中两辆候选车辆的号牌不符。这两份回包一并保留。独立重跑曾通过旧位置离开判定，本次新回包的字段冲突不能作为独立通过依据。[`306986` 模型回包](../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/comparison/306986-model-review.json) · [`307028` 模型回包](../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/comparison/307028-near-model-review.json) · [`307129` 投影核查回包](../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/comparison/307129-model-review.json) · [`307129` 单独身份核查回包](../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/comparison/307129-identity-model-review.json)

## 类别门控与后续运行节奏

从此次读取的两个冻结账本重算，`155` 个第 2 期快照中，`128` 个实体找得到 `XY ≤ 2.5 m` 的第 1 期最近邻，涉及 `91` 个不同旧实体。`75` 个最近邻类别相同，`53` 个类别不同，`27` 个物体在该半径无近邻。归档进展文档早先记录 `92/76/52`，本次复现以输入文件 SHA-256 标识的当前版本为准。这里衡量的是无门控最近邻的风险。用 `3.5 m` 类别门控后的禁配数量和真实身份复核另见联合账本审计。[输入及统计](../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/comparison/existing-run-comparison.json) · [旧分析](../261202-offline-patrol/docs/PARK_4D_MEMORY_PROGRESS_20261208.md)

后续采用**每期轻量扫描，按需刷新同构物体快照和空间底图**的混合节奏。日常以 1 Hz 生成候选，按空位深度、同类 RGB 重检和 VLM 复核写入主账本。停车排邻接误配或长车被切成多段时，读取原频率相邻帧补证。固定设施缺覆盖、连续出现较多待补证或新增巡检区域时，运行全量语义提取作对照。对同一 `map_v1` 的日常更新继续只读底图。大范围实体环境或巡检覆盖改造时，再评估建立新版底图。此次对比只有一条录制，能测出成本和当前漏检类型，尚不足以估计后续每期的召回率或固定全量刷新间隔。

## 复现

从仓库运行以下命令。脚本以只读方式打开两期 SQLite，读取存档产物和原始 RGB-D，将复查结果写入 `comparison/`。省略两个模型端点参数可在现有图像和几何数据上复现其余结果。

```bash
/home/jialianzheng/.venvs/daaam/bin/python -B \
  new-system/261202-gaijin/261208-cross-session-memory/comparison/compare_existing_runs.py \
  --bus-model-endpoint http://127.0.0.1:8799/v1/chat/completions \
  --vehicle-model-endpoint http://127.0.0.1:8799/v1/chat/completions
```
