# 第一期 DAAAM 到底复现了什么，位姿从哪里来

核对日期：2026-11-20（北京时间）。结论：**用第一期数据跑通了主要建图链路，并已有离线上层后处理；不能称为论文全部模块、配置与基准指标的严格完整复现。**

[论文式展示图 PNG](../../../../archive-backup/new-system/results/first-session/paper-style/paper-overview.png) · [可导出的 PDF](../results/first-session/paper-style/paper-overview.pdf) · [数据与位姿核对证据 JSON](../../../../archive-backup/new-system/results/first-session/paper-style/figure-evidence.json)。

新增：[两页可编辑 draw.io 源文件](../results/first-session/paper-style/editable/first-session.drawio) · [逐阶段执行证据](../../../../archive-backup/new-system/results/first-session/paper-style/editable/execution-audit.json)。第一页是第一期真实结果，第二页对照论文 Figure 2。后者进一步核对了选帧异常、闭环与对象合并记录，不能把“后端启动”当成“全局优化效果已复现”。

## 哪些地方用了大模型

这里把“预训练视觉模型”和“能够理解图像、生成文字的视觉语言大模型”区分开，否则容易误以为整张地图都是聊天模型生成的。

| 步骤 | 第一期间实际使用 | 模型做什么 |
|---|---|---|
| 分割 | FastSAM-x `.pt` | 视觉分割网络，产生二维掩码；不生成文字，不是LLM代理 |
| 跟踪 | BoT-SORT + CLIP ReID | BoT-SORT执行关联；CLIP把外观编码成特征，辅助判断相邻观测是否同一目标；不在这里写描述 |
| 三维融合 | Hydra/Khronos + 深度、相机标定、外部位姿 | 主要是几何投影、体素融合、三维关联和图更新；不调用语言大模型生成几何 |
| DAM描述 | 本地 DAM-3B | **实际调用了视觉语言大模型**，把选定画面及对象掩码变成文字描述；完整一期日志有原始返回文字 |
| 离线区域摘要 | 本地 Qwen3-4B-Q4_K_M | **实际另用了语言大模型**选择已存在的证据、概括区域外观；不是论文工具调用问答代理的完整实现 |

位姿的DROID-SLAM本身也有学习型视觉网络和几何优化，但它负责估计相机运动，不负责语言描述。`pipeline.yaml` 中虽然留有 `agent_model_name: gpt-5-mini`，实际 `grounding_worker: dam_multi_image` 选择了本地DAM路线，不能据配置字符串声称运行了GPT代理。日志中的 `DAM Multi-Image Agent Response` 也是DAM描述工作进程的名字，不等于论文的工具调用LLM代理。

## Figure 2 逐步核对

下表针对**历史第一期完整运行及其离线后处理**。当前 `run_first_session.py` 负责主链路，已在新目录实际重跑前120帧；它不执行完整一期离线区域后处理，也不重估DROID轨迹。

| 论文步骤 | 实际证据 | 判断与缺口 |
|---|---|---|
| A：活动窗口、分割跟踪、Khronos | FastSAM/BoT-SORT日志；原生融合9,940帧；实际网格和1,226个对象节点；原生活动窗口计时 | 主要流程已执行；本机有修改和额外保存的运动门控，不能称为纯原版逐配置复现 |
| B：提示帧选择 | `mapping-1/map/logs/AssignmentWorker-0.log` 有319条 `Optimization problem 2 status: optimal` 和对应选中帧号 | 实际执行了贪心覆盖和整数优化；本机实现优先CVXPY/GLPK_MI，日志未记录求解器回退。另有13次任务异常，不能称为无异常运行 |
| C：语义提升 | DAM-3B实际描述日志、保存图中1,202个带描述的对象节点 | 描述已执行；论文后续使用的图像CLIP + 描述Sentence-T5-xl特征组合没有按同一配置实现 |
| D：地点提取 | 实际图中4,312个 `TRAVERSABILITY` 节点，以及可通行性/地点提取原生计时 | 地点几何提取已执行；地点的描述与特征仍受本机替代配置影响 |
| E：全局优化、碎片合并 | 后端更新与因子图状态记录存在；`backend/loop_closures.csv` 只有表头；PGMO状态中 `total_lc` 最大值0，`optimize_time` 全部非有限值；对象统计 `nodes_merged` 全部0 | **不能认定论文的全局优化及重复对象语义合并已执行并验证成功**。DROID轨迹后端优化与此处场景图后端是两件事 |
| E：区域聚类及摘要 | 历史聚类/层级/摘要命令、10个区域及1个场景组织容器、`hierarchy-report.json` | **离线替代版本已执行**；不是当前新入口在线增量生成、也不是论文同特征配置 |
| 最终4D场景图 | 保存对象观测时间、地点、区域和父子关系 | 有结果图；对象身份、区域语义与时序正确性尚未独立验收。对象节点没有原生区域父节点，不应补画为已存在的边 |

13次选帧任务异常均可在该历史日志中找到 `FileLogger` 缺少 `exception` 的错误，伴随没有合格track的消息。319次有成功求解证据的任务不等于全部任务成功，也不能仅凭描述存在推断每个合格对象均已完整标注。此处保留原日志，不改写历史报告。

论文正文还介绍了F：检索增强推理（Figure 2 的A–E之外）。它让LLM调用工具检索对象、区域、时间和位置，再组织答案。论文的NaVQA、OC-NaVQA、SG3D等评测检验问答、定位、时间及任务关联能力。本项目没有按论文完整执行这些代理与基准；有一次正确读取节点时间，也不能换算成论文的问答准确率。原生计时文件另有负值等异常，不能直接拼成可靠的论文实时性能指标；完整输入准备、定位、建图与描述的端到端实时性还未证明。

### “特征配置不同”具体指什么

特征是供相似度计算的数值向量。论文组合**对象图像的CLIP特征 + DAM描述的Sentence-T5-xl句向量**，同时保留外观和语言含义。我们历史离线处理的是**DAM文字描述 → CLIP ViT-B/16文本编码器 → 512维向量**，再用于聚类/检索；没有按同样组合保存这两类特征。两种配置可能得到不同的检索结果、合并结果和区域，因此不能把论文的准确率直接当作我们的准确率。

跟踪中的CLIP ReID是另一条外观匹配数据流。用了CLIP进行跟踪，不表示已经完成C/E所需的论文特征组合。实际开关可见 `config/pipeline.yaml`：`enable_perframe_clip_features: false`、`enable_selectframe_clip_features: false`、`sentence_embedding_model_name: ''`。

### “上层区域有历史离线结果”具体指什么

“上层”指图的组织层级：很多小地点汇成一个区域，区域再挂到场景容器；不是建筑楼上。历史上在主要建图结束后，另外运行了：

```text
mapping-1/map/dsg.json
  → 计算描述文本的CLIP向量：semantics/dsg_updated.json
  → 聚类可通行地点：semantics/clustered_dsg.json
  → 添加层级：semantics/hierarchical_dsg.json
  → 本地Qwen摘要：semantics/clustered_dsg_with_summaries.json
```

4,106/4,312个地点被分到10个区域；B(0)作为1个场景组织容器。对象描述与区域的关联还用了距附近地点不超过5米的启发式规则，不能把自动区域解释成已人工确认的房间/建筑用途。主要地图和这些后处理属于同一期，但不是一个程序在同一条实时流水线上一次生成。

## 已完成与仍有差异的部分

| 部分 | 已有实际结果 | 边界或与论文的差异 |
|---|---|---|
| 第一期输入 | 9,940组RGB-D，640×360，约10Hz，995.43秒 | 源包约30Hz彩色输入每3帧取1、宽高各缩小一半；不是原始1280×720全帧重跑 |
| 相机位姿 | DROID-SLAM RGB-D优化轨迹，9,940个逐帧4×4矩阵 | 位姿由单独的定位系统提供，不是DAAAM自行从RGB-D估计；轨迹精度未独立验收 |
| DAAAM主要链路 | FastSAM、BoT-SORT/CLIP ReID、Hydra/Khronos融合、DAM描述 | 复用有历史修改的本机安装与保存的运动门控，不是干净原版的逐配置论文复现 |
| 三维重建 | 实际PLY：864,314个顶点、1,182,281个三角面 | 网格存在与帧数一致不证明表面精度、闭环精度或完整覆盖 |
| 对象与时间 | 1,226个对象层节点，其中1,202个有描述，部分含观测时间历史 | 节点含碎片；描述、身份、动态轨迹正确性未独立验收 |
| 地点与区域 | 4,312个可通行地点节点，10个自动区域，1个上层组织节点 | 采用离线文本CLIP特征和本地摘要；不是论文图像CLIP与描述句向量的完整组合。B(0)不是经验证的一栋物理建筑 |
| 问答 | 本图可以从保存的图中读取真实对象时间记录 | 没有把这次确定性读取当成执行论文LLM代理；论文NaVQA等全套基准未在此验收 |
| 实时性 | 历史报告有各阶段计时，主循环约8.65帧/秒，输入约9.99Hz | 尚未证明完整输入准备、定位、建图、描述的端到端实时性 |

官方流程和论文的模块范围分别见 [RUNNING.md](https://github.com/MIT-SPARK/DAAAM/blob/main/RUNNING.md) 和 [DAAAM论文](https://arxiv.org/html/2512.00565v1)。官方CODa示例同样从外部位姿与传感器标定得到相机变换；使用外部定位并不妨碍接入DAAAM，但必须说明来源和质量。

`run_first_session.py` 当前负责已有RGB-D/位姿到主要建图输出；本图的10个区域和场景容器来自保存的历史离线后处理。该入口不会自动重新生成这些上层后处理，所以不能把单条运行命令称为整篇论文所有步骤的一键复现。

## 位姿的真实处理过程

### 1. 从本期RGB-D估计相机运动

历史实际执行入口为 `daaam-tools/run_droid_dataset.py`，命令保存在：

`data/processed-recordings/20260813_152548/droid_trial_1-command.json`。

它读取本期旧导出的彩色图、米制深度和相机内参，使用DROID-SLAM RGB-D模式：

- 向 `Droid.track()` 输入每帧图像、深度与相机K；深度约束范围为0.25–8米。
- 本期9,940帧共保留934个关键帧。
- 调用 `Droid.terminate()` 完成后端优化及原生非关键帧轨迹补全，最终输出9,940个相机位姿；这不是简单地把934个位姿复制成9,940个。
- 不使用雷达/机体轨迹、相机IMU或人为地面高度约束估计这条DROID轨迹。
- `terminate()` 返回的变换已取逆，保存为把相机坐标点变换到世界坐标的 `T_world_camera`：`p_world = T_world_camera @ p_camera`。

输出与实际配置为 `droid-1/pose/poses.txt`、`droid-1/completed.json`、`droid-1/config.json`。本期输入640×360已经满足8像素整除，配置没有额外裁成352行。算法为每帧输出位姿不证明每帧定位都正确。

### 2. 用一个固定变换设置地图朝向与原点

后处理入口 `daaam-tools/orient_visual_world.py` 观察开头约30秒的局部地面法向，选择一个固定的“向上”方向，并将首帧位置移到原点：

```text
T_mapping_camera[i] = C_fixed @ T_DROID_camera[i]
```

**所有帧乘的是同一个矩阵。** 它旋转和平移整张地图，不修改相机之间的相对运动；没有尺度拟合、逐段压平地面或强制首尾闭合。局部地面可能有坡度，所以这种朝向选择不等价于经标定IMU验证的物理重力。

本次重新读取所有矩阵，验证：

- 最终轨迹与 `C_fixed @ 原始DROID轨迹` 的最大元素差为0。
- 相邻帧相对变换变化只在浮点误差范围内，约5.7e-14。
- 首尾相机位置相距约1.336米；这是轨迹端点间距离，不是独立测量的漂移误差。

固定变换与原记录在 `droid-world/world-orientation.json`，本次复核值在展示图的 `figure-evidence.json`。

直观上，这相当于拿起一张完整画好的路线图，将整张纸转正、挪到原点：纸上的相邻点距离和转角不变。它不是逐段把高低起伏拉平，也没有把最后一个点拖到起点。若原定位有漂移、地面重影或错误，这种整体坐标变换不会修好它们。“没有强制闭合”仅指这个坐标后处理；不等于断言DROID内部从未做过全局轨迹优化或回访约束。

### 3. 选择DROID候选并交给DAAAM

历史上另有基于雷达/机体轨迹的候选，两条候选通过覆盖率、速度和局部深度一致性规则比较。本期保存的选择结果是DROID，检查覆盖9,940帧，共比较68组局部背景深度对。这是内部启发式筛查，不是测绘真值验收，也不是用首尾距离挑选一条“看起来闭合”的路线。

DAAAM实际读取的 `droid-dataset/pose/poses.txt` 指向 `droid-world/pose/poses.txt`。现在的 `new-system/run_first_session.py` 复用这条已保存轨迹和运动门控；本次整理及120帧运行没有重新估计DROID。

## “精度仍待独立验收”是什么意思

目前验证的是程序读完输入、逐帧位姿存在、三维融合产生了结果、描述与时间可以读取。**这证明流程运行，不证明输出符合真实世界到什么程度。** 现有深度一致性筛查仍使用本系统的输入和估计，属于内部自检。

独立验收应使用未参与上述拟合的依据，例如测量距离/控制点或可信参考轨迹，检查轨迹位置和转角误差、墙面与地面重影、尺度和表面偏差；再人工核对“是否真是这个物体、回访是否被重复编号、时间记录是否正确”。在这些检查完成前，不能承诺厘米级精度、所有对象身份正确或完整覆盖。首尾相距1.336米本身不等于1.336米定位误差，因为真实首尾位置也不一定相同。

## 这张论文式图用了哪些真实数据

渲染入口：[render_paper_overview.py](../../../../archive-backup/new-system/first-session/render_paper_overview.py)。它只读已有结果，不启动任何模型：

- 左侧：本期第0、2485、4970、7455、9939张导出RGB画面。
- 中央：第一期真实网格、真实对象包围盒、`semantics/clustered_dsg_with_summaries.json` 中的地点/区域/场景组织节点及真实父子边。
- 仅为了显示，网格采样为100,000个顶点、对象框显示221个、地点到区域边显示抽样；采样不改变原数据。
- 上层节点的Z方向被抬高，形成论文式层级图；横纵位置来自原图，显示高度不代表真实楼层。
- 对象层在保存图中没有区域父节点，因此没有补画对象到区域的虚构父子边。上层是已有区域到地点、场景容器到区域的边。
- 右侧：保存的兰花对象节点 `O(7)`（语义ID48）的描述与时间历史。照片由其3D框投影到时间匹配的源图索引73得到，属于真实源画面裁剪，不是重新推理出的掩码。
- 该节点有74条记录，时间匹配到导出索引2–75，对应本段起点后0.203–7.501秒。历史元数据的frame ID比导出索引大1，因此以实际时间戳匹配，避免帧号偏一。
- 查询框直接读取这74条时间记录，没有生成或执行LLM代理推理轨迹；也不能据此证明同类兰花后来完全不可见。

## 重新生成图片

从项目根目录运行：

```bash
source daaam-runtime/activate.sh
python new-system/first-session/render_paper_overview.py \
  --output new-system/results/first-session/my-paper-style
```

输出只有三项：`paper-overview.png`（查看）、`paper-overview.pdf`（导出）、`figure-evidence.json`（数据和位姿溯源）。输出目录默认必须不存在；若有意更新此脚本生成的三个文件，可显式加 `--overwrite`。

## 可编辑 draw.io 版本

[build_drawio.py](../../../../archive-backup/new-system/first-session/build_drawio.py) 读取同一期真实网格、图和源图，生成两页 `.drawio`。第一张PNG/PDF原先由Matplotlib排版渲染，没有用图像生成模型，也没有运行新的建图/问答模型。draw.io版本是重新组织成原生文本框、节点和连线，不是把整张PNG塞进编辑器：

- 第1页：实际地图和对象框为嵌入底图；抽样360条真实父子边及其节点、标题、数据卡片、描述和查询框均为独立可编辑元素。
- 第2页：Figure 2 的A–E流程与实际执行边界。边上的流程箭头为流程关系，右侧抽样的层级父子边来自实际图。
- 源画面和密集三维几何仍是图片素材，不会变成可逐三角面编辑的draw.io形状。图片嵌在文件内，移动文件后无需依赖本机数据路径。

```bash
source daaam-runtime/activate.sh
python new-system/first-session/build_drawio.py \
  --output new-system/results/first-session/my-editable-figure
```

用draw.io桌面版或diagrams.net“打开现有绘图”，选择 `first-session.drawio`，可改字、移动节点和连线，再导出SVG/PDF/PNG。脚本验证每个连线端点都存在，并逐条比对第一页父子边确实来自原图；图中显示偏移不回写原始地图。
