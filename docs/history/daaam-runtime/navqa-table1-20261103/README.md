# DAAAM论文表1：原始NaVQA实验准备与实跑记录

用户问题（2026-11-03）：DAAAM论文表1展示的结果能不能实际跑一下？

**已经启动公开数据准备，并实跑了真实CODa前三组双目深度；尚未完成场景图和问答评分，当前没有本系统的表1分数。** 后台当前只自动执行第0段下载及其全段深度前处理，不会自动完成全部7段建图或问答。进度以[status.json](../../../../daaam-runtime/navqa-table1-20261103/status.json)及[下载状态](../../../../daaam-runtime/navqa-table1-20261103/data/CODa/download-0.json)为准。

## 1. 跑的是哪张表

本轮目标是原始NaVQA表1中 **DAAAM — DAM-3B + GPT-5-mini** 这一行，不是重跑所有基线。论文报告的All指标为：描述问答准确率0.672、位置误差33.89米、时间误差1.591分钟；这些是论文数字，**不是本机测量值**。

依据：[论文4.1节与表1](https://arxiv.org/html/2512.00565v1#S4.SS1)。论文对所有方法提供真值位姿，因此本实验不需要使用此前校园录制的视觉里程计。

特别注意：本地DAAAM默认的`eval_navqa.py`实际运行的是 **OC-NaVQA**。它使用整段前缀窗口和对象真实位置标注；截图的原始NaVQA保留Short/Medium/Long窗口，位置真值为观察者位置。不能直接运行默认脚本，就把结果命名为表1复现。依据：[官方评测说明](https://github.com/MIT-SPARK/DAAAM/blob/main/EVAL.md)、[两种数据的区别](https://github.com/MIT-SPARK/DAAAM/blob/main/data/DATA.md)。

## 2. 已完成的真实工作

| 项目 | 实际结果 |
|---|---|
| 原始题库 | 210题，7段各30题；短/中/长各70题 |
| 题型 | 71位置、67二元、33自由文本、30时间、9时长 |
| 原始时间窗口 | 已保留，未替换成OC整段窗口 |
| 第0段输入小样本 | 前3组双目图像及全部标定/位姿/时间戳，24文件已校验ZIP CRC |
| 原始输入尺寸 | 1224×1024 |
| 第0段时长 | 821.27秒，约13分41秒；8,213个时间点 |
| 输入几何检查 | 3组SIFT匹配的几何内点分别399/469/448；不是建图精度验收 |
| 原始题目目标重建 | 使用dense位姿、3秒片段和显式America/Los_Angeles时区，生成第0段30题的目标 |
| 重建验证 | 实际执行上游`form_question_jsons.py`，30题答案目标与本地重建全部一致 |
| 模型 | 从作者链接的Google Drive获取FoundationStereo 11-33-40 ViT-small，完整权重strict加载通过 |
| 深度推理 | 真正跑通第0、1、2帧，保存米制NPY和毫米PNG |

原始题目和窗口来自[ReMEmbR原始评测](https://github.com/NVIDIA-AI-IOT/remembr/blob/main/eval.md)。本地固定版本为`964faab296fe70f8a8dbb9135adf20fecb758525`，原始CSV SHA256为`7bfb33da88c325d30e25e998e7ec0ea5cb4fc33d1aa8fb91a6f8a06d68d34e09`。

[题库审计](../../../../daaam-runtime/navqa-table1-20261103/protocol-audit.json) · [210题原始清单](../../../../daaam-runtime/navqa-table1-20261103/questions-original-manifest.json) · [输入检查](../../../../daaam-runtime/navqa-table1-20261103/input-preflight.json) · [第0段重建目标](../../../../daaam-runtime/navqa-table1-20261103/questions-public-reconstructed/questions-0.json) · [对照上游生成器的验证](../../../../daaam-runtime/navqa-table1-20261103/validation/question-reconstruction.json)。重建目标包含答案，必须与代理查询输入分开，不能作为提示示例泄漏给代理。验证只证明选定设置下与公开生成器相同，不证明作者私有实验的片段长度、时区、版本和失败处理完全一致。

![真实CODa第0组左、右图像](../../../../daaam-runtime/navqa-table1-20261103/first-stereo-pair.jpg)

## 3. 显存、耗时和失败记录

运行于物理GPU0：RTX4090，24GB。既有问答服务位于其他显卡，本轮未关闭它们。

| 路径 | 结果 |
|---|---|
| 原始1224×1024直接推理 | 显存不足，失败记录已保存 |
| 官方高分辨率分层路径 | 仍显存不足，失败记录已保存；不能说已跑通原始尺寸 |
| 0.5倍尺寸、612×512、32次迭代 | 3帧成功，当前4090适配设置 |

成功运行：首帧2.621秒，后两帧0.408/0.405秒；总计5.548秒（模型构建/加载及3帧处理，不含此前下载、安装和排错）。PyTorch峰值已分配 **19.669 GiB**，峰值保留 **22.707 GiB**。这是深度预处理的指标，不是完整DAAAM建图FPS、问答延迟或所有进程显存之和。

使用投影矩阵焦距随图像缩放、双目基线约0.19637米，将视差转换为米制深度。有限正视差比例接近100%并不表示深度准确：远处/天空会出现几千米的离群预测。建图必须继续使用0.05～20米范围过滤；独立深度精度和相机投影/外参仍需核验。

[成功运行资源记录](../../../../daaam-runtime/navqa-table1-20261103/depth-smoke/result.json) · [直接路径失败](../../../../daaam-runtime/navqa-table1-20261103/depth-smoke/full-resolution-direct-failure.json) · [分层路径失败](../../../../daaam-runtime/navqa-table1-20261103/depth-smoke/full-resolution-hierarchical-failure.json)。当前半分辨率设置不属于已确认的论文同配置；后续得分必须携带这一差异。

## 4. 正在后台做什么

官方第0段压缩包为44,739,572,963字节（41.67 GiB），与官方说明中的粗略15GB估计不一致。已读取真实ZIP索引，选择16,444个文件，共31,890,753,745字节解压数据，压缩传输约29.43 GiB，仅含双目图像、标定、各类位姿和时间戳，不下载LiDAR主体。

下载器使用HTTP Range读取选定文件并校验尺寸及CRC，重启时验证已下载文件后跳过。作业与终端脱离：关闭当前窗口不会主动终止这两个有限进程；服务器关机、进程报错等仍会停止任务。

1. 第0段输入下载：进程记录[download-process.json](../../../../daaam-runtime/navqa-table1-20261103/download-process.json)，日志[download-seq0.log](../../../../daaam-runtime/navqa-table1-20261103/logs/download-seq0.log)。
2. 已排队的第0段全段深度：等待下载完整后，在GPU0按同样半分辨率设置处理8,213对图像，输出至`depth-seq0/`，完成后退出。进程记录[full-depth-process.json](../../../../daaam-runtime/navqa-table1-20261103/full-depth-process.json)，日志[depth-seq0.log](../../../../daaam-runtime/navqa-table1-20261103/logs/depth-seq0.log)。这是已测试3帧推理的全段扩展，**当前尚未完成全段验收**。

没有后台AI持续自行改代码；已启动的是具体Python下载/推理任务。第3、4、6、16、21、22段尚未启动下载。输入传输和深度准备成本要与论文DAAAM主链路吞吐分开记时，不能用几小时下载反推系统FPS。

## 5. 表1评分前仍需完成的步骤

1. 完成第0段深度，核验深度与RGB像素、投影矩阵及相机坐标系；选择dense位姿并正确变换到相机，保留原观察者轨迹用于位置评测。现有CODa加载器默认优先dense_global，不能静默沿用。
2. 实跑第0段DAAAM分割/跟踪/DAM/几何融合、后端归并、区域总结、图像与句向量编码，生成该数据的场景图。当前还没有CODa场景图；已有校园图不能代替。
3. 实现原始窗口的代理评测入口，保留完整工具调用证据；位置答案返回被匹配观测的观察者位置，而不是对象中心。原版OC脚本的时间前缀过滤与位置工具也需要适配，不能只替换CSV。
4. 评测时只给该题合法时间窗内的观测，检查对象描述、区域总结和历史字段是否含未来信息，避免只删时间戳却保留未来语义。
5. 核对论文模型/特征、参考答案生成参数和计分口径。公开脚本默认不判33道自由文本；需同时报告各指标实际计分题数、拒答与失败数，不能默默丢掉失败题。保留原始噪声标注的结果与修正版结果，分开命名。
6. 本机没有配置GPT-5-mini接口。论文同模型评测需要配置可用服务；本地Qwen3-4B可以做**更换问答模型的对照**，需要适配其Chat Completions与原代理Responses API的差别，不能只改模型名。尚未运行该对照。
7. 第0段链路验收后扩展全部7段、210题，固定种子并进行重复试验；输出Short/Medium/Long/All三类指标、每题证据和资源统计。完整基准尚未开始，暂不承诺完成时间或复现分数。

## 6. 代码与环境来源

- [按ZIP索引下载CODa](../../../../archive-backup/daaam-tools/prepare_navqa_coda.py)
- [重建原始NaVQA问题目标](../../../../archive-backup/daaam-tools/build_original_navqa_questions.py)
- [作者链接权重下载器](../../../../archive-backup/daaam-tools/download_foundation_stereo_official.py)
- [真实双目小样本/全段深度运行器](../../../../archive-backup/daaam-tools/smoke_coda_foundation_stereo.py)

FoundationStereo代码采用DAAAM官方指向的作者分支，固定`132a18ef5af47a27ae99f7f639f7cad3c979eb9b`。为避免影响既有环境，新装omegaconf/ANTLR/trimesh放在本目录`env-overlay/`，复用既有PyTorch运行时。三个部署改动：Open3D变为可选可视化依赖；EdgeNeXt初始化不再额外下载其预训练权重（随后全模型strict加载）；允许从已随仓库提供的本地DINOv2源码加载网络。没有训练新模型；所有修改应在最终配置差异中保留。

权重787,711,942字节，本机记录SHA256 `8d7850b9dc68d1366722a02a39745704b1db41471211be6abd93ef463727e6be`；作者未提供校验和，因此这是本机留档值，不是与作者公布校验值的比对。[下载记录](../../../../daaam-runtime/navqa-table1-20261103/models/FoundationStereo/11-33-40/download-record.json)


## 7. 后台状态与磁盘空间补充核对

用户追问：现在是否正在后台运行？当前还有多少空间，是否够用？

已核验下载进程和全段深度等待进程均存活；下载结束后才进行深度推理，完整建图及问答未排队。空间核对时下载完成2,686/16,444个文件。`/home/jialianzheng`位于`/dev/sda2`（挂载点`/`），可用约1,700.97 GiB（1.66 TiB），占用率41%。本实验目录目前约6.7 GiB。

第0段输入预计还需25.37 GiB，8,213帧612×512深度的float32 NPY与uint16 PNG按未压缩像素计算约14.38 GiB，二者合计约39.75 GiB。PNG实际会压缩，但文件系统元数据等也占空间，所以这是像素存储预算，不是精确磁盘上界。即使再预留100 GiB建图与中间产物预算，当前容量仍充足；建图结果尚未产生，100 GiB是预留而非实测。其他用户写盘和后续6段实验会改变余量，需要持续按实际数据核对。

`/nvme`与`/data`为独立挂载磁盘，并非共享本实验所在系统分区容量。本次分别约3.5 TiB、2.0 TiB可用；实验仍在`/home`，未移动目录。
