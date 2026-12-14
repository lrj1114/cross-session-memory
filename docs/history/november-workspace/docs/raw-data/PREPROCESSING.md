# 从原始录制到 DAAAM 输入

## 第一期开箱数据

第一期录制 ID 为 `20260813_152548`。目录包含 RealSense D455 的 `realsense.bag`、彩色视频、时间戳、采集配置、Fast-LIO 点云及机器人本体轨迹。bag 内有 RGB、深度、RealSense IMU 和当期标定。原始目录约 **110.77 GB**，包内有 **29,827 条彩色消息和 29,832 条深度消息**。 [第一期原始文件与真实样本](../../../first-session/FIRST_SESSION_DATA_FLOW.md#2-原始录制目录里的文件) · [文件清单 TSV](../../../../../archive-backup/new-system/results/first-session/raw-samples/source-file-inventory.tsv) · [标定 JSON](../../../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json)

## 历史预处理

| 步骤 | 第一期实际做法 |
|---|---|
| 导出 RGB-D | 从本期 bag 读取同步帧、当期标定与采集时间。深度换算为米并对齐到彩色像素网格，历史设置为每 3 帧取 1 帧、宽高减半，输出约 10 Hz、640×360。 |
| 估计并定向相机位姿 | DROID 使用 RGB-D 与内参估计位姿，再按历史固定变换设定地图原点与向上方向。 |
| 组装建图输入 | 写出匹配的彩色图、深度、内参、时间戳和相机位姿。第一期历史建图输入为 9,940 组。 |
| 准备运动证据 | 第一期历史配置另外使用从 RGB-D 与位姿生成的逐帧运动掩码。各期的运行配置见版本索引。 |

历史 26 期导出记录均使用 `stride=3` 和 `scale=0.5`。后续共同表面融合另有独立抽样。原分辨率连续帧导出另有候选实现，历史全期结果采用上表的导出流程。 [26 期处理记录](../../artifacts/first-session-workspace-archive/preprocessing/METHOD.md) · [实际预处理与公式](../PREPROCESSING.md) · [处理前后对照](../../../first-session/results/first-session/preprocessing-comparison/README.md) · [各期版本索引](../../../../../data/processing-records/current-versions.json)

## 雷达与相机位姿

Fast-LIO 轨迹描述机器人本体的运动。将它用作相机位姿候选时，需要考虑本体到相机的外参、时间对应，以及轨迹本身的质量。第一期实际选用定向后的 DROID 位姿，雷达点云及本体轨迹用于比较备选位姿。26 期已保存轨迹的质量初筛见 [26 期数据检查总结](26期数据检查总结.md)。 [历史位姿与雷达说明](../../../web-guides/位姿与输入数据说明.md) · [第一期位姿选型记录](../../../../../data/processed-recordings/20260813_152548/pose-selection.json)

## 实现与复现资料

- [工具入口与阶段命令](../../../first-session/preprocessing/README.md) · [输入字段约定](../INPUT_CONTRACT.md) · [带代码的预处理说明](../../../first-session/FIRST_SESSION_DATA_FLOW_BRIEF.md)
- 建图说明章节：[RGB-D 导出](../../../first-session/第一期DAAAM建图与地图存储说明/02-RGB-D导出与预处理.md) · [坐标与位姿](../../../first-session/第一期DAAAM建图与地图存储说明/03-相机位姿与地图坐标.md) · [建图输入与运动证据](../../../first-session/第一期DAAAM建图与地图存储说明/04-建图输入与运动证据.md) · [其余录制与版本](../../../first-session/第一期DAAAM建图与地图存储说明/10-其余录制与版本.md)
- 早期记录：[原始录制接入试跑](../../artifacts/first-session-workspace-archive/DAAAM_TRIAL.md) · [原尺寸连续帧候选方案](../../artifacts/first-session-workspace-archive/preprocessing/CANDIDATE_METHOD.md) · [相机、轨迹和雷达处理流程](../../../web-guides/当前输入数据处理流程说明.md) · [组会版输入说明](../../../daaam-runtime/group-meeting-20261106/输入流程通俗说明.md)
