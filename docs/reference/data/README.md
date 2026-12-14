# 数据目录说明

本目录按完整源录制、逐期处理成果和批处理记录分组。26期处理成果和批处理记录现在是项目内实体目录；完整源录制使用NVMe入口。原有程序所需的历史路径保留兼容链接，实际文件没有复制。

| 入口 | 内容 |
|---|---|
| `original-recordings/` | 26期完整源录制，存放在NVMe，已完成传输和逐期校验。见 [逐期原始数据清单](../../history/november-workspace/docs/ORIGINAL_RECORDINGS.md) |
| `processed-recordings/` | 26个期次目录；各期包括此前导出的RGB-D、位姿候选、单期DAAAM建图及语义处理结果 |
| `processing-records/` | 批处理配置、清单、汇总、日志、来源资料、试运行和临时目录 |

某期的完整相机包在 `original-recordings/<期次>/realsense.bag`，历史RGB-D导出在 `processed-recordings/<期次>/rgbd/`。历史导出每3帧取1帧，宽高各减半，保留配套标定和时间戳。见 [历史预处理记录](../../history/november-workspace/artifacts/first-session-workspace-archive/preprocessing/METHOD.md)。

## 逐期处理结果

下列入口在26期 `processed-recordings/<期次>/` 中均存在。

| 文件或目录 | 内容 |
|---|---|
| `rgbd/` | 640×360的RGB和深度、`camera_info.json`、`timestamps.json`、导出报告 |
| `droid-1/`、`droid-world/` | DROID估计的相机位姿、关键帧与审计，以及经过固定坐标定向的位姿 |
| `droid-dataset/` | 组织好的DAAAM输入，包括选定位姿、清单及指向 `rgbd/` 的图像、时间戳和标定链接 |
| `mapping-1/` | 单期DAAAM建图成果、配置及运行记录 |
| `semantics/` | 场景图、对象描述、区域摘要、层次结构与检索索引 |
| `completed.json`、`pose-selection.json`、`*.log` | 本期完成记录、位姿选择依据及各阶段日志 |

其中15期还保留 `lidar-dataset/`、`lidar-input-audit/` 和 `ground/`，分别存放雷达位姿候选输入、相机与雷达核对记录和地面参考。`20260821_093123` 和 `20260827_093335` 另有 `mapping-2/`。当前选用地图索引指向19期 `mapping-1/`、2期 `mapping-2/` 及5期 `daaam-runtime/pose-repair-20261111/` 下的修复结果。见 [版本索引](../../../data/processing-records/current-versions.json)。

## 批处理记录分别是什么

| 文件或目录 | 作用 |
|---|---|
| `historical-readme.md` | 原批量建图目录的历史说明，包含当时的进度快照；不表示当前下载进度 |
| `remote-inventory.json` | 当时保存的远端源文件路径、大小和修改时间清单 |
| `plan.json` | 历史批量处理计划、期次及源包总量 |
| `current-versions.json` | 各期当前选用的数据或处理版本索引 |
| `runtime-overrides.json` | 原生动态处理、几何验证等运行配置覆盖及版本依据 |
| `summary.json` | 历史26期批量建图任务的完成、失败及逐期结果汇总 |
| `continuation-validation.json` | 历史批处理接续检查记录 |
| `first-download-job.json`、`first-download.log` | 早期下载任务的参数和输出 |
| `worker-job.json`、`worker.lock`、`worker.log` | 历史批处理工作进程的启动信息、锁文件和日志；不能据旧PID判断现在仍在运行 |
| `smoke/` | 小规模试运行的输入和结果 |
| `smoke-*.log` | 位姿估计、建图、特征、聚类、摘要和层次结构试运行日志 |
| `sources/` | 26期的相机元数据和时间戳、雷达元数据和轨迹，其中15期还保留雷达点云 |
| `staging/` | 22个历史下载和导出临时目录，目前各保留一个 `owner.json` |

`processing-records/` 下同名的26个期次入口指向 `processed-recordings/`，其 `original-recordings` 链接同样指向NVMe源录制。批处理完成情况见 [历史汇总](../../../data/processing-records/summary.json)，源录制传输校验见 [下载状态](../../../archive-backup/artifacts/original-recordings-download/status.json)。
