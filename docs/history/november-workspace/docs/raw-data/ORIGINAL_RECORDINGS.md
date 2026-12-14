# 26期原始录制逐期清单

核对日期为2026-11-20。26期均有 RealSense 彩色和深度、彩色视频、采集时间戳和配置，也都有 Fast-LIO 点云和机器人本体轨迹。主要区别是深度分辨率、IMU 来源、雷达坐标系和采集配套文件。

26 期的原始录制共 **144,058 个文件、约 1.635 TB**，其中保存的 Fast-LIO 点云共 **143,765 份**，约 **10.12 GB**。每期另有机器人本体轨迹和雷达采集元数据。这里的点云是 Fast-LIO 的输出，记录格式和采集配置见下表。 [完整录制说明](../DATA_GUIDE.md#数据总量与历史降采样)

## 每期都有的文件

| 相对路径 | 内容 |
|---|---|
| `realsense.bag` | 26期均含彩色、深度、两路各自的相机内参和畸变参数，以及用于对齐的相机外参。15期还含相机加速度与角速度流。 |
| `realsense.mp4` | 已有彩色视频。26期均为1280×720、30 fps，视频帧数分别与各自 bag 的彩色索引消息数一致。 |
| `realsense.timestamps.csv` | 各数据流的帧号、主机时间、设备时间与时间域。 |
| `realsense.metadata.json`、`session_config.json` | 启用的数据流、采集配置、时间与计数。 |
| `lidar/frames/scan_*.npz` | 保存的 Fast-LIO 点云，共143,765份NPZ。单帧可能带时间、姿态和强度字段。 |
| `lidar/trajectory.csv`、`lidar/metadata.json` | 逐帧索引、机器人本体里程计和雷达采集统计。 |

原始内参随 `Color_0/info/camera_info` 和 `Depth_0/info/camera_info` 两条消息保存在包内。历史预处理使用各期的标定，将深度对齐到彩色像素网格，再把彩色和深度一起缩为640×360。与这个输出尺寸匹配的内参保存在 `data/processed-recordings/<期次>/rgbd/camera_info.json`，同一期的 `droid-dataset/camera_info.json` 通过链接提供给DAAAM。见 [历史导出代码](../../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L19) 和 [从原始录制到 DAAAM 输入](PREPROCESSING.md)。

## 两组采集的差别

| 项目 | 848×480深度，15期 | 640×480深度，11期 |
|---|---|---|
| RealSense 彩色 | 1280×720，30 Hz | 1280×720，30 Hz |
| RealSense 深度 | 848×480，30 Hz | 640×480，30 Hz |
| `realsense.bag` 数据块压缩 | 600,519 块均为 `none` | 207,144 块均为 `lz4` |
| RealSense IMU | bag 内有加速度计100 Hz和陀螺仪200 Hz记录 | bag 内只有彩色和深度数据流 |
| 独立 Unitree IMU | 无独立录制文件 | `unitree_imu.csv`、`unitree_imu.metadata.json`，来自 `rt/lowstate`，含四元数、陀螺仪和加速度等 |
| 雷达数据来源 | `FastLio2.lidar`，点云在 `odom` 坐标系，轨迹为 `odom` → `body` | ROS2 Fast-LIO `/cloud_registered_body_1` 与 `/Odometry_loc`，点云在 `body` 坐标系，轨迹为 `camera_init` → `body` |
| 其他文件 | 第一期另有 `extract_mp4.py` | `livox_runtime.json`、`session_summary.json`、`lidar/status.json` 和五份采集日志 |

11期的日志为 `logs/fast-lio.log`、`logs/lidar-recorder.log`、`logs/livox-driver.log`、`logs/realsense.log` 和 `logs/unitree-state.log`。这11期的 RealSense 配置虽列出默认 IMU 频率，启用流和 bag 索引均只有彩色和深度。Unitree IMU 与 RealSense IMU 来自不同设备，其时间和坐标对应关系需要单独核对。

压缩统计来自逐包检查数据块头。26 期的彩色、深度、标定和时间采用相同的消息组织方式，可以由同一导出入口读取。[bag 组织和导出代码](../../../first-session/FIRST_SESSION_DATA_FLOW.md#511-从-bag-查看话题和导出文件)

## 逐期数据量

彩色时长取 `realsense.timestamps.csv` 的首末彩色设备时间差。彩色和深度消息数分别来自 bag 索引。雷达点云按磁盘上的 NPZ 文件计数，Unitree 按 CSV 数据行计数，`—` 表示没有独立 Unitree CSV。目录大小包含 MP4、雷达点云和其他配套文件，1 GB 为十亿字节。

| 期次 | 深度分辨率 | 彩色时长（分:秒） | 彩色 / 深度消息数 | 雷达点云 | Unitree IMU 行数 | 原始目录（GB） |
|---|---|---:|---:|---:|---:|---:|
| [20260813_152548](../../../../../archive-backup/data/original-recordings/20260813_152548/) | 848×480 | 16:35.7 | 29,827 / 29,832 | 7,338 | — | 110.77 |
| [20260814_094002](../../../../../archive-backup/data/original-recordings/20260814_094002/) | 640×480 | 8:47.8 | 15,727 / 15,690 | 5,260 | 526,974 | 38.61 |
| [20260814_152853](../../../../../archive-backup/data/original-recordings/20260814_152853/) | 640×480 | 8:53.8 | 15,933 / 15,922 | 5,308 | 539,611 | 41.40 |
| [20260817_093652](../../../../../archive-backup/data/original-recordings/20260817_093652/) | 640×480 | 9:59.8 | 17,893 / 17,847 | 5,976 | 612,309 | 44.61 |
| [20260817_152825](../../../../../archive-backup/data/original-recordings/20260817_152825/) | 640×480 | 9:03.8 | 16,244 / 16,225 | 5,423 | 563,198 | 41.91 |
| [20260818_093717](../../../../../archive-backup/data/original-recordings/20260818_093717/) | 640×480 | 10:39.9 | 19,108 / 19,085 | 6,380 | 643,836 | 48.40 |
| [20260818_151821](../../../../../archive-backup/data/original-recordings/20260818_151821/) | 640×480 | 11:05.9 | 19,942 / 19,897 | 6,627 | 679,168 | 50.59 |
| [20260818_164820](../../../../../archive-backup/data/original-recordings/20260818_164820/) | 640×480 | 10:29.9 | 18,842 / 18,781 | 6,269 | 629,241 | 46.13 |
| [20260819_093909](../../../../../archive-backup/data/original-recordings/20260819_093909/) | 640×480 | 10:23.9 | 18,625 / 18,616 | 6,227 | 634,226 | 47.46 |
| [20260819_151927](../../../../../archive-backup/data/original-recordings/20260819_151927/) | 640×480 | 9:45.9 | 17,522 / 17,512 | 5,847 | 609,602 | 44.60 |
| [20260820_093735](../../../../../archive-backup/data/original-recordings/20260820_093735/) | 640×480 | 13:42.0 | 24,605 / 24,549 | 8,183 | 823,527 | 61.73 |
| [20260820_111857](../../../../../archive-backup/data/original-recordings/20260820_111857/) | 640×480 | 12:32.0 | 22,502 / 22,501 | 7,521 | 782,570 | 56.51 |
| [20260820_151939](../../../../../archive-backup/data/original-recordings/20260820_151939/) | 848×480 | 16:40.7 | 29,981 / 29,981 | 7,410 | — | 111.06 |
| [20260821_093123](../../../../../archive-backup/data/original-recordings/20260821_093123/) | 848×480 | 8:48.6 | 15,839 / 15,839 | 3,960 | — | 58.57 |
| [20260821_151407](../../../../../archive-backup/data/original-recordings/20260821_151407/) | 848×480 | 10:26.7 | 18,774 / 18,775 | 4,679 | — | 69.61 |
| [20260824_093516](../../../../../archive-backup/data/original-recordings/20260824_093516/) | 848×480 | 9:33.7 | 17,183 / 17,182 | 4,327 | — | 63.57 |
| [20260824_151650](../../../../../archive-backup/data/original-recordings/20260824_151650/) | 848×480 | 10:49.7 | 19,466 / 19,466 | 4,847 | — | 72.29 |
| [20260825_093309](../../../../../archive-backup/data/original-recordings/20260825_093309/) | 848×480 | 10:50.7 | 19,495 / 19,495 | 4,893 | — | 72.08 |
| [20260827_093335](../../../../../archive-backup/data/original-recordings/20260827_093335/) | 848×480 | 10:47.6 | 19,403 / 19,404 | 4,840 | — | 71.75 |
| [20260827_105939](../../../../../archive-backup/data/original-recordings/20260827_105939/) | 848×480 | 10:49.7 | 19,464 / 19,464 | 4,838 | — | 72.00 |
| [20260827_151638](../../../../../archive-backup/data/original-recordings/20260827_151638/) | 848×480 | 10:00.7 | 17,996 / 17,997 | 4,451 | — | 66.53 |
| [20260831_151648](../../../../../archive-backup/data/original-recordings/20260831_151648/) | 848×480 | 11:41.7 | 20,684 / 20,701 | 5,125 | — | 76.84 |
| [20260901_110012](../../../../../archive-backup/data/original-recordings/20260901_110012/) | 848×480 | 9:53.6 | 17,788 / 17,788 | 4,468 | — | 66.03 |
| [20260902_093505](../../../../../archive-backup/data/original-recordings/20260902_093505/) | 848×480 | 9:55.7 | 17,842 / 17,842 | 4,439 | — | 66.18 |
| [20260911_151539](../../../../../archive-backup/data/original-recordings/20260911_151539/) | 848×480 | 10:23.7 | 18,683 / 18,684 | 4,655 | — | 69.44 |
| [20260914_111154](../../../../../archive-backup/data/original-recordings/20260914_111154/) | 848×480 | 9:54.7 | 17,813 / 17,816 | 4,474 | — | 66.18 |

## 逐期核对发现的差异

- **彩色时间戳和包内数量。** 全部26期合计507,181条包内彩色消息、506,891条包内深度消息。有14期的包内彩色消息比时间戳 CSV 少1–27条。差异最大的是 `20260831_151648`，CSV有20,711行彩色时间戳，bag 有20,684条彩色消息。该期彩色设备时间戳还有五处约1.64–3.67秒的相邻间隔。见 [该期时间戳](../../../../../archive-backup/data/original-recordings/20260831_151648/realsense.timestamps.csv)。
- **点云文件和轨迹行数。** `20260817_152825` 有5,423份点云，元数据保存数和轨迹行数都是5,422。多出的末尾文件 `scan_005422.npz` 能读出 XYZ 点，但 `odom_ts.npy` 为空，也没有对应的轨迹行。该文件在已校验的源清单中。见 [该期雷达目录](../../../../../archive-backup/data/original-recordings/20260817_152825/lidar/)。
- **雷达轨迹异常。** 历史轨迹审计将使用 ROS2 Fast-LIO 的11期均标为 `candidate_allowed=false`。例如 `20260817_152825` 的5,422行都写有 `pose_valid=true`，但审计记录的高度跨度约936,697米。原始行中的有效标记用于记录当时的位姿匹配情况，以轨迹作为相机位姿输入还涉及轨迹质量与外参。见 [该期轨迹审计](../../../../../data/processed-recordings/20260817_152825/raw-trajectory-audit.json)。

## 核对依据

26期于2026-11-19 08:19（美东时间）完成传输，每期有独立的 `rsync` 校验和比对。传输范围为每期根目录的录制文件及 `lidar/`、`logs/`。本次逐文件对比本地与源清单，144,058个文件的相对路径与逻辑大小全部一致，共1,634,876,444,546字节，约1.635 TB。源录制入口指向 `/nvme/jialianzheng/original-recordings/`。见 [下载状态](../../../../../archive-backup/artifacts/original-recordings-download/status.json) 和 [源文件清单](../../../../../archive-backup/artifacts/original-recordings-download/source-manifest.json)。

相机统计读取了26个 bag 的完整消息索引及相机时间戳 CSV，MP4用 `ffprobe` 检查视频元数据。索引统计覆盖文件中的消息，逐帧图像质量、深度有效率、传感器同步和轨迹精度仍未验收。见 [相机流核对工具](../../../../../archive-backup/new-system/preprocessing/audit_streams.py) 和 [三个数据目录的入口](../../../../reference/data/README.md)。

- [逐期文件容量 CSV](../../../../../archive-backup/artifacts/data-inventory/session-sizes.csv)
- [原始录制目录](../../../../../archive-backup/data/original-recordings/)
- [原始录制清单原文](../ORIGINAL_RECORDINGS.md) · [数据来源与格式原文](../DATA_GUIDE.md)
