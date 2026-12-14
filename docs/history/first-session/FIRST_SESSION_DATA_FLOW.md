# 第一期建图用到的数据与预处理

1. [#1-复现-daaam-用到的数据和-26-期覆盖情况](#1-复现-daaam-用到的数据和-26-期覆盖情况)
2. [#2-原始录制目录里的文件](#2-原始录制目录里的文件)
3. [#3-realsensebag-是什么文件](#3-realsensebag-是什么文件)
4. [#4-第一期原始数据的真实样本](#4-第一期原始数据的真实样本)
5. [#5-预处理流程](#5-预处理流程) · [#515-第-4-步怎样计算去畸变映射](#515-第-4-步怎样计算去畸变映射) · [#516-第-5-步怎样生成-camera_infojson](#516-第-5-步怎样生成-camera_infojson) · [#521-带注释的完整位姿估计代码](#521-带注释的完整位姿估计代码)

## 1. 复现 DAAAM 用到的数据和 26 期覆盖情况

**对同一期的 RGB-D 单期建图，`realsense.bag` 足够作为唯一的原始录制输入。** 每一期的 bag 都有彩色、深度、本期标定和帧时间。先从 bag 导出 RGB-D、内参和时间，再用 DROID 估计每组图像的相机位姿，组装成 `droid-dataset/` 交给本项目的 DAAAM 入口。第一期配置使用的额外运动掩码，也从这套 RGB-D 和位姿生成。雷达另用于对照第一期的备选位姿，26 期联合总图也有一期使用了 Fast-LIO 推算的位姿。[first-session/pipeline.py#L42](../../../archive-backup/new-system/first-session/pipeline.py#L42) · [../daaam-runtime/unified-registration-road-core-20261113/input-manifest.json#L102](../../../daaam-runtime/unified-registration-road-core-20261113/input-manifest.json#L102)

| 编号 | 数据项 | 第一期 `20260813_152548` 怎么用 | 26 期是否都有 |
|---|---|---|---|
| 01 | **必需 · 彩色图** | 从 `realsense.bag` 导出彩色图，与深度成对。 | **26/26**。包内彩色均配置为 1280×720、30 帧/秒。 |
| 02 | **必需 · 深度图** | 包内的 848×480 深度先对齐到彩色图，再换算成米并导出。 | **26/26**。原始深度有两组，15 期为 848×480，11 期为 640×480。 |
| 03 | **必需 · 相机标定** | 从包内读两路内参、畸变参数、外参和深度单位。建图读导出图像对应的 `camera_info.json`。 [#422-四个内参怎么理解](#422-四个内参怎么理解) | **26/26**。每期从自己的包读标定，缩放后按实际输出尺寸更新内参。 |
| 04 | **必需 · 帧时间** | 用 bag 中保留的彩色帧时间写出 `timestamps.json`。 | **26/26**。另有采集 CSV，历史导出直接读 bag 中的帧时间。 |
| — | **必需 · 逐帧相机位姿** | 用本期 RGB-D 估计相机位置和朝向，存入 `pose/poses.txt`。 | **26/26 已有历史估计结果**。它是预处理产物，每组 RGB-D 对应一个位姿。 |
| — | **第一期历史配置的附加输入 · 运动掩码** | 从 RGB-D 和选中的相机位姿计算，第一期建图启用了这项。 | 最初批处理有 **8/26** 期启用，计入后来的重建版本后，当前选用地图有 **10/26** 期启用。各期按实际建图配置使用。 |

### 1.1 DAAAM 的输入在哪里规定

| 哪一层 | 规定了什么 |
|---|---|
| **论文第 3 节** | 方法接收 **RGB-D 图像和相机位姿**，用于构建四维场景图。RGB-D 同时提供颜色和场景几何，位姿让不同时刻的观测能放在同一地图坐标里。 [https://arxiv.org/html/2512.00565v1#S3](https://arxiv.org/html/2512.00565v1#S3) |
| **官方运行说明和数据加载器** | CODa 示例发布彩色和深度图、`CameraInfo` 相机标定和 `/tf` 位姿，读取数据的时间戳。官方也有读取图像序列的入口。深度单位由入口配置解释，例如 CODa 的毫米深度用 `depth_scale=1000.0`。 [https://github.com/MIT-SPARK/DAAAM/blob/main/RUNNING.md#3-creating-ros-bags](https://github.com/MIT-SPARK/DAAAM/blob/main/RUNNING.md#3-creating-ros-bags) · [https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/image_sequence.py](https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/image_sequence.py) |
| **本项目的第一期入口** | 读取每帧对应的 RGB PNG、**以米表示**的深度 NPY、`camera_info.json`、`timestamps.json` 和 `pose/poses.txt`。入口检查图像路径、尺寸、内参、时间顺序、位姿和帧数是否对应。这里的文件名和米制深度存法属于本项目的图像序列入口。 [run_first_session.py#L47](../../../archive-backup/new-system/run_first_session.py#L47) · [first-session/pipeline.py#L48](../../../archive-backup/new-system/first-session/pipeline.py#L48) |

### 1.2 第一期的外加运动掩码可以省掉吗

**一般可以。** 这里说的是项目另存的 `motion-evidence/*.bin`，它限制 Khronos 可以在哪些像素上继续检查运动。原批次有 18 期在未开启这项外加掩码的配置下完成建图。例如 `20260827_105939` 使用原生动态检测配置，运行完成且融合帧数通过检查。通用的数据组装与输入检查可以只检查 RGB-D、时间、内参和位姿。[../data/processed-recordings/20260827_105939/mapping-1/dynamic-configuration.json](../../../data/processed-recordings/20260827_105939/mapping-1/dynamic-configuration.json) · [../data/processed-recordings/20260827_105939/mapping-1/result.json](../../../data/processed-recordings/20260827_105939/mapping-1/result.json) · [preprocessing/dataset.py#L33](../../../archive-backup/new-system/preprocessing/dataset.py#L33)

**复现第一期历史运行配置时要提供它。** 第一期的配置启用了 `verification_mask_dir`，现在的 `run_first_session.py` 会逐帧查找并检查这些掩码。使用不带外加掩码的流程时，建图配置和入口要对应到同一个方案。两种运行的运动检测条件会不同。[../data/processed-recordings/20260813_152548/mapping-1/dynamic-configuration.json](../../../data/processed-recordings/20260813_152548/mapping-1/dynamic-configuration.json) · [run_first_session.py#L74](../../../archive-backup/new-system/run_first_session.py#L74)

### 1.3 本期正式建图输入之外的记录

| 编号 | 数据项 | 第一期的用法 | 26 期是否都有 |
|---|---|---|---|
| 05 | 激光雷达点云 `lidar/frames/scan_*.npz` | **用作备选核对。** 提供地面参考和相机与雷达的几何核对。 | **26/26** 有点云，15 期实际准备了雷达位姿候选。 |
| 06 | Fast-LIO 本体轨迹 `lidar/trajectory.csv` | **用作备选位姿。** 经时间匹配和外参换算生成候选，正式建图选择 DROID 位姿。 | **26/26** 有本体轨迹，11 期的轨迹在历史候选初筛中被拒绝。 |
| 07 | 相机加速度 `Accel` | **第一期历史定位和建图未用**。包内配置为 100 Hz。 | **15/26** 的相机包有此流，另 **11 期缺这一路**。 |
| 08 | 相机角速度 `Gyro` | **第一期历史定位和建图未用**。包内配置为 200 Hz。 | **15/26** 的相机包有此流，另 **11 期缺这一路**。 |
| 09 | 彩色视频 `realsense.mp4` | **建图未用**，用于回看现场。 | **26/26** 有。 |
| 10 | 采集配置和元数据 | **建图入口未读取这些 JSON**。用于核对数据流、采集参数和保存计数。 | **26/26** 有 `session_config.json`、`realsense.metadata.json` 和 `lidar/metadata.json`。 |
| — | 独立机器人 IMU `unitree_imu.csv` | **第一期没有这份独立文件**。 | **11/26** 有，就是相机包未录 `Accel` 和 `Gyro` 的 11 期。 |

`01`–`10` 是第一期原始数据项的编号，下方样本沿用这些编号。采集差异见 [../docs/ORIGINAL_RECORDINGS.md#两组采集的差别](../november-workspace/docs/ORIGINAL_RECORDINGS.md#两组采集的差别)，各期选用的建图版本见 [../data/processing-records/current-versions.json](../../../data/processing-records/current-versions.json)。

### 1.4 预处理怎样覆盖两组录制

通用路径从每期的 bag 读取 **彩色、深度、本期标定和帧时间**，再用 RGB-D 生成对应的相机位姿并组装输入。两种原始深度尺寸均使用本期的标定对齐到彩色网格。IMU 留作原始记录，雷达候选和运动掩码按各期的资料和配置使用。`run_first_session.py` 使用第一期的历史输入和掩码，逐期预处理用接收本期路径的 `preprocessing/run.py`。[preprocessing/README.md](preprocessing/README.md) · [../artifacts/first-session-workspace-archive/preprocessing/METHOD.md](../november-workspace/artifacts/first-session-workspace-archive/preprocessing/METHOD.md)

- **两组原包都通过短段导出。** 用同一个 `legacy-export` 从第一期和第二期各重导前 3 组。第一期代表 848×480 深度加相机 IMU，第二期代表 640×480 深度、包内仅彩色和深度。两期的图像、深度、时间戳和输出内参均与各自的历史导出一致。[preprocessing/legacy/export_rgbd.py](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py)
- **26/26 已有输入都通过检查。** 历史 `droid-dataset/` 共 **168,987 组**。检查遍历了全部彩色和深度路径、内参、时间戳和位姿，并解码各期首、中、末帧核对图像尺寸和深度格式。本次原包重导范围为上面两期各 3 组，完整建图以各期历史记录为依据。[preprocessing/dataset.py#L33](../../../archive-backup/new-system/preprocessing/dataset.py#L33) · [../data/processing-records/summary.json](../../../data/processing-records/summary.json)

原始录制在 `data/original-recordings/20260813_152548/`。建图输入和处理结果在 `data/processed-recordings/20260813_152548/`。下文的 `rgbd/`、`droid-dataset/` 等都是该期处理结果目录下的路径。[../docs/DATA_GUIDE.md#第一期完整录制包含什么](../november-workspace/docs/DATA_GUIDE.md#第一期完整录制包含什么) · [../data/processed-recordings/20260813_152548/droid-dataset/manifest.json](../../../data/processed-recordings/20260813_152548/droid-dataset/manifest.json)

## 2. 原始录制目录里的文件

### 2.1 26 期都有的文件

| 文件 | 里面是什么 | 本项目怎么用 |
|---|---|---|
| `realsense.bag` | 相机的二进制录制，含彩色、深度、标定和帧时间，部分期次还录了相机 IMU。 | 单期预处理的原始输入。 |
| `realsense.mp4` | 同次采集的彩色视频。 | 用于回看现场。 |
| `realsense.metadata.json` | 相机采集的开始结束时间、采集配置、回调和时间戳计数等。 | 核对当时录了什么、录了多久。 |
| `realsense.timestamps.csv` | 各数据流每条记录的帧号、主机时间、设备时间和时间域。 | 核对时间与缺帧。历史导出用 SDK 读 bag 里的采集时间。 |
| `session_config.json` | 启用的相机流和清晰度、帧率、雷达采集设置与输出路径等。 | 回查这次采集的配置。 |
| `lidar/frames/scan_*.npz` | 录制保存的 Fast-LIO 点云帧。 | 用于地面参考和雷达、相机之间的几何核对。 |
| `lidar/trajectory.csv` | Fast-LIO 保存的机器人本体位置、朝向，以及每条轨迹记录对应的点云及时间。 | 可配合外参和时间匹配生成备选相机位姿。 |
| `lidar/metadata.json` | 雷达来源、采集时长、保存帧数、轨迹数等统计。 | 核对雷达采集情况。 |

### 2.2 第一期和另 11 期的配套文件

`20260813_152548` 多保留了 `extract_mp4.py`。`20260814_094002` 和 `20260814_152853` 的目录结构相同，它们属于多保存了 Livox 和 Unitree 采集配套文件的 11 期。[../docs/ORIGINAL_RECORDINGS.md#两组采集的差别](../november-workspace/docs/ORIGINAL_RECORDINGS.md#两组采集的差别)

| 文件 | 哪些期有 | 里面是什么 |
|---|---|---|
| `extract_mp4.py` | 第一期 | 用 RealSense SDK 从 bag 读彩色图，再用 OpenCV 写成 MP4 的辅助脚本。 [../data/original-recordings/20260813_152548/extract_mp4.py#L88](../../../data/original-recordings/20260813_152548/extract_mp4.py#L88) |
| `livox_runtime.json` | 包括截图中第二、三期的 11 期 | Livox MID360 驱动运行配置，记录网络、点云格式、扫描模式和驱动外参设置。 [../data/original-recordings/20260814_094002/livox_runtime.json](../../../data/original-recordings/20260814_094002/livox_runtime.json) |
| `logs/` | 同上 11 期 | 采集日志，分别是 `livox-driver.log`、`fast-lio.log`、`lidar-recorder.log`、`realsense.log` 和 `unitree-state.log`。可查看启动、保存进度和退出情况。 [../data/original-recordings/20260814_094002/logs/](../../../data/original-recordings/20260814_094002/logs/) |
| `session_summary.json` | 同上 11 期 | 整次采集的汇总，包括起止时间、各采集进程命令和退出状态。 [../data/original-recordings/20260814_094002/session_summary.json](../../../data/original-recordings/20260814_094002/session_summary.json) |
| `lidar/status.json` | 同上 11 期 | 雷达采集的接收、保存、缺位姿而跳过的计数。 [../data/original-recordings/20260814_094002/lidar/status.json](../../../data/original-recordings/20260814_094002/lidar/status.json) |
| `unitree_imu.csv` | 同上 11 期 | 从 `rt/lowstate` 单独采集的机器人本体 IMU，包含时间、姿态四元数、角速度和加速度等。 [../data/original-recordings/20260814_094002/unitree_imu.csv#L1](../../../data/original-recordings/20260814_094002/unitree_imu.csv#L1) |
| `unitree_imu.metadata.json` | 同上 11 期 | 这份本体 IMU 记录的采集时间、时长、消息话题和保存行数。 [../data/original-recordings/20260814_094002/unitree_imu.metadata.json](../../../data/original-recordings/20260814_094002/unitree_imu.metadata.json) |

## 3. realsense.bag 是什么文件

`realsense.bag` 是 RealSense 相机的**二进制录制文件**。本项目 26 期的文件头都是 `#ROSBAG V2.0`，这是 **ROS 1 bag 的 v2.0 文件格式**。它按数据流保存不同类型的消息。第一期同一个 bag 内有彩色帧、深度帧、加速度和角速度消息，也保存了帧时间和相机标定。历史预处理用 RealSense SDK 从文件离线回读彩色和深度。[https://github.com/realsenseai/librealsense/blob/master/doc/record-and-playback-legacy-ros1.md](https://github.com/realsenseai/librealsense/blob/master/doc/record-and-playback-legacy-ros1.md) · [preprocessing/legacy/export_rgbd.py#L8](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L8)

### 3.1 第一期 bag 实际存了什么

第一期文件大小是 **107,155,834,714 字节**。索引中有 **124 个话题、3,192,845 条消息**。话题是文件内给一类消息起的名字。这里的 V2.0 格式可以按块配置压缩，第一期查到的 **59,660 个数据块均为 `compression=none`**，所以这份录制的数据块没有压缩。RGB 和深度的每一帧都在对应的话题里，帧的时间及索引也保存在同一个文件内。[https://ftp.osuosl.org/.1/ros/ros_wiki_mirror/Bags%282f%29Format%282f%292%282e%290.html](https://ftp.osuosl.org/.1/ros/ros_wiki_mirror/Bags%282f%29Format%282f%292%282e%290.html)

| 对应编号 | bag 内实际记录 | 话题名或消息字段 | 第一期实际内容 |
|---|---|---|---|
| 01 | 彩色帧 | `Color_0/image/data` | **29,827 帧**。1280×720，`bgr8`。 |
| 02 | 深度帧 | `Depth_0/image/data` | **29,832 帧**。848×480，`mono16` 保存原始深度整数。 |
| 03 | 彩色和深度的内参及畸变 | 两路各自的 `info/camera_info` | 各 **1 条** `CameraInfo`，包含尺寸、矩阵 `K` 和畸变参数。 |
| 03 | 传感器之间的外参和深度单位 | 各流的 `tf/0`、`Depth_Units/value` | 静态外参用于深度到彩色的对齐，深度比例约为 `0.001 米/单位`。 |
| 04 | 每帧时间和元数据 | 图像消息的 `header.stamp`、各流的 `metadata` | 保存采样时间以及帧号、时间域等字段。另存的采集 CSV 也可以回查时间。 |
| 07 | 相机加速度 | `Accel_0/imu/data` | **99,780 条**加速度消息。 |
| 08 | 相机角速度 | `Gyro_0/imu/data` | **198,672 条**角速度消息。 |
| 10 | 设备和传感器记录 | `info`、`option`、`imu_intrinsic`、通知和版本话题 | 包含流配置、传感器选项及说明、IMU 标定和录制通知。 |

表里的 **01 到 04 都能从 bag 读到**。时间戳在消息头里，标定是包内的另一类消息。这里的 `tf/0` 记录的是传感器之间的固定变换，建图所需的**逐帧相机到地图位姿**由 DROID 另行估计。雷达点云和本体轨迹保存在同一期的 `lidar/` 目录。[../docs/ORIGINAL_RECORDINGS.md#每期都有的文件](../november-workspace/docs/ORIGINAL_RECORDINGS.md#每期都有的文件)

<details>
<summary>展开从第一期 bag 索引读出的全部 124 个话题</summary>

```text
话题	消息类型（rosbags 的命名）	消息数
/device_0/info	diagnostic_msgs/msg/KeyValue	15
/device_0/sensor_0/Depth_0/image/data	sensor_msgs/msg/Image	29832
/device_0/sensor_0/Depth_0/image/metadata	diagnostic_msgs/msg/KeyValue	715966
/device_0/sensor_0/Depth_0/info	realsense_msgs/msg/StreamInfo	1
/device_0/sensor_0/Depth_0/info/camera_info	sensor_msgs/msg/CameraInfo	1
/device_0/sensor_0/Depth_0/tf/0	geometry_msgs/msg/Transform	1
/device_0/sensor_0/info	diagnostic_msgs/msg/KeyValue	2
/device_0/sensor_0/notification/Hardware Error	realsense_msgs/msg/Notification	1
/device_0/sensor_0/option/Asic_Temperature/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Asic_Temperature/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Auto_Exposure_Limit/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Auto_Exposure_Limit/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Auto_Exposure_Limit_Toggle/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Auto_Exposure_Limit_Toggle/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Auto_Exposure_Mode/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Auto_Exposure_Mode/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Auto_Gain_Limit/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Auto_Gain_Limit/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Auto_Gain_Limit_Toggle/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Auto_Gain_Limit_Toggle/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Depth_Units/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Depth_Units/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Emitter_Always_On/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Emitter_Always_On/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Emitter_Enabled/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Emitter_Enabled/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Emitter_Frequency/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Emitter_Frequency/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Emitter_On_Off/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Emitter_On_Off/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Enable_Auto_Exposure/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Enable_Auto_Exposure/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Error_Polling_Enabled/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Error_Polling_Enabled/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Exposure/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Exposure/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Frames_Queue_Size/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Frames_Queue_Size/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Gain/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Gain/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Global_Time_Enabled/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Global_Time_Enabled/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Hdr_Enabled/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Hdr_Enabled/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Inter_Cam_Sync_Mode/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Inter_Cam_Sync_Mode/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Laser_Power/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Laser_Power/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Output_Trigger_Enabled/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Output_Trigger_Enabled/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Projector_Temperature/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Projector_Temperature/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Sequence_Id/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Sequence_Id/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Sequence_Name/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Sequence_Name/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Sequence_Size/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Sequence_Size/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Stereo_Baseline/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Stereo_Baseline/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Thermal_Compensation/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Thermal_Compensation/value	std_msgs/msg/Float32	1
/device_0/sensor_0/option/Visual_Preset/description	std_msgs/msg/String	1
/device_0/sensor_0/option/Visual_Preset/value	std_msgs/msg/Float32	1
/device_0/sensor_0/post_processing	std_msgs/msg/String	10
/device_0/sensor_1/Color_0/image/data	sensor_msgs/msg/Image	29827
/device_0/sensor_1/Color_0/image/metadata	diagnostic_msgs/msg/KeyValue	626366
/device_0/sensor_1/Color_0/info	realsense_msgs/msg/StreamInfo	1
/device_0/sensor_1/Color_0/info/camera_info	sensor_msgs/msg/CameraInfo	1
/device_0/sensor_1/Color_0/tf/0	geometry_msgs/msg/Transform	1
/device_0/sensor_1/info	diagnostic_msgs/msg/KeyValue	2
/device_0/sensor_1/option/Auto_Exposure_Priority/description	std_msgs/msg/String	1
/device_0/sensor_1/option/Auto_Exposure_Priority/value	std_msgs/msg/Float32	1
/device_0/sensor_1/option/Backlight_Compensation/description	std_msgs/msg/String	1
/device_0/sensor_1/option/Backlight_Compensation/value	std_msgs/msg/Float32	1
/device_0/sensor_1/option/Brightness/description	std_msgs/msg/String	1
/device_0/sensor_1/option/Brightness/value	std_msgs/msg/Float32	1
/device_0/sensor_1/option/Contrast/description	std_msgs/msg/String	1
/device_0/sensor_1/option/Contrast/value	std_msgs/msg/Float32	1
/device_0/sensor_1/option/Enable_Auto_Exposure/description	std_msgs/msg/String	1
/device_0/sensor_1/option/Enable_Auto_Exposure/value	std_msgs/msg/Float32	1
/device_0/sensor_1/option/Enable_Auto_White_Balance/description	std_msgs/msg/String	1
/device_0/sensor_1/option/Enable_Auto_White_Balance/value	std_msgs/msg/Float32	1
/device_0/sensor_1/option/Exposure/description	std_msgs/msg/String	1
/device_0/sensor_1/option/Exposure/value	std_msgs/msg/Float32	1
/device_0/sensor_1/option/Frames_Queue_Size/description	std_msgs/msg/String	1
/device_0/sensor_1/option/Frames_Queue_Size/value	std_msgs/msg/Float32	1
/device_0/sensor_1/option/Gain/description	std_msgs/msg/String	1
/device_0/sensor_1/option/Gain/value	std_msgs/msg/Float32	1
/device_0/sensor_1/option/Gamma/description	std_msgs/msg/String	1
/device_0/sensor_1/option/Gamma/value	std_msgs/msg/Float32	1
/device_0/sensor_1/option/Global_Time_Enabled/description	std_msgs/msg/String	1
/device_0/sensor_1/option/Global_Time_Enabled/value	std_msgs/msg/Float32	1
/device_0/sensor_1/option/Hue/description	std_msgs/msg/String	1
/device_0/sensor_1/option/Hue/value	std_msgs/msg/Float32	1
/device_0/sensor_1/option/Power_Line_Frequency/description	std_msgs/msg/String	1
/device_0/sensor_1/option/Power_Line_Frequency/value	std_msgs/msg/Float32	1
/device_0/sensor_1/option/Saturation/description	std_msgs/msg/String	1
/device_0/sensor_1/option/Saturation/value	std_msgs/msg/Float32	1
/device_0/sensor_1/option/Sharpness/description	std_msgs/msg/String	1
/device_0/sensor_1/option/Sharpness/value	std_msgs/msg/Float32	1
/device_0/sensor_1/option/White_Balance/description	std_msgs/msg/String	1
/device_0/sensor_1/option/White_Balance/value	std_msgs/msg/Float32	1
/device_0/sensor_1/post_processing	std_msgs/msg/String	2
/device_0/sensor_2/Accel_0/imu/data	sensor_msgs/msg/Imu	99780
/device_0/sensor_2/Accel_0/imu/metadata	diagnostic_msgs/msg/KeyValue	498900
/device_0/sensor_2/Accel_0/imu_intrinsic	realsense_msgs/msg/ImuIntrinsic	1
/device_0/sensor_2/Accel_0/info	realsense_msgs/msg/StreamInfo	1
/device_0/sensor_2/Accel_0/tf/0	geometry_msgs/msg/Transform	1
/device_0/sensor_2/Gyro_0/imu/data	sensor_msgs/msg/Imu	198672
/device_0/sensor_2/Gyro_0/imu/metadata	diagnostic_msgs/msg/KeyValue	993360
/device_0/sensor_2/Gyro_0/imu_intrinsic	realsense_msgs/msg/ImuIntrinsic	1
/device_0/sensor_2/Gyro_0/info	realsense_msgs/msg/StreamInfo	1
/device_0/sensor_2/Gyro_0/tf/0	geometry_msgs/msg/Transform	1
/device_0/sensor_2/info	diagnostic_msgs/msg/KeyValue	1
/device_0/sensor_2/option/Enable_Motion_Correction/description	std_msgs/msg/String	1
/device_0/sensor_2/option/Enable_Motion_Correction/value	std_msgs/msg/Float32	1
/device_0/sensor_2/option/Frames_Queue_Size/description	std_msgs/msg/String	1
/device_0/sensor_2/option/Frames_Queue_Size/value	std_msgs/msg/Float32	1
/device_0/sensor_2/option/Global_Time_Enabled/description	std_msgs/msg/String	1
/device_0/sensor_2/option/Global_Time_Enabled/value	std_msgs/msg/Float32	1
/device_0/sensor_2/option/Gyro_Sensitivity/description	std_msgs/msg/String	1
/device_0/sensor_2/option/Gyro_Sensitivity/value	std_msgs/msg/Float32	1
/file_version	std_msgs/msg/UInt32	1
```

</details>

### 3.2 26 期 bag 的组织有什么相同和不同

可以把**话题名**当作目录名来理解，把**一条消息**当作其中的一条记录。程序打开的是同一个 bag 文件，通过索引查出某话题下的消息。以第一期彩色采集帧 `104` 为例，其中一条图像消息的结构可以这样读：

```text
realsense.bag
  /device_0/sensor_1/Color_0/image/data   彩色图像话题
    一条 Image 消息
      header.stamp   采集时间
      width, height  1280, 720
      encoding       bgr8
      data           这一帧的像素字节
  /device_0/sensor_0/Depth_0/image/data   深度图像话题
  ……/info/camera_info                   各图像流的标定消息
  ……/tf/0                               传感器间的静态变换消息
```

逐包检查了 26 个索引。它们共有 **113 个路径、消息类型和定义相同的话题**，包括彩色、深度、各自的 `CameraInfo` 和元数据、静态外参及深度单位。对每包的首条彩色和深度消息抽查，也都读到了采集时间。组织相同，标定的**数值**和录制内容仍按每包各自读取。[../docs/ORIGINAL_RECORDINGS.md#两组采集的差别](../november-workspace/docs/ORIGINAL_RECORDINGS.md#两组采集的差别)

| 采集组 | 彩色 | 包内深度 | 包内相机 IMU | 实际数据块压缩 |
|---|---|---|---|---|
| 15 期，包括第一期 | 1280×720、30 fps | 848×480、30 fps | 各包多出加速度和角速度相关的 10 个话题 | `none` |
| 11 期，包括第二期 | 1280×720、30 fps | 640×480、30 fps | 本体 IMU 另外存于 `unitree_imu.csv`，包内无相机 IMU 流 | `lz4` |

**这条单期建图路线从 bag 用到的是 `01`–`04`。** 预处理读取彩色、深度、两路标定和帧时间。设备信息和选项中的深度单位参与解码及换算，通知和 IMU 留作采集记录。DROID 再用整理好的连续 RGB-D 和内参估计相机位姿。到这一步，每组建图数据才有一份自己的相机到地图变换。[preprocessing/legacy/export_rgbd.py#L8](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L8) · [preprocessing/estimate_poses.py#L13](../../../archive-backup/new-system/preprocessing/estimate_poses.py#L13)

## 4. 第一期原始数据的真实样本

### 4.1 01 彩色图和 02 深度图

![第一期原始彩色第104帧和原始深度第96帧](../../../archive-backup/new-system/results/first-session/raw-samples/raw-rgb-depth.png)

两帧都从 `realsense.bag` 解码，保留各自的原始像素网格。右图把深度数值换算成米后着色，黑色区域对应原始值 `0`，表示无效深度。超过 8 米的值显示为色条上端颜色。白圈标出深度图的像素 `(u=423, v=239)`，原始整数是 **6178**，乘包内记录的比例约 `0.001 米/单位` 得到 **6.178 米**。[results/first-session/preprocessing-comparison/raw-color.png](../../../archive-backup/new-system/results/first-session/preprocessing-comparison/raw-color.png) · [results/first-session/preprocessing-comparison/raw-depth-z16.npy](../../../archive-backup/new-system/results/first-session/preprocessing-comparison/raw-depth-z16.npy) · [results/first-session/preprocessing-comparison/comparison-evidence.json](../../../archive-backup/new-system/results/first-session/preprocessing-comparison/comparison-evidence.json)

#### 4.1.1 未换算的原始深度值

原始深度第 96 帧是一张 **480 行 × 848 列**的 `uint16` 整数数组，每个像素存一个设备原始整数。下表是从白圈附近直接取出的 7×7 个值，保留设备原始单位。`v` 是行号，`u` 是列号，都从 0 开始数。加粗的 `6178` 就是右图白圈所指的像素。[results/first-session/preprocessing-comparison/raw-depth-z16.npy](../../../archive-backup/new-system/results/first-session/preprocessing-comparison/raw-depth-z16.npy)

| 行 `v` / 列 `u` | 420 | 421 | 422 | 423 | 424 | 425 | 426 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 236 | 6065 | 6065 | 6121 | 6121 | 6149 | 6178 | 6207 |
| 237 | 6065 | 6121 | 6121 | 6149 | 6178 | 6207 | 6237 |
| 238 | 6065 | 6121 | 6149 | 6178 | 6207 | 6237 | 6266 |
| 239 | 6121 | 6121 | 6149 | **6178** | 6237 | 6266 | 6296 |
| 240 | 6121 | 6149 | 6178 | 6207 | 6237 | 6266 | 6296 |
| 241 | 6121 | 6149 | 6178 | 6207 | 6237 | 6266 | 6296 |
| 242 | 6149 | 6178 | 6178 | 6207 | 6266 | 6296 | 6296 |

### 4.2 03 相机标定

每组内参都对应一张特定尺寸和像素坐标的图。前两行来自包内的原始标定，第三行是这两路数据预处理后供建图使用的标定。表中按原文件精度列出四个数，单位为像素。[results/first-session/raw-samples/source-calibration.json](../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json) · [../data/processed-recordings/20260813_152548/rgbd/camera_info.json](../../../data/processed-recordings/20260813_152548/rgbd/camera_info.json)

| 对应图像 | 尺寸 | `fx` | `fy` | `cx` | `cy` |
|---|---|---:|---:|---:|---:|
| bag 内的原始彩色 | 1280×720 | 644.1136474609375 | 642.5847778320312 | 643.2470092773438 | 361.23974609375 |
| bag 内的原始深度 | 848×480 | 433.8808898925781 | 433.8808898925781 | 425.736328125 | 239.91839599609375 |
| **导出后供 DAAAM 使用的 RGB-D** | **640×360** | **322.05682373046875** | **321.2923889160156** | **321.3735046386719** | **180.369873046875** |

<a id="导出图的四个内参怎么来的"></a>

#### 4.2.1 导出图的四个内参怎么来的

原始深度图先用两路标定对齐到 **1280×720 的彩色像素网格**。校正后的彩色和对齐后的深度共用这个网格，所以缩成 `640×360` 时使用**原始彩色那一行的内参**来计算导出内参。横向比例是 `640 / 1280 = 0.5`，竖向比例是 `360 / 720 = 0.5`。[preprocessing/legacy/export_rgbd.py#L19](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L19)

| 写进 `camera_info.json` 的参数 | 从原始彩色内参怎么算 | 保存的结果 |
|---|---|---:|
| `fx`，矩阵第 1 行第 1 列 | `644.1136474609375 × 0.5` | `322.05682373046875` |
| `fy`，矩阵第 2 行第 2 列 | `642.5847778320312 × 0.5` | `321.2923889160156` |
| `cx`，矩阵第 1 行第 3 列 | `(643.2470092773438 + 0.5) × 0.5 − 0.5` | `321.3735046386719` |
| `cy`，矩阵第 2 行第 3 列 | `(361.23974609375 + 0.5) × 0.5 − 0.5` | `180.369873046875` |

`fx`、`fy` 描述长度在图上占多少像素，所以直接乘缩放比例。`cx`、`cy` 则是位置。第 `0` 个像素的中心距图像边缘 `0.5` 个像素，因此程序先加 `0.5`，把坐标转成从图像边缘量起的距离，缩小这段距离，再减 `0.5` 回到以像素中心编号的坐标。[preprocessing/legacy/export_rgbd.py#L28](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L28)

<a id="四个内参怎么理解"></a>

#### 4.2.2 四个内参怎么理解

![第一期实际彩色画面上的主点和像素，以及内参怎样决定水平和竖直视线](../../../archive-backup/new-system/results/first-session/raw-samples/camera-intrinsics-explained.png)

图里是第一期历史导出索引为 32 的 **640×360** 彩色帧，四个数来自上面表格的**第三行**，也就是截图里的 `camera_info.json`。[#421-导出图的四个内参怎么来的](#421-导出图的四个内参怎么来的) · [../data/processed-recordings/20260813_152548/rgbd/rgb/000032.png](../../../data/processed-recordings/20260813_152548/rgbd/rgb/000032.png) · [../data/processed-recordings/20260813_152548/rgbd/camera_info.json](../../../data/processed-recordings/20260813_152548/rgbd/camera_info.json)

1. **先求蓝点离相机正前方有多远。** 图上手动选了像素 `P = (450, 240)`，两个数从图像左上角数起。黄点 `C` 是相机正前方落在图上的位置，坐标来自输出 JSON 的 `cx=321.3735046386719` 和 `cy=180.369873046875`。用**蓝点坐标减黄点坐标**，就得到相对于正前方的像素偏移。

   ```text
   横向偏移 Δu = u - cx = 450 - 321.3735046386719 = 128.6264953613281 ≈ 128.63 像素
   竖向偏移 Δv = v - cy = 240 - 180.369873046875  =  59.630126953125 ≈  59.63 像素
   ```

   图像坐标的 `u` 向右增加，`v` 向下增加。两个差值都为正，所以 `P` 在主点的右下方。
2. **再求这个像素对应的视线。** `322.06`、`321.29` 是图里四舍五入显示的 `fx=322.05682373046875`、`fy=321.2923889160156`，仍来自同一份输出 JSON。把上一步的像素偏移除以对应的焦距，就得到了三维方向的比例。

   ```text
   水平 X/Z = Δu / fx = 128.6264953613281 / 322.05682373046875 ≈ 0.39939068
   竖直 Y/Z = Δv / fy =  59.630126953125  / 321.2923889160156  ≈ 0.18559458
   ```

   沿这条视线每向前 1 米，就向右约 **0.399 米**、向下约 **0.186 米**。图里的横向和竖向截面把两个比例分别显示为 `0.3994` 和 `0.1856`。虚线保持像素和主点不变，只把 `fx` 加倍，给出更靠近正前方的水平视线。

3. **最后用深度算出相机坐标中的三维点。** 这一步的用途是把二维影像里的一个像素变成建图程序可以放进地图的一个三维观测。同一帧的深度文件 `depth/000032.npy` 中，取第 `240` 行、第 `450` 列，保存的深度约为 **5.353 米**。按第一期建图采用的针孔模型，把该深度作为 `Z`，就得到这个像素对应的相机坐标。[../data/processed-recordings/20260813_152548/rgbd/depth/000032.npy](../../../data/processed-recordings/20260813_152548/rgbd/depth/000032.npy) · [../docs/PREPROCESSING.md](../november-workspace/docs/PREPROCESSING.md)

   ```text
   Z = 5.353000164031982 米              （向前，历史深度文件里的数值）
   X = (X/Z) × Z ≈ 0.39939068 × Z ≈ 2.13794 米  （向右）
   Y = (Y/Z) × Z ≈ 0.18559458 × Z ≈ 0.99349 米  （向下）
   ```

   DAAAM 再用同一帧的相机位姿把这个相机坐标中的点变换到地图坐标。这样，相机走到另一个位置后再次观察同一片表面，两次深度观测就能放到同一张地图上。[../docs/PREPROCESSING.md](../november-workspace/docs/PREPROCESSING.md)

#### 4.2.3 为什么建图用深度反投影

深度反投影是**标准相机几何**。像素和内参给出观察方向，深度确定这条视线上的三维位置。RealSense SDK 也提供这项操作，例如从深度图生成三维点。第一期建图时，DAAAM 的几何后端 Hydra 会用内参和深度执行这一步，再结合该帧位姿把观测放进地图。预处理要交给它的是时间和像素对应的 RGB-D、与图像匹配的标定，以及对应的相机位姿。三维点由建图时的相机模型计算。[https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0#intrinsic-camera-parameters](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0#intrinsic-camera-parameters) · [https://github.com/MIT-SPARK/Hydra/blob/main/src/input/camera.cpp](https://github.com/MIT-SPARK/Hydra/blob/main/src/input/camera.cpp)

#### 4.2.4 注释版 camera_info.json

截图里打开的就是这份历史预处理输出，同一期 `droid-dataset/camera_info.json` 指向它。下面是带行注释的阅读版，数值沿用原文件。[../data/processed-recordings/20260813_152548/rgbd/camera_info.json](../../../data/processed-recordings/20260813_152548/rgbd/camera_info.json)

```jsonc
{
  "width": 640,   // 导出图的宽度，有 640 列像素
  "height": 360,  // 导出图的高度，有 360 行像素
  "intrinsics": [  // 内参矩阵 K，图上黄点的位置和换算视线的尺度都在这里
    [322.05682373046875, 0, 321.3735046386719],  // [fx, 0, cx]，水平尺度和主点的列坐标
    [0, 321.2923889160156, 180.369873046875],    // [0, fy, cy]，竖直尺度和主点的行坐标
    [0, 0, 1]                                  // 矩阵写法中保留最后的常数 1
  ],
  "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],    // 导出时图像已经做过去畸变
  "distortion_model": "none"                   // 处理后的图像使用无畸变针孔模型
}
```

<details>
<summary>展开 camera_info.json 原文</summary>

```json
{
  "width": 640,
  "height": 360,
  "intrinsics": [
    [
      322.05682373046875,
      0,
      321.3735046386719
    ],
    [
      0,
      321.2923889160156,
      180.369873046875
    ],
    [
      0,
      0,
      1
    ]
  ],
  "distortion": [
    0.0,
    0.0,
    0.0,
    0.0,
    0.0
  ],
  "distortion_model": "none"
}
```

</details>

按相机坐标中的右、下、前三个方向写作 `X`、`Y`、`Z`，`K` 的第一行计算 `u = fx × (X/Z) + cx`，第二行计算 `v = fy × (Y/Z) + cy`。前两行里的 `0` 表示这套模型下横纵互相独立。图里是在反过来算，从 `u, v` 找到视线。[preprocessing/legacy/export_rgbd.py#L21](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L21) · [../data/processed-recordings/20260813_152548/mapping-1/mapping.log#L39](../../../data/processed-recordings/20260813_152548/mapping-1/mapping.log#L39)

#### 4.2.5 原始包里的标定 JSON 回读

采集时的标定保存在 `realsense.bag` 的二进制消息里。下面展开的是用 RealSense SDK 从同一期包直接回读并保存下来的完整 `source-calibration.json`。上方标定表的前两行来自此处的 `streams` 字段。[results/first-session/raw-samples/source-calibration.json](../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json) · [preprocessing/export_rgbd.py#L63](../../../archive-backup/new-system/preprocessing/export_rgbd.py#L63)

| JSON 字段 | 怎么读 |
|---|---|
| `depth_unit_m` | 原始深度整数每增加 1 对应多少米。本期大约是 `0.001`，所以图里的 `6178` 换算后约为 `6.178 米`。 |
| `streams[].type`、`width`、`height` | 先看这一段属于 `stream.depth` 还是 `stream.color`，再看该数据流的原始图像尺寸。 |
| `streams[].intrinsics` | 各流原始尺寸的 `K`，四个数的位置和注释版 `camera_info.json` 一样。 |
| `streams[].distortion`、`distortion_model` | 这一路图像的镜头畸变系数与模型，用于原图校正。 |
| `extrinsics[].source`、`target` | 坐标是从哪一路换到哪一路。要把深度点投到彩色图，读 `stream.depth` 到 `stream.color` 这一组。 |
| `rotation_column_major`、`translation_m` | 对应方向的旋转矩阵和米制平移，用于两台相机的坐标变换。 |

<details>
<summary>展开包内原始标定的 JSON 回读</summary>

```json
{
  "device": "Intel RealSense D455",
  "depth_unit_m": 0.0010000000474974513,
  "sdk_duration_s": 996.25961,
  "streams": [
    {
      "type": "stream.depth",
      "fps": 30,
      "format": "format.z16",
      "width": 848,
      "height": 480,
      "intrinsics": [
        [
          433.8808898925781,
          0,
          425.736328125
        ],
        [
          0,
          433.8808898925781,
          239.91839599609375
        ],
        [
          0,
          0,
          1
        ]
      ],
      "distortion": [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      "distortion_model": "distortion.brown_conrady"
    },
    {
      "type": "stream.color",
      "fps": 30,
      "format": "format.bgr8",
      "width": 1280,
      "height": 720,
      "intrinsics": [
        [
          644.1136474609375,
          0,
          643.2470092773438
        ],
        [
          0,
          642.5847778320312,
          361.23974609375
        ],
        [
          0,
          0,
          1
        ]
      ],
      "distortion": [
        -0.05565471202135086,
        0.06651534885168076,
        -0.0004282226727809757,
        0.0004979441873729229,
        -0.0218034740537405
      ],
      "distortion_model": "distortion.inverse_brown_conrady"
    }
  ],
  "extrinsics": [
    {
      "source": "stream.depth",
      "target": "stream.depth",
      "rotation_column_major": [
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0
      ],
      "translation_m": [
        0.0,
        0.0,
        0.0
      ]
    },
    {
      "source": "stream.depth",
      "target": "stream.color",
      "rotation_column_major": [
        0.9999985098838806,
        -0.0013139263028278947,
        -0.0011053301859647036,
        0.0013111126609146595,
        0.9999958872795105,
        -0.0025423362385481596,
        0.0011086660670116544,
        0.0025408833753317595,
        0.9999961853027344
      ],
      "translation_m": [
        -0.05903559550642967,
        -2.264215800096281e-05,
        0.00016894507280085236
      ]
    },
    {
      "source": "stream.color",
      "target": "stream.depth",
      "rotation_column_major": [
        0.9999985098838806,
        0.0013111126609146595,
        0.0011086660670116544,
        -0.0013139263028278947,
        0.9999958872795105,
        0.0025408833753317595,
        -0.0011053301859647036,
        -0.0025423362385481596,
        0.9999961853027344
      ],
      "translation_m": [
        0.05903567001223564,
        0.00010047390969702974,
        -0.00010343611938878894
      ]
    },
    {
      "source": "stream.color",
      "target": "stream.color",
      "rotation_column_major": [
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0
      ],
      "translation_m": [
        0.0,
        0.0,
        0.0
      ]
    }
  ]
}
```

</details>

### 4.3 04 帧时间

图中两帧在原始采集 CSV 中各占一行，以下摘录保留了文件里的时间值。两条设备时间都属于 `GLOBAL_TIME` 域，相差约 **0.034 毫秒**。[../data/original-recordings/20260813_152548/realsense.timestamps.csv#L1375](../../../data/original-recordings/20260813_152548/realsense.timestamps.csv#L1375)

| 图像流 | 帧号 | 主机时间 `host_time_s`（秒） | 设备时间 `rs_timestamp_ms`（毫秒） |
|---|---:|---:|---:|
| Depth | 96 | 1786605961.708495855 | 1786605961688.192383 |
| Color | 104 | 1786605961.708526850 | 1786605961688.226318 |

#### 4.3.1 帧时间在哪里用

第一期这个例子里，彩色帧号是 `104`，深度帧号是 `96`。它们由 RealSense SDK 作为同一个帧组返回。历史导出保留这组的**彩色采集时间**，从毫秒换成秒，存成 `timestamps.json` 的第 `32` 个索引值 `1786605961.6882262`。它距第 0 组约 **3.196 秒**。对应的文件都叫 `000032`，位姿则在 `poses.txt` 的第 33 行，因为文件行号从 1 数，导出索引从 0 数。[../data/processed-recordings/20260813_152548/rgbd/timestamps.json](../../../data/processed-recordings/20260813_152548/rgbd/timestamps.json) · [../data/processed-recordings/20260813_152548/droid-1/frame-audit.csv#L34](../../../data/processed-recordings/20260813_152548/droid-1/frame-audit.csv#L34)

- **DROID 用顺序估计运动。** 这一期的调用是 `native.track(i, ...)`，传给 DROID 的 `i` 是导出帧索引。同一索引对应的真实 `ts[i]` 保存下来，用来追溯每个输出位姿对应哪次采集。[preprocessing/estimate_poses.py#L23](../../../archive-backup/new-system/preprocessing/estimate_poses.py#L23)
- **DAAAM 用真实时间标记观测。** 加载器用同一索引取 RGB、深度、位姿和时间。物体的观测发生在什么时候、两个观测间隔多久，都按这个时间记录。第一期启用的额外运动掩码也按帧时间查找。[https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/image_sequence.py](https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/image_sequence.py) · [run_first_session.py#L74](../../../archive-backup/new-system/run_first_session.py#L74)

### 4.4 05 雷达点云和 06 本体位姿

![第一期首帧 Fast-LIO 点云的俯视图](../../../archive-backup/new-system/results/first-session/raw-samples/lidar-scan-000000.png)

这是录制保存的 `scan_000000.npz`，共 **2,447 个点**，坐标系为 `odom`。每个点有 `x, y, z` 坐标和对应的强度值。图上横纵轴是 `x, y`，颜色表示 `z`。红圈标出文件中的第一个点。[../data/original-recordings/20260813_152548/lidar/frames/scan_000000.npz](../../../data/original-recordings/20260813_152548/lidar/frames/scan_000000.npz)

| 同一雷达帧中的记录 | 样本数值 |
|---|---|
| 点云的第一个点 | `x=-6.248923, y=2.426250, z=-0.236997` 米，强度 `1` |
| `trajectory.csv` 对应的本体位置 | `x=-0.003445918, y=-0.009247048, z=1.209486016` 米 |
| 同一行的本体朝向 | 四元数 `(qx, qy, qz, qw) = (0.172641163, 0.982806962, 0.001251635, 0.065451797)` |

`trajectory.csv` 第 2 行的 `frame_file` 就是 `scan_000000.npz`，位姿记录的是 **机器人本体 `body` 在 `odom` 中的位置和朝向**。[../data/original-recordings/20260813_152548/lidar/trajectory.csv#L2](../../../data/original-recordings/20260813_152548/lidar/trajectory.csv#L2)

### 4.5 07–10 IMU、视频和采集配置

| 编号 | 原始文件或数据流 | 样本 |
|---|---|---|
| 07 | bag 内的 `Accel` | 该流第一条消息的 `x, y, z` 加速度为 `(0.382459, -9.620323, -1.108151)` m/s²。 |
| 08 | bag 内的 `Gyro` | 该流第一条消息的 `x, y, z` 角速度为 `(-0.002662, 0.005859, 0.002662)` rad/s。 |
| 09 | `realsense.mp4` | 可直接回看这次录制。视频为 `1280×720`、`30 fps`，共 `29,827` 帧。 [../data/original-recordings/20260813_152548/realsense.mp4](../../../data/original-recordings/20260813_152548/realsense.mp4) |
| 10 | `session_config.json` | `streams` 为 `depth,color,accel,gyro`，加速度计配置 `100 Hz`、陀螺仪配置 `200 Hz`、雷达保存配置 `10 Hz`。 [../data/original-recordings/20260813_152548/session_config.json](../../../data/original-recordings/20260813_152548/session_config.json) |

两条 IMU 样本分别取各自数据流的第一条消息。测量值从 bag 解码，CSV 记录两条消息各自的采样时间。[../data/original-recordings/20260813_152548/realsense.bag](../../../data/original-recordings/20260813_152548/realsense.bag) · [../data/original-recordings/20260813_152548/realsense.timestamps.csv#L2](../../../data/original-recordings/20260813_152548/realsense.timestamps.csv#L2)

## 5. 预处理流程

**这条 RGB-D 路线需要额外估计的是每帧相机位姿。** 彩色、深度、标定和时间都已采到，预处理要把这些已有数据整理成时间对应、像素对齐、单位明确的一组输入。历史运行还采用了抽帧和缩小，目的是减少后续定位、分割和建图的计算量。

### 5.1 第一步整理已有的彩色、深度、内参和时间

| 序号 | 动作 | 为什么做 | 第一期实际怎么做 |
|---:|---|---|---|
| 1 | 按帧组读彩色与深度 | 相机在移动，需要把时间上对应的颜色和深度放成一组。 | 用 RealSense SDK 离线读取帧组，按彩色帧号去重。只保存同时有彩色和深度的组。 |
| 2 | 每 3 个彩色帧保留 1 个 | 减少后续处理的帧数。 | 从去重后的彩色序列取第 0、3、6……帧。本期导出约 10 帧/秒。 |
| 3 | 将深度对齐到彩色图 | 彩色与深度传感器位置和原始尺寸不同。同一个物体在两张原图上的像素位置也可能不同。 | 用 RealSense SDK 和包内标定，将 848×480 深度投到 1280×720 的彩色图网格，使对应位置可以一起取颜色和深度。 |
| 4 | 将深度转成米并校正图像 | 建图要按实际长度计算。校正后的像素要和下游采用的针孔相机模型一致。 | 深度乘设备比例，本期约为 0.001 米/单位。用包内畸变模型生成校正映射，再对彩色和已对齐的深度一起重采样。 |
| 5 | 图像缩小并更新内参 | 减少每帧像素数，同时让内参继续对应输出图像。 | 彩色和深度的宽高各减半至 640×360。调整焦距和主点的像素坐标，将输出内参写入 `rgbd/camera_info.json`。例如第一期的 `fx` 从约 644.11 像素变为 322.06 像素。 |
| 6 | 保存每组图像与时间 | 后续要按组对应彩色、深度和位姿。 | 同一组用同编号保存为 `rgbd/rgb/*.png` 和 `rgbd/depth/*.npy`。从 bag 取保留彩色帧的时间，将毫秒换成秒并写入 `rgbd/timestamps.json`，保留真实的帧间间隔。 |

**表里的六项全部由 `legacy/export_rgbd.py` 完成。** 这一步从 bag 得到 **9,940 组 640×360 RGB-D**、内参和时间戳，保存在 `rgbd/`。完整的建图输入准备还包括以下代码。[preprocessing/legacy/export_rgbd.py](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py) · [../data/processed-recordings/20260813_152548/export_rgbd-command.json](../../../data/processed-recordings/20260813_152548/export_rgbd-command.json) · [../data/processed-recordings/20260813_152548/rgbd/export-report.json](../../../data/processed-recordings/20260813_152548/rgbd/export-report.json)

| 后续工作 | 代码 | 第一期的输出 |
|---|---|---|
| 为每组估计一个相机位姿 | [#521-带注释的完整位姿估计代码](#521-带注释的完整位姿估计代码) | `droid-1/pose/poses.txt` |
| 设置地图的原点和向上方向，并比较候选 | [preprocessing/orient_world.py](../../../archive-backup/new-system/preprocessing/orient_world.py) · [preprocessing/compare_poses.py](../../../archive-backup/new-system/preprocessing/compare_poses.py) | 第一期开图选用了定向后的 `droid-world/pose/poses.txt` |
| 把图像、内参、时间和选中位姿组装到一起 | [../daaam-tools/run_all_private_sessions.py#L68](../../../archive-backup/daaam-tools/run_all_private_sessions.py#L68) · [preprocessing/dataset.py](../../../archive-backup/new-system/preprocessing/dataset.py) | `droid-dataset/`，供 DAAAM 读取 |
| 生成第一期配置启用的额外运动掩码 | [preprocessing/motion_evidence.py](../../../archive-backup/new-system/preprocessing/motion_evidence.py) | `mapping-1/motion-evidence/` |

<a id="从-bag-查看话题和导出文件"></a>

#### 5.1.1 从 bag 查看话题和导出文件

**只想列出包里有什么**时，用 `rosbags` 读取话题索引。下列代码从项目根目录执行，打印话题名、消息类型和条数。第一个表里的 `29,827` 就是彩色图像话题的 `msgcount`。[preprocessing/audit_streams.py](../../../archive-backup/new-system/preprocessing/audit_streams.py)

```bash
~/.venvs/daaam/bin/python -B - <<'PY'
from pathlib import Path
from rosbags.rosbag1 import Reader

path = Path("data/original-recordings/20260813_152548/realsense.bag")
with Reader(path) as bag:
    for topic in sorted(bag.connections, key=lambda c: c.topic):
        print(topic.topic, topic.msgtype, topic.msgcount, sep="\t")
PY
```

**要把图像真正写成文件**时，用项目的历史导出入口。从项目根目录执行以下命令，输出路径选一个新目录。它从第一期原包读取帧组，按历史的 `stride=3`、`scale=0.5` 导出前 3 组。[preprocessing/run.py](../../../archive-backup/new-system/preprocessing/run.py) · [preprocessing/legacy/export_rgbd.py](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py)

```bash
python3 new-system/preprocessing/run.py legacy-export \
  --bag data/original-recordings/20260813_152548/realsense.bag \
  --output new-system/outputs/first-session-bag-export-demo \
  --stride 3 --scale 0.5 --max-frames 3
```

#### 5.1.2 带注释的完整历史导出代码

这就是 `legacy/export_rgbd.py` 的完整逻辑。展开后的代码里，`[1]` 到 `[6]` 对应上表的六个序号。第 4 步在首组有效数据到达时计算采样表，后续每组都查这张表校正图像；第 5 步也在此时写一次 `camera_info.json`，随后每组都用同一输出尺寸。[#515-第-4-步怎样计算去畸变映射](#515-第-4-步怎样计算去畸变映射) · [#516-第-5-步怎样生成-camera_infojson](#516-第-5-步怎样生成-camera_infojson) · [preprocessing/legacy/export_rgbd.py](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py)

<details>
<summary>展开完整 Python 代码</summary>

```python
"""Export aligned, SDK-rectified RGB-D at 10 Hz without inventing camera poses."""
import argparse, json, time
from pathlib import Path

import cv2, numpy as np, pyrealsense2 as rs


# 接收本期 bag 和输出路径。stride 是时间抽样，args.scale 是图像缩放。
p = argparse.ArgumentParser()
p.add_argument('--bag', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--stride', type=int, default=3)
p.add_argument('--scale', type=float, default=.5)
p.add_argument('--max-frames', type=int, default=1000000)
args = p.parse_args()

# [6] 准备新输出目录，彩色和深度分别存放。
if args.output.exists():
    raise FileExistsError(args.output)
for s in ['rgb', 'depth']:
    (args.output / s).mkdir(parents=True, exist_ok=True)

# [1] 打开同一期录制，读取 SDK 同步帧组里的彩色和深度。
cv2.setNumThreads(4)
pipeline = rs.pipeline()
config = rs.config()
config.enable_device_from_file(str(args.bag), repeat_playback=False)
config.enable_stream(rs.stream.color)
config.enable_stream(rs.stream.depth)
profile = pipeline.start(config)
playback = profile.get_device().as_playback()
playback.set_real_time(False)

# [4] scale 是该设备的深度单位（米/原始计数），与 args.scale 含义不同。
scale = profile.get_device().first_depth_sensor().get_depth_scale()
# [3] 创建深度对齐到彩色的 SDK 处理器。
align = rs.align(rs.stream.color)
last = -1
seen = 0
timestamps = []
mapping = None
started = time.monotonic()
validdepth = []

try:
    while len(timestamps) < args.max_frames:
        try:
            # [1] 等 SDK 提供下一组彩色和深度帧。
            frames = pipeline.wait_for_frames(10000)
        except RuntimeError:
            # 播放到包末停止，其他 SDK 错误继续抛出。
            if playback.current_status() == rs.playback_status.stopped:
                break
            raise

        # [1] 彩色缺失或与上次见到的帧号相同就跳过。
        color = frames.get_color_frame()
        if not color or color.get_frame_number() == last:
            continue
        last = color.get_frame_number()
        seen += 1

        # [2] 去重后按彩色序号取第 0、3、6……组，stride 从参数读取。
        if (seen - 1) % args.stride:
            continue

        # [3] 用 SDK 和包内标定，将深度投到彩色网格。只导出彩色与深度齐全的组。
        frames = align.process(frames)
        color = frames.get_color_frame()
        dep = frames.get_depth_frame()
        if not color or not dep:
            continue
        intr = color.profile.as_video_stream_profile().get_intrinsics()

        if mapping is None:
            # [4] 第一组有效图像上建立去畸变的采样表，供随后各组复用。
            w, h = intr.width, intr.height
            print('Preparing SDK rectification', w, h, flush=True)
            rays = np.array(
                [
                    rs.rs2_deproject_pixel_to_point(intr, [float(x), float(y)], 1.)
                    for y in range(h)
                    for x in range(w)
                ],
                dtype=np.float32,
            ).reshape(h, w, 3)

            # 这里的 fx、fy 是整张图的坐标数组。intr.fx、intr.fy 才是焦距。
            fx = rays[:, :, 0] * intr.fx + intr.ppx
            fy = rays[:, :, 1] * intr.fy + intr.ppy
            gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            mx, my = gx.copy(), gy.copy()

            # 找到校正后每个像素应当在原图哪个位置取样，沿用历史的 12 次迭代。
            for _ in range(12):
                mx += gx - cv2.remap(fx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                my += gy - cv2.remap(fy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

            residual = np.hypot(
                cv2.remap(fx, mx, my, cv2.INTER_LINEAR) - gx,
                cv2.remap(fy, mx, my, cv2.INTER_LINEAR) - gy,
            )
            # 保留落在图内、回算偏差小于 0.08 像素的采样位置。
            # 无效位置设为 -1，之后在 remap 中落到图像外并填零。
            valid = (mx >= 0) & (mx < w - 1) & (my >= 0) & (my < h - 1) & (residual < .08)
            mx[~valid] = -1
            my[~valid] = -1
            mapping = (mx, my)

            # [5] w、h 来自包内彩色标定，第一期是 1280×720。
            # 缩放参数为 0.5，先确定最终尺寸 640×360，再得到 sx = sy = 0.5。
            nw, nh = round(w * args.scale), round(h * args.scale)
            sx, sy = nw / w, nh / h
            # 焦距是以像素量出的尺度，直接乘比例。ppx、ppy 就是主点 cx、cy。
            # 主点先加 0.5 改成从图像边缘量的距离，缩放后减 0.5 回到像素中心坐标。
            # 输出图已应用上面的去畸变映射，文件记录供后续使用的针孔模型。
            camera = dict(
                width=nw,
                height=nh,
                intrinsics=[
                    [intr.fx * sx, 0, (intr.ppx + .5) * sx - .5],
                    [0, intr.fy * sy, (intr.ppy + .5) * sy - .5],
                    [0, 0, 1],
                ],
                distortion=[0.] * 5,
                distortion_model='none',
            )
            (args.output / 'camera_info.json').write_text(json.dumps(camera, indent=2))

        # OpenCV 的 PNG 写入接口接收 BGR 顺序。录制已经是 BGR 时可以直接用。
        rgb = np.asanyarray(color.get_data())
        if color.profile.format() == rs.format.rgb8:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        elif color.profile.format() != rs.format.bgr8:
            raise RuntimeError('Unexpected RGB format')

        # [4] 将原始整数深度转成米。对齐后的深度和彩色共用去畸变采样表。
        depth = np.asanyarray(dep.get_data()).astype(np.float32) * scale
        rgb = cv2.remap(rgb, *mapping, cv2.INTER_LINEAR)
        depth = cv2.remap(depth, *mapping, cv2.INTER_NEAREST)

        # [5] 彩色按区域重采样，深度取最近的像素值。第一期 args.scale 为 0.5。
        if args.scale != 1:
            rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            depth = cv2.resize(depth, (nw, nh), interpolation=cv2.INTER_NEAREST)

        # [6] 组号从 0 开始。用组内彩色的原采集时间，毫秒转秒。
        i = len(timestamps)
        ts = color.get_timestamp() / 1000
        if timestamps and ts <= timestamps[-1]:
            raise RuntimeError('Non-increasing camera timestamps')
        cv2.imwrite(str(args.output / 'rgb' / f'{i:06d}.png'), rgb, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        np.save(args.output / 'depth' / f'{i:06d}.npy', depth)
        timestamps.append(ts)
        validdepth.append(float(np.mean(depth > 0)))

        # 写阶段进度，记录数量、时间跨度和实际运行耗时。
        if i % 100 == 0:
            print('Export', i, 'seconds', ts - timestamps[0], flush=True)
            (args.output / 'progress.json').write_text(
                json.dumps(dict(frames=i + 1, span_s=ts - timestamps[0], elapsed_s=time.monotonic() - started))
            )
finally:
    pipeline.stop()

if not timestamps:
    raise RuntimeError('No synchronized RGB-D frames')

# [6] 保存时间列表和历史导出报告。实际位姿由下面的 DROID 步骤生成。
(args.output / 'timestamps.json').write_text(json.dumps(timestamps))
report = dict(
    source_bag=str(args.bag),
    source_color_frames_seen=seen,
    frames=len(timestamps),
    duration_s=timestamps[-1] - timestamps[0],
    elapsed_s=time.monotonic() - started,
    stride=args.stride,
    image_scale=args.scale,
    depth_units='metres',
    depth_valid_fraction_median=float(np.median(validdepth)),
    poses='not estimated here; use calibrated body odometry',
    rectification='SDK inverse-Brown deprojection, inverse mapping; same camera optical frame',
)
(args.output / 'export-report.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
```

</details>

#### 5.1.3 导出文件怎样对应下面的图

下面三行样本每行是一组数据。同一行的两张图用同一个组号。用第一行的 `000032` 举例，对应关系如下。

| 导出文件 | 文件里存什么 | 在图中怎么找到 |
|---|---|---|
| [../data/processed-recordings/20260813_152548/rgbd/rgb/000032.png](../../../data/processed-recordings/20260813_152548/rgbd/rgb/000032.png) | 导出索引 `32` 对应的 640×360 彩色图。 | 左边第一张图。 |
| [../data/processed-recordings/20260813_152548/rgbd/depth/000032.npy](../../../data/processed-recordings/20260813_152548/rgbd/depth/000032.npy) | 同一组的 360 行 × 640 列深度数字表，单位为米。 | 右边第一张图是这张数字表的着色预览。白圈 `(u=450,v=240)` 处从数组 `[240,450]` 读取，约为 `5.353 米`。 |
| [../data/processed-recordings/20260813_152548/rgbd/camera_info.json](../../../data/processed-recordings/20260813_152548/rgbd/camera_info.json) | 导出图的 `width=640`、`height=360` 和适用于这套像素网格的内参。第一期各组共用。 | 图的顶部标着 `640×360`。这些内参供 DAAAM 解释图上每个像素的观察方向。 |
| [../data/processed-recordings/20260813_152548/rgbd/timestamps.json](../../../data/processed-recordings/20260813_152548/rgbd/timestamps.json) | 从 0 开始索引的一组采集时刻，单位为秒。 | 第一行标的「距首组 3.196 秒」取 `timestamps[32] − timestamps[0]`，即 `1786605961.6882262 − 1786605958.4922664`，四舍五入得 `3.196`。 |

我用上面的参数在临时目录实际导出了前 3 组，图像像素、深度、内参和时间均与第一期历史文件一致。各组对应的相机位姿在第二步生成，下面的样本表也给出了位姿文件的行号。[../data/processed-recordings/20260813_152548/rgbd/export-report.json](../../../data/processed-recordings/20260813_152548/rgbd/export-report.json)

#### 5.1.4 第一期开头、中段和末尾的三组实际输出

![第一期实际导出的 000032、004970、009939 三组彩色图和米制深度图](../../../archive-backup/new-system/results/first-session/processed-samples/rgbd-groups.png)

每行是一组 **640×360** 的彩色图和深度图。白圈标在各组的同一图像坐标 `(u=450, v=240)`，可以直接从对应的 PNG 和 NPY 读出颜色和深度。右图的黑色表示深度原值 `0`，超过 8 米的值用色条上限的颜色显示。

| 导出组号 | 包内彩色 / 深度帧号 | `timestamps.json` 中的时间（秒） | 白圈深度（米） | 实际文件 |
|---|---:|---:|---:|---|
| `000032` | `104 / 96` | `1786605961.6882262` | 5.353 | [../data/processed-recordings/20260813_152548/rgbd/rgb/000032.png](../../../data/processed-recordings/20260813_152548/rgbd/rgb/000032.png) · [../data/processed-recordings/20260813_152548/rgbd/depth/000032.npy](../../../data/processed-recordings/20260813_152548/rgbd/depth/000032.npy) · [../data/processed-recordings/20260813_152548/droid-dataset/pose/poses.txt#L33](../../../data/processed-recordings/20260813_152548/droid-world/pose/poses.txt#L33) |
| `004970` | `14922 / 14914` | `1786606456.220799` | 4.575 | [../data/processed-recordings/20260813_152548/rgbd/rgb/004970.png](../../../data/processed-recordings/20260813_152548/rgbd/rgb/004970.png) · [../data/processed-recordings/20260813_152548/rgbd/depth/004970.npy](../../../data/processed-recordings/20260813_152548/rgbd/depth/004970.npy) · [../data/processed-recordings/20260813_152548/droid-dataset/pose/poses.txt#L4971](../../../data/processed-recordings/20260813_152548/droid-world/pose/poses.txt#L4971) |
| `009939` | `29835 / 29827` | `1786606953.9217942` | 1.456 | [../data/processed-recordings/20260813_152548/rgbd/rgb/009939.png](../../../data/processed-recordings/20260813_152548/rgbd/rgb/009939.png) · [../data/processed-recordings/20260813_152548/rgbd/depth/009939.npy](../../../data/processed-recordings/20260813_152548/rgbd/depth/009939.npy) · [../data/processed-recordings/20260813_152548/droid-dataset/pose/poses.txt#L9940](../../../data/processed-recordings/20260813_152548/droid-world/pose/poses.txt#L9940) |

三组共用这一期的 `camera_info.json`，每组各取自己在 `timestamps.json` 里的时间值。表里的位姿来自下一步的 DROID 和坐标定向，按组号对应到最终建图输入。三组的包内帧号也通过 SDK 回读确认，按历史步骤重新处理后，彩色和深度都与保存文件逐像素一致。[../data/processed-recordings/20260813_152548/rgbd/camera_info.json](../../../data/processed-recordings/20260813_152548/rgbd/camera_info.json) · [../data/processed-recordings/20260813_152548/rgbd/timestamps.json](../../../data/processed-recordings/20260813_152548/rgbd/timestamps.json)

#### 5.1.5 第 4 步怎样计算去畸变映射

**去畸变要解决的是「校正后这一个像素，该从原图哪个位置取值？」** 第一期的彩色镜头带有畸变。原图上的像素位置会偏离针孔模型预测的位置，偏差随像素位置变化。第 3 步做完后，深度已经放在原彩色图的网格上，所以彩色和深度都要用同一张采样表移到校正后的网格上。此时宽高仍是 **1280×720**。[#425-原始包里的标定-json-回读](#425-原始包里的标定-json-回读) · [preprocessing/legacy/export_rgbd.py#L19](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L19)

这套计算来自第一期调用的 RealSense 导出脚本。SDK 根据包里的 `inverse_brown_conrady` 标定计算视线，脚本用针孔投影得到校正坐标，再用自己实现的残差迭代求出 OpenCV 要用的反向采样表。[../data/processed-recordings/20260813_152548/export_rgbd-command.json](../../../data/processed-recordings/20260813_152548/export_rgbd-command.json) · [../daaam-tools/export_realsense_rgbd.py#L24](../../../archive-backup/daaam-tools/export_realsense_rgbd.py#L24)

![第一期真实彩色帧中，校正后像素 A 怎样查表找到原图的分数坐标并取色](../../../archive-backup/new-system/results/first-session/processed-samples/rectification-mapping.png)

1. **先算正向关系，从原图像素找校正后的位置。** 遍历原图的每个像素，把坐标和包内彩色标定交给 `rs2_deproject_pixel_to_point`。SDK 按包里的畸变模型求出该像素的视线，用 `Z=1` 取视线方向 `(X,Y,1)`。随后用同一组彩色内参做针孔投影，得到校正坐标 `(intr.fx × X + intr.ppx, intr.fy × Y + intr.ppy)`。代码里的数组 `fx`、`fy` 存这两个坐标，带 `intr.` 的 `intr.fx`、`intr.fy` 才是镜头焦距。这里的 `Z=1` 只用来计算方向，每帧的实际深度另从深度图读取。[https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0) · [preprocessing/legacy/export_rgbd.py#L24](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L24)
2. **再倒过来，从每个输出像素反查原图。** `cv2.remap` 需要的是输出到原图的采样坐标。代码对每个目标 `(gx,gy)`，先猜从原图同一坐标取值，再用上一步的关系检查猜测投影到了哪里。把「目标坐标减去投影坐标」得到的差加到猜测上，先修正横坐标，再用更新后的横坐标修正纵坐标。历史脚本重复 12 次，最后保留落在代码规定的图内范围且回算偏差小于 `0.08` 像素的位置，将原图取样列和行分别保存在 `mx`、`my` 两张表里。无效位置在表中记为 `(-1,-1)`，重采样时输出填零。[https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html) · [preprocessing/legacy/export_rgbd.py#L25](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L25)

   以图中 `A` 点为例。先猜原图坐标 `(1200,100)`，这个位置的视线投到校正图时落在约 `(1205.6433,97.4694)`。横坐标偏右了 `5.6433` 像素，所以第一次更新原图取样的横坐标到 `1200 + (1200 − 1205.6433) = 1194.3567`。纵坐标接着用更新后的横坐标计算。第一轮得到约 `(1194.3567,102.5830)`，12 轮后得到图中标出的取样位置。

3. **每帧查表取值。** 图中 `A` 点表示校正后的 `(u=1200,v=100)`。采样表 `mx[100,1200]`、`my[100,1200]` 给出原彩色图位置约 `(1194.2925,102.5701)`，回算偏差约 `0.0072` 像素。这个位置夹在四个像素之间，彩色做双线性插值，得到这帧的 RGB `[197,52,174]`。已对齐的深度也从同一位置附近取值，用最近邻保留单个深度采样，避免把物体边界两侧的远近值平均起来。[preprocessing/legacy/export_rgbd.py#L32](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L32)

**为什么首组算一次就够？** 采样表由该期彩色流的尺寸、内参和畸变参数决定。只要这些标定和尺寸保持一致，相机拍到不同场景时，需要从原图哪一列、哪一行取值仍然相同，变化的是该位置的颜色和深度。每一期从自己的 bag 读标定，生成自己的一张表。

**可以省掉吗？** 第一期继续使用当前的针孔建图入口时，应对这一批带畸变的图像先做校正。直接跳过校正并继续按无畸变针孔模型计算，会让像 `A` 这样的像素对应到错误的视线，进而影响三维点的位置。上游已经提供校正好的图像和匹配的内参时，可以省去这次重复校正。若定位和融合都改用支持原始畸变模型的算法，也可以让它们用包内畸变参数处理。深度转米和深度对齐是独立的操作，仍要满足各自的输入要求。

DAAAM 的 CODa 示例同样读取校正图和匹配的内参。CODa 工具用该数据集的 `K`、`D`、`R`、`P` 调用 OpenCV `initUndistortRectifyMap` 生成采样表，第一期则用 RealSense SDK 和上面的迭代生成采样表。[https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/coda.py](https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/coda.py) · [https://github.com/ut-amrl/coda-devkit/blob/main/helpers/geometry.py](https://github.com/ut-amrl/coda-devkit/blob/main/helpers/geometry.py)

#### 5.1.6 第 5 步怎样生成 camera_info.json

**是的，`camera_info.json` 是导出脚本生成的。** 镜头的标定值来自 bag，脚本把它们换算到实际导出的图像尺寸。第一期用的是**彩色**内参，因为第 3 步已经把深度放到了彩色网格，第 4 步用这组彩色内参定义校正后的针孔网格。两张输出图因此共用一份内参。[#42-03-相机标定](#42-03-相机标定) · [../data/processed-recordings/20260813_152548/rgbd/camera_info.json](../../../data/processed-recordings/20260813_152548/rgbd/camera_info.json)

| 代码里的量 | 第一期具体怎么算 | 得到什么 |
|---|---|---|
| `nw, nh` | `round(1280 × 0.5)`、`round(720 × 0.5)` | 输出宽 `640`、高 `360`，写入 `width`、`height`。 |
| `sx, sy` | `640 / 1280`、`360 / 720` | 横纵方向的实际比例均为 `0.5`。先算整像素宽高，再除以原尺寸，可把取整算进去。 |
| `intr.fx * sx`、`intr.fy * sy` | `644.1136474609375 × 0.5`、`642.5847778320312 × 0.5` | `fx=322.05682373046875`，`fy=321.2923889160156`。焦距的单位是像素，所以像素尺度减半。 |
| `(intr.ppx + .5) * sx - .5`、`(intr.ppy + .5) * sy - .5` | `(643.2470092773438 + 0.5) × 0.5 − 0.5`、`(361.23974609375 + 0.5) × 0.5 − 0.5` | `cx=321.3735046386719`，`cy=180.369873046875`。SDK 的 `ppx,ppy` 就是主点坐标 `cx,cy`。 |
| `distortion`、`distortion_model` | 第 4 步已将图像校正到针孔网格 | 写入五个 `0` 和 `none`，表示这套导出图按无畸变针孔模型解释。 |

**为什么主点要先加 `0.5`，最后再减 `0.5`？** 横向第 `0` 列像素的中心编号是 `0`，它离图像左边缘有半个像素。`cx + 0.5` 就是从左边缘量到主点的距离。先把这段距离乘 `sx`，再减去输出图的半个像素，才能得到从输出像素中心编号的 `cx`。纵向按同样的办法从上边缘量。以缩小一半为例，原图的第 `0`、`1` 列中心合起来的中点在 `u=0.5`。套用 `(0.5 + 0.5) × 0.5 − 0.5`，这个中点恰好落到输出的第 `0` 列中心。这里换算的是像素网格的几何坐标，各种重采样方法按自己的规则取颜色和深度数值。[#424-注释版-camera_infojson](#424-注释版-camera_infojson)

**为什么缩图后要换算？** 把针孔投影 `u = fx × X/Z + cx` 代入像素中心变换 `u′ = sx × (u + 0.5) − 0.5`，就得到 `u′ = (sx × fx) × X/Z + [sx × (cx + 0.5) − 0.5]`。所以用换算后的焦距和主点，同一条视线在两种网格上有相同的 `X/Z`，纵向同理。第一期缩小一半时，输出像素 `(u′,v′)` 的中心对应校正网格的 `(2u′+0.5,2v′+0.5)`，恰好是彩色 `INTER_AREA` 所覆盖的 2×2 区域的中心。深度的 `INTER_NEAREST` 在这个比例下取 `(2u′,2v′)` 的深度值，公式描述的是输出网格中心的视线。[https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0#pixel-coordinates](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0#pixel-coordinates) · [preprocessing/legacy/export_rgbd.py#L28](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L28)

用图中 `000032` 的像素 `u=450` 做例子，它在缩小前的**校正网格**上对应 `u=(450+0.5)/0.5−0.5=900.5`。在各自网格上使用匹配的内参，横向方向都为 `X/Z≈0.3994`。若在 640×360 图上直接拿旧的 `cx=643.247…` 和 `fx=644.114…` 计算 `(450−cx)/fx`，会得到 `−0.3000`，把本来朝右的视线误算成朝左。[#422-四个内参怎么理解](#422-四个内参怎么理解)

第一期的 DAAAM 图像序列入口读取已导出的 RGB-D 和 `camera_info.json`，建图命令用 `--scale 1`。官方 DAAAM-ROS 的裁剪缩放工具采用另一套主点换算，把裁剪后的 `cx`、`cy` 直接乘比例。若用同一份原始内参、无裁剪并缩小一半，它算出的 `fx`、`fy` 与第一期相同，`cx`、`cy` 各比第一期大 `0.25` 个输出像素。[../data/processed-recordings/20260813_152548/mapping-1/command.json#L12](../../../data/processed-recordings/20260813_152548/mapping-1/command.json#L12) · [https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/image_sequence.py](https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/image_sequence.py) · [https://github.com/MIT-SPARK/DAAAM-ROS/blob/main/src/daaam_ros/nodes/dataloader/image_utils.py#L135-L148](https://github.com/MIT-SPARK/DAAAM-ROS/blob/main/src/daaam_ros/nodes/dataloader/image_utils.py#L135-L148)

**可以省掉吗？** 保留校正后的 **1280×720** 输出时，`sx=sy=1`，四个值代入后原样返回，可以省去尺寸换算。仍要让后续读到用于这张校正图的内参。若输出 **640×360**，就要提供和这套像素坐标匹配的内参。

### 5.2 第二步补出每组图像对应的相机位姿

1. **估计拍摄位置和朝向。** DROID-SLAM 读入导出的彩色图、米制深度和内参，通过连续画面估计相机运动，为全部 9,940 组图像导出位姿。原始估计保存在 `droid-1/pose/poses.txt`。[preprocessing/estimate_poses.py](../../../archive-backup/new-system/preprocessing/estimate_poses.py) · [../data/processed-recordings/20260813_152548/droid_trial_1-command.json](../../../data/processed-recordings/20260813_152548/droid_trial_1-command.json)
2. **设置地图的向上方向和原点。** 从开头约 30 秒的 RGB-D 地面观测估计哪个方向朝上，再把首帧相机位置设为原点。给整条 DROID 轨迹应用同一个旋转和平移，保留各帧之间的相对运动。结果在 `droid-world/pose/poses.txt`。[preprocessing/orient_world.py](../../../archive-backup/new-system/preprocessing/orient_world.py) · [../data/processed-recordings/20260813_152548/droid-world/world-orientation.json](../../../data/processed-recordings/20260813_152548/droid-world/world-orientation.json)
3. **比较两套位姿候选。** 第一期还用雷达点云做地面参考和相机与雷达的标定核对。Fast-LIO 轨迹描述的是机器人本体，通过时间匹配和本体到相机的外参换算成一套相机位姿。历史流程对比了两套位姿各自能覆盖多少帧，以及用它们放置相邻帧深度时，同一处表面能否对齐。最终选择 DROID，所以交给 DAAAM 的就是上一步得到的 DROID 位姿，表面深度来自 RealSense。[../data/processed-recordings/20260813_152548/lidar-input-audit/calibration-report.json](../../../data/processed-recordings/20260813_152548/lidar-input-audit/calibration-report.json) · [preprocessing/compare_poses.py](../../../archive-backup/new-system/preprocessing/compare_poses.py) · [../data/processed-recordings/20260813_152548/pose-selection.json](../../../data/processed-recordings/20260813_152548/pose-selection.json)

#### 5.2.1 带注释的完整位姿估计代码

**位姿是从连续画面推出来的。** 同一处场景在前后帧中的像素位置会随相机移动而变化。DROID-SLAM 在多帧图像中估计像素的对应关系，调整相机的位置、朝向和内部深度估计，使同一处场景投影到各帧时尽量对得上。每帧的内参说明像素对应哪条视线，RealSense 的米制深度为估计提供实际尺度。[https://arxiv.org/abs/2108.10869](https://arxiv.org/abs/2108.10869) · [../daaam-runtime/odometry-comparison-20261106/DROID-SLAM/droid_slam/droid.py#L61](../../../daaam-runtime/odometry-comparison-20261106/DROID-SLAM/droid_slam/droid.py#L61)

| 代码注释 | 输入与结果 |
|---|---|
| `[1]` 读导出数据 | 从 `rgbd/` 读图像、深度、内参和时间表。第一期尺寸为 640×360，宽高本来就是 8 的倍数，因此这里没有裁边。DROID 跟踪时从深度文件读一个副本，保留 `0.25–8` 米之间的有限值，其他位置设为 `0`。 |
| `[2]` 跟踪与保留关键帧 | 每一组都交给 `native.track(...)`。DROID 选择其中有用的帧作为关键帧，持续优化它们之间的相对位置。第一期输入 9,940 组，保留 934 个关键帧。`i` 是组号，真实采集时间 `ts[i]` 随该组写到审计表。 |
| `[3]` 优化并输出每组位姿 | `native.terminate(...)` 优化整条关键帧轨迹，再为其余帧补算位姿。它按组返回 `[x, y, z, qx, qy, qz, qw]`，前三项是位置，后四项是表示朝向的四元数。脚本将它们组装成相机到 DROID 世界坐标的 4×4 矩阵，每组写一行，共 9,940 行。 |
| `[4]` 保存对应关系和报告 | 保存逐帧时间、关键帧和完成报告。`keyframes.npz` 内保存的是 DROID 内部的世界到相机位姿，方向与 `poses.txt` 相反。给 DAAAM 的位姿由 `orient_world.py` 对 `poses.txt` 的整条轨迹做地图坐标定向后得到。 |

下面是整理版 `estimate_poses.py` 的完整本地调用脚本。第一期实际运行的是 `daaam-tools/run_droid_dataset.py`。整理版保留同一位姿计算逻辑，增加了可配置的 DROID 路径和一份独立的时间列表。真正做图像匹配和轨迹优化的是 DROID 库，通过 `[2]` 的 `track` 和 `[3]` 的 `terminate` 调用。[preprocessing/estimate_poses.py](../../../archive-backup/new-system/preprocessing/estimate_poses.py) · [../daaam-tools/run_droid_dataset.py](../../../archive-backup/daaam-tools/run_droid_dataset.py) · [../data/processed-recordings/20260813_152548/droid-1/completed.json](../../../data/processed-recordings/20260813_152548/droid-1/completed.json)

<details>
<summary>展开完整 Python 代码和中文注释</summary>

```python
"""Finite native DROID RGB-D run for one exported recording, with immutable source images."""
from pathlib import Path
import argparse, sys, json, time, csv, traceback, math, os

# 定位本机 DROID-SLAM、CUDA 运行组件和网络权重。
BASE = Path(os.environ.get(
    'PARK_DROID_RUNTIME',
    str(Path(__file__).resolve().parents[2] / 'daaam-runtime/odometry-comparison-20261106'),
))
REPO = BASE / 'DROID-SLAM'
sys.path[:0] = [
    str(BASE / 'droid-native-runtime'),
    str(REPO / 'droid_slam'),
    str(REPO),
    str(REPO / 'thirdparty/lietorch'),
    str(REPO / 'thirdparty/pytorch_scatter'),
]
import numpy as np, torch, cv2
from scipy.spatial.transform import Rotation
from droid import Droid

p = argparse.ArgumentParser()
p.add_argument('--dataset', type=Path, required=True)  # 读入 rgbd/ 目录
p.add_argument('--output', type=Path, required=True)   # 位姿和运行报告的输出目录
p.add_argument('--limit', type=int)                    # 可选的输入组数上限
p.add_argument('--buffer', type=int)                   # 可选的关键帧容量
a = p.parse_args()
D = a.dataset
W = a.output
W.mkdir(parents=True, exist_ok=False)
start = time.monotonic()


def status(stage, **kw):
    # 先写临时文件，再替换状态文件，方便在运行中查看当前阶段。
    d = {'stage': stage, 'elapsed_s': time.monotonic() - start, **kw}
    temp = W / 'status.tmp'
    temp.write_text(json.dumps(d, indent=2))
    temp.replace(W / 'status.json')
    print(json.dumps(d), flush=True)


try:
    torch.set_num_threads(4)
    cv2.setNumThreads(2)

    # [1] 时间列表给出组数和对应的真实采集时刻。K 是前面导出的内参矩阵。
    ts = np.array(json.loads((D / 'timestamps.json').read_text()))
    ts = ts[:a.limit] if a.limit else ts
    meta = json.loads((D / 'camera_info.json').read_text())
    K = np.array(meta['intrinsics'])
    h, w = meta['height'] // 8 * 8, meta['width'] // 8 * 8
    intr = torch.tensor([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dtype=torch.float32)

    # 默认容量随组数计算，第一期是 1536。第一期使用单路彩色和深度。
    buffer = a.buffer or min(3072, max(1024, math.ceil(len(ts) * .15 / 256) * 256))
    cfg = argparse.Namespace(
        weights=str(REPO / 'droid.pth'),
        buffer=buffer,
        image_size=[h, w],
        disable_vis=True,
        stereo=False,
        beta=.3,
        filter_thresh=2.4,
        warmup=8,
        keyframe_thresh=4.,
        frontend_thresh=16.,
        frontend_window=25,
        frontend_radius=2,
        frontend_nms=1,
        backend_thresh=22.,
        backend_radius=2,
        backend_nms=3,
        upsample=False,
    )
    (W / 'config.json').write_text(json.dumps({
        **vars(cfg),
        'dataset': str(D),
        'K': K.tolist(),
        'crop': 'bottom/right edges to multiple of eight; no pixel origin or scale change',
        'no_lidar': True,
        'no_ground_prior': True,
        'no_body_camera_extrinsic': True,
    }, indent=2))

    def stream(depth=False):
        # [1] 用组号找同名 PNG 和 NPY。只可能从右边和下边裁边，左上角不移动。
        for i in range(len(ts)):
            im = cv2.imread(str(D / 'rgb' / f'{i:06d}.png'))
            assert im is not None
            im = im[:h, :w].copy()
            im = torch.from_numpy(im).permute(2, 0, 1)[None]  # 变成 [1, 3, 高, 宽]
            if depth:
                z = np.load(D / 'depth' / f'{i:06d}.npy')[:h, :w].copy()
                # 只在这份输入副本上筛选 0.25 到 8 米内的有效深度。
                z = np.where(np.isfinite(z) & (z >= .25) & (z <= 8), z, 0).astype(np.float32)
                yield i, im, torch.from_numpy(z), intr
            else:
                # terminate 补齐位姿时按组重读图像和内参。
                yield i, im, intr

    # [2] 逐组跟踪。传入的 i 是组号，真实时刻 ts[i] 另存到 CSV。
    native = Droid(cfg)
    status('tracking', input_frames=len(ts), buffer=buffer)
    with (W / 'frame-audit.csv').open('w') as f:
        wr = csv.writer(f)
        wr.writerow(['frame', 'timestamp', 'keyframes', 'wall_s'])
        for i, im, dep, k in stream(True):
            assert native.video.counter.value < buffer - 32, (
                'Keyframe buffer near capacity; preserve failure, retry larger buffer explicitly'
            )
            st = time.monotonic()
            native.track(i, im, depth=dep, intrinsics=k)
            torch.cuda.synchronize()
            wr.writerow([i, ts[i], native.video.counter.value, time.monotonic() - st])
            if i % 100 == 0:
                f.flush()
                status('tracking', completed_input_frames=i + 1,
                       input_frames=len(ts), keyframes=native.video.counter.value)

    # [3] 检查轨迹已初始化，再做全局优化和其余帧的位姿估计。
    assert native.video.counter.value >= 8, (
        'Insufficient motion/initialized keyframes; do not invent a complete trajectory'
    )
    status('global_optimization', input_frames=len(ts))
    traj = native.terminate(stream())
    assert traj.shape == (len(ts), 7) and np.isfinite(traj).all()

    # [3] 由位置和四元数组装相机到 DROID 世界的矩阵。
    # 左上 3×3 是旋转，右上 3×1 是平移，末行是 [0, 0, 0, 1]。
    P = np.repeat(np.eye(4)[None], len(ts), axis=0)
    P[:, :3, :3] = Rotation.from_quat(traj[:, 3:]).as_matrix()
    P[:, :3, 3] = traj[:, :3]
    (W / 'pose').mkdir()
    np.savetxt(W / 'pose/poses.txt', P.reshape(-1, 16))  # 一组一行，每行 16 个数
    np.save(W / 'trajectory.npy', traj)

    # [4] 存逐帧时间和内部关键帧。后者用的是世界到相机方向。
    (W / 'timestamps.json').write_text(json.dumps(ts.tolist()) + '\n')
    n = native.video.counter.value
    np.savez_compressed(
        W / 'keyframes.npz',
        frame_indices=native.video.tstamp[:n].cpu().numpy(),
        poses_world_to_camera=native.video.poses[:n].cpu().numpy(),
    )
    done = {
        'frames': len(ts),
        'keyframes': n,
        # 统计关键帧内部深度网格中有效的传感器深度约束数。
        'sensor_depth_constraints': int((native.video.disps_sens[:n] > 0).sum().item()),
        'wall_s': time.monotonic() - start,
        'no_ground_prior': True,
        'no_lidar': True,
        'native_nonkeyframe_optimization': True,
        'per_frame_tracking_OK_not_independently_certified': True,
    }
    (W / 'completed.json').write_text(json.dumps(done, indent=2))
    status('complete', **done)
except Exception as e:
    status('failed', error=str(e), traceback=traceback.format_exc())
    raise
```

</details>

### 5.3 第三步把数据组装成 DAAAM 的输入

历史批处理创建 `droid-dataset/`，把 `rgbd/` 中的彩色、深度、`camera_info.json`、`timestamps.json` 和选中的 `droid-world/pose/poses.txt` 链接到一起。DAAAM 从这里读取同一帧的图像、标定、时间和位姿。[../daaam-tools/run_all_private_sessions.py#L68](../../../archive-backup/daaam-tools/run_all_private_sessions.py#L68) · [preprocessing/dataset.py](../../../archive-backup/new-system/preprocessing/dataset.py) · [../data/processed-recordings/20260813_152548/mapping-1/command.json](../../../data/processed-recordings/20260813_152548/mapping-1/command.json)

#### 5.3.1 DAAAM 输入入口实际读什么

**本项目的第一期 DAAAM 入口接收 `droid-dataset/` 目录**，使用 DAAAM 的 `ImageSequenceDataset`。源 `realsense.bag` 由前面的 RealSense 导出器读取。官方运行说明还提供了 ROS 2 话题接入、图像序列和与所选加载器兼容的 rosbag 输入方式。要看某个项目的文件格式，以它调用的加载器和入口检查为准。[https://github.com/MIT-SPARK/DAAAM/blob/main/RUNNING.md#5-running-without-ros-2](https://github.com/MIT-SPARK/DAAAM/blob/main/RUNNING.md#5-running-without-ros-2) · [first-session/pipeline.py#L42](../../../archive-backup/new-system/first-session/pipeline.py#L42)

| 输入文件 | 本项目的存法 | 代码怎样读 |
|---|---|---|
| `rgb/000032.png` | 640×360 彩色 PNG | OpenCV 读图，转成 RGB 顺序的 `uint8` 数组，形状是 `(360, 640, 3)`。 |
| `depth/000032.npy` | 640×360 的 `float32` 深度，单位为米 | `np.load` 读二维数组，除以 `depth_scale`。本项目传 `1.0`，因为导出时已转米。 |
| `camera_info.json` | 宽、高和与这套图对应的内参矩阵 `K` | 读取 JSON，把标定字典交给每组图像。 |
| `timestamps.json` | 按导出顺序排列的秒值 | 取下标 `32` 的时间，第一期这组为 `1786605961.6882262` 秒。 |
| `pose/poses.txt` | 每帧一行，16 个数表示 4×4 相机到地图的变换 | 取第 33 行，把矩阵转成位置加四元数 `[x, y, z, qx, qy, qz, qw]`。 |

项目建图入口的实际调用如下。`data` 来自传入的 `--dataset`。入口加载后检查位姿数必须和图像组数一致。[first-session/pipeline.py#L48](../../../archive-backup/new-system/first-session/pipeline.py#L48)

```python
dataset = ImageSequenceDataset(data, config={'fps': config.dataset.fps}, depth_scale=1.0)
if dataset.poses is None or len(dataset.poses) != len(dataset):
    raise ValueError('One camera pose per RGB-D frame is required; no identity fallback')
```

本机安装的加载器在 `__getitem__()` 里按同一个索引取出一组数据。下面按第一期文件都齐全的情况摘出读入逻辑。这里的 `timestamp` 从 `timestamps.json` 读取，公开仓库的图像序列加载器当前用 `idx / fps` 计算时间。[../../DAAAM/src/daaam/datasets/loaders/image_sequence.py#L216](../../../../DAAAM/src/daaam/datasets/loaders/image_sequence.py#L216) · [https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/image_sequence.py](https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/image_sequence.py)

```python
# 以 __getitem__(32) 为例，各列表已按文件名排序
rgb_path = self.rgb_files[idx]                         # rgb/000032.png
rgb_image = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
depth_image = self._load_depth(self.depth_files[idx])  # depth/000032.npy
transform = self.poses[idx]                            # poses.txt 的第 33 行
timestamp = float(self.timestamps[idx])                # timestamps.json 的索引 32

# 实际返回对象还含线速度和角速度字段，这里摘出五项输入
return DatasetFrame(
    frame_id=idx,
    rgb_image=rgb_image,
    depth_image=depth_image,
    camera_info=self.camera_info,
    timestamp=timestamp,
    transform=transform,
)
```

下面这个例子可以在项目根目录直接运行，只读取已有输入的第 32 组。第一期复现入口另外检查逐帧文件、时间顺序、内参、位姿，以及该配置启用的运动掩码。[run_first_session.py#L47](../../../archive-backup/new-system/run_first_session.py#L47)

```bash
~/.venvs/daaam/bin/python -B - <<'PY'
import json
from pathlib import Path

from daaam.datasets.loaders.image_sequence import ImageSequenceDataset

data = Path("data/processed-recordings/20260813_152548/droid-dataset")
fps = json.loads((data / "manifest.json").read_text())["nominal_fps"]
dataset = ImageSequenceDataset(data, config={"fps": fps}, depth_scale=1.0)
frame = dataset[32]

print("总帧组数", len(dataset))
print("RGB", frame.rgb_image.shape, frame.rgb_image.dtype)
print("深度", frame.depth_image.shape, frame.depth_image.dtype)
print("时间（秒）", frame.timestamp)
print("内参 K", frame.camera_info["intrinsics"])
print("位姿 xyz + xyzw", frame.transform)
PY
```

实际读取确认共 **9,940 组**，第 32 组的 RGB 是 `(360, 640, 3)`、`uint8`，深度是 `(360, 640)`、`float32`。同一像素 `(450, 240)` 读出的颜色为 `[78, 74, 73]`，深度为 `5.353000164031982` 米，与前面用来讲反投影的是同一组数据。[../data/processed-recordings/20260813_152548/rgbd/rgb/000032.png](../../../data/processed-recordings/20260813_152548/rgbd/rgb/000032.png) · [../data/processed-recordings/20260813_152548/rgbd/depth/000032.npy](../../../data/processed-recordings/20260813_152548/rgbd/depth/000032.npy) · [../data/processed-recordings/20260813_152548/droid-dataset/pose/poses.txt#L33](../../../data/processed-recordings/20260813_152548/droid-world/pose/poses.txt#L33)

第一期历史配置还启用了**额外运动掩码**，用来限制候选运动位置。它由 RGB-D、内参、时间和选中的位姿计算。方法是用光流找相邻画面的像素对应，扣除相机自身运动，再根据剩余的三维和图像误差标记候选运动像素。掩码存于 `mapping-1/motion-evidence/`，属于本期运行的附加输入。[preprocessing/motion_evidence.py](../../../archive-backup/new-system/preprocessing/motion_evidence.py) · [../data/processed-recordings/20260813_152548/mapping-1/motion-evidence/report.json](../../../data/processed-recordings/20260813_152548/mapping-1/motion-evidence/report.json)

预处理代码集中在 `new-system/preprocessing/`。可以用 `run.py` 分阶段调用，第一期历史 RGB-D 导出对应 `legacy-export`。[preprocessing/run.py](../../../archive-backup/new-system/preprocessing/run.py) · [preprocessing/README.md](preprocessing/README.md) · [../docs/PREPROCESSING.md](../november-workspace/docs/PREPROCESSING.md)
