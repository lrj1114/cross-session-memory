# 2. 第一阶段 从原包导出可用的 RGB-D

[返回目录](../第一期DAAAM建图与地图存储说明.md)

第一期从原始 `realsense.bag` 读取**彩色图、深度图、帧号和采集时间、两路相机各自的内参与畸变参数、两路之间的外参，以及深度单位**。脚本先通过 RealSense SDK 回放原包，按彩色帧号去重和抽帧，再对保留的帧组执行对齐、去畸变和缩放，最后在 `rgbd/` 保存 RGB-D、`timestamps.json` 和**与导出图像相匹配的 `camera_info.json`**。第 3 节用这一阶段产出的 RGB-D 和标定估计相机位姿，第 4 节组装建图输入并准备运动掩码。 [第一期原包](../../../../data/original-recordings/20260813_152548/realsense.bag) · [历史导出命令](../../../../data/processed-recordings/20260813_152548/export_rgbd-command.json) · [内参读取及换算代码](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L19) · [输出标定](../../../../data/processed-recordings/20260813_152548/rgbd/camera_info.json)

## 原包有多少话题 第一期用到了哪些

对原始 bag 的索引计数得到 **124 个不同话题、3,192,845 条消息**。一个话题是一条命名的数据通道，例如彩色图话题内有 29,827 张图像消息。深度图、内参、设备设置等各有自己的话题，因此话题数量多于相机传感器流的数量。 [第一期原包索引统计](../../../../archive-backup/artifacts/first-session-workspace-archive/outputs/20260813_152548-probe/checks/stream-audit-v2.json) · [全部 124 个话题的逐条清单](../FIRST_SESSION_DATA_FLOW_BRIEF.md#12-为什么一个-bag-里有-124-个话题) · [RealSense ROS 1 录制格式](https://github.com/realsenseai/librealsense/blob/master/doc/record-and-playback-legacy-ros1.md#topics)

**原包盘点代码。** 盘点工具用 ROS 1 的 bag 索引查数据话题与消息数。下面是 `audit_bag()` 内负责取话题名、消息数和时间范围的语句。这一步产生盘点报告，后面的图像转换由 RealSense SDK 回放完成。 [原包索引盘点代码](../../../../archive-backup/new-system/preprocessing/audit_streams.py#L44)

```python
with Reader(path) as reader:  # 打开 bag，查看索引
    for connection in reader.connections:
        if connection.topic.endswith(('/image/data', '/imu/data')):  # 只统计图像和 IMU 数据话题的时间范围
            indexes = reader.indexes[connection.id]
            times = np.array([entry.time for entry in indexes], dtype=np.int64)
            topics.append({'topic': connection.topic, 'type': connection.msgtype,
                           'messages': connection.msgcount,
                           'first_record_time_ns': int(times[0]),
                           'last_record_time_ns': int(times[-1]),
                           'record_time_span_s': float((times[-1]-times[0])/1e9)})
```

| 包内话题分类 | 数量 | 第一期开包时能看到的内容 |
| --- | ---: | --- |
| 传感器数据 | 4 | 彩色图、深度图、加速度、角速度，各有一条数据话题。 |
| 逐帧元数据 | 4 | 四路各有一条 `metadata` 话题。 |
| 传感器标定 | 8 | 两路相机各一条 `camera_info`，两路 IMU 各一条 `imu_intrinsic`，四路各一条固定外参 `tf/0`。 |
| 传感器选项 | 96 | 48 个选项各有一条值和一条说明话题，包括深度单位、曝光和增益。 |
| 流配置与设备记录 | 12 | 包括流配置、文件版本、设备和传感器信息、通知、后处理记录。 |
| **总计** | **124** | 完整的 RealSense 录制。 |

**第一期导出脚本只启用彩色和深度两路传感器流。按导出所用的图像、标定和深度单位计，共有 7 个核心话题**，即两条图像数据、两条内参、两条固定外参和一条深度单位。下面是完整话题名和回读样例。 [启用两路流的代码](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L8) · [包内完整话题清单](../FIRST_SESSION_DATA_FLOW_BRIEF.md#12-为什么一个-bag-里有-124-个话题) · [SDK 回读的原始标定](../../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json)

### 通俗理解：这 7 个核心话题分别是什么

`realsense.bag` 本质上是按 ROS 格式打包的录像文件，里面的“**话题（Topic）**”可以理解成一条条分类存放数据的独立轨道（就像视频文件里的画面轨、音轨、字幕轨，只是拆得更细）。路径里的 `sensor_0` 指深度传感器，`sensor_1` 指彩色传感器。看起来名字很长，其实按用途只有 **4 类**：

1. **两条“原始画面”（拍到了什么）**
   - **彩色图**（`Color_0/image/data`）：普通 `1280×720`、30 Hz 彩色录像（`BGR8` 指每个像素用蓝、绿、红三个 8 位整数存颜色，每通道 `0~255`）。它是整个导出流程的**基准尺**——按它的帧号去重和抽帧，用它的时间标记整组数据，深度图也要对齐到它的画幅上。
   - **深度图**（`Depth_0/image/data`）：小一号的 `848×480`、30 Hz 测距图。`mono16`（ROS 里的叫法：单通道 16 位整数）和 `Z16`（RealSense SDK 的叫法：16 位深度整数）指的是**同一种底层格式**（每个像素存一个 `0~65535` 的 16 位无符号整数，如 `6178`；`0` 表示无效深度，非零值还不是米）。因为 8 位最多只能数到 255 毫米，不够测距，所以深度图用 1 个通道但给足 16 位。
2. **一条“比例尺”（整数怎么变成米）**
   - **深度单位**（`Depth_Units/value`）：告诉程序深度图里“1 个整数计数等于多少米”。本期约为 `0.001` 米（1 毫米），所以读数 `6178` 乘以它就是 **6.178 米**（16 位最大可表示到约 `65.5` 米）。
3. **两条“镜头光学参数”（内参 `camera_info`，深度相机和彩色相机各一条）**
   - RealSense 机身里有两套独立摄像头，所以深度和彩色各自存了一份 `camera_info`。**两条的参数结构完全一样**，都记录了图像宽高、**针孔内参 `K`**（焦距 `fx, fy` 和中心主点 `cx, cy`，负责二维像素 ↔ 三维视线互转）、畸变模型名以及 5 个**畸变系数 `D`**（`brown_conrady` / `inverse_brown_conrady` 描述镜头边缘的轻微弯曲），只是两颗镜头的具体数值不同：本期深度镜头分辨率 `848×480`、5 个畸变系数全为 `0`（出厂输出已无畸变）；彩色镜头分辨率 `1280×720`、有非零畸变（如 `k1 ≈ -0.05565`），所以第 2.3 节需要拿它把画面拉直（去畸变）。
4. **两条“镜头安装位置关系”（固定外参 `tf/0`，深度相机和彩色相机各一条）**
   - **`tf` 是什么**：ROS 里 **Transform（空间坐标变换）** 的缩写，用来记录传感器在机身里的固定偏移（平移多少米 + 旋转多少度）；因为镜头焊死在主板上不会动，每路只需存一条固定外参 `tf/0`。
   - **为什么存两条而不是直接存一条“深度到彩色”**：一台 RealSense 里有多路传感器（深度、彩色、两路 IMU），录制格式的统一做法是先在机身内选一个**组内参考原点**，再让每路传感器各报一次“自己相对参考原点在哪儿、朝哪儿”。本期深度流的 `Depth_0/tf/0` 记录平移 `(0, 0, 0)` 米、四元数 `(0, 0, 0, -1)`（表示 `0°` 单位旋转），意思就是**直接把深度镜头光心当成参考原点**；彩色流的 `Color_0/tf/0` 则记录了彩色镜头相对这个原点的固定偏移。
   - **SDK 合并后得到什么**：SDK 读取这两条 `tf/0` 并合并，就得到直接的**深度 → 彩色**刚体变换：
     - **平移 `t ≈ (-0.059036, -0.000023, +0.000169)` 米**：两颗镜头左右并排安装，横向 `X` 相隔约 **5.90 厘米**（深度镜头原点在彩色镜头左侧 `5.90` 厘米），上下 `Y` 仅差约 `0.02` 毫米、前后 `Z` 仅差约 `0.17` 毫米，几乎齐平；
     - **旋转矩阵 `R`**：对角线元素都在 `0.999996 ~ 0.999999` 之间，说明两颗镜头几乎完全平行朝前，只有**零点几度**的极微小安装夹角（但在 6 米远处也会造成约 1.5 厘米偏差，因此对齐时必须一起算进去）。
   - **直观理解**：就像人的左眼和右眼隔了约 6 厘米看同一根手指会产生视差，这两条 `tf/0` 就是这台相机“深度眼”和“彩色眼”出厂量好的精确间距与朝向差，是第 2.2 节把深度点换到彩色镜头视角的核心依据。

**一句话串起 7 条话题如何配合**：**两条画面**提供颜色和原始测距整数 → **深度单位**把整数换成米 → **深度内参**把深度像素还原成 3D 点 → **两条外参**把 3D 点从深度镜头换到彩色镜头视角 → **彩色内参**把点投到彩色网格并做去畸变与缩图，最终导出成套的 RGB-D、标定和时间文件。

| 原包话题 | 读取内容和用途 | 真实样例 | 第一期在哪一步用到 |
| --- | --- | --- | --- |
| `/device_0/sensor_1/Color_0/image/data` | 彩色像素、原始帧号和帧时间。用彩色帧号去重，用保留帧的时间标记整组 RGB-D，彩色像素经校正后写为 PNG | 包内 **29,827 条**，`1280×720`、`BGR8`、标称 30 Hz。原彩色帧 `104` 进入导出组 `000032`。 [原始彩色样例](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/raw-color.png) | [2.1 同步和抽帧](#21-回放原包并按彩色帧号去重和抽帧)，按彩色帧号去重和抽帧。[2.2 深度对齐](#22-把深度对齐到彩色图)，提供目标像素网格。彩色图经过[2.3 去畸变](#23-去畸变-让像素对应正确的视线)和[2.4 缩图](#24-缩小分辨率并更新内参)后，在[2.5 保存](#25-保存-rgb-d标定和采集时间)写成 PNG，采集时间写入 `timestamps.json`。 |
| `/device_0/sensor_0/Depth_0/image/data` | 深度像素及该帧的标识和时间，由 SDK 与彩色帧同步配对。把深度对齐到彩色，再换成米写为 NPY | 包内 **29,832 条**，`848×480`、标称 30 Hz。ROS 图像编码是 `mono16`，SDK 把它作为 `Z16` 深度。原深度帧 `96` 与彩色帧 `104` 配对，像素 `(423, 239)` 的整数为 `6178`。 [原始深度数组](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/raw-depth-z16.npy) · [同步帧回读](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/comparison-evidence.json#L2) | [2.1 同步和抽帧](#21-回放原包并按彩色帧号去重和抽帧)，与彩色帧配成一组。[2.2 深度对齐](#22-把深度对齐到彩色图)，提供要投到彩色网格的 Z16 读数。深度图和彩图共用[2.3 去畸变](#23-去畸变-让像素对应正确的视线)的采样位置，经过[2.4 缩图](#24-缩小分辨率并更新内参)后在[2.5 保存](#25-保存-rgb-d标定和采集时间)写成米制 NPY。 |
| `/device_0/sensor_1/Color_0/info/camera_info` | 原始彩色相机的内参矩阵 `K` 和畸变参数 `D`。SDK 用它将深度点投到彩色图，脚本还用它去畸变并计算缩图后的内参 | 原始 `(fx, fy, cx, cy) ≈ (644.1136, 642.5848, 643.2470, 361.2397)`，畸变模型为 `inverse_brown_conrady`，其中第一个系数约 `−0.05565`。 [完整原始彩色内参与畸变](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/comparison-evidence.json#L13) | [2.2 深度对齐](#22-把深度对齐到彩色图)，用彩色内参把点投到彩色网格。[2.3 去畸变](#23-去畸变-让像素对应正确的视线)，用彩色内参和畸变参数算两张图共用的采样位置。[2.4 缩图](#24-缩小分辨率并更新内参)，更新内参。在[2.5 保存](#25-保存-rgb-d标定和采集时间)写出新的 `camera_info.json`。 |
| `/device_0/sensor_0/Depth_0/info/camera_info` | 原始深度相机的 `K` 和 `D`。SDK 用它把深度像素反投影到深度相机坐标系 | 原始 `(fx, fy, cx, cy) ≈ (433.8809, 433.8809, 425.7363, 239.9184)`，记录的 `brown_conrady` 五个系数均为 `0`。 [完整原始深度内参与畸变](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/comparison-evidence.json#L42) | [2.2 深度对齐](#22-把深度对齐到彩色图)，SDK 用这路标定把原深度像素反投影成深度相机坐标下的三维点。 |
| `/device_0/sensor_0/Depth_0/tf/0` | 深度流相对组内参考系的固定关系 | 包内记录平移 `(0, 0, 0)` 米、四元数 `(0, 0, 0, −1)`，表示单位旋转。 [固定外参话题](../FIRST_SESSION_DATA_FLOW_BRIEF.md#L54) | [2.2 深度对齐](#22-把深度对齐到彩色图)，SDK 用这条深度流外参与彩色流外参一起求深度到彩色的变换。 |
| `/device_0/sensor_1/Color_0/tf/0` | 彩色流的固定外参。SDK 根据同组两路外参得到深度到彩色的刚体变换，用于 `rs.align(rs.stream.color)` | SDK 回读的**深度到彩色**平移约为 `(-0.059036, -0.000023, +0.000169) m`，同时有对应的旋转矩阵。 [固定外参话题](../FIRST_SESSION_DATA_FLOW_BRIEF.md#L118) · [深度到彩色的完整旋转和平移](../../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json#L92) | [2.2 深度对齐](#22-把深度对齐到彩色图)，SDK 用这条彩色流外参与深度流外参一起求深度到彩色的变换。 |
| `/device_0/sensor_0/option/Depth_Units/value` | 深度原始计数转米的比例，脚本通过 `get_depth_scale()` 读取 | 本期为 `0.0010000000474974513 m/计数`，原始整数 `6178` 约等于 **6.178 m**。 [包内选项话题](../FIRST_SESSION_DATA_FLOW_BRIEF.md#L70) · [SDK 回读的深度单位](../../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json#L3) | [2.2 深度对齐](#22-把深度对齐到彩色图)，SDK 把 Z16 计数换算成米来计算投影位置。对齐输出仍保留 Z16 计数，脚本在[2.3 去畸变](#23-去畸变-让像素对应正确的视线)取样前用同一比例换成米，后续在[2.5 保存](#25-保存-rgb-d标定和采集时间)写入 NPY。 |

帧号和帧时间来自图像消息头，分别对应 `header.seq` 和 `header.stamp`。回放时另有 **4 个直接对应 RGB-D 的辅助话题**。`Color_0/info` 与 `Depth_0/info` 提供流配置，`Color_0/image/metadata` 与 `Depth_0/image/metadata` 提供帧属性和时间域。SDK 初始化还会解析文件版本与设备信息，历史记录没有保留 SDK 内部的逐话题访问清单。第 4 节组装完成后，DAAAM 的文件入口读取 `droid-dataset/`。 [包内彩色与深度辅助话题](../FIRST_SESSION_DATA_FLOW_BRIEF.md#12-为什么一个-bag-里有-124-个话题) · [SDK 读取流配置与标定](https://github.com/realsenseai/librealsense/blob/v2.59.1/src/media/ros/ros_reader.cpp#L1364-L1397) · [SDK 解码图像头和元数据](https://github.com/realsenseai/librealsense/blob/v2.59.1/src/media/ros/ros_reader.cpp#L357-L442) · [建图文件入口](../../../../archive-backup/new-system/first-session/pipeline.py#L42)

包内两路 IMU 数据随原始录制保存。包外的 `realsense.timestamps.csv` 用于核对导出覆盖率，雷达点云和 Fast-LIO 本体轨迹用于比较备选相机位姿。 [第一期原始文件用途](../../../../261123/第一期数据解析.md) · [导出覆盖检查](../../../../archive-backup/daaam-tools/run_all_private_sessions.py#L95) · [位姿候选选择](../../../../data/processed-recordings/20260813_152548/pose-selection.json)

## 2.1 回放原包并按彩色帧号去重和抽帧

**做什么（What）** 从 `realsense.bag` 里选出后续要处理的采集时刻。每个保留的时刻取一张彩色图和一张拍摄时间接近的深度图，两张图合起来叫一组 RGB-D。

**为什么（Why）** 彩色和深度按采集时间配对，是把两张图作为同一组 RGB-D 使用的前提。时间配对确定哪张彩色图配哪张深度图。第 2.2 节的像素对齐再确定彩色图里的一个像素该取哪里的深度。选取帧组时，去重让回放中连续重复出现的彩色帧只计一次，抽帧把标称 30 Hz 降到约 10 Hz，让后续处理的帧数降到约三分之一。 [历史导出命令](../../../../data/processed-recordings/20260813_152548/export_rgbd-command.json)

**怎么做（How）**

1. **先按时间配对。** 脚本同时启用彩色流和深度流。RealSense SDK 回放时按时间戳匹配两路图像，`pipeline.wait_for_frames(10000)` 每次取回一个帧组。此时彩色原图是 `1280×720`，深度原图是 `848×480`。 [SDK 回放时间匹配](https://github.com/realsenseai/librealsense/blob/v2.59.1/src/media/playback/playback_device.cpp#L217-L240) · [SDK 取同步帧组](https://github.com/realsenseai/librealsense/blob/v2.59.1/include/librealsense2/h/rs_pipeline.h#L46-L61)
2. **按彩色帧号去重，再按顺序抽帧。** 帧组里没有彩色帧，或彩色帧号和上一次计入的一样，就跳过。其余帧组按顺序计数，`stride=3` 选出第 1、4、7 组，依此类推。每次选中的是整组，彩色和深度一起进入下一步。 [实际去重和抽帧](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L10)
3. **把选中组送去对齐，处理完成后同号保存。** 脚本执行第 2.2 节的深度对齐，确认组里彩色和深度齐全，再继续去畸变、缩放和写盘。一对图使用同一个导出组号，整组的采集时间取彩色帧的时间戳。 [对齐后检查帧组](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L19) · [组号和时间写盘](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L34)

第一期的原包有 **29,827 张彩色图**和 **29,832 张深度图**。包外的时间 CSV 两路各有 **29,834 行**，是另外保存的时间记录。导出脚本在回放去重后、抽帧前计到 **29,819 张彩色帧**，按上述流程最终写出 **9,940 对 RGB-D**。 [原包图像计数](../../../../archive-backup/artifacts/first-session-workspace-archive/outputs/20260813_152548-probe/checks/stream-audit-v2.json#L132) · [CSV 行数](../../../../archive-backup/artifacts/first-session-workspace-archive/outputs/20260813_152548-probe/checks/stream-audit-v2.json#L58) · [历史导出报告](../../../../data/processed-recordings/20260813_152548/rgbd/export-report.json)

```python
pipeline = rs.pipeline()
config = rs.config()
config.enable_device_from_file(str(args.bag), repeat_playback=False)  # 打开原始 realsense.bag
config.enable_stream(rs.stream.color)
config.enable_stream(rs.stream.depth)  # 彩色和深度一起启用
profile = pipeline.start(config)
playback = profile.get_device().as_playback()
playback.set_real_time(False)  # 允许脚本按处理速度离线读帧
scale = profile.get_device().first_depth_sensor().get_depth_scale()  # 原始深度计数乘它得到米
last = -1  # 上一张彩色帧的帧号
seen = 0   # 通过去重的彩色帧数
timestamps = []
mapping = None  # 首组有效帧到达后才算去畸变采样表

while len(timestamps) < args.max_frames:
    # 节选帧循环主体。完整源码还处理原包读完时的退出。
    frames = pipeline.wait_for_frames(10000)  # 从回放获取帧组，两路原图都由该组传递
    color = frames.get_color_frame()
    if not color or color.get_frame_number() == last:
        continue  # 彩色帧为空或与上一张重复，跳过
    last = color.get_frame_number()
    seen += 1
    if (seen - 1) % args.stride:
        continue  # 本期 stride=3，每三个新彩色帧取一个
    # 选中的帧组进入第 2.2 节的对齐操作。
```

### 抽中的一组原始彩色和深度

SDK 给出的这组是**彩色帧 `104`（`1786605961.6882262` 秒）**和**深度帧 `96`（`1786605961.6881924` 秒）**。两帧只差约 **0.034 毫秒**。导出后的 `rgb/000032.png` 和 `depth/000032.npy` 统一编号为 `000032`，组时间取彩色帧的时间。 [帧号和时间回读](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/comparison-evidence.json#L4) · [组号和时间写盘](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L34)

**下图怎么看。** 左边看原彩色帧，像素 `(634, 362)` 的 RGB 是 `(167, 168, 181)`。右边看原深度帧，白圈 `(423, 239)` 的读数是 `6178`，黑色是无效深度。**图中两张原图已经按时间配成一组。** 同一处在两路图上的像素坐标不同，第 2.2 节用这两个坐标解释怎样做像素对齐。 [原彩色像素文件](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/raw-color.png) · [原深度像素数组](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/raw-depth-z16.npy)

![第一期原包的彩色帧 104 和深度帧 96](../../../../archive-backup/new-system/results/first-session/raw-samples/raw-rgb-depth.png)

## 2.2 把深度对齐到彩色图

**做什么（What）** 把原深度读数放到彩色图的像素网格上，得到一张和彩色图一样大的深度图。对于有深度覆盖的彩色像素，直接用同一行、同一列就能读到它的深度。

**为什么（Why）** 第 2.1 节已经配好了拍摄时间。D455 的彩色和深度各有自己的视角，两者的光心相隔约 **5.9 厘米**。同一处物体边缘在两张原图里可能落到不同的像素上。只按宽高缩放深度图，会留下这种视角造成的偏差。把深度对齐以后，后面在彩色图上圈出一个对象，就能用掩码里的每个像素去查对应的深度。 [回放原包并按彩色帧号去重和抽帧](#21-回放原包并按彩色帧号去重和抽帧) · [两路相机的实际外参](../../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json#L92) · [第一期像素位置对照](#对齐时看这三张图)

**怎么做（How）**

1. **反投影。** 从原深度图取一个有效像素，用它的深度读数和深度相机内参算出这个点的三维位置。
2. **换坐标。** 用两台相机之间的外参，把同一个三维点改用彩色相机的坐标表示。
3. **投影。** 用彩色相机内参，找到这个点在彩色图上落到哪里。
4. **写入像素格。** 本期用投影得到的覆盖范围填入原始深度整数 `Z16`。如果多条读数覆盖同一格，取最小的原始读数。没有有效深度覆盖的格子保留 `0`。 [SDK 两角投影](https://github.com/realsenseai/librealsense/blob/v2.59.1/src/proc/sse/sse-align.cpp#L301-L324) · [SDK 写值](https://github.com/realsenseai/librealsense/blob/v2.59.1/src/proc/sse/sse-align.cpp#L256-L282)

这四步由 RealSense SDK 的 C++ 实现完成。项目脚本通过 `pyrealsense2` 指定以彩色图为目标，把同组的两张原图交给 SDK，再取出对齐后的深度帧。下面先看调用代码，再用第一期的 `000032` 帧算一遍。 [历史脚本初始化](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L8) · [历史脚本执行对齐](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L19) · [Python 接口](https://github.com/realsenseai/librealsense/blob/v2.59.1/wrappers/python/pyrs_processing.cpp#L140-L144) · [RealSense 对齐实现](https://github.com/realsenseai/librealsense/blob/v2.59.1/src/proc/align.cpp#L49-L110)

```python
align = rs.align(rs.stream.color)  # 设置对齐目标，只执行一次
frames = align.process(frames)    # 对当前这组彩色和深度帧执行对齐
dep = frames.get_depth_frame()    # 取出对齐后的深度帧
```

| 这一步 | 第一期实际用的内容 |
| --- | --- |
| **输入** | 同组里的 **848×480 原深度帧**和 **1280×720 原彩色帧**，以及原包里已有的两路内参、两路之间的外参和深度单位。深度帧提供读数，彩色帧提供目标像素网格。 |
| **输出** | 一张新的 **1280×720 深度图**。有有效深度覆盖的格子保留原测量整数，未被覆盖的格子记为 `0`，表示无有效深度。样例原深度图 `(423, 239)` 的 `6178`，在新深度图 `(634, 362)` 读到同一个整数值。接下来导出脚本才去畸变、缩到 **640×360**，并把深度以米保存成 `.npy`。 |

第一期使用的 DAAAM 图像序列入口读取已经对齐的图像和配套标定。 [DAAAM 图像序列加载器](../../../../../DAAAM/src/daaam/datasets/loaders/image_sequence.py#L216)

### 输入里具体有哪些内容（7 个核心话题与内参、外参含义）

这一步正好用全了第 2 节开头提到的 **7 个核心话题**，按用途可以分为四类：

1. **两路图像数据（2 个话题）**
   - **原深度图** `/device_0/sensor_0/Depth_0/image/data`（`848×480`）：提供每个像素的原始深度整数读数 `n`（Z16 格式，如 `6178`）。
   - **原彩色图** `/device_0/sensor_1/Color_0/image/data`（`1280×720`）：在 2.2 节里**不读取它的 RGB 颜色值**，只借用它的宽高和像素网格作为目标画布，告诉 SDK 新深度图要对齐成 `1280×720`。
2. **深度单位（1 个话题）**
   - **深度单位** `/device_0/sensor_0/option/Depth_Units/value`（`s ≈ 0.001` 米/计数）：把传感器输出的整数计数换算成真实距离（米），例如 `6178 × 0.001 ≈ 6.178` 米。三维几何计算和外参平移都以米为单位，必须先统一量纲。
3. **两路内参（2 个话题）——负责「二维像素 ↔ 三维视线」互转**
   - **内参（Intrinsics）** 是单台相机自身的成像几何参数，决定三维空间里的一条视线落在图像上的哪个位置。最核心的四个数是：**焦距 `(fx, fy)`**（类似镜头放大倍率，把视线偏离角度换算成图像上的像素偏移量）和**主点 `(cx, cy)`**（相机正前方光轴打在图像上的中心像素坐标，大致在画面正中）。此外还附带**畸变系数 `D`**，描述镜头边缘的弯曲程度（本期原深度流畸变全为 `0`；原彩色流有畸变，但 2.2 的 SSE 路径先按无畸变针孔投影，留到 2.3 节将彩色与已对齐深度一起去畸变）。
   - `/device_0/sensor_0/Depth_0/info/camera_info`（**深度内参**）：用于第 1 步反投影，把深度像素还原成深度相机坐标系下的三维点。
   - `/device_0/sensor_1/Color_0/info/camera_info`（**彩色内参**）：用于第 3 步投影，把彩色相机坐标系下的三维点投回彩色像素网格。
4. **两路固定外参（2 个话题）——负责「深度 3D ↔ 彩色 3D」换坐标**
   - **外参（Extrinsics）** 是两台镜头在物理机身上的相对安装位置和朝向差，由一个 `3×3` **旋转矩阵 `R`**（两个镜头朝向的微小夹角）和一个 3 维**平移向量 `t`**（两个镜头光心相隔的米数）组成。
   - 原包把深度流和彩色流相对设备组内参考系的固定位姿分别存成 `/device_0/sensor_0/Depth_0/tf/0` 和 `/device_0/sensor_1/Color_0/tf/0` 两条话题。SDK 读取并合并这两条后，得到**深度到彩色**的直接刚体变换 `(R, t)`。
   - 第一期的平移 `t ≈ (-0.059 m, 0, 0)`，直观来说就是深度镜头与彩色镜头在机身上左右并排隔了约 **5.9 厘米**（类似人的左右眼视差）。正因为存在这个物理间距和视野差异，不能把 `848×480` 深度图直接拉伸成 `1280×720`，必须经三维空间换视角再重新投影。

### 涉及的 4 个坐标系与完整转换流程

整个对齐过程依次经过 **4 个坐标系**（2 个二维像素坐标系 + 2 个三维相机坐标系）：

1. **深度图像素坐标系 `(u_d, v_d)`**：二维，`848×480`，单位为像素（列向右、行向下）。
2. **深度相机坐标系 `(X_d, Y_d, Z_d)`**：三维，原点在深度镜头光心，单位为米（右、下、前）。
3. **彩色相机坐标系 `(X_c, Y_c, Z_c)`**：三维，原点在彩色镜头光心，单位为米（右、下、前）。
4. **彩色图像素坐标系 `(u_c, v_c)`**：二维，`1280×720`，单位为像素（列向右、行向下）。

> 原包里两条 `tf/0` 话题名义上还经过一个设备组内参考系，本期深度流的 `tf/0` 为零平移、单位旋转，等同于参考系与深度相机坐标系重合；SDK 合并外参后，实际流转的就是上面这 4 个坐标系。

完整流程就是 **3 步几何转换（反投影 → 换坐标 → 投影）+ 1 步落格写入**：

![深度对齐到彩色图：4 个坐标系与 7 个核心话题流转](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/depth-alignment-pipeline.jpg)

### 用公式跟着一个真实深度像素走完对齐

取第一期 `000032`。原深度图第 423 列、第 239 行的整数读数是 `6178`。先用像素和读数求出三维点的位置，再用两台相机之间的标定找到这个点在彩色图上的位置。下标 $d$ 表示深度相机，$c$ 表示彩色相机。像素坐标 $(u,v)$ 按列、行书写，分别向右、向下增加。两台相机各自的三维坐标 $X,Y,Z$ 分别向右、向下、向前为正。 [原始深度数组](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/raw-depth-z16.npy) · [两路相机的实际标定](../../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json)

| 符号 | 含义 | 第一期样例 |
| --- | --- | --- |
| $(u_d,v_d)$ | 原深度像素的列、行，单位为像素 | $(423,239)$ |
| $n$、$s$ | 原始 Z16 读数、每个计数代表的米数 | $n=6178$，$s\approx0.001$ 米/计数 |
| $(f_{x,d},f_{y,d})$、$(c_{x,d},c_{y,d})$ | 深度相机的横纵焦距、主点坐标，单位均为像素。主点是相机正前方在图上的位置 | 焦距 $(433.881,433.881)$，主点 $(425.736,239.918)$ |
| $(f_{x,c},f_{y,c})$、$(c_{x,c},c_{y,c})$ | 彩色相机的横纵焦距、主点坐标，单位均为像素 | 焦距 $(644.114,642.585)$，主点 $(643.247,361.240)$ |

**1. 反投影。由深度像素求深度相机坐标（2D → 3D）。**

$$
Z_d = s\,n, \qquad
\mathbf P_d =
\begin{bmatrix}X_d\\Y_d\\Z_d\end{bmatrix}
=
Z_d\begin{bmatrix}
(u_d-c_{x,d})/f_{x,d}\\
(v_d-c_{y,d})/f_{y,d}\\
1
\end{bmatrix}
$$

这一步的核心是**利用针孔模型的相似三角形，把“像素位置 + 前方距离”还原成真实三维空间坐标**，拆开看分三小步：
- **先转成米**：$Z_d = s\,n$ 把整数读数 `6178` 乘以深度单位 `0.001`，得到该点在深度相机正前方约 `6.178` 米处。
- **再算视线斜率**：$(u_d - c_{x,d})$ 表示该像素偏离画面中心（主点）多少列（`423 - 425.736 ≈ -2.74` 像素，略偏左）；除以焦距 $f_{x,d} \approx 433.881$ 后，得到归一化横向斜率 $(u_d - c_{x,d})/f_{x,d} \approx -0.00631$，含义是“沿这条视线每向前走 1 米，就会向左偏约 `6.31` 毫米”。纵向 $v_d$ 同理。
- **最后乘以深度 $Z_d$ 还原米数**：沿这条视线向前走出 `6.178` 米，横向偏移量就是 `-0.00631 × 6.178 ≈ -0.03896` 米（向左约 `3.90` 厘米），纵向约 `-0.01308` 米（向上约 `1.31` 厘米）。

$\mathbf P_d$ 是场景点在深度相机坐标系中的位置，三个分量均以米为单位。$Z_d$ 是沿相机正前方量出的深度。第一期原深度标定的五个畸变系数均为零，可以直接使用这个反投影式。代入样例，$Z_d\approx6.178$ 米，$\mathbf P_d\approx(-0.03896,\,-0.01308,\,6.17800)^{\mathsf T}$ 米。上标 $\mathsf T$ 表示将三个分量写成列向量。 [原深度内参与畸变](../../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json#L6) · [SDK 反投影实现](https://github.com/realsenseai/librealsense/blob/v2.59.1/src/rs.cpp#L4077-L4156)

**2. 换坐标。把同一个点写成彩色相机坐标（3D → 3D）。**

$$
\mathbf P_c =
\begin{bmatrix} X_c\\Y_c\\Z_c\end{bmatrix}
= R_{c\leftarrow d}\,\mathbf P_d + \mathbf t_{c\leftarrow d}
$$

这一步是一个**三维刚体变换**——场景里的物理点本身没动，只是把描述它的参考原点和朝向，从深度镜头切换到彩色镜头，拆开看分两小步：
- **先旋转对齐朝向（$R_{c\leftarrow d}\,\mathbf P_d$）**：两台镜头固定在机身上时难免有极微小的安装夹角，矩阵乘法把深度相机的“右、下、前”三个轴微调旋转到与彩色相机完全平行。哪怕夹角只有零点几度，乘上 `6.178` 米的远距离也会带来厘米级位移（样例中 $Y$ 从约 `-1.31` 厘米变为 `+0.27` 厘米，主要就来自这一步旋转）。
- **再平移对齐原点（$+ \mathbf t_{c\leftarrow d}$）**：把坐标原点从深度镜头光心挪到彩色镜头光心。第一期 $\mathbf t_{c\leftarrow d}\approx(-0.059036,\,-0.000023,\,0.000169)^{\mathsf T}$ 米，表示深度镜头原点位于彩色镜头左侧约 `5.90` 厘米处，因此同一个点在彩色相机眼里会显得更偏左，横向 $X$ 从约 `-3.90` 厘米进一步移到 `-9.12` 厘米。

$R_{c\leftarrow d}$ 是把深度相机的轴转到彩色相机坐标系的 $3\times3$ 旋转矩阵。$\mathbf t_{c\leftarrow d}$ 是深度相机原点在彩色坐标系的位置，单位为米。这两项都来自原包中**深度到彩色**的外参。用完整外参代入后，$\mathbf P_c\approx(-0.09117,\,0.00265,\,6.17822)^{\mathsf T}$ 米。$X_c,Y_c,Z_c$ 分别是同一个点相对彩色相机向右、向下、向前的坐标。 [实际旋转矩阵和平移](../../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json#L92)

**3. 投影。由彩色相机坐标求彩色图上的像素位置（3D → 2D）。**

$$
u_c = f_{x,c}\frac{X_c}{Z_c}+c_{x,c}, \qquad
v_c = f_{y,c}\frac{Y_c}{Z_c}+c_{y,c}
$$

这一步用**彩色相机的内参**把三维点投到 `1280×720` 的彩色成像平面上。可以想象彩色相机从自己的位置拍下这个点，再算它会出现在第几列、第几行。具体分三步。
- **先做透视除法（除以 $Z_c$）**：计算 $X_c/Z_c \approx -0.09117 / 6.17822 \approx -0.01476$ 和 $Y_c/Z_c \approx +0.00043$，把三维点沿视线拉回到正前方 1 米处的归一化平面，体现“近大远小”的透视规律。
- **再乘以彩色焦距 $(f_{x,c}, f_{y,c})$**：把归一化视线斜率换算成彩色图上的像素偏移量，例如横向偏离画面中心 `644.114 × (-0.01476) ≈ -9.51` 像素，纵向偏离 `+0.28` 像素。
- **最后加上彩色主点 $(c_{x,c}, c_{y,c})$**：把“相对画面中心的偏移”换算成“相对左上角 `(0, 0)` 的绝对列、行坐标”，即 `643.247 - 9.51 ≈ 633.74` 列、`361.240 + 0.28 ≈ 361.52` 行。

$(u_c,v_c)$ 是投影得到的连续列、行坐标，可以有小数。用历史导出的环境回放这组帧时，SDK 日志显示启用了 SSE 实现。对这台相机的 `inverse_brown_conrady` 彩色标定，这条对齐路径按上式投影。下一节用原彩色畸变系数对两路图一起校正。用彩色内参和上一步的 $\mathbf P_c$ 代入，得到 $(u_c,v_c)\approx(633.74,361.52)$。 [SDK 的 SSE 投影](https://github.com/realsenseai/librealsense/blob/v2.59.1/src/proc/sse/sse-align.cpp#L121-L169) · [SSE 的彩色模型分支](https://github.com/realsenseai/librealsense/blob/v2.59.1/src/proc/sse/sse-align.cpp#L242-L253) · [第一期彩色内参](../../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json#L39)

![同一条第一期深度读数经过反投影、换坐标、投影三个步骤到达彩色图](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/alignment-three-steps-000032.png)

**4. 从连续坐标写入整数格（落格与取近写入）。** 前三步用深度像素的中心算出一个小数落点。实际上一格深度像素对应一小片视野，可能覆盖彩色图的几格。SDK 根据两路相机的视场和每度像素数等条件决定如何填格。本期使用两角投影，用相同的 $n$ 把原深度像素的左上角 $(u_d-0.5,v_d-0.5)$ 和右下角 $(u_d+0.5,v_d+0.5)$ 各走一遍上面的三个公式。每个投影坐标 $a$ 转成格号的方法是 $\operatorname{trunc}(a+0.5)$，即加 $0.5$ 后向零取整。设两角转换后的列、行分别为 $(U_0,V_0)$ 和 $(U_1,V_1)$，覆盖范围就是满足 $U_0\leq U\leq U_1$、$V_0\leq V\leq V_1$ 的图内整数格 $(U,V)$。样例两角分别投到约 $(633.00,360.78)$ 和 $(634.49,362.25)$，转换后覆盖 $(633,361)$ 到 $(634,362)$ 之间的四格。 [SDK 两角投影与覆盖范围](https://github.com/realsenseai/librealsense/blob/v2.59.1/src/proc/sse/sse-align.cpp#L301-L324)

输出先填零。对某个被有效读数 $n>0$ 覆盖的图内整数格 $(U,V)$，$D_{\mathrm{out}}(U,V)$ 表示该格当前的 Z16 读数，写入规则是

$$
D_{\mathrm{out}}(U,V) \leftarrow
\begin{cases}
n, & D_{\mathrm{out}}(U,V)=0,\\
\min\bigl(D_{\mathrm{out}}(U,V),n\bigr), & D_{\mathrm{out}}(U,V)>0.
\end{cases}
$$

箭头表示把右边的结果写回该格，$\min$ 表示取两个原始读数中较小的一个。样例的 $(634,362)$ 被读数 `6178` 和 `6207` 覆盖，回放实际读到 **`6178`**。$Z_c$ 参与算彩色图位置，最终写入的是原深度整数 $n$。 [SDK 写值与取较小读数](https://github.com/realsenseai/librealsense/blob/v2.59.1/src/proc/sse/sse-align.cpp#L256-L282) · [项目的读数核对代码](#怎样核对输出格子的原始读数)

### 对齐后哪些像素会缺深度

上面的写入式只更新被有效测量覆盖的格子。原深度读数为 `0` 时跳过该像素。原深度相机没有测到的位置，以及因视野差异或遮挡只被彩色相机看到的位置，都可能没有有效深度覆盖。这些格子会保持 `0`。 [SDK 投影与写值](https://github.com/realsenseai/librealsense/blob/v2.59.1/src/proc/align.cpp#L49-L110)

用原包回放 `000032` 对应的帧组，刚对齐的深度图左上角 `(0, 0)` 是 `0`。各阶段按本阶段的网格统计值为 `0` 的像素。 [回放与计数方法](#怎样核对输出格子的原始读数)

| 深度图 | 值为 `0` 的像素数 / 总像素数 | 缺深度比例 |
| --- | ---: | ---: |
| 原包深度 848×480 | 39,932 / 407,040 | 9.81% |
| 刚对齐到彩色图 1280×720 | 101,238 / 921,600 | 10.99% |
| 去畸变、缩小后保存的 640×360 深度 | 21,805 / 230,400 | 9.46% |

后续去畸变和缩小都对深度使用最近邻取样。取到 `0` 时仍保存为 `0.0`，采样位置变化会改变缺深度的比例。 [第一期导出代码](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L32) · [该组保存的米制深度](../../../../data/processed-recordings/20260813_152548/rgbd/depth/000032.npy)

### 对齐时看这三张图

**只缩放和按标定对齐的落点。** 看图右侧的三条像素带。中间一条把原深度图调到彩色图的宽高，蓝点的位置仍有偏差。最下面一条显示按两台相机的标定找到对应位置后，深度采样落在哪儿。

![两台相机的视角与对齐前后像素位置示意图](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/alignment-parallax-explained.png)

**这个例子里，直接缩放会偏到哪里。** 看下半部分的青色圆点和橙色菱形。前面三步算出的落点是 `(633.74, 361.52)`，只按宽高比例缩放会得到 `(638.75, 358.75)`，两者相差约 **5.72 个原彩色像素**。

![第一期 000032 彩色帧上两种落点的局部放大](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/alignment-real-pixel-000032.png)

**找到格子以后，里面填哪个深度值。** Z 表示一个点在相机**正前方有多远**。图右侧两栏指的是同一个彩色像素格。第一期历史导出填入沿**深度相机**正前方量出的 **6.1780 米**。后续 `export` 对照把这个点换成沿**彩色相机**正前方量出的 **6.1782 米**。两台相机的位置和朝向略有不同，量出的前后坐标也略有不同。图中放大了两台相机正前方的夹角。 [历史导出写深度](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L32) · [对照版 Z 换算](../../../../archive-backup/new-system/preprocessing/export_rgbd.py#L133)

![同一彩色像素格在历史导出和对照版中保存的 Z 值](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/alignment-depth-z-explained.png)

对 `000032` 整帧比较时，两种 Z 的绝对差中位数约 **4 毫米**。这是整帧的数值统计。第一期全期复跑沿用 `legacy-export`。已经对齐的数据可以直接读取，支持双相机模型的程序也可以在取深度时用标定现算对应位置。 [整帧 Z 对照](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/comparison-evidence.json#L181) · [RealSense 投影和对齐说明](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0) · [项目的读数核对与 Z 对照代码](#预处理核对与对照)

## 2.3 去畸变 让像素对应正确的视线

**做什么（What）** 把彩色图和第 2.2 节已经对齐的深度图一起换到校正后的像素网格。输出还是两张 **1280×720** 的图，像素的位置现在可以按针孔模型解释。第 2.4 节才缩到 **640×360**。

**为什么（Why）** 建图要用像素的行列确定视线，再沿这条视线用深度算三维位置。可以把针孔相机想成一个带小孔的盒子，从图上的一格经过小孔往场景里画一条直线，就是那一格的观察方向。第一期的原彩色镜头有畸变，直接把原像素位置套进针孔公式，会把视线算偏。即使深度读数一样，算出来的三维点也会落在不同的位置。 [相机模型与畸变参数](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) · [第一期原始标定](../../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json) · [像素偏移的三维量级示例](#几个像素的偏移怎样影响三维位置)

深度已经放在原彩色图的网格上。校正时，彩色和深度要从同一个原图位置取值，再放进同一个新格子。这样后面拿彩色图的掩码逐像素查深度时，两路数据依然能对上。 [先对齐深度](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L19) · [彩色与深度一起重映射](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L32)

**怎么做（How）**

1. **先建一张反向采样表。** 脚本根据彩色相机的原始标定，算出每个原彩色像素的视线和它在针孔图里的位置。然后反过来为输出图的每一格求「该去原图的哪一行、哪一列取值」。标定和图像尺寸固定，第一组建好的表可以供后续帧复用。 [读取彩色标定建表](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L21)
2. **彩色和深度都查这张表。** 表里的位置可能落在四个像素之间。彩色用双线性插值，根据周围四格算出颜色。深度取最近的一格，沿用已有的深度读数。这样在物体边缘就能避免把前景和背景的深度平均到一起。 [两路取样方式](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L32) · [同一位置的彩色和深度前后对照](#彩色和深度怎样一起找到原图)

| 输入 | 输出 |
| --- | --- |
| **1280×720** 的原彩色图、已对齐到原彩色网格的同尺寸深度图，以及原包里的彩色相机标定。 | 两张 **1280×720** 的校正图，共用针孔模型的像素网格。 |

原始 **848×480 深度流**的五个畸变系数全为零，它自己的内参用于第 2.2 节的反投影。到了本节，处理的是已经放到彩色网格的深度图，所以两路一起按彩色标定重采样。 [原深度流标定](../../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json#L6)

### 第一期镜头的实际畸变有多大

**原包彩色相机标定**指该路彩色流的完整成像参数记录。几何里说的**针孔内参矩阵 `K`** 由焦距 `fx、fy` 和主点 `cx、cy` 构成。RealSense SDK 的 `rs2_intrinsics` 结构还记录适用的图像尺寸、畸变模型及系数，所以这些项目也在同一张表里。 [第一期彩色标定原始数值](../../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json#L39) · [RealSense 内参结构定义](https://github.com/realsenseai/librealsense/blob/v2.59.1/include/librealsense2/h/rs_types.h#L53-L64)

| 原包彩色相机标定项 | 第一期原包回读值 | 含义 |
| --- | --- | --- |
| 图像尺寸 `(width, height)` | 1280×720 | 这组参数对应的原彩色图有 1280 列、720 行。 |
| 针孔焦距 `(fx, fy)` | `(644.113647, 642.584778)` 像素 | `fx` 把视线的横向偏离换算成相对主点的列偏移，`fy` 做纵向的换算，得到行偏移。 |
| 针孔主点 `(cx, cy)` | `(643.247009, 361.239746)` 像素 | 相机正前方在理想针孔图上的落点。`cx` 是列，`cy` 是行，都可以是小数。 |
| 畸变模型 | `inverse_brown_conrady` | 指定用哪套公式解释原彩色像素与视线的关系，SDK 据此使用下面五个系数。 |
| 径向系数 `(k1, k2, k3)` | `(−0.0556547120, +0.0665153489, −0.0218034741)` | 控制图像沿离主点方向的缩放。三项分别乘归一化半径的平方、四次方和六次方，共同决定不同距离处的缩放量。归一化半径是在焦距归一化的成像平面上到主点的距离。 |
| 切向系数 `(p1, p2)` | `(−0.0004282227, +0.0004979442)` | 两项共同描述镜头偏心带来的非对称偏移，都会影响像素的横向和纵向位置。 |

**第一期原彩色图带有标定记录的镜头畸变。** 模型名给出计算规则，这组非零系数描述需要校正的偏移。若五个系数全为零，畸变项给出的偏移就是零。系数本身没有单位，实际需偏移几个像素，要把像素位置、内参和这五项一起算。下图的颜色表示**校正图这一格和它在原图的取样位置相隔多少像素**。 [针孔投影公式](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) · [SDK 按畸变标定计算视线](https://github.com/realsenseai/librealsense/blob/v2.59.1/src/rs.cpp#L4078-L4104) · [历史采样表实现](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L21)

![第一期 1280×720 校正网格的真实反向采样偏移热图和三处像素](../../../../archive-backup/new-system/results/first-session/processed-samples/rectification-displacement.png)

左边热图里的 A、B、C 引线标出三个校正后的格子，底部色标表示原图取样位置离同号坐标有多远。主点附近，校正图 `(640, 360)` 从原图同坐标取样。靠右上的 B 点 `(1200, 100)` 要从原图约 `(1194.29, 102.57)` 取样，差 **6.26 像素**。左下的 C 点 `(100, 600)` 从原图约 `(107.77, 596.47)` 取样，差 **8.53 像素**。按全图 **921,600** 个输出格计算，位置差的中位数为 **4.79 像素**，最大值为 **8.58 像素**。 [按历史算法回算采样表](../../../../archive-backup/new-system/preprocessing/export_rgbd.py#L22) · [第一期标定与回算核对](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/comparison-evidence.json#L124)

### B 点的去畸变过程

![第一期 000032 的 B 点去畸变过程，从待填格反查原图并把颜色和深度填回校正图](../../../../archive-backup/new-system/results/first-session/processed-samples/rectification-sampling-process.png)

先选定校正图里要填的 `(1200, 100)`，按彩色标定算出的表，反查到原图约 `(1194.29, 102.57)`。这条查找方向是从同号位置向左 **5.71 像素**、向下 **2.57 像素**。在原图取到颜色和深度后，把两个值填回校正图刚选定的那一格。 [历史重映射代码](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L32) · [同一组 RGB-D 回放](../../../../archive-backup/new-system/first-session/compare_preprocessing.py#L97)

### 几个像素的偏移怎样影响三维位置

拿真实帧组 `000032` 的这个右上样例来看。校正图 `(1200, 100)` 的深度读数是 **1.492 米**。把两种计算都放在同一个 `Z=1.492 米` 的平面上，用针孔公式 `X=(u−cx)×Z/fx` 和 `Y=(v−cy)×Z/fy` 算落点。 [样例原包回放与校正](../../../../archive-backup/new-system/first-session/compare_preprocessing.py#L94) · [Hydra 针孔反投影](../../../../../daaam-ws/src/hydra/src/input/camera.cpp#L200)

![用第一期真实采样位置和深度展示原图坐标与校正坐标算出的三维落点差](../../../../archive-backup/new-system/results/first-session/processed-samples/rectification-ray-error.png)

| 套入针孔公式的坐标 `(u, v)` | 横向 `X`（米） | 纵向 `Y`（米） |
| --- | ---: | ---: |
| 原图取样位置 `(1194.29, 102.57)` | 1.2764 | −0.6006 |
| 校正图对应位置 `(1200, 100)` | 1.2896 | −0.6066 |

**只因视线的计算不同，两个落点在同一深度平面上就相差约 1.45 厘米。** 这是用第一期标定和真实读数做的几何比较。Hydra 用针孔公式恢复各帧的三维点，再用位姿把它们放进同一张地图，因此要先把像素摆到对应正确视线的位置。DROID 估计相机位姿时也使用校正、缩小后的针孔内参。第 6.1 节还演示了一个像素怎样从相机坐标放到地图里。 [DAAAM 初始化相机](../../../../../DAAAM/src/daaam/hydra/integration.py#L87) · [第一期实际相机配置](../../../../data/processed-recordings/20260813_152548/mapping-1/map/hydra_output/hydra_config.yaml#L24648) · [DROID 内参输入](../../../../archive-backup/new-system/preprocessing/estimate_poses.py#L13)

### 彩色和深度怎样一起找到原图

项目脚本先让 SDK 按原标定计算每个原彩色像素的视线，再用针孔公式求出该视线在校正图上的位置。写出新图时要反过来问**校正图每一格要去原图哪里取值**。脚本由此算出列、行两张反向采样表。固定的相机标定和尺寸让这张表可以在首组算一次，后面所有帧沿用。 [历史建表代码](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L21) · [OpenCV 的反向重映射说明](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html)

![第一期真实帧 000032 的彩色与已对齐深度在去畸变前后的局部对照](../../../../archive-backup/new-system/results/first-session/processed-samples/rectification-edge-rgbd.png)

- **彩色。** 校正格 `(1200, 100)` 对应原图的分数坐标 `(1194.29, 102.57)`。用周围四格做双线性插值，得到 RGB **`(197, 52, 174)`**。 [历史彩色重映射](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L32) · [原图四格取样示意](../../../../archive-backup/new-system/results/first-session/processed-samples/rectification-mapping.png)
- **深度。** 查同一张表，取离该位置最近的整数格 `(1194, 103)`，沿用这格已对齐的 **1.492 米**。校正前同号位置 `(1200, 100)` 存的是 **1.484 米**。两个位置各有自己的读数，校正把对应视线的读数放进输出格。最近邻也避免把边界两侧的远近深度平均。 [历史深度重映射](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L32) · [同一组 RGB-D 回放](../../../../archive-backup/new-system/first-session/compare_preprocessing.py#L97)

图中的另一处样例 `(1245, 100)` 从原图最近格 `(1240, 102)` 取到 **1.445 米**，校正前同号格的深度为 `0`。这里用的是原图邻近位置已有的测量。若采样表查到的原深度为 `0`，输出也保留为 `0`。本期所有 921,600 个输出格都有合法取样坐标，深度是否有效还取决于对应格子的读数。回放的 `000032` 校正、缩小后，彩色像素和米制深度数组与历史文件逐格一致。 [本期回算结果](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/comparison-evidence.json#L124)

**输出里为什么写 `none`。** 校正时，1280×720 的针孔网格沿用原标定的四个内参数值。最终的 `camera_info.json` 里，畸变模型 `none` 和五个零系数描述已校正的图像，宽高和内参则对应下一节缩小后的 640×360 网格。 [历史标定写盘](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L28) · [实际输出标定](../../../../data/processed-recordings/20260813_152548/rgbd/camera_info.json)

若输入已经是校正图并附有匹配的针孔内参，可以直接使用，例如 ETH3D 的 RGB-D SLAM 数据。支持原畸变模型的定位与建图程序也可以读取原标定来算视线。本项目的标准 `assemble` 入口接收校正后的针孔图像。 [ETH3D 数据格式](https://eth3d.ethz.ch/slam_documentation) · [本项目输入检查](../../../../archive-backup/new-system/preprocessing/dataset.py#L24)

<details>
<summary>查看历史导出脚本怎样建表和取样</summary>

下面是历史脚本的摘录。建表时的 `1 米` 用于表示视线方向，实际深度读数从帧中读取。源码里的 `fx`、`fy` 数组保存针孔投影后的像素坐标，`intr.fx`、`intr.fy` 是焦距。 [实际建表和重采样代码](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L21)

```python
intr = color.profile.as_video_stream_profile().get_intrinsics()  # 读取原彩色标定
if mapping is None:
    w, h = intr.width, intr.height
    # 借 SDK 畸变模型取得逐像素视线，暂用 1 米作为计算深度。
    rays = np.array([
        rs.rs2_deproject_pixel_to_point(intr, [float(x), float(y)], 1.)
        for y in range(h) for x in range(w)
    ], dtype=np.float32).reshape(h, w, 3)
    fx = rays[:, :, 0] * intr.fx + intr.ppx  # 每个原像素在理想针孔图上的列
    fy = rays[:, :, 1] * intr.fy + intr.ppy  # 对应的行
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = gx.copy(), gy.copy()
    for _ in range(12):  # 反过来求输出图的每一格该去原图哪里取样
        mx += gx - cv2.remap(fx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        my += gy - cv2.remap(fy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    residual = np.hypot(cv2.remap(fx, mx, my, cv2.INTER_LINEAR) - gx,
                        cv2.remap(fy, mx, my, cv2.INTER_LINEAR) - gy)
    valid = (mx >= 0) & (mx < w-1) & (my >= 0) & (my < h-1) & (residual < .08)
    mx[~valid] = -1  # 标记越界或误差太大的采样位置
    my[~valid] = -1
    mapping = (mx, my)

rgb = np.asanyarray(color.get_data())
if color.profile.format() == rs.format.rgb8:
    rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)  # 按 OpenCV 的 BGR 约定准备彩色图
elif color.profile.format() != rs.format.bgr8:
    raise RuntimeError('Unexpected RGB format')
depth = np.asanyarray(dep.get_data()).astype(np.float32) * scale  # 设备整数计数转米
rgb = cv2.remap(rgb, *mapping, cv2.INTER_LINEAR)
depth = cv2.remap(depth, *mapping, cv2.INTER_NEAREST)  # 深度用最近邻，两张图用同一张采样表
```

</details>

## 2.4 缩小分辨率并更新内参

**目的。** 去畸变完成后，才把宽高各减半到 640×360。每帧由 921,600 个像素减到 230,400 个，用于降低全期图像存储、加载和逐像素处理的开销。代价是小物体、细边缘和纹理的采样更稀。缩小时，彩色用面积插值汇总像素颜色，深度继续用最近邻取样。选中的深度仍用原来的米制数值。 [缩小图像的代码](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L33) · [OpenCV 重映射与插值](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html)

**为什么要改内参。** 焦距 `fx`、`fy` 和主点 `cx`、`cy` 都以像素为单位。图片尺寸变了，同一条视线在图上的坐标也随之改变。本期把焦距乘缩放系数 `s`。换算主点时，先用 `c + 0.5` 把坐标原点从首个像素中心换到图像边缘，乘 `s` 后再减 `0.5`，回到缩小图的像素中心约定。最后得到 `fx=322.0568`、`fy=321.2924`、`cx=321.3735`、`cy=180.3699`。**这组公式和数字讲的是缩放，`none` 讲的是去畸变。** 若保存 640×360 的图却沿用 1280×720 的内参，原来接近光轴的像素也可能被算成一条斜向视线，三维点会落错位置。 [内参换算代码](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L28) · [本期输出标定](../../../../data/processed-recordings/20260813_152548/rgbd/camera_info.json) · [OpenCV 内参与分辨率](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

**历史代码怎样算输出标定和缩图。** 前半段在建采样表时计算并保存一次标定。后半段在每帧的 `remap` 之后执行。第一期命令传入 `--scale .5`。 [缩放与标定代码](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L28) · [保存的第一期命令](../../../../data/processed-recordings/20260813_152548/export_rgbd-command.json)

```python
nw, nh = round(w * args.scale), round(h * args.scale)  # 1280×720 变成 640×360
sx, sy = nw / w, nh / h  # 按实际整数尺寸算比例
camera = dict(
    width=nw, height=nh,
    intrinsics=[
        [intr.fx * sx, 0, (intr.ppx + .5) * sx - .5],  # 横向焦距与主点
        [0, intr.fy * sy, (intr.ppy + .5) * sy - .5],  # 纵向焦距与主点
        [0, 0, 1],
    ],
    distortion=[0.] * 5, distortion_model='none',  # 描述校正后的输出图
)
(args.output/'camera_info.json').write_text(json.dumps(camera, indent=2))

if args.scale != 1:  # 每组图去畸变后，彩色用面积插值，深度用最近邻
    rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    depth = cv2.resize(depth, (nw, nh), interpolation=cv2.INTER_NEAREST)
```

**能否省略。** 640×360 是第一期全期运行的工程选择。算力和程序接口允许时，可以在对齐、去畸变后保留 1280×720，配套使用该分辨率的内参。第 2.6 节用同一批 180 组观测比较了两种尺寸的速度和局部几何。TUM RGB-D 也按其传感器的原始分辨率发布数据。只要选择了缩放，图像和内参仍需对应。 [本期预处理消融](#26-去畸变缩放与抽帧的消融结果) · [TUM RGB-D 采集与发布](https://cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf#page=4)

## 2.5 保存 RGB-D、标定和采集时间

**输入**是经过对齐、校正和缩小的 640×360 RGB-D 帧组、对应内参和原彩色帧的采集时间。**输出**是 `rgbd/` 里的 `rgb/*.png`、`depth/*.npy`、`camera_info.json` 和 `timestamps.json`。PNG 和 NPY 用相同的六位组号，深度 NPY 里的 `float32` 值以米为单位。整期共用同一份标定。相机位姿由第 3 章生成，完整的文件清单见[第 4.3 节](04-建图输入与运动证据.md#43-建图启动前的完整输入)。 [历史导出脚本](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L28) · [本期导出目录](../../../../data/processed-recordings/20260813_152548/rgbd/)

### `timestamps.json` 的数据从哪里来

对每组经过第 2.1 节筛选并成功导出的 RGB-D，`color.get_timestamp()` 读取**原包中这张彩色帧的时间戳**，单位毫秒。脚本执行 `ts = color.get_timestamp() / 1000` 得到秒值，按写 `rgb/` 和 `depth/` 的顺序追加到列表，最后写成 `rgbd/timestamps.json`。原录制另有 `realsense.timestamps.csv`，历史批处理用它核对导出覆盖率。 [时间换算与写盘](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L34) · [CSV 覆盖率检查](../../../../archive-backup/daaam-tools/run_all_private_sessions.py#L95) · [RealSense 帧时间接口](https://github.com/realsenseai/librealsense/blob/master/include/librealsense2/h/rs_frame.h)

**每组怎样同时保存三份信息。** 每次成功导出先写彩色与深度，再追加这组的时间。最后一行在整个帧循环结束后执行。 [保存深度、彩色与时间列表](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L34)

```python
i = len(timestamps)  # 当前导出编号，例如 32 同时对应两种文件的 000032
ts = color.get_timestamp() / 1000  # 彩色帧时间由毫秒转成秒
if timestamps and ts <= timestamps[-1]:
    raise RuntimeError('Non-increasing camera timestamps')
cv2.imwrite(str(args.output/'rgb'/f'{i:06d}.png'), rgb, [cv2.IMWRITE_PNG_COMPRESSION, 2])
np.save(args.output/'depth'/f'{i:06d}.npy', depth)  # Float32，单位米
timestamps.append(ts)  # 与图像文件用相同的帧索引

(args.output/'timestamps.json').write_text(json.dumps(timestamps))
```

**历史批处理如何用 CSV 核对抽帧覆盖率。** 从原始 CSV 中数出彩色记录数，除以本期抽帧间隔，和实际写出的帧数比较。 [批处理覆盖率检查](../../../../archive-backup/daaam-tools/run_all_private_sessions.py#L95) · [第一期检查结果](../../../../data/processed-recordings/20260813_152548/rgbd-coverage-check.json)

```python
csvfile = source/'realsense.timestamps.csv'
if csvfile.exists():
    with csvfile.open() as f:
        color = [r for r in csv.DictReader(f) if r.get('stream_name') == 'Color']
    if color:
        expected = math.ceil(len(color)/3)  # 原始彩色记录按 stride=3 的预计帧数
        coverage = {'recorded_color_rows': len(color), 'expected_stride3_frames': expected,
                    'export_fraction': len(ts)/expected}
        assert len(ts) >= expected*.97, 'RGB-D export incomplete relative to recorded Color timestamps'
```

例如，导出索引 `32` 对应原包的彩色帧 `104` 和深度帧 `96`。SDK 读到的彩色帧时间约为 `1786605961688.2263` 毫秒。换算成秒后，`timestamps[32]` 为 `1786605961.6882262`，对应 `rgb/000032.png` 和 `depth/000032.npy`。 [原包两帧的回读结果](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/comparison-evidence.json#L2) · [第一期时间列表](../../../../data/processed-recordings/20260813_152548/rgbd/timestamps.json)

### 第一期导出的 RGB-D 样例

完成去重和抽帧、对齐、去畸变、缩小与保存后，`rgbd/` 共有 **9,940 组 640×360 的 RGB-D**。首尾采集时间相差 **995.4295 秒**，后续组装的数据集清单标称约 **9.988 Hz**。每组的彩色和米制深度共用一个六位编号，整期共用一份输出内参 `(fx, fy, cx, cy) ≈ (322.0568, 321.2924, 321.3735, 180.3699)`。 [历史导出报告](../../../../data/processed-recordings/20260813_152548/rgbd/export-report.json) · [输出内参](../../../../data/processed-recordings/20260813_152548/rgbd/camera_info.json) · [建图输入清单](../../../../data/processed-recordings/20260813_152548/droid-dataset/manifest.json)

![第一期开头、中段和末尾三组实际导出的彩色图和米制深度图](../../../../archive-backup/new-system/results/first-session/processed-samples/rgbd-groups.png)

图中每行展示导出完成后的一对图像。左边是 640×360 彩色图，右边是与它对齐的米制深度图，黑色表示无有效深度。表中的 RGB 和深度分别从 PNG 和 NPY 的 `[240, 450]` 读取，即两个白圈所在的像素 `(u, v)=(450, 240)`。这些文件提供建图输入中的 RGB-D 图像。第 3 节估计位姿，第 4 节再将图像与标定、采集时间、位姿关联，并准备第一期使用的运动掩码。 [原包帧号和导出样本核对](../FIRST_SESSION_DATA_FLOW_BRIEF.md#L1869) · [全部采集时间](../../../../data/processed-recordings/20260813_152548/rgbd/timestamps.json)

| 导出组号 | 原包彩色帧 / 深度帧 | `timestamps.json` 的采集时间（秒） | 白圈 RGB | 白圈深度（米） | 导出文件 |
| --- | --- | ---: | --- | ---: | --- |
| `000032` | `104 / 96` | `1786605961.6882262` | `(78, 74, 73)` | `5.353` | [RGB](../../../../data/processed-recordings/20260813_152548/rgbd/rgb/000032.png) · [深度](../../../../data/processed-recordings/20260813_152548/rgbd/depth/000032.npy) |
| `004970` | `14922 / 14914` | `1786606456.220799` | `(120, 121, 123)` | `4.575` | [RGB](../../../../data/processed-recordings/20260813_152548/rgbd/rgb/004970.png) · [深度](../../../../data/processed-recordings/20260813_152548/rgbd/depth/004970.npy) |
| `009939` | `29835 / 29827` | `1786606953.9217942` | `(66, 89, 25)` | `1.456` | [RGB](../../../../data/processed-recordings/20260813_152548/rgbd/rgb/009939.png) · [深度](../../../../data/processed-recordings/20260813_152548/rgbd/depth/009939.npy) |

## 2.6 去畸变、缩放与抽帧的消融结果

**覆盖率和绝对误差中位数都有公开评测依据。** ETH3D 官方双目排行榜同时列出两项指标，2017 年的首版评分代码就实现了它们。双目榜单评估的是视差，也就是同一个点在左右图里横向错开多少像素。 [ETH3D 官方排行榜](https://www.eth3d.net/low_res_two_view.php?mask=all&metric=coverage) · [ETH3D 首版评分代码](https://github.com/ETH3D/two-view-evaluation/blob/0374bd941f694d75ee74b6b7cc166a13f1739cad/src/main.cc#L369-L457)

- **地图深度覆盖率问「实测到了的地方，有多少能从地图读到值？」** DynSLAM（IEEE ICRA 2018）用这个思路评估三维地图。研究者把 KITTI 的 LiDAR 参考点和重建结果投到同一张相机图上，数有多少参考位置能从重建结果读到数值，把这个比例称为完整度（Completeness）。 [DynSLAM 论文第 IV-B 节](https://www.cvlibs.net/publications/Barsan2018ICRA.pdf#page=5)
- **绝对深度误差中位数问「算得出的地方，典型的偏差有多大？」** Pseudo-LiDAR++（ICLR 2020）用它在 KITTI 验证图像上评估深度，以 LiDAR 测量作参考。每个像素先算预测深度与参考深度相差多少，再把这些误差按大小排列，取中位数。这个统计量也叫 MedAE。 [Pseudo-LiDAR++ 论文图 4](https://openreview.net/pdf?id=BJedHRVtPB#page=4) · [scikit-learn 的 MedAE 定义](https://scikit-learn.org/stable/modules/model_evaluation.html#median-absolute-error)

**怎么做对照。** 使用同一期最初约 **17.916 秒**。基线保留去畸变、640×360 和每三帧取一帧，输入 180 组，并关闭外加运动掩码。基线重跑得到字节一致的网格和轨迹文件。跳过去畸变、保留原尺寸两组沿用同一批 180 组图像的采集时刻和 DROID 位姿。跳过去畸变组照常把原图交给针孔建图入口，测试的是在当前入口省掉校正的影响。原尺寸组使用配套的 1280×720 内参。取消抽帧组使用同一时段的 538 组，保留原有 180 个位姿，在增加的 358 个时刻沿同一轨迹插值。三组都用同一套建图配置和 GPU 完成融合。 [实验设置](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/experiment.json) · [基线重跑校验](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/control-repeat.json) · [输入核对与插值记录](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/inputs/preparation-report.json) · [各组实际开关](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/inputs/prepare_inputs.py#L247)

**用什么指标。** 三张留出画面是 `000180`、`000185`、`000190`，均在建图用的时段之后。评估用同一套 **640×360 校正内参和 DROID 位姿**，把每张网格投回这三张图，取每条像素视线碰到的最近表面，再和相机记录的深度比较。 [投影与有效深度筛选](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/score_geometry.py#L273)

| 指标 | 本次怎样计算 | 能回答的问题 | 本次计算的出处 |
| --- | --- | --- | --- |
| 地图深度覆盖率 | 分母是三张留出图合计 **416,237** 个有限且在 **0.25–8 米**范围内的实测像素。分子是其中网格能投出有限深度的像素数。 | 这几张图里，有多少实测位置能从地图读到深度。 | 项目脚本的 `coverage_of_valid_observations`。 [覆盖率计数](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/score_geometry.py#L134) · [有效实测深度范围](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/score_geometry.py#L285) |
| 绝对深度误差中位数 | 每个像素取 `abs(网格投影深度 − 相机实测深度)`。每个变体仅与基线在**两张地图共同给出深度的像素**上比较，合并三帧后分别求中位数，按厘米报告。 | 在同一批可比位置上，地图深度和实测深度相差多少。 | 项目脚本的 `median_abs_m`。 [取绝对值与中位数](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/score_geometry.py#L120) · [成对选取共同像素](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/score_geometry.py#L156) |
| 处理帧率与总耗时 | 主循环帧率为 `(处理帧数−1) / 从首帧回调到末帧几何排空的秒数`。总耗时从启动建图进程计到退出。 | 这次同机器试验的处理开销。 | [帧率计时](../../../../archive-backup/new-system/first-session/pipeline.py#L112) · [进程耗时](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/run_ablations.py#L90) |

某格实测 1 米、地图投出 3 米，这一格算有覆盖，深度误差是 2 米。基线在三张留出图的 **416,237** 个有效实测像素里覆盖 **46,510** 个，得到 **11.17%**。 [基线几何统计](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/geometry-comparison.json#L50)

| 方案 | 地图深度覆盖率 | 两张地图都有深度的像素数 | 绝对深度误差中位数，基线 → 改动 | 主循环帧率（帧/秒） | 总耗时（秒） |
| --- | ---: | ---: | ---: | ---: | ---: |
| **基线**（去畸变、缩到 640×360、每 3 帧取 1 帧） · [基线结果页](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/depth-error-inspector.html#pm-depth-audit) | **11.17%** | — | 见各改动行的左值 | **7.99**（重跑 8.30） | **126.9**（重跑 126.3） |
| 跳过去畸变 | 9.91% | 35,701 | 55.47 → 61.25 厘米 | 3.13 | 161.3 |
| 保留原尺寸 1280×720 | 35.25% | 43,411 | 54.80 → 36.69 厘米 | 4.04 | 149.1 |
| 取消抽帧 | 2.77% | 10,329 | 43.37 → 61.28 厘米 | 8.89 | 164.2 |

**误差那一列怎么读。** 比较要不要去畸变时，用两张地图都能给出深度的 **35,701** 个格子。比较画面尺寸时，改用基线和原尺寸地图都有深度的 **43,411** 个格子。每次都用这次挑出的格子重算两张地图的误差。箭头左边是基线的误差，右边是改动方案的误差。结果页里的「基线地图深度」可以查看任一张留出图的基线投影。 [三张图的几何统计](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/geometry-comparison.json#L50) · [基线和各方案的运行记录](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/run-metrics.json#L3)

- **保留去畸变更好。** 三张留出图的覆盖率是 **11.17% 对 9.91%**。两张地图都有深度的位置，保留去畸变的误差中位数也更小，**55.47 对 61.25 厘米**。
- **想让地图更完整、深度更准，保留 1280×720。想建得更快，缩到 640×360。** 保留原尺寸把覆盖率从 **11.17% 提到 35.25%**，把同一批位置的误差中位数从 **54.80 降到 36.69 厘米**。同样处理 180 帧，原尺寸用 **149.1 秒**，半尺寸用 **126.9 秒**。这里的半尺寸是把整张画面的宽、高各缩一半，四边的视野都保留。
- **这次保留每 3 帧取 1 帧效果更好。** 每帧都输入时，融合了 **538 帧**，总耗时增至 **164.2 秒**，覆盖率降至 **2.77%**，可比位置的误差中位数也更大。这个结果对应新增帧用插值位姿的设置。

**下图怎么看。** 这是单张留出图 `000180`。上排左边是拍摄画面，中间是相机实测深度。下排左、中分别是半尺寸和原尺寸建出的地图投回这张画面的深度，两个结果用下方同一把米制色标。

1. **先看右上有哪些地方有深度。** 蓝色只有原尺寸地图给出了深度，橙色只有半尺寸地图给出了深度，绿色两张地图都有，灰色两张都没有。接近白色的地方缺少有效实测深度。
2. **再看右下哪些地方更准。** 这里只比较两张地图都有深度的 **18,060** 个格子。蓝色表示原尺寸的深度更接近实测，红色表示半尺寸更接近实测，接近白色表示两边误差差不多。

**下图说明什么。** 门口左侧和下方有成片蓝色覆盖区，原尺寸地图在这张图上的覆盖率由半尺寸的 **12.9%** 提到 **42.3%**。两张地图都有深度的位置，原尺寸的误差中位数也更小，为 **24.0 厘米**，半尺寸为 **57.1 厘米**。右下图里的红色标出了半尺寸在局部更准的位置。这里是单帧结果，表格汇总了三张留出图。 [留出帧 000180 的实际评分](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/geometry-comparison.json#L220)

![留出帧 000180 的实测深度、半尺寸与原尺寸地图投影，以及共同像素误差变化](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/depth-error-000180.png)

**证据的范围。** 这两项是可复算的项目内对照指标。实测深度来自同一台 RealSense，评估位姿来自同一条 DROID 轨迹，含有共同的传感器和位姿误差，相邻像素也相关。因此结果用于判断**第一期三张留出画面在固定轨迹下的建图几何取舍**。公开基准的成绩需要按各自的协议和独立参考计算。DAAAM 的 OC-NaVQA 官方评估面向问答与定位，报告问答正确率、位置误差和时间误差。全期绝对地图精度需要独立几何参考。评估预处理对位姿估计的影响，需要为每种方案重新估计位姿，再与参考轨迹比较。 [本地实验范围](../../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/geometry-comparison.json) · [DAAAM 官方 OC-NaVQA 指标](https://github.com/MIT-SPARK/DAAAM/blob/159f8daf1cf508b316c813890bdc164626842ff4/EVAL.md#L27-L37)

## 预处理核对与对照

### 怎样核对输出格子的原始读数

这些语句用于回放 `000032` 对应的彩色帧 `104` 和深度帧 `96`，检查对齐前后的像素读数，再与保存的深度图一起统计各阶段的无效像素数。 [回放取出对齐深度的源码](../../../../archive-backup/new-system/first-session/compare_preprocessing.py#L57)

```python
# 回放到指定帧组后执行的核对。帧组 frames 来自 wait_for_frames()。
depth = frames.get_depth_frame()  # 对齐之前，从同一组帧取出原深度图
raw = np.asanyarray(depth.get_data())
aligned_frames = align.process(frames)
dep = aligned_frames.get_depth_frame()
aligned = np.asanyarray(dep.get_data())
print(raw.shape, raw.dtype, int(raw[239, 423]))  # (480, 848) uint16 6178
print(aligned.shape, aligned.dtype, int(aligned[362, 634]))  # (720, 1280) uint16 6178
print(int(aligned[0, 0]))  # 0

# 从工作区根目录读取这组最终导出的米制深度。
saved = np.load('data/processed-recordings/20260813_152548/rgbd/depth/000032.npy')
for image in (raw, aligned, saved):
    print(np.count_nonzero(image == 0), image.size)  # 各阶段的无效像素数和总像素数
```

### 后续对照怎样把深度换到彩色相机坐标

**Z 是沿相机正前方量出的距离。** 假设一个点相对镜头向右偏 3 米、向前偏 4 米，它的 Z 就是 4 米。从镜头斜着量到这个点，直线距离是 5 米。建图时，Hydra 用彩色像素和内参找到一条视线，再把深度图的数值当作彩色相机的 Z 来确定三维点的位置。 [第 6.1 节的实际建图样例](06-三维融合地点提取与场景图.md#61-a-活动窗口用深度和位姿找三维点) · [Hydra 反投影代码](../../../../../daaam-ws/src/hydra/src/input/camera.cpp#L200)

**第一期实际用的是 `legacy-export`。** 对齐把深度放进彩色图对应的格子，格子里仍是深度相机量出的 Z，导出时转成米保存。后续 `export` 对照用两台相机之间的标定再算一步，把这个值换成沿彩色相机正前方量出的 Z，使深度和像素使用同一台相机的坐标。样例 `000032` 的同一个点由 **6.1780 米**换成约 **6.1782 米**。在这张检查图的有效像素上，读数的绝对改变量中位数约为 **3.9 毫米**。 [两台相机怎样量同一个点](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/alignment-depth-z-explained.png) · [第一期历史导出命令](../../../../data/processed-recordings/20260813_152548/export_rgbd-command.json) · [实际对照统计](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/comparison-evidence.json#L181)

下面是后续对照的代码。**输入**是对齐、去畸变后的原相机深度 `distance`（米）、彩色内参和两台相机的外参。**输出**是同一像素格内的 `color_z`（米），无深度的格子仍填 `0`。代码沿该格对应的彩色视线找一个点，使这个点换回深度相机坐标时的 Z 等于实测值。`translation[2]` 是前后方向的原点偏移，`z_denominator` 是这一格沿彩色视线的两个 Z 之间的换算系数。 [对照版准备外参与像素方向](../../../../archive-backup/new-system/preprocessing/export_rgbd.py#L114) · [对照版深度换算](../../../../archive-backup/new-system/preprocessing/export_rgbd.py#L130)

```python
ext = color_profile.get_extrinsics_to(depth_profile)  # 从彩色相机换到深度相机的变换
rotation = np.array(ext.rotation).reshape(3, 3, order='F')
translation = np.array(ext.translation)
gx, gy = np.meshgrid(np.arange(intr.width), np.arange(intr.height))
z_denominator = (rotation[2, 0]*(gx-intr.ppx)/intr.fx
                 + rotation[2, 1]*(gy-intr.ppy)/intr.fy + rotation[2, 2])

# distance 是对齐、去畸变后仍沿深度相机轴计的米制 Z。
valid = distance > 0
color_z = np.where(valid, (distance-translation[2])/z_denominator, 0).astype(np.float32)
```

