# 第一期 DAAAM 数据预处理、完整代码与样例

## 1. 原始数据与 DAAAM 需要的输入

### 1.1 第一期原始目录文件清单

第一期原始目录一共有 **7,346 个文件**，其中 **7,338 个是雷达点云**。下方文件树用连续编号表示这组点云。逐个文件的路径和字节数见清单。 [../data/original-recordings/20260813_152548/](../../../data/original-recordings/20260813_152548/) · [results/first-session/raw-samples/source-file-inventory.tsv](../../../archive-backup/new-system/results/first-session/raw-samples/source-file-inventory.tsv)

~~~text
data/original-recordings/20260813_152548/
├── realsense.bag
├── realsense.timestamps.csv
├── realsense.metadata.json
├── realsense.mp4
├── session_config.json
├── extract_mp4.py
└── lidar/
    ├── metadata.json
    ├── trajectory.csv
    └── frames/
        ├── scan_000000.npz
        ├── …                  中间编号连续
        └── scan_007337.npz
~~~

### 1.2 为什么一个 bag 里有 124 个话题

第一期正式建图的 RGB-D 导出使用 **7 个核心话题**，包括 **2 个图像话题**（彩色和深度）、**2 个相机内参话题、2 个静态外参话题和 1 个深度单位话题**。SDK 回放时还会处理流配置和逐帧元数据。DAAAM 读取已经导出的图像和配套文件。 [七个话题及其用途](#16-第一期实际用了哪些原始数据) · [历史导出代码](../../../archive-backup/daaam-tools/export_realsense_rgbd.py#L8)

**ROS 1 bag V2.0 是录制文件的格式。** 本期实际的数据文件叫 `realsense.bag`，大小为 **107,155,834,714 字节**。这个二进制文件按话题保存带时间的消息，文件头是 `#ROSBAG V2.0`，数据块使用 `compression=none`。包内 `/file_version` 的值 `4` 是 RealSense 对包内数据组织的版本编号。 [RealSense 录制格式说明](https://github.com/realsenseai/librealsense/blob/master/doc/record-and-playback-legacy-ros1.md)

**`pyrealsense2` 是 RealSense SDK 的官方 Python 包。** 导出脚本用 `import pyrealsense2 as rs` 调用它，离线打开 `realsense.bag`，取出彩色、深度、拍摄时间和标定，把深度图对齐到彩色图的像素网格。 [RealSense Python 接口说明](https://github.com/realsenseai/librealsense/blob/master/wrappers/python/readme.md) · [历史导出代码](../../../archive-backup/daaam-tools/export_realsense_rgbd.py#L4)

一个**话题**是 bag 里的命名记录通道。例如 `Color_0/image/data` 这一条话题里有 **29,827 条彩色帧消息**。RealSense SDK 除了记录四路传感器读数，还保存回放需要的流配置、标定、每帧元数据以及设备选项。像曝光这类选项分别占一个 `value` 话题和一个 `description` 话题。第一期这样存了 **48 组传感器选项，占 96 个话题**。整个包共有 **124 个话题、3,192,845 条消息**。 [https://github.com/realsenseai/librealsense/blob/master/doc/record-and-playback-legacy-ros1.md#topics](https://github.com/realsenseai/librealsense/blob/master/doc/record-and-playback-legacy-ros1.md#topics)

| 话题类别 | 数量 | 典型内容 |
|---|---:|---|
| 传感器读数 | 4 | 彩色、深度、加速度、角速度各有一个数据话题。 |
| 每帧元数据 | 4 | 四路各一个元数据话题，记录帧的附加信息。 |
| 标定 | 8 | 两路相机的 `camera_info`，加速度和陀螺仪的 `imu_intrinsic`，四路各自的 `tf/0`。 |
| 设备选项 | 96 | 48 组，每组有值和说明，例如深度单位、曝光、增益。 |
| 流配置及设备记录 | 12 | 流配置、设备和传感器信息、文件版本、通知及后处理记录。 |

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

### 1.3 原始彩色与深度样例

![第一期原始彩色第104帧和原始深度第96帧](../../../archive-backup/new-system/results/first-session/raw-samples/raw-rgb-depth.png)

两帧都从 `realsense.bag` 解码，保留各自的原始像素网格。右图把深度数值换算成米后着色，黑色区域对应原始值 `0`，表示无效深度。超过 8 米的值显示为色条上端颜色。白圈标出深度图的像素 `(u=423, v=239)`，原始整数是 **6178**，乘包内记录的比例约 `0.001 米/单位` 得到 **6.178 米**。[results/first-session/preprocessing-comparison/raw-color.png](../../../archive-backup/new-system/results/first-session/preprocessing-comparison/raw-color.png) · [results/first-session/preprocessing-comparison/raw-depth-z16.npy](../../../archive-backup/new-system/results/first-session/preprocessing-comparison/raw-depth-z16.npy) · [results/first-session/preprocessing-comparison/comparison-evidence.json](../../../archive-backup/new-system/results/first-session/preprocessing-comparison/comparison-evidence.json)

#### 白圈周围的原始深度整数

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

### 1.4 原始相机标定样例

两路相机的内参分别对应各自原始网格，下面按包内回读的精度列出四个数。输出内参与图例放在第 3 章。 [results/first-session/raw-samples/source-calibration.json](../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json)

| 对应图像 | 尺寸 | `fx` | `fy` | `cx` | `cy` |
|---|---|---:|---:|---:|---:|
| bag 内的原始彩色 | 1280×720 | 644.1136474609375 | 642.5847778320312 | 643.2470092773438 | 361.23974609375 |
| bag 内的原始深度 | 848×480 | 433.8808898925781 | 433.8808898925781 | 425.736328125 | 239.91839599609375 |

采集时的标定保存在 `realsense.bag` 的二进制消息里。下面展开的是用 RealSense SDK 从同一期包直接回读并保存下来的完整 `source-calibration.json`。上方标定表的两行来自此处的 `streams` 字段。[results/first-session/raw-samples/source-calibration.json](../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json) · [preprocessing/export_rgbd.py#L63](../../../archive-backup/new-system/preprocessing/export_rgbd.py#L63)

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

### 1.5 原始时间戳样例

图中两帧在原始采集 CSV 中各占一行，以下摘录保留了文件里的时间值。两条设备时间都属于 `GLOBAL_TIME` 域，相差约 **0.034 毫秒**。[../data/original-recordings/20260813_152548/realsense.timestamps.csv#L1375](../../../data/original-recordings/20260813_152548/realsense.timestamps.csv#L1375)

| 图像流 | 帧号 | 主机时间 `host_time_s`（秒） | 设备时间 `rs_timestamp_ms`（毫秒） |
|---|---:|---:|---:|
| Depth | 96 | 1786605961.708495855 | 1786605961688.192383 |
| Color | 104 | 1786605961.708526850 | 1786605961688.226318 |

### 1.6 第一期实际用了哪些原始数据

| 文件 | 存的内容 | 第一期的实际用途 |
|---|---|---|
| `realsense.bag` | 彩色、深度、逐帧时间、设备标定和内部 IMU 等。 | **正式建图路线的原始数据入口。** 导出程序取彩色、深度、时间、标定和深度单位。 [preprocessing/legacy/export_rgbd.py](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py) |
| `realsense.timestamps.csv` | 采集时另存的帧号、主机时间和设备时间。 | **覆盖率核对。** 历史批处理数了彩色行，检查抽帧之后有没有少导很多帧。输出的实际采集时间取自 bag 中的彩色帧。 [../daaam-tools/run_all_private_sessions.py#L95](../../../archive-backup/daaam-tools/run_all_private_sessions.py#L95) |
| `lidar/trajectory.csv` | 7,338 条 Fast-LIO 机器人本体位姿及点云索引。 | **历史备选位姿。** 做轨迹检查，再配合外参与时间匹配，转成一套可比较的相机位姿。 |
| `lidar/frames/scan_*.npz` | 7,338 份保存的雷达点云。 | **历史备选位姿。** 取部分点云估计地面参考并核对雷达与相机的关系。最终选择见位姿对比记录。 [../data/processed-recordings/20260813_152548/pose-selection.json](../../../data/processed-recordings/20260813_152548/pose-selection.json) |
| `realsense.metadata.json` | 相机流配置、录制时间和采集计数。 | 用于原始录制核对，当前检查工具会读取。 |
| `session_config.json` | 采集时的设备配置和路径。 | 采集记录，当前检查工具核对文件是否齐全。 |
| `lidar/metadata.json` | 雷达采集参数和保存数量。 | 采集记录，用于回查点云数量和来源。 |
| `realsense.mp4` | 从彩色流导出的回看视频。 | 用于回看。 |
| `extract_mp4.py` | 从 bag 导出 MP4 的辅助脚本。 | 视频导出工具。 |

**第一期导出用到以下 7 个核心话题。** 两个存图像，另外五个存图像处理需要的相机参数和深度单位。话题的完整路径见 [#12-为什么一个-bag-里有-124-个话题](#12-为什么一个-bag-里有-124-个话题) 的展开清单。

| 数量 | 话题名的末尾 | 从里面取什么、怎么用 |
|---:|---|---|
| 2 | `Color_0/image/data`、`Depth_0/image/data` | 取彩色照片和距离图。原包有 29,827 张彩色照片和 29,832 张距离图。 |
| 2 | `Color_0/info/camera_info`、`Depth_0/info/camera_info` | 取两台相机各自的成像参数，用来确定像素看向哪里、校正画面畸变并计算缩图后的内参。 |
| 2 | `Color_0/tf/0`、`Depth_0/tf/0` | 取两台相机的固定安装位置和朝向，用来找到距离图上的一个点在彩色照片里落在哪里。 |
| 1 | 深度传感器的 `option/Depth_Units/value` | 取深度单位。本期约为每计数 `0.001 米`，所以距离图里的整数 `6178` 约等于 `6.178 米`。 |

帧号和拍摄时间跟着图像一起保存。RealSense SDK 把同一时段拍到的彩色照片和距离图配成一组，导出时按彩色帧号去重，并保存入选彩色帧的拍摄时间。

Python 入口只启用彩色和深度两路。SDK 负责解析文件版本、流配置、帧时间域等回放信息，项目代码通过帧对象和标定接口取数据。相机 IMU 的加速度 **99,780 条**、角速度 **198,672 条**随 bag 保存，第一期选定的 DROID 路线以 RGB-D 和相机内参估计运动。 [preprocessing/legacy/export_rgbd.py#L8](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L8) · [https://github.com/realsenseai/librealsense/blob/master/src/media/ros/ros_reader.cpp#L357-L438](https://github.com/realsenseai/librealsense/blob/master/src/media/ros/ros_reader.cpp#L357-L438)

### 1.7 DAAAM 需要什么数据

用连续拍下的图像建图时，DAAAM 要知道它看到了什么、离相机多远，以及相机当时在哪里、朝哪里拍。官方离线加载器的目录示例包含 `rgb/`、`depth/`、`pose/` 和 `camera_info.json`，采集时间由加载器按 `帧索引 / fps` 计算。第一期的本地入口额外读取 `timestamps.json`，按组使用下面五样东西。 [官方离线加载器](https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/image_sequence.py) · [官方运行示例](https://github.com/MIT-SPARK/DAAAM/blob/main/RUNNING.md#5-running-without-ros-2)

- **彩色图** `rgb/*.png`，记录看到了什么。
- **深度图** `depth/*.npy`，记录彩色图上对应位置的深度，单位是米。
- **相机内参** `camera_info.json`，告诉程序输出图上的每个像素朝哪个方向看。
- **拍摄时间** `timestamps.json`，记录每组图像何时采集。
- **相机位姿** `pose/poses.txt`，记录每组拍摄时相机的位置和朝向，让程序把各帧看到的点放到同一张地图。

第一期的动态检测配置还使用逐帧运动掩码，给程序标出哪些像素值得继续检查是否在动。 [first-session/pipeline.py#L48](../../../archive-backup/new-system/first-session/pipeline.py#L48) · [run_first_session.py#L47](../../../archive-backup/new-system/run_first_session.py#L47)

<details>
<summary>展开论文、官方运行说明和本项目入口的出处</summary>

| 哪一层 | 规定了什么 |
|---|---|
| **论文第 3 节** | 方法接收 **RGB-D 图像和相机位姿**，用于构建四维场景图。RGB-D 同时提供颜色和场景几何，位姿让不同时刻的观测能放在同一地图坐标里。 [https://arxiv.org/html/2512.00565v1#S3](https://arxiv.org/html/2512.00565v1#S3) |
| **官方离线图像序列** | 彩色和深度分别按文件名字典序排列，再按索引配对。深度与彩色使用同一个像素网格，官方读取后用 `depth_scale` 除原始数值，米制填 `1.0`，毫米填 `1000.0`。相机内参用 `intrinsics` 的 3×3 矩阵表示。若用 `pose/poses.txt`，每行是按行展开的 16 个数，表示该帧相机到世界的 4×4 变换。官方按设定帧率生成时间。 [官方离线加载器](https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/image_sequence.py) |
| **官方 CODa ROS 2 示例** | 播放彩色和深度图、`CameraInfo` 相机标定和 `/tf` 位姿，时间通过 ROS 消息传递。 [官方 ROS 2 示例](https://github.com/MIT-SPARK/DAAAM/blob/main/RUNNING.md#3-creating-ros-bags) |
| **本项目的第一期入口** | 按六位组号读取 RGB PNG、**以米表示**的深度 NPY、`camera_info.json`、`timestamps.json` 和 `pose/poses.txt`。`timestamps.json` 是按组号排列的真实采集秒数。入口检查图像路径、尺寸、内参、时间顺序、位姿和帧数是否对应。现有 `droid-dataset/` 是本地目录实例。 [第一期入口](../../../archive-backup/new-system/run_first_session.py#L47) · [第一期目录](../../../data/processed-recordings/20260813_152548/droid-dataset) |

</details>

### 1.8 第一期做了哪些预处理，哪些可以省

从第一期原始 RealSense bag 开始，移动相机建图需要时间上对应的彩色和深度、对齐后的像素网格、正确的深度尺度、与图像匹配的内参和逐帧相机位姿。其余做法取决于入口和已有的数据。第 2 章保留历史做法，原包彩色第 `104` 帧和深度第 `96` 帧对应导出组 `000032`，可用来核对每一步的输入和输出。 [实际 RGB-D 样例](#31-三组实际的-rgb-d)

1. **配对彩色和深度。** 时间上对应的 RGB-D 必须成组。已有 RealSense SDK 同步帧组时直接采用。官方文件入口按排序后的索引配对，按帧率生成时间，可省 `timestamps.json`。ROS 2 入口从消息读取时间。第一期本地入口用真实拍摄时间匹配额外运动掩码，复跑时要保留时间表。 [配对和时间样例](#21-配对彩色深度和时间) · [两种官方入口](#34-python-文件入口与-ros-2-入口)
2. **深度对齐和单位。** 原 bag 的两路图像视角不同，仍要把深度投到彩色图的网格上。上游已对齐时可直接用。建图需要正确的米制深度，官方文件入口可在读取时按 `depth_scale` 换算，所以可省去预先另存米制 NPY 的步骤。 [对齐和深度单位](#22-将深度对齐到彩色并转成米) · [官方深度读取](https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/image_sequence.py#L245-L261)
3. **去畸变和内参。** 第一期开头的消融支持为这批带畸变的图保留去畸变，让像素对应到下游针孔模型的正确视线。上游已经校正并提供匹配内参时，可省去重复校正。历史的 `640×360` 是可选的输出尺寸，保留校正后的 `1280×720` 也可以，提供与实际尺寸对应的内参即可。 [去畸变与内参](#23-去畸变并更新内参) · [原尺寸对照](#35-用留出帧评估深度误差和覆盖率)
4. **提供逐帧相机位姿。** 移动建图需要每组 RGB-D 对应的相机位置和朝向。第一期用 DROID-SLAM 生成位姿。已有可靠、时间和坐标系都匹配的相机轨迹时，可以直接复用并省去 DROID-SLAM。 [位姿来源和估计](#24-估计逐帧相机位姿)
5. **按入口组织和核对输入。** 官方文件入口需要整理成可读目录，已有匹配目录时直接用。ROS 2 可直接发布对应的图像、标定和位姿消息，省去导出这套目录。两种都要确认图像与位姿一一对应。 [图像序列的组装](#25-组装与核对图像序列)
6. **额外运动掩码可选。** 官方建图可以使用自身的动态检测，省去生成第一期的额外掩码。第一期使用额外掩码后，这段留出图的静态几何有所改善，行人跟踪抽查未见改善。复跑第一期历史配置时使用已有掩码。 [掩码生成和使用](#26-生成第一期使用的运动掩码) · [消融结果](../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/geometry-comparison.json)

**抽帧 `stride=3` 和缩图 `scale=0.5` 都是可选的。** 在保持现有跟踪配置、给中间帧插值位姿的对照里，`stride=3` 的结果优于同一时段全部 538 组。这个结果适用于这套配置。对于同样的 180 组，保留校正后的原尺寸重建得更好，半尺寸的好处是更快。 [消融输入核对](../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/inputs/preparation-report.json) · [留出帧结果](#35-用留出帧评估深度误差和覆盖率)

## 2. 逐项预处理和完整代码

本章按[第 1.8 节](#18-第一期做了哪些预处理哪些可以省)的顺序记录历史操作。第 1～3 项由同一个 RGB-D 导出脚本完成，第 4～6 项分别估计位姿、组装输入和生成运动掩码。 [从原始包重新生成输入并建图](README.md#2-从原始包重新生成输入并建图)

### 2.1 配对彩色、深度和时间

RealSense SDK 离线读取同步帧组，按彩色帧号去重。历史参数 `stride=3` 使输出约为 10 组/秒。导出器保存同时有彩色和深度的组，实际采集时间乘 `0.001` 从毫秒换成秒。 [../data/processed-recordings/20260813_152548/export_rgbd-command.json](../../../data/processed-recordings/20260813_152548/export_rgbd-command.json) · [preprocessing/legacy/export_rgbd.py#L8](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L8)

#### 样例时间怎样对应到 000032

第一期这个例子里，彩色帧号是 `104`，深度帧号是 `96`。它们由 RealSense SDK 作为同一个帧组返回。历史导出保留这组的**彩色采集时间**，从毫秒换成秒，存成 `timestamps.json` 的第 `32` 个索引值 `1786605961.6882262`。它距第 0 组约 **3.196 秒**。对应的文件都叫 `000032`，位姿则在 `poses.txt` 的第 33 行，因为文件行号从 1 数，导出索引从 0 数。[../data/processed-recordings/20260813_152548/rgbd/timestamps.json](../../../data/processed-recordings/20260813_152548/rgbd/timestamps.json) · [../data/processed-recordings/20260813_152548/droid-1/frame-audit.csv#L34](../../../data/processed-recordings/20260813_152548/droid-1/frame-audit.csv#L34)

- **DROID 用顺序估计运动。** 这一期的调用是 `native.track(i, ...)`，传给 DROID 的 `i` 是导出帧索引。同一索引对应的真实 `ts[i]` 保存下来，用来追溯每个输出位姿对应哪次采集。[preprocessing/estimate_poses.py#L23](../../../archive-backup/new-system/preprocessing/estimate_poses.py#L23)
- **DAAAM 用真实时间标记观测。** 加载器用同一索引取 RGB、深度、位姿和时间。物体的观测发生在什么时候、两个观测间隔多久，都按这个时间记录。第一期启用的额外运动掩码也按帧时间查找。[https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/image_sequence.py](https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/image_sequence.py) · [run_first_session.py#L74](../../../archive-backup/new-system/run_first_session.py#L74)

#### 从 bag 查看话题和导出文件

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

### 2.2 将深度对齐到彩色并转成米

**固定外参描述的是机身上这两个镜头的相对位置和朝向。** 彩色镜头和深度镜头隔着一段距离，观察同一个物体时，物体在两张图上的像素坐标会不同，近处尤其明显。第一期标定里，深度相机的原点在彩色相机坐标中的位置约是 `(-59.04, -0.02, 0.17) 毫米`，外参还记录了两者坐标轴之间的旋转。两个镜头固定在一起，机器人移动时这个相对关系仍可用于每组图像。 [results/first-session/raw-samples/source-calibration.json](../../../archive-backup/new-system/results/first-session/raw-samples/source-calibration.json) · [https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0#extrinsic-camera-parameters](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0#extrinsic-camera-parameters)

第一期调用 `rs.align(rs.stream.color)`。用真实的深度第 `96` 帧，像素 `(423,239)` 处的原始值 `6178` 可以这样跟一遍。 [preprocessing/legacy/export_rgbd.py#L19](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L19) · [https://github.com/realsenseai/librealsense/blob/master/src/proc/align.cpp](https://github.com/realsenseai/librealsense/blob/master/src/proc/align.cpp)

| 顺序 | 用哪份标定 | 这个样例算到哪里 |
|---|---|---|
| 1. 深度像素找三维点 | 深度相机内参与深度单位。 | `6178 × 0.0010000000474974513 ≈ 6.178 米`。用深度像素中心得到深度相机坐标约 `(-0.039, -0.013, 6.178) 米`。 |
| 2. 换成彩色相机坐标 | 两个相机之间的固定外参。 | 用旋转和平移 `P_color = R × P_depth + t`，同一点在彩色相机坐标中约是 `(-0.091, 0.003, 6.178) 米`。 |
| 3. 找彩色图上的位置 | 彩色相机内参及其畸变模型。 | 三维点投到原始 1280×720 彩色图约在 `(633.74, 361.52)`。实际回读 SDK 对齐图，附近像素 `(634,362)` 的深度原值是 `6178`。 |

表里的小数坐标是用原深度像素**中心**计算的。SDK 对齐时还会计算像素四周对应的覆盖范围。对齐后可以在彩色图的对应位置一起查颜色和深度，有效覆盖之外可能留空。第一期的历史导出在重新放置深度样本后，仍用源深度相机测得的整数乘设备比例存为 `float32` 米值，随后才做共同去畸变和缩图。这里的固定外参用来把深度相机坐标换成彩色相机坐标。第 2.4 节的 DROID 位姿则随帧变化，用来把相机坐标变到地图坐标。 [results/first-session/preprocessing-comparison/raw-depth-z16.npy](../../../archive-backup/new-system/results/first-session/preprocessing-comparison/raw-depth-z16.npy) · [preprocessing/legacy/export_rgbd.py#L32](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L32) · [results/first-session/preprocessing-comparison/README.md#深度版本区别](results/first-session/preprocessing-comparison/README.md#深度版本区别)

### 2.3 去畸变并更新内参

导出器按包内彩色畸变模型生成采样表，对彩色和已对齐的深度一起重采样。校正后的网格是 1280×720。第一期历史导出随后用了可选的 `scale=0.5`，把宽高减半到 640×360，再写入与输出图像匹配的 `camera_info.json`。

#### 2.3.1 RGB-D 导出器的完整代码

| 序号 | 动作 | 为什么做 | 第一期实际怎么做 |
|---:|---|---|---|
| 1 | 按帧组读彩色与深度 | 相机在移动，需要把时间上对应的颜色和深度放成一组。 | 用 RealSense SDK 离线读取帧组，按彩色帧号去重。只保存同时有彩色和深度的组。 |
| 2 | 每 3 个彩色帧保留 1 个 | 减少后续处理的帧数。 | 从去重后的彩色序列取第 0、3、6……帧。本期导出约 10 帧/秒。 |
| 3 | 将深度对齐到彩色图 | 彩色与深度传感器位置和原始尺寸不同。同一个物体在两张原图上的像素位置也可能不同。 | 用 RealSense SDK 和包内标定，将 848×480 深度投到 1280×720 的彩色图网格，使对应位置可以一起取颜色和深度。 |
| 4 | 将深度转成米并校正图像 | 建图要按实际长度计算。校正后的像素要和下游采用的针孔相机模型一致。 | 深度乘设备比例，本期约为 0.001 米/单位。用包内畸变模型生成校正映射，再对彩色和已对齐的深度一起重采样。 |
| 5 | 按选定尺寸输出，并写入匹配的内参 | 缩小是可选的，用较少像素换取处理速度。无论选什么尺寸，内参都要与输出网格匹配。 | 历史上用 `scale=0.5` 将彩色和深度缩成 640×360，`fx` 从约 644.11 像素变为 322.06 像素。可保留校正后的 1280×720 来保留细节。 [原尺寸对照](#35-用留出帧评估深度误差和覆盖率) |
| 6 | 保存每组图像与时间 | 后续要按组对应彩色、深度和位姿。 | 同一组用同编号保存为 `rgbd/rgb/*.png` 和 `rgbd/depth/*.npy`。从 bag 取保留彩色帧的时间，将毫秒换成秒并写入 `rgbd/timestamps.json`，保留真实的帧间间隔。 |

**表里的六项全部由 `legacy/export_rgbd.py` 完成。** 这一步从 bag 得到 **9,940 组 640×360 RGB-D**、内参和时间戳，保存在 `rgbd/`。下面的代码块按导出器内部的六步编号。[preprocessing/legacy/export_rgbd.py](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py) · [../data/processed-recordings/20260813_152548/export_rgbd-command.json](../../../data/processed-recordings/20260813_152548/export_rgbd-command.json) · [../data/processed-recordings/20260813_152548/rgbd/export-report.json](../../../data/processed-recordings/20260813_152548/rgbd/export-report.json)

RGB-D 导出阶段只写图像、时间和标定。报告字段 `poses` 中提到本体里程计，是导出脚本的固定说明。第一期实际位姿由第 2.4 节的 DROID 路线生成。

这就是 `legacy/export_rgbd.py` 的完整逻辑。展开后的代码里，`[1]` 到 `[6]` 对应上表的六个序号。第 4 步在首组有效数据到达时计算采样表，后续每组都查这张表校正图像；第 5 步也在此时写一次 `camera_info.json`，随后每组都用同一输出尺寸。[#232-去畸变映射的真实像素例子](#232-去畸变映射的真实像素例子) · [#233-缩小图像并更新-camera_infojson](#233-缩小图像并更新-camera_infojson) · [preprocessing/legacy/export_rgbd.py](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py)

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

<details>
<summary>展开第一期原始执行脚本 export_realsense_rgbd.py</summary>

[../daaam-tools/export_realsense_rgbd.py](../../../archive-backup/daaam-tools/export_realsense_rgbd.py)

```python
"""Export aligned, SDK-rectified RGB-D at 10 Hz without inventing camera poses."""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np,pyrealsense2 as rs
p=argparse.ArgumentParser();p.add_argument('--bag',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--stride',type=int,default=3);p.add_argument('--scale',type=float,default=.5);p.add_argument('--max-frames',type=int,default=1000000);args=p.parse_args()
if args.output.exists():raise FileExistsError(args.output)
for s in ['rgb','depth']:(args.output/s).mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(4);pipeline=rs.pipeline();config=rs.config();config.enable_device_from_file(str(args.bag),repeat_playback=False);config.enable_stream(rs.stream.color);config.enable_stream(rs.stream.depth);profile=pipeline.start(config);playback=profile.get_device().as_playback();playback.set_real_time(False);scale=profile.get_device().first_depth_sensor().get_depth_scale();align=rs.align(rs.stream.color);last=-1;seen=0;timestamps=[];mapping=None;started=time.monotonic();validdepth=[]
try:
 while len(timestamps)<args.max_frames:
  try:frames=pipeline.wait_for_frames(10000)
  except RuntimeError:
   if playback.current_status()==rs.playback_status.stopped:break
   raise
  color=frames.get_color_frame()
  if not color or color.get_frame_number()==last:continue
  last=color.get_frame_number();seen+=1
  if (seen-1)%args.stride:continue
  frames=align.process(frames);color=frames.get_color_frame();dep=frames.get_depth_frame()
  if not color or not dep:continue
  intr=color.profile.as_video_stream_profile().get_intrinsics()
  if mapping is None:
   w,h=intr.width,intr.height;print('Preparing SDK rectification',w,h,flush=True)
   rays=np.array([rs.rs2_deproject_pixel_to_point(intr,[float(x),float(y)],1.) for y in range(h) for x in range(w)],dtype=np.float32).reshape(h,w,3)
   fx=rays[:,:,0]*intr.fx+intr.ppx;fy=rays[:,:,1]*intr.fy+intr.ppy;gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32));mx,my=gx.copy(),gy.copy()
   for _ in range(12):mx+=gx-cv2.remap(fx,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);my+=gy-cv2.remap(fy,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
   residual=np.hypot(cv2.remap(fx,mx,my,cv2.INTER_LINEAR)-gx,cv2.remap(fy,mx,my,cv2.INTER_LINEAR)-gy);valid=(mx>=0)&(mx<w-1)&(my>=0)&(my<h-1)&(residual<.08);mx[~valid]=-1;my[~valid]=-1;mapping=(mx,my)
   nw,nh=round(w*args.scale),round(h*args.scale);sx,sy=nw/w,nh/h;camera=dict(width=nw,height=nh,intrinsics=[[intr.fx*sx,0,(intr.ppx+.5)*sx-.5],[0,intr.fy*sy,(intr.ppy+.5)*sy-.5],[0,0,1]],distortion=[0.]*5,distortion_model='none');(args.output/'camera_info.json').write_text(json.dumps(camera,indent=2))
  rgb=np.asanyarray(color.get_data())
  if color.profile.format()==rs.format.rgb8:rgb=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
  elif color.profile.format()!=rs.format.bgr8:raise RuntimeError('Unexpected RGB format')
  depth=np.asanyarray(dep.get_data()).astype(np.float32)*scale;rgb=cv2.remap(rgb,*mapping,cv2.INTER_LINEAR);depth=cv2.remap(depth,*mapping,cv2.INTER_NEAREST)
  if args.scale!=1:rgb=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_AREA);depth=cv2.resize(depth,(nw,nh),interpolation=cv2.INTER_NEAREST)
  i=len(timestamps);ts=color.get_timestamp()/1000
  if timestamps and ts<=timestamps[-1]:raise RuntimeError('Non-increasing camera timestamps')
  cv2.imwrite(str(args.output/'rgb'/f'{i:06d}.png'),rgb,[cv2.IMWRITE_PNG_COMPRESSION,2]);np.save(args.output/'depth'/f'{i:06d}.npy',depth);timestamps.append(ts);validdepth.append(float(np.mean(depth>0)))
  if i%100==0:
   print('Export',i,'seconds',ts-timestamps[0],flush=True);(args.output/'progress.json').write_text(json.dumps(dict(frames=i+1,span_s=ts-timestamps[0],elapsed_s=time.monotonic()-started)))
finally:pipeline.stop()
if not timestamps:raise RuntimeError('No synchronized RGB-D frames')
(args.output/'timestamps.json').write_text(json.dumps(timestamps));report=dict(source_bag=str(args.bag),source_color_frames_seen=seen,frames=len(timestamps),duration_s=timestamps[-1]-timestamps[0],elapsed_s=time.monotonic()-started,stride=args.stride,image_scale=args.scale,depth_units='metres',depth_valid_fraction_median=float(np.median(validdepth)),poses='not estimated here; use calibrated body odometry',rectification='SDK inverse-Brown deprojection, inverse mapping; same camera optical frame')
(args.output/'export-report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
```

</details>

#### 2.3.2 去畸变映射的真实像素例子

**去畸变要解决的是「校正后这一个像素，该从原图哪个位置取值？」** 第一期的彩色镜头带有畸变。原图上的像素位置会偏离针孔模型预测的位置，偏差随像素位置变化。深度对齐完成后，深度已经放在原彩色图的网格上，所以彩色和深度都要用同一张采样表移到校正后的网格上。此时宽高仍是 **1280×720**。[#14-原始相机标定样例](#14-原始相机标定样例) · [preprocessing/legacy/export_rgbd.py#L19](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L19)

这套计算来自第一期调用的 RealSense 导出脚本。SDK 根据包里的 `inverse_brown_conrady` 标定计算视线，脚本用针孔投影得到校正坐标，再用自己实现的残差迭代求出 OpenCV 要用的反向采样表。[../data/processed-recordings/20260813_152548/export_rgbd-command.json](../../../data/processed-recordings/20260813_152548/export_rgbd-command.json) · [../daaam-tools/export_realsense_rgbd.py#L24](../../../archive-backup/daaam-tools/export_realsense_rgbd.py#L24)

![第一期真实彩色帧中，校正后像素 A 怎样查表找到原图的分数坐标并取色](../../../archive-backup/new-system/results/first-session/processed-samples/rectification-mapping.png)

1. **先算正向关系，从原图像素找校正后的位置。** 遍历原图的每个像素，把坐标和包内彩色标定交给 `rs2_deproject_pixel_to_point`。SDK 按包里的畸变模型求出该像素的视线，用 `Z=1` 取视线方向 `(X,Y,1)`。随后用同一组彩色内参做针孔投影，得到校正坐标 `(intr.fx × X + intr.ppx, intr.fy × Y + intr.ppy)`。代码里的数组 `fx`、`fy` 存这两个坐标，带 `intr.` 的 `intr.fx`、`intr.fy` 才是镜头焦距。这里的 `Z=1` 只用来计算方向，每帧的实际深度另从深度图读取。[https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0) · [preprocessing/legacy/export_rgbd.py#L24](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L24)
2. **再倒过来，从每个输出像素反查原图。** `cv2.remap` 需要的是输出到原图的采样坐标。代码对每个目标 `(gx,gy)`，先猜从原图同一坐标取值，再用上一步的关系检查猜测投影到了哪里。把「目标坐标减去投影坐标」得到的差加到猜测上，先修正横坐标，再用更新后的横坐标修正纵坐标。历史脚本重复 12 次，最后保留落在代码规定的图内范围且回算偏差小于 `0.08` 像素的位置，将原图取样列和行分别保存在 `mx`、`my` 两张表里。无效位置在表中记为 `(-1,-1)`，重采样时输出填零。[https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html) · [preprocessing/legacy/export_rgbd.py#L25](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L25)

   以图中 `A` 点为例。先猜原图坐标 `(1200,100)`，这个位置的视线投到校正图时落在约 `(1205.6433,97.4694)`。横坐标偏右了 `5.6433` 像素，所以第一次更新原图取样的横坐标到 `1200 + (1200 − 1205.6433) = 1194.3567`。纵坐标接着用更新后的横坐标计算。第一轮得到约 `(1194.3567,102.5830)`，12 轮后得到图中标出的取样位置。

3. **每帧查表取值。** 图中 `A` 点表示校正后的 `(u=1200,v=100)`。采样表 `mx[100,1200]`、`my[100,1200]` 给出原彩色图位置约 `(1194.2925,102.5701)`，回算偏差约 `0.0072` 像素。这个位置夹在四个像素之间，彩色做双线性插值，得到这帧的 RGB `[197,52,174]`。已对齐的深度也从同一位置附近取值，用最近邻保留单个深度采样，避免把物体边界两侧的远近值平均起来。[preprocessing/legacy/export_rgbd.py#L32](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L32)

**为什么首组算一次就够？** 采样表由该期彩色流的尺寸、内参和畸变参数决定。只要这些标定和尺寸保持一致，相机拍到不同场景时，需要从原图哪一列、哪一行取值仍然相同，变化的是该位置的颜色和深度。每一期从自己的 bag 读标定，生成自己的一张表。

**可以省掉吗？** 第一期继续使用当前的针孔建图入口时，应对这一批带畸变的图像先做校正。直接跳过校正并继续按无畸变针孔模型计算，会让像 `A` 这样的像素对应到错误的视线，进而影响三维点的位置。上游已经提供校正好的图像和匹配的内参时，可以省去这次重复校正。若定位和融合都改用支持原始畸变模型的算法，也可以让它们用包内畸变参数处理。深度转米和深度对齐是独立的操作，仍要满足各自的输入要求。

DAAAM 的 CODa 示例同样读取校正图和匹配的内参。CODa 工具用该数据集的 `K`、`D`、`R`、`P` 调用 OpenCV `initUndistortRectifyMap` 生成采样表，第一期则用 RealSense SDK 和上面的迭代生成采样表。[https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/coda.py](https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/coda.py) · [https://github.com/ut-amrl/coda-devkit/blob/main/helpers/geometry.py](https://github.com/ut-amrl/coda-devkit/blob/main/helpers/geometry.py)

#### 2.3.3 缩小图像并更新 camera_info.json

镜头的标定值来自 bag，脚本把它们换算到实际导出的图像尺寸。第一期用的是**彩色**内参，因为深度已经对齐到彩色网格，去畸变用这组彩色内参定义校正后的针孔网格。两张输出图因此共用一份内参。[#14-原始相机标定样例](#14-原始相机标定样例) · [../data/processed-recordings/20260813_152548/rgbd/camera_info.json](../../../data/processed-recordings/20260813_152548/rgbd/camera_info.json)

| 代码里的量 | 第一期具体怎么算 | 得到什么 |
|---|---|---|
| `nw, nh` | `round(1280 × 0.5)`、`round(720 × 0.5)` | 输出宽 `640`、高 `360`，写入 `width`、`height`。 |
| `sx, sy` | `640 / 1280`、`360 / 720` | 横纵方向的实际比例均为 `0.5`。先算整像素宽高，再除以原尺寸，可把取整算进去。 |
| `intr.fx * sx`、`intr.fy * sy` | `644.1136474609375 × 0.5`、`642.5847778320312 × 0.5` | `fx=322.05682373046875`，`fy=321.2923889160156`。焦距的单位是像素，所以像素尺度减半。 |
| `(intr.ppx + .5) * sx - .5`、`(intr.ppy + .5) * sy - .5` | `(643.2470092773438 + 0.5) × 0.5 − 0.5`、`(361.23974609375 + 0.5) × 0.5 − 0.5` | `cx=321.3735046386719`，`cy=180.369873046875`。SDK 的 `ppx,ppy` 就是主点坐标 `cx,cy`。 |
| `distortion`、`distortion_model` | 去畸变已将图像校正到针孔网格 | 写入五个 `0` 和 `none`，表示这套导出图按无畸变针孔模型解释。 |

**为什么主点要先加 `0.5`，最后再减 `0.5`？** 横向第 `0` 列像素的中心编号是 `0`，它离图像左边缘有半个像素。`cx + 0.5` 就是从左边缘量到主点的距离。先把这段距离乘 `sx`，再减去输出图的半个像素，才能得到从输出像素中心编号的 `cx`。纵向按同样的办法从上边缘量。以缩小一半为例，原图的第 `0`、`1` 列中心合起来的中点在 `u=0.5`。套用 `(0.5 + 0.5) × 0.5 − 0.5`，这个中点恰好落到输出的第 `0` 列中心。这里换算的是像素网格的几何坐标，各种重采样方法按自己的规则取颜色和深度数值。[#321-注释版-camera_infojson](#321-注释版-camera_infojson)

**为什么缩图后要换算？** 把针孔投影 `u = fx × X/Z + cx` 代入像素中心变换 `u′ = sx × (u + 0.5) − 0.5`，就得到 `u′ = (sx × fx) × X/Z + [sx × (cx + 0.5) − 0.5]`。所以用换算后的焦距和主点，同一条视线在两种网格上有相同的 `X/Z`，纵向同理。第一期缩小一半时，输出像素 `(u′,v′)` 的中心对应校正网格的 `(2u′+0.5,2v′+0.5)`，恰好是彩色 `INTER_AREA` 所覆盖的 2×2 区域的中心。深度的 `INTER_NEAREST` 在这个比例下取 `(2u′,2v′)` 的深度值，公式描述的是输出网格中心的视线。[https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0#pixel-coordinates](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0#pixel-coordinates) · [preprocessing/legacy/export_rgbd.py#L28](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L28)

用图中 `000032` 的像素 `u=450` 做例子，它在缩小前的**校正网格**上对应 `u=(450+0.5)/0.5−0.5=900.5`。在各自网格上使用匹配的内参，横向方向都为 `X/Z≈0.3994`。若在 640×360 图上直接拿旧的 `cx=643.247…` 和 `fx=644.114…` 计算 `(450−cx)/fx`，会得到 `−0.3000`，把本来朝右的视线误算成朝左。[#具体像素怎样变成一条视线](#具体像素怎样变成一条视线)

第一期的 DAAAM 图像序列入口读取已导出的 RGB-D 和 `camera_info.json`，建图命令用 `--scale 1`。官方 DAAAM-ROS 的裁剪缩放工具采用另一套主点换算，把裁剪后的 `cx`、`cy` 直接乘比例。若用同一份原始内参、无裁剪并缩小一半，它算出的 `fx`、`fy` 与第一期相同，`cx`、`cy` 各比第一期大 `0.25` 个输出像素。[../data/processed-recordings/20260813_152548/mapping-1/command.json#L12](../../../data/processed-recordings/20260813_152548/mapping-1/command.json#L12) · [https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/image_sequence.py](https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/image_sequence.py) · [https://github.com/MIT-SPARK/DAAAM-ROS/blob/main/src/daaam_ros/nodes/dataloader/image_utils.py#L135-L148](https://github.com/MIT-SPARK/DAAAM-ROS/blob/main/src/daaam_ros/nodes/dataloader/image_utils.py#L135-L148)

**可以省掉吗？** 保留校正后的 **1280×720** 输出时，`sx=sy=1`，四个值代入后原样返回，可以省去尺寸换算。仍要让后续读到用于这张校正图的内参。若输出 **640×360**，就要提供和这套像素坐标匹配的内参。

**缩小换来的是速度。** 在 180 组对照里，半尺寸约用 126 秒，原尺寸约用 149 秒。保留原尺寸多用约 23 秒，三张留出图的覆盖率从 **11.17%** 升到 **35.25%**，共同覆盖像素的深度误差中位数从 **54.8 厘米**降到 **36.7 厘米**。因此这段以静态几何质量为主时，优先保留校正后的 1280×720。该尺寸是对齐后的彩色网格，原始深度传感器仍是 848×480。 [留出帧评估和对照图](#35-用留出帧评估深度误差和覆盖率) · [实际耗时](../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/run-metrics.json)

##### 四个内参的逐项代入

原始深度图先用两路标定对齐到 **1280×720 的彩色像素网格**。校正后的彩色和对齐后的深度共用这个网格，所以缩成 `640×360` 时使用**原始彩色那一行的内参**来计算导出内参。横向比例是 `640 / 1280 = 0.5`，竖向比例是 `360 / 720 = 0.5`。[preprocessing/legacy/export_rgbd.py#L19](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L19)

| 写进 `camera_info.json` 的参数 | 从原始彩色内参怎么算 | 保存的结果 |
|---|---|---:|
| `fx`，矩阵第 1 行第 1 列 | `644.1136474609375 × 0.5` | `322.05682373046875` |
| `fy`，矩阵第 2 行第 2 列 | `642.5847778320312 × 0.5` | `321.2923889160156` |
| `cx`，矩阵第 1 行第 3 列 | `(643.2470092773438 + 0.5) × 0.5 − 0.5` | `321.3735046386719` |
| `cy`，矩阵第 2 行第 3 列 | `(361.23974609375 + 0.5) × 0.5 − 0.5` | `180.369873046875` |

`fx`、`fy` 描述长度在图上占多少像素，所以直接乘缩放比例。`cx`、`cy` 则是位置。第 `0` 个像素的中心距图像边缘 `0.5` 个像素，因此程序先加 `0.5`，把坐标转成从图像边缘量起的距离，缩小这段距离，再减 `0.5` 回到以像素中心编号的坐标。[preprocessing/legacy/export_rgbd.py#L28](../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py#L28)

### 2.4 估计逐帧相机位姿

1. **估计拍摄位置和朝向。** DROID-SLAM 读入导出的彩色图、米制深度和内参，通过连续画面估计相机运动，为全部 9,940 组图像导出位姿。原始估计保存在 `droid-1/pose/poses.txt`。[preprocessing/estimate_poses.py](../../../archive-backup/new-system/preprocessing/estimate_poses.py) · [../data/processed-recordings/20260813_152548/droid_trial_1-command.json](../../../data/processed-recordings/20260813_152548/droid_trial_1-command.json)
2. **设置地图的向上方向和原点。** 从开头约 30 秒的 RGB-D 地面观测估计哪个方向朝上，再把首帧相机位置设为原点。给整条 DROID 轨迹应用同一个旋转和平移，保留各帧之间的相对运动。结果在 `droid-world/pose/poses.txt`。[preprocessing/orient_world.py](../../../archive-backup/new-system/preprocessing/orient_world.py) · [../data/processed-recordings/20260813_152548/droid-world/world-orientation.json](../../../data/processed-recordings/20260813_152548/droid-world/world-orientation.json)

#### 2.4.1 带注释的完整位姿估计代码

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

<details>
<summary>展开第一期实际执行的 DROID 脚本 run_droid_dataset.py</summary>

[../daaam-tools/run_droid_dataset.py](../../../archive-backup/daaam-tools/run_droid_dataset.py)

```python
"""Finite native DROID RGB-D run for one exported recording, with immutable source images."""
from pathlib import Path
import argparse,sys,json,time,csv,traceback,math
BASE=Path('/home/jialianzheng/daaam-runtime/odometry-comparison-20261106');REPO=BASE/'DROID-SLAM'
sys.path[:0]=[str(BASE/'droid-native-runtime'),str(REPO/'droid_slam'),str(REPO),str(REPO/'thirdparty/lietorch'),str(REPO/'thirdparty/pytorch_scatter')]
import numpy as np,torch,cv2
from scipy.spatial.transform import Rotation
from droid import Droid
p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--buffer',type=int);a=p.parse_args();D=a.dataset;W=a.output;W.mkdir(parents=True,exist_ok=False);start=time.monotonic()
def status(stage,**kw):
 d={'stage':stage,'elapsed_s':time.monotonic()-start,**kw};temp=W/'status.tmp';temp.write_text(json.dumps(d,indent=2));temp.replace(W/'status.json');print(json.dumps(d),flush=True)
try:
 torch.set_num_threads(4);cv2.setNumThreads(2);ts=np.array(json.loads((D/'timestamps.json').read_text()));ts=ts[:a.limit] if a.limit else ts;meta=json.loads((D/'camera_info.json').read_text());K=np.array(meta['intrinsics']);h,w=meta['height']//8*8,meta['width']//8*8;intr=torch.tensor([K[0,0],K[1,1],K[0,2],K[1,2]],dtype=torch.float32)
 buffer=a.buffer or min(3072,max(1024,math.ceil(len(ts)*.15/256)*256));cfg=argparse.Namespace(weights=str(REPO/'droid.pth'),buffer=buffer,image_size=[h,w],disable_vis=True,stereo=False,beta=.3,filter_thresh=2.4,warmup=8,keyframe_thresh=4.,frontend_thresh=16.,frontend_window=25,frontend_radius=2,frontend_nms=1,backend_thresh=22.,backend_radius=2,backend_nms=3,upsample=False)
 (W/'config.json').write_text(json.dumps({**vars(cfg),'dataset':str(D),'K':K.tolist(),'crop':'bottom/right edges to multiple of eight; no pixel origin or scale change','no_lidar':True,'no_ground_prior':True,'no_body_camera_extrinsic':True},indent=2))
 def stream(depth=False):
  for i in range(len(ts)):
   im=cv2.imread(str(D/'rgb'/f'{i:06d}.png'));assert im is not None;im=im[:h,:w].copy();im=torch.from_numpy(im).permute(2,0,1)[None]
   if depth:
    z=np.load(D/'depth'/f'{i:06d}.npy')[:h,:w].copy();z=np.where(np.isfinite(z)&(z>=.25)&(z<=8),z,0).astype(np.float32);yield i,im,torch.from_numpy(z),intr
   else:yield i,im,intr
 native=Droid(cfg);status('tracking',input_frames=len(ts),buffer=buffer)
 with (W/'frame-audit.csv').open('w') as f:
  wr=csv.writer(f);wr.writerow(['frame','timestamp','keyframes','wall_s'])
  for i,im,dep,k in stream(True):
   assert native.video.counter.value<buffer-32,'Keyframe buffer near capacity; preserve failure, retry larger buffer explicitly'
   st=time.monotonic();native.track(i,im,depth=dep,intrinsics=k);torch.cuda.synchronize();wr.writerow([i,ts[i],native.video.counter.value,time.monotonic()-st])
   if i%100==0:f.flush();status('tracking',completed_input_frames=i+1,input_frames=len(ts),keyframes=native.video.counter.value)
 assert native.video.counter.value>=8,'Insufficient motion/initialized keyframes; do not invent a complete trajectory'
 status('global_optimization',input_frames=len(ts));traj=native.terminate(stream());assert traj.shape==(len(ts),7) and np.isfinite(traj).all();P=np.repeat(np.eye(4)[None],len(ts),axis=0);P[:,:3,:3]=Rotation.from_quat(traj[:,3:]).as_matrix();P[:,:3,3]=traj[:,:3];(W/'pose').mkdir();np.savetxt(W/'pose/poses.txt',P.reshape(-1,16));np.save(W/'trajectory.npy',traj)
 n=native.video.counter.value;np.savez_compressed(W/'keyframes.npz',frame_indices=native.video.tstamp[:n].cpu().numpy(),poses_world_to_camera=native.video.poses[:n].cpu().numpy())
 done={'frames':len(ts),'keyframes':n,'sensor_depth_constraints':int((native.video.disps_sens[:n]>0).sum().item()),'wall_s':time.monotonic()-start,'no_ground_prior':True,'no_lidar':True,'native_nonkeyframe_optimization':True,'per_frame_tracking_OK_not_independently_certified':True};(W/'completed.json').write_text(json.dumps(done,indent=2));status('complete',**done)
except Exception as e:status('failed',error=str(e),traceback=traceback.format_exc());raise
```

</details>

#### 2.4.2 用初始地面观测设置地图坐标

历史定向脚本从第 `0、10、…、290` 组 RGB-D 拟合局部平面。地面法向转换到 DROID 世界坐标，取代表方向并转到地图 `+Z`。整条轨迹乘同一个 `4×4` 刚体变换，首帧相机位置设为原点。第一期法向散布的第 90 百分位约为 `1.1103°`，定向前后相邻相机变换的最大元素差约为 `5.684×10⁻¹⁴`。历史脚本从 `correct_visual_height.py` 取出地面拟合函数 `fit`。 [../data/processed-recordings/20260813_152548/orient_visual_world-command.json](../../../data/processed-recordings/20260813_152548/orient_visual_world-command.json) · [../data/processed-recordings/20260813_152548/droid-world/world-orientation.json](../../../data/processed-recordings/20260813_152548/droid-world/world-orientation.json)

![同一条 DROID 轨迹在设置地图坐标前后的真实对照](../../../archive-backup/new-system/results/first-session/preprocessing-comparison/pose-comparison.png)

<details>
<summary>展开历史定向脚本 orient_visual_world.py</summary>

[../daaam-tools/orient_visual_world.py](../../../archive-backup/daaam-tools/orient_visual_world.py)

```python
"""One fixed coordinate change for a visual map; preserves every relative pose and shape."""
from pathlib import Path
import argparse,ast,json
import numpy as np,cv2
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--poses',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();D=a.dataset;ts=np.array(json.loads((D/'timestamps.json').read_text()));P=np.loadtxt(a.poses).reshape(-1,4,4);meta=json.loads((D/'camera_info.json').read_text());K=np.array(meta['intrinsics']);scale=min(1,640/meta['width']);K[:2]*=scale;K[0,2]+=(scale-1)/2;K[1,2]+=(scale-1)/2;rng=np.random.default_rng(73);cv2.setNumThreads(3)
tree=ast.parse((Path(__file__).parent/'correct_visual_height.py').read_text())
for node in tree.body:
 if isinstance(node,ast.FunctionDef) and node.name=='fit':exec(compile(ast.Module(body=[node],type_ignores=[]),'shared_floor_observation','exec'))
obs=[]
for i in range(0,min(len(P),300),10):
 m=fit(i)
 if m:obs.append(m)
source='fixed initial optical camera-axis convention; gravity not independently verified';normal=P[0,:3,:3]@np.array([0.,-1.,0.]);scatter=None
if len(obs)>=3:
 normals=np.array([P[m['frame'],:3,:3]@m['normal_camera'] for m in obs]);guess=np.median(normals,axis=0);guess/=np.linalg.norm(guess);scatter=float(np.percentile(np.degrees(np.arccos(np.clip(normals@guess,-1,1))),90))
 if scatter<10:normal=guess;source='one fixed up direction from initial local RGB-D floor observations, no along-route flattening'
normal/=np.linalg.norm(normal);axis=np.cross(normal,[0,0,1]);angle=np.arctan2(np.linalg.norm(axis),normal[2]);Q=Rotation.from_rotvec(axis/max(np.linalg.norm(axis),1e-12)*angle).as_matrix();C=np.eye(4);C[:3,:3]=Q;C[:3,3]=-Q@P[0,:3,3];out=C@P
old_delta=np.linalg.inv(P[:-1])@P[1:];new_delta=np.linalg.inv(out[:-1])@out[1:];error=float(np.max(abs(old_delta-new_delta)));assert error<1e-8
(a.output/'pose').mkdir(parents=True,exist_ok=False);np.savetxt(a.output/'pose/poses.txt',out.reshape(-1,16));(a.output/'world-orientation.json').write_text(json.dumps({'fixed_transform':C.tolist(),'source':source,'floor_observation_frames':[m['frame'] for m in obs],'normal_dispersion_p90_deg':scatter,'max_relative_pose_change':error,'no_scale':True,'no_time_varying_transform':True,'no_endpoint_constraint':True,'no_along_route_flat_ground_constraint':True,'limits':['An initial local floor can be sloped; this is a coordinate choice, not verified physical gravity','No observation can remove genuine trajectory deformation by a single fixed transform']},indent=2));print('Fixed world orientation only; relative-pose difference',error,flush=True)
```

</details>

<details>
<summary>展开历史定向实际调用的完整 fit 函数</summary>

[../daaam-tools/correct_visual_height.py#L13](../../../archive-backup/daaam-tools/correct_visual_height.py#L13)

```python
def fit(i):
 d=np.load(D/'depth'/f'{i:06d}.npy');h,w=d.shape
 if scale<1:d=cv2.resize(d,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_NEAREST)
 h,w=d.shape;v,u=np.mgrid[0:h:3,0:w:3];z=d[::3,::3];edge=cv2.dilate(d,np.ones((3,3),np.uint8))-cv2.erode(d,np.ones((3,3),np.uint8));mask=(v>h*.48)&(v<h*.98)&(u>w*.04)&(u<w*.96)&np.isfinite(z)&(z>.35)&(z<5)&(edge[::3,::3]<.16);zz=z[mask];P=np.column_stack(((u[mask]-K[0,2])*zz/K[0,0],(v[mask]-K[1,2])*zz/K[1,1],zz));pixels=np.column_stack((u[mask],v[mask]))
 if len(P)<250:return None
 if len(P)>4000:ix=rng.choice(len(P),4000,replace=False);P=P[ix];pixels=pixels[ix]
 ix=rng.integers(0,len(P),(240,3));V=P[ix];norm=np.cross(V[:,1]-V[:,0],V[:,2]-V[:,0]);norm/=np.maximum(np.linalg.norm(norm,axis=1)[:,None],1e-12);norm[norm[:,1]>0]*=-1;dist=-np.einsum('ij,ij->i',norm,V[:,0]);good=(norm[:,1]<-.65)&(dist>.55)&(dist<1.9);norm=norm[good];dist=dist[good]
 if not len(norm):return None
 scores=(np.abs(P@norm.T+dist)<.045).sum(0);best=int(scores.argmax());n=norm[best];dd=dist[best];inside=np.abs(P@n+dd)<.045
 for _ in range(3):
  Q=P[inside]
  if len(Q)<200:return None
  center=Q.mean(0);_,_,vh=np.linalg.svd(Q-center,full_matrices=False);n=vh[-1];n*=(-1 if n[1]>0 else 1);dd=-n@center;inside=np.abs(P@n+dd)<.045
 Q=P[inside];uv=pixels[inside];fraction=float(inside.mean());spread=np.ptp(np.percentile(Q,[5,95],axis=0),axis=0)
 if fraction<.22 or n[1]>-.65 or not .55<dd<1.9 or spread[0]<.6 or spread[2]<.5:return None
 return {'frame':i,'time':float(ts[i]),'normal_camera':n.tolist(),'camera_ground_distance_m':float(dd),'inliers':int(inside.sum()),'fraction':fraction,'residual_p95_m':float(np.percentile(np.abs(Q@n+dd),95)),'holdout':int((ts[i]-ts[0])//4)%5==4,'inlier_pixels':uv[::max(1,len(uv)//350)].astype(int).tolist()}
```

</details>

<details>
<summary>展开当前的定向脚本 orient_world.py</summary>

[preprocessing/orient_world.py](../../../archive-backup/new-system/preprocessing/orient_world.py)

```python
"""One fixed coordinate change for a visual map; preserves every relative pose and shape."""
from pathlib import Path
import argparse,json
import numpy as np,cv2
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--poses',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();D=a.dataset;ts=np.array(json.loads((D/'timestamps.json').read_text()));P=np.loadtxt(a.poses).reshape(-1,4,4);meta=json.loads((D/'camera_info.json').read_text());K=np.array(meta['intrinsics']);scale=min(1,640/meta['width']);K[:2]*=scale;K[0,2]+=(scale-1)/2;K[1,2]+=(scale-1)/2;rng=np.random.default_rng(73);cv2.setNumThreads(3)
from floor_plane import fit_plane
if len(P)!=len(ts) or len(P)<2 or not np.isfinite(P).all():
 raise ValueError('Orientation requires at least two finite poses, one per dataset timestamp')
def fit(i):
 return fit_plane(D,K,scale,rng,ts,i)
obs=[]
for i in range(0,min(len(P),300),10):
 m=fit(i)
 if m:obs.append(m)
source='fixed initial optical camera-axis convention; gravity not independently verified';normal=P[0,:3,:3]@np.array([0.,-1.,0.]);scatter=None
if len(obs)>=3:
 normals=np.array([P[m['frame'],:3,:3]@m['normal_camera'] for m in obs]);guess=np.median(normals,axis=0);guess/=np.linalg.norm(guess);scatter=float(np.percentile(np.degrees(np.arccos(np.clip(normals@guess,-1,1))),90))
 if scatter<10:normal=guess;source='one fixed up direction from initial local RGB-D floor observations, no along-route flattening'
normal/=np.linalg.norm(normal);axis=np.cross(normal,[0,0,1]);angle=np.arctan2(np.linalg.norm(axis),normal[2]);Q=Rotation.from_rotvec(axis/max(np.linalg.norm(axis),1e-12)*angle).as_matrix();C=np.eye(4);C[:3,:3]=Q;C[:3,3]=-Q@P[0,:3,3];out=C@P
old_delta=np.linalg.inv(P[:-1])@P[1:];new_delta=np.linalg.inv(out[:-1])@out[1:];error=float(np.max(abs(old_delta-new_delta)));assert error<1e-8
(a.output).mkdir(parents=True,exist_ok=False)
(a.output/'timestamps.json').write_text(json.dumps(ts.tolist())+'\n')
(a.output/'pose').mkdir(parents=True,exist_ok=False);np.savetxt(a.output/'pose/poses.txt',out.reshape(-1,16));(a.output/'world-orientation.json').write_text(json.dumps({'fixed_transform':C.tolist(),'source':source,'floor_observation_frames':[m['frame'] for m in obs],'normal_dispersion_p90_deg':scatter,'max_relative_pose_change':error,'no_scale':True,'no_time_varying_transform':True,'no_endpoint_constraint':True,'no_along_route_flat_ground_constraint':True,'limits':['An initial local floor can be sloped; this is a coordinate choice, not verified physical gravity','No observation can remove genuine trajectory deformation by a single fixed transform']},indent=2));print('Fixed world orientation only; relative-pose difference',error,flush=True)
```

</details>

<details>
<summary>展开当前的局部平面拟合 floor_plane.py</summary>

[preprocessing/floor_plane.py](../../../archive-backup/new-system/preprocessing/floor_plane.py)

```python
"""Local plane observations only; no trajectory or height correction.

Extracted from daaam-tools/correct_visual_height.py:fit, with explicit arguments.
"""
import numpy as np
import cv2

def fit_plane(D, K, scale, rng, ts, i):
    d = np.load(D / 'depth' / f'{i:06d}.npy')
    h, w = d.shape
    if scale < 1:
        d = cv2.resize(d, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_NEAREST)
    h, w = d.shape
    v, u = np.mgrid[0:h:3, 0:w:3]
    z = d[::3, ::3]
    edge = cv2.dilate(d, np.ones((3, 3), np.uint8)) - cv2.erode(d, np.ones((3, 3), np.uint8))
    mask = (v > h * 0.48) & (v < h * 0.98) & (u > w * 0.04) & (u < w * 0.96) & np.isfinite(z) & (z > 0.35) & (z < 5) & (edge[::3, ::3] < 0.16)
    zz = z[mask]
    P = np.column_stack(((u[mask] - K[0, 2]) * zz / K[0, 0], (v[mask] - K[1, 2]) * zz / K[1, 1], zz))
    pixels = np.column_stack((u[mask], v[mask]))
    if len(P) < 250:
        return None
    if len(P) > 4000:
        ix = rng.choice(len(P), 4000, replace=False)
        P = P[ix]
        pixels = pixels[ix]
    ix = rng.integers(0, len(P), (240, 3))
    V = P[ix]
    norm = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    norm /= np.maximum(np.linalg.norm(norm, axis=1)[:, None], 1e-12)
    norm[norm[:, 1] > 0] *= -1
    dist = -np.einsum('ij,ij->i', norm, V[:, 0])
    good = (norm[:, 1] < -0.65) & (dist > 0.55) & (dist < 1.9)
    norm = norm[good]
    dist = dist[good]
    if not len(norm):
        return None
    scores = (np.abs(P @ norm.T + dist) < 0.045).sum(0)
    best = int(scores.argmax())
    n = norm[best]
    dd = dist[best]
    inside = np.abs(P @ n + dd) < 0.045
    for _ in range(3):
        Q = P[inside]
        if len(Q) < 200:
            return None
        center = Q.mean(0)
        _, _, vh = np.linalg.svd(Q - center, full_matrices=False)
        n = vh[-1]
        n *= -1 if n[1] > 0 else 1
        dd = -n @ center
        inside = np.abs(P @ n + dd) < 0.045
    Q = P[inside]
    uv = pixels[inside]
    fraction = float(inside.mean())
    spread = np.ptp(np.percentile(Q, [5, 95], axis=0), axis=0)
    if fraction < 0.22 or n[1] > -0.65 or (not 0.55 < dd < 1.9) or (spread[0] < 0.6) or (spread[2] < 0.5):
        return None
    return {'frame': i, 'time': float(ts[i]), 'normal_camera': n.tolist(), 'camera_ground_distance_m': float(dd), 'inliers': int(inside.sum()), 'fraction': fraction, 'residual_p95_m': float(np.percentile(np.abs(Q @ n + dd), 95)), 'holdout': int((ts[i] - ts[0]) // 4) % 5 == 4, 'inlier_pixels': uv[::max(1, len(uv) // 350)].astype(int).tolist()}
```

</details>

#### 2.4.3 历史候选比较记录

Fast-LIO 本体轨迹和雷达点云用于建立备选相机轨迹。历史上比较了 68 对共同有效帧，DROID 有 9,940 个有效位姿，帧间深度点近邻距离的中位数约为 0.2200 米。Fast-LIO 推算的备选有 9,930 个有效位姿，对应约 0.2341 米。项目选择了 DROID，复跑选定路线时直接使用该结果。这些数值衡量两次观测在各候选下的内部一致性。 [../data/processed-recordings/20260813_152548/compare_pose_candidates-command.json](../../../data/processed-recordings/20260813_152548/compare_pose_candidates-command.json) · [../data/processed-recordings/20260813_152548/pose-selection.json](../../../data/processed-recordings/20260813_152548/pose-selection.json)

<details>
<summary>展开历史候选所用的点云、固定外参与本体轨迹记录</summary>

![第一期首帧 Fast-LIO 点云的俯视图](../../../archive-backup/new-system/results/first-session/raw-samples/lidar-scan-000000.png)

这是录制保存的 `scan_000000.npz`，共 **2,447 个点**，坐标系为 `odom`。每个点有 `x, y, z` 坐标和对应的强度值。图上横纵轴是 `x, y`，颜色表示 `z`。红圈标出文件中的第一个点。[../data/original-recordings/20260813_152548/lidar/frames/scan_000000.npz](../../../data/original-recordings/20260813_152548/lidar/frames/scan_000000.npz)

| 同一雷达帧中的记录 | 样本数值 |
|---|---|
| 点云的第一个点 | `x=-6.248923, y=2.426250, z=-0.236997` 米，强度 `1` |
| `trajectory.csv` 对应的本体位置 | `x=-0.003445918, y=-0.009247048, z=1.209486016` 米 |
| 同一行的本体朝向 | 四元数 `(qx, qy, qz, qw) = (0.172641163, 0.982806962, 0.001251635, 0.065451797)` |

`trajectory.csv` 第 2 行的 `frame_file` 就是 `scan_000000.npz`，位姿记录的是 **机器人本体 `body` 在 `odom` 中的位置和朝向**。[../data/original-recordings/20260813_152548/lidar/trajectory.csv#L2](../../../data/original-recordings/20260813_152548/lidar/trajectory.csv#L2)

</details>

<details>
<summary>展开候选路线的雷达地面参考脚本</summary>

[../daaam-tools/build_lidar_ground_reference.py](../../../archive-backup/daaam-tools/build_lidar_ground_reference.py)

```python
"""Build a LiDAR reference and validate a flat-ground drift correction on held-out scans.
The user's flat-ground prior is explicit. Object heights are preserved, not clamped.
"""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('--session',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--fit-stride',type=int,default=5);p.add_argument('--map-stride',type=int,default=4);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(2411)
def fit_ground(points,body):
 delta=points-body;mask=(np.linalg.norm(delta[:,:2],axis=1)<5)&(delta[:,2]<-.55)&(delta[:,2]>-2.2);P=points[mask].astype(float)
 if len(P)<100:return None
 S=P[rng.choice(len(P),min(800,len(P)),replace=False)];idx=rng.integers(0,len(S),(128,3));v=S[idx];n=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);norm=np.linalg.norm(n,axis=1);ok=norm>1e-6;n[ok]/=norm[ok,None];n[n[:,2]<0]*=-1;ok&=n[:,2]>.94
 n=n[ok];v=v[ok]
 if not len(n):return None
 d=-np.einsum('ij,ij->i',n,v[:,0]);dist=np.abs(S@n.T+d);score=(dist<.06).sum(0);best=int(score.argmax());inliers=np.abs(P@n[best]+d[best])<.06
 if inliers.sum()<100 or inliers.mean()<.35:return None
 for _ in range(3):
  pts=P[inliers];center=pts.mean(0);_,_,vh=np.linalg.svd(pts-center,full_matrices=False);normal=vh[-1];normal*=np.sign(normal[2]);offset=-normal@center;inliers=np.abs(P@normal+offset)<.06
 height=float(normal@body+offset)
 if not .6<height<1.9 or normal[2]<.94:return None
 return dict(normal=normal,offset=float(offset),body_height_m=height,inliers=int(inliers.sum()),fraction=float(inliers.mean()),residual_p95_m=float(np.percentile(np.abs(P[inliers]@normal+offset),95)))
def voxel(points,size=.12):
 g=np.floor(points/size).astype(np.int64);g-=g.min(0);span=g.max(0)+1;key=(g[:,0]*span[1]+g[:,1])*span[2]+g[:,2];unique,inv=np.unique(key,return_inverse=True);counts=np.bincount(inv)
 return np.column_stack([np.bincount(inv,weights=points[:,k])/counts for k in range(3)]).astype(np.float32)
rows=list(csv.DictReader((args.session/'lidar/trajectory.csv').open()));t=np.array([float(r['pose_host_time_s']) for r in rows]);b=np.array([[float(r[k]) for k in ['x','y','z']] for r in rows]);fits=[]
for i in range(0,len(rows),args.fit_stride):
 P=np.load(args.session/'lidar/frames'/rows[i]['frame_file'])['points'];f=fit_ground(P,b[i])
 if f:fits.append(dict(index=i,time=t[i],**f))
 if i%500==0:print('Ground fit',i,'/',len(rows),'accepted',len(fits),flush=True)
if len(fits)<len(rows)/args.fit_stride*.5:raise RuntimeError('Insufficient ground support; do not flatten this sequence')
ft=np.array([f['time'] for f in fits]);normal=np.array([f['normal'] for f in fits]);height=np.array([f['body_height_m'] for f in fits]);offset=np.array([f['offset'] for f in fits])
# Smooth only measured local ground orientation and height; retain actual camera/body motion.
for k in range(3):normal[:,k]=gaussian_filter1d(normal[:,k],2)
normal/=np.linalg.norm(normal,axis=1,keepdims=True)
floor_under_body=np.array([-f['offset']/f['normal'][2]-(f['normal'][0]*b[f['index'],0]+f['normal'][1]*b[f['index'],1])/f['normal'][2] for f in fits]);floor_under_body=gaussian_filter1d(floor_under_body,2)
full_normal=np.column_stack([np.interp(t,ft,normal[:,k]) for k in range(3)]);full_normal/=np.linalg.norm(full_normal,axis=1,keepdims=True);full_floor=np.interp(t,ft,floor_under_body)
axis=np.cross(full_normal,np.array([0.,0.,1.]));angle=np.arctan2(np.linalg.norm(axis,axis=1),full_normal[:,2]);axis/=np.maximum(np.linalg.norm(axis,axis=1,keepdims=True),1e-12);level=Rotation.from_rotvec(axis*angle[:,None]).as_matrix();C=np.repeat(np.eye(4)[None],len(rows),axis=0);C[:,:3,:3]=level;target=b.copy();target[:,2]=(b[:,2]-full_floor)*full_normal[:,2];C[:,:3,3]=target-np.einsum('nij,nj->ni',level,b)
validation=[];cloud=[]
for i in range(0,len(rows),args.map_stride):
 P=np.load(args.session/'lidar/frames'/rows[i]['frame_file'])['points'].astype(float);delta=P-b[i];mask=(np.linalg.norm(delta,axis=1)<18)&(np.linalg.norm(delta,axis=1)>.6);P=P[mask];corrected=P@C[i,:3,:3].T+C[i,:3,3];cloud.append(corrected.astype(np.float32))
 if i%args.fit_stride!=0 and i%40==4:
  f=fit_ground(P,b[i])
  if f:
   foot=np.array([b[i,0],b[i,1],-(f['normal'][0]*b[i,0]+f['normal'][1]*b[i,1]+f['offset'])/f['normal'][2]])
   new=foot@C[i,:3,:3].T+C[i,:3,3];validation.append(dict(index=i,ground_z_before_m=float(foot[2]),ground_z_after_m=float(new[2])))
 if i%800==0:print('Map',i,'/',len(rows),flush=True)
P=voxel(np.concatenate(cloud));np.savez_compressed(args.output/'ground-reference.npz',timestamps=t,body_positions=b,ground_corrections=C,ground_normals=full_normal,ground_z_under_body=full_floor,cloud=P)
report=dict(session=args.session.name,source_frame='odom; stored clouds already in world coordinates, not raw sensor points',assumption='Walking surface is approximately planar as stated by user; local measured planes remove drift. Curbs/stairs would require separate treatment.',trajectory_frames=len(rows),ground_fit_samples=len(fits),ground_attempted_samples=len(range(0,len(rows),args.fit_stride)),ground_reference_z_span_m=float(np.ptp(full_floor)),corrected_body_z_span_m=float(np.ptp(target[:,2])),reference_map_points=len(P),heldout_samples=len(validation),heldout_ground_z_before_span_m=float(np.ptp([v['ground_z_before_m'] for v in validation])),heldout_ground_abs_z_after_p95_m=float(np.percentile(np.abs([v['ground_z_after_m'] for v in validation]),95)),heldout_ground_abs_z_after_median_m=float(np.median(np.abs([v['ground_z_after_m'] for v in validation]))),heldout=validation,limitations=['Floor correction is a measured ground prior, not independent pose ground truth','Horizontal odometry drift remains before multi-session registration'])
(args.output/'ground-report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='heldout'},indent=2),flush=True)
```

</details>

<details>
<summary>展开候选路线的相机外参与时间匹配脚本</summary>

[../daaam-tools/prepare_new_private_dataset.py](../../../archive-backup/daaam-tools/prepare_new_private_dataset.py)

```python
"""Estimate/check a new date's camera/body calibration and prepare its independent map input.
No source overwrite, forced closure or automatic cross-date identity/registration.
"""
from pathlib import Path
import argparse,json,csv,shutil
import numpy as np,cv2,pyrealsense2 as rs
from scipy.spatial.transform import Rotation,Slerp
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
from rgbd_vo import estimate
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--rgbd',type=Path,required=True);p.add_argument('--ground',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);a=p.parse_args();a.audit.mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(4);cv2.setRNGSeed(17)
rows=list(csv.DictReader((a.source/'lidar/trajectory.csv').open()));assert all(r['pose_valid'].lower()=='true' for r in rows)
bt=np.array([float(r['pose_host_time_s']) for r in rows]);xyz=np.array([[float(r[k]) for k in ['x','y','z']] for r in rows]);q=np.array([[float(r[k]) for k in ['qx','qy','qz','qw']] for r in rows]);keep=np.r_[True,np.diff(bt)>1e-6];inter=Slerp(bt[keep],Rotation.from_quat(q[keep]))
def body(t):
 t=np.atleast_1d(t);T=np.repeat(np.eye(4)[None],len(t),axis=0);T[:,:3,:3]=inter(t).as_matrix()
 for k in range(3):T[:,k,3]=np.interp(t,bt[keep],xyz[keep,k])
 return T
meta=json.loads((a.rgbd/'camera_info.json').read_text());K=np.array(meta['intrinsics']);ts=np.array(json.loads((a.rgbd/'timestamps.json').read_text()));intr=rs.intrinsics();intr.width=meta['width'];intr.height=meta['height'];intr.fx=K[0,0];intr.fy=K[1,1];intr.ppx=K[0,2];intr.ppy=K[1,2];intr.model=rs.distortion.none;intr.coeffs=[0.]*5
valid=np.flatnonzero((ts>bt[0]+.6)&(ts<bt[-1]-.6));assert len(valid)>100
old=json.loads(Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/calibration/handeye-report.json').read_text());seed=np.array(old['T_body_camera']);seed_lag=float(old['time_offset_s']);motions=[]
for n,i in enumerate(np.unique(np.linspace(valid[0],valid[-1]-7,100,dtype=int))):
 j=i+5
 try:
  im=cv2.imread(str(a.rgbd/'rgb'/f'{i:06d}.png'),0);other=cv2.imread(str(a.rgbd/'rgb'/f'{j:06d}.png'),0);d=np.load(a.rgbd/'depth'/f'{i:06d}.npy');delta,stats=estimate(im,other,d,intr,float(ts[j]-ts[i]));motions.append({'i':int(i),'j':int(j),'B':np.linalg.inv(delta).tolist(),'holdout':n%4==3,**stats})
 except RuntimeError:pass
print('Accepted independent local RGB-D motions:',len(motions),flush=True);(a.audit/'motions.json').write_text(json.dumps(motions,indent=2));scan=[];motion_candidate=None
if len(motions)>=25:
 B=np.array([m['B'] for m in motions]);t0=ts[[m['i'] for m in motions]];t1=ts[[m['j'] for m in motions]];train=np.array([not m['holdout'] for m in motions]);bv=Rotation.from_matrix(B[:,:3,:3]).as_rotvec()
 for lag in np.arange(-.4,.401,.02):
  A=np.linalg.inv(body(t0+lag))@body(t1+lag);av=Rotation.from_matrix(A[:,:3,:3]).as_rotvec();good=train&(np.linalg.norm(av,axis=1)>.01)&(np.linalg.norm(bv,axis=1)>.01)
  if good.sum()<8:continue
  rot,_=Rotation.align_vectors(av[good],bv[good]);err=np.linalg.norm(av-rot.apply(bv),axis=1);scan.append({'lag_s':float(lag),'score':float(np.mean(np.minimum(err[good],.08)**2)),'R':rot.as_matrix().tolist()})
 if scan:
  best=min(scan,key=lambda x:x['score']);lag=best['lag_s'];rot=np.array(best['R']);A=np.linalg.inv(body(t0+lag))@body(t1+lag);M=A[:,:3,:3]-np.eye(3);rhs=B[:,:3,3]@rot.T-A[:,:3,3];fit=least_squares(lambda x:(np.einsum('nij,j->ni',M[train],x)-rhs[train]).ravel(),seed[:3,3],loss='soft_l1',f_scale=.03);E=np.eye(4);E[:3,:3]=rot;E[:3,3]=fit.x;condition=float(np.linalg.cond(M[train].reshape(-1,3)))
  L=A@E;RR=E@B;re=np.degrees(Rotation.from_matrix(L[:,:3,:3]@RR[:,:3,:3].transpose(0,2,1)).magnitude());te=np.linalg.norm(L[:,:3,3]-RR[:,:3,3],axis=1);motion_candidate={'T_body_camera':E.tolist(),'time_offset_s':lag,'translation_condition_number':condition,'holdout_rotation_median_deg':float(np.median(re[~train])),'holdout_translation_median_m':float(np.median(te[~train])),'eligible':bool(abs(lag)<.39 and np.linalg.norm(fit.x)<.5 and condition<1000 and np.median(re[~train])<4 and np.median(te[~train])<.15)}
# Raw LiDAR world coordinates; do not transform stored clouds as sensor coordinates.
frames=[]
for n,i in enumerate(np.unique(np.linspace(valid[0],valid[-1],42,dtype=int))):
 now=ts[i];near=int(np.argmin(np.abs(bt-now)));cloud=np.concatenate([np.load(a.source/'lidar/frames'/rows[k]['frame_file'])['points'] for k in range(max(0,near-2),min(len(rows),near+3))]);cloud=cloud[np.isfinite(cloud).all(1)];cloud=cloud[::max(1,len(cloud)//60000)];d=np.load(a.rgbd/'depth'/f'{i:06d}.npy');v,u=np.mgrid[0:d.shape[0]:16,0:d.shape[1]:16];z=d[::16,::16];good=np.isfinite(z)&(z>.5)&(z<7);P=np.column_stack(((u[good]-K[0,2])*z[good]/K[0,0],(v[good]-K[1,2])*z[good]/K[1,1],z[good]));assert len(P)>100
 frames.append({'frame':int(i),'time':float(now),'P':P,'cloud':cloud,'tree':cKDTree(cloud),'holdout':n%3==0})
def residuals(E,lag,fs,raw=False):
 out=[]
 for f in fs:
  T=body(f['time']+lag)[0]@E;W=f['P']@T[:3,:3].T+T[:3,3];d,idx=f['tree'].query(W,workers=1)
  if raw:out.append({'frame':f['frame'],'holdout':f['holdout'],'median_nn_m':float(np.median(d)),'p90_nn_m':float(np.percentile(d,90)),'within_20cm':float(np.mean(d<.2))})
  else:out.extend(((W-f['cloud'][idx])*np.minimum(1,.3/np.maximum(d,1e-9))[:,None]).ravel())
 return out
candidates=[('previous_estimate_checked_on_new_date',seed,seed_lag)]
if motion_candidate and motion_candidate['eligible']:candidates.append(('new_date_motion_estimate',np.array(motion_candidate['T_body_camera']),motion_candidate['time_offset_s']))
train=[f for f in frames if not f['holdout']];scores=[]
for label,E,lag in candidates:
 metrics=residuals(E,lag,train,True);scores.append((float(np.median([x['median_nn_m'] for x in metrics])),label,E,lag))
_,label,startE,startlag=min(scores,key=lambda x:x[0]);bounds=np.array([.12]*3+[.15]*3+[.18])
def transform(z):
 D=np.eye(4);D[:3,:3]=Rotation.from_rotvec(z[:3]).as_matrix();D[:3,3]=z[3:6];return startE@D,startlag+z[6]
def loss(z):
 E,lag=transform(z);return np.r_[residuals(E,lag,train),z*.1]
fit=least_squares(loss,np.zeros(7),bounds=(-bounds,bounds),loss='soft_l1',f_scale=.06,max_nfev=30);newE,newlag=transform(fit.x)
before=residuals(startE,startlag,frames,True);after=residuals(newE,newlag,frames,True)
def hm(m):return float(np.median([x['median_nn_m'] for x in m if x['holdout']]))
adopt=hm(after)<=hm(before)*1.03 and np.linalg.norm(newE[:3,3])<.6
E,lag=(newE,newlag) if adopt else (startE,startlag);used=after if adopt else before;passed=hm(used)<.30 and float(np.median([x['p90_nn_m'] for x in used if x['holdout']]))<.8
report={'session':a.source.name,'source':'New-date local RGB-D/body motion fit plus bounded raw depth/LiDAR consistency refinement with held-out frames','initial_estimate_source':str(Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/calibration/handeye-report.json')),'motion_candidate':motion_candidate,'lag_scan':scan,'geometry_start':label,'T_body_camera':E.tolist(),'time_offset_s':float(lag),'geometry_refinement_adopted':bool(adopt),'geometry_holdout_before_median_m':hm(before),'geometry_holdout_after_median_m':hm(after),'geometry_before':before,'geometry_after':after,'sensor_consistency_gate_passed':bool(passed),'independent_survey_accuracy_verified':False,'limits':['LiDAR and camera-transformed geometry share saved odometry; NN consistency is not surveyed accuracy','No cross-date rigid registration or identity inference performed','Old installation estimate only an initialization; explicitly checked on this new date']}
(a.audit/'calibration-report.json').write_text(json.dumps(report,indent=2));assert passed,'New-date sensor consistency failed; inspect calibration-report.json instead of blindly building'
# Local ground prior validated by ground-reference script; independent map frame, no date overlay.
g=np.load(a.ground/'ground-reference.npz');C=g['ground_corrections'];gt=g['timestamps'];good=np.r_[True,np.diff(gt)>1e-6];ids=np.flatnonzero((ts+lag>=max(bt[0],gt[0]))&(ts+lag<=min(bt[-1],gt[-1])));t=ts[ids]+lag;L=np.repeat(np.eye(4)[None],len(t),axis=0);L[:,:3,:3]=Slerp(gt[good],Rotation.from_matrix(C[good,:3,:3]))(t).as_matrix()
for k in range(3):L[:,k,3]=np.interp(t,gt[good],C[good,k,3])
poses=L@body(t)@E;assert np.isfinite(poses).all();a.output.mkdir(parents=True,exist_ok=False)
for part in ['rgb','depth','pose']:(a.output/part).mkdir()
for j,i in enumerate(ids):
 for part,ext in [('rgb','png'),('depth','npy')]:(a.output/part/f'{j:06d}.{ext}').symlink_to((a.rgbd/part/f'{i:06d}.{ext}').resolve())
shutil.copy2(a.rgbd/'camera_info.json',a.output/'camera_info.json');(a.output/'timestamps.json').write_text(json.dumps(ts[ids].tolist()));np.savetxt(a.output/'pose/poses.txt',poses.reshape(-1,16));manifest={'session_id':a.source.name,'frames':len(ids),'nominal_fps':float(1/np.median(np.diff(ts[ids]))),'duration_s':float(np.ptp(ts[ids])),'source':str(a.source),'rgbd_source':str(a.rgbd),'calibration':str(a.audit/'calibration-report.json'),'time_offset_s':float(lag),'excluded_no_body_support':int(len(ts)-len(ids)),'depth_units':'metres','map_frame':'new date ground-corrected local world; not aligned to earlier dates','cross_date_registered':False,'camera_endpoint_distance_m':float(np.linalg.norm(poses[-1,:3,3]-poses[0,:3,3])),'quality':'sensor consistency checked; independent absolute geometry accuracy not verified'};(a.output/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2),flush=True)
```

</details>

<details>
<summary>展开实际运行的两套位姿比较脚本</summary>

[../daaam-tools/evaluate_batch_pose_candidates.py](../../../archive-backup/daaam-tools/evaluate_batch_pose_candidates.py)

```python
"""Rank local RGB-D trials, with explicit global-review status. Never equate this ranking with global map acceptance."""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('--rgbd',type=Path,required=True);p.add_argument('--candidate',action='append',required=True,help='name=dataset directory');p.add_argument('--output',type=Path,required=True);a=p.parse_args();D=a.rgbd;ts=np.array(json.loads((D/'timestamps.json').read_text()));K=np.array(json.loads((D/'camera_info.json').read_text())['intrinsics']);candidates={};cv2.setNumThreads(2)
for spec in a.candidate:
 name,path=spec.split('=',1);path=Path(path);ct=np.array(json.loads((path/'timestamps.json').read_text()));raw=np.loadtxt(path/'pose/poses.txt').reshape(-1,4,4);ix=np.clip(np.searchsorted(ct,ts),1,len(ct)-1);ix=np.where(abs(ct[ix]-ts)<abs(ct[ix-1]-ts),ix,ix-1);v=(abs(ct[ix]-ts)<.005)&np.isfinite(raw[ix]).all((1,2));P=np.full((len(ts),4,4),np.nan);P[v]=raw[ix[v]];candidates[name]={'P':P,'valid':v,'path':str(path)}
def cloud(i):
 d=np.load(D/'depth'/f'{i:06d}.npy');v,u=np.mgrid[0:d.shape[0]:6,0:d.shape[1]:6];z=d[::6,::6];edge=cv2.dilate(d,np.ones((3,3),np.uint8))-cv2.erode(d,np.ones((3,3),np.uint8));ok=(v<d.shape[0]*.6)&np.isfinite(z)&(z>.3)&(z<7)&(edge[::6,::6]<.15);z=z[ok];return np.column_stack(((u[ok]-K[0,2])*z/K[0,0],(v[ok]-K[1,2])*z/K[1,1],z))
common=np.logical_and.reduce([x['valid'] for x in candidates.values()]);pairs=[]
for i in np.unique(np.linspace(0,len(ts)-10,90,dtype=int)):
 j=int(np.searchsorted(ts,ts[i]+.5))
 if j>=len(ts) or not(common[i] and common[j]):continue
 points,target=cloud(i),cloud(j)
 if min(len(points),len(target))<100:continue
 pairs.append((int(i),j,points,cKDTree(target)))
results={}
for name,c in candidates.items():
 P,v=c['P'],c['valid'];adj=v[:-1]&v[1:];delta=np.diff(P[:,:3,3],axis=0)[adj];dt=np.diff(ts)[adj];speed=np.linalg.norm(delta,axis=1)/dt;rot=Rotation.from_matrix(P[:-1,:3,:3][adj]).inv()*Rotation.from_matrix(P[1:,:3,:3][adj]);ang=np.degrees(rot.magnitude())/dt;per=[]
 for i,j,points,tree in pairs:
  T=np.linalg.inv(P[j])@P[i];ds,_=tree.query(points@T[:3,:3].T+T[:3,3],workers=2);per.append({'i':i,'j':j,'median_m':float(np.median(ds)),'p90_m':float(np.percentile(ds,90))})
 median=float(np.median([x['median_m'] for x in per])) if per else None;eligible=bool(v.mean()>=.95 and len(per)>=20 and median is not None and median<.5 and np.percentile(speed,99)<5 and speed.max()<5 and np.percentile(ang,99)<180)
 results[name]={'dataset':c['path'],'coverage':float(v.mean()),'valid_frames':int(v.sum()),'temporal_samples':len(per),'upper_scene_median_nn_m':median,'speed_p99_mps':float(np.percentile(speed,99)),'speed_max_mps':float(speed.max()),'full_trajectory_max_speed_gate_passed':bool(speed.max()<5),'angular_speed_p99_dps':float(np.percentile(ang,99)),'eligible_for_mapping_trial':eligible,'per_pair':per}
eligible=[(r['upper_scene_median_nn_m'],name) for name,r in results.items() if r['eligible_for_mapping_trial']];selected=min(eligible)[1] if eligible else None
# Near ties do not establish superiority; prefer the no-ground route when available.
if selected and 'droid' in results and results['droid']['eligible_for_mapping_trial'] and results['droid']['upper_scene_median_nn_m']<=min(eligible)[0]*1.05+.005:selected='droid'
for name,c in candidates.items():
 valid_poses=c['P'][c['valid']]; distance=float(np.linalg.norm(valid_poses[-1,:3,3]-valid_poses[0,:3,3])); path_length=float(np.linalg.norm(np.diff(valid_poses[:,:3,3],axis=0),axis=1).sum())
 results[name]['endpoint_distance_m']=distance
 results[name]['path_length_m']=path_length
 results[name]['global_review_required']=True
 results[name]['return_distance_warning']=bool(distance>max(5.,path_length*.01))
 results[name]['global_quality_accepted']=False
report={'selection_scope':'Local consistency trial ranking only; requires independent fixed-background revisits before global acceptance','methods':results,'selected_candidate':selected,'selection':'Non-ground temporal depth consistency + pose coverage and motion sanity; no endpoint, floor-flatness or surveyed accuracy ranking','shared_pairs':len(pairs),'limits':['Heuristic internal quality screen, not proof globally optimal','Dense nearest-neighbor consistency does not verify object identities or whole-route drift','Only eligible candidates available for this date compared; rejected raw odometry is not passed into mapping']};a.output.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='methods'},indent=2))
```

</details>

### 2.5 组装与核对图像序列

历史批处理创建 `droid-dataset/`，把 `rgbd/` 中的彩色、深度、`camera_info.json`、`timestamps.json` 和选中的 `droid-world/pose/poses.txt` 链接到一起。DAAAM 从这里读取同一帧的图像、标定、时间和位姿。[../daaam-tools/run_all_private_sessions.py#L68](../../../archive-backup/daaam-tools/run_all_private_sessions.py#L68) · [preprocessing/dataset.py](../../../archive-backup/new-system/preprocessing/dataset.py) · [../data/processed-recordings/20260813_152548/mapping-1/command.json](../../../data/processed-recordings/20260813_152548/mapping-1/command.json)

历史导出覆盖率核对从采集 CSV 数出 29,834 行彩色记录，按三取一估算得到 9,945 组，实际导出 9,940 组。入口还检查时间递增、图像尺寸、内参、相机矩阵和掩码是否一一对应。整理版组装要求提供位姿对应的时间表逐项校验。 [../data/processed-recordings/20260813_152548/rgbd-coverage-check.json](../../../data/processed-recordings/20260813_152548/rgbd-coverage-check.json) · [run_first_session.py#L47](../../../archive-backup/new-system/run_first_session.py#L47)

<details>
<summary>展开历史批处理中实际使用的覆盖率核对与组装函数</summary>

[../daaam-tools/run_all_private_sessions.py#L68](../../../archive-backup/daaam-tools/run_all_private_sessions.py#L68)

```python
def atomic(path,d):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False));tmp.replace(path)

def export_check(source,rgbd,report_output):
 report=json.loads((rgbd/'export-report.json').read_text());ts=json.loads((rgbd/'timestamps.json').read_text());assert report['frames']==len(ts)>100 and report['stride']==3 and report['image_scale']==.5 and report['depth_units']=='metres';assert np.all(np.diff(ts)>0);coverage={}
 csvfile=source/'realsense.timestamps.csv'
 if csvfile.exists():
  with csvfile.open() as f:color=[r for r in csv.DictReader(f) if r.get('stream_name')=='Color']
  if color:
   expected=math.ceil(len(color)/3);coverage={'recorded_color_rows':len(color),'expected_stride3_frames':expected,'export_fraction':len(ts)/expected};assert len(ts)>=expected*.97,'RGB-D export incomplete relative to recorded Color timestamps'
 for i in np.linspace(0,len(ts)-1,45,dtype=int):
  z=np.load(rgbd/'depth'/f'{i:06d}.npy');assert np.isfinite(z).mean()>.99;assert (rgbd/'rgb'/f'{i:06d}.png').is_file()
 atomic(report_output,{'passed':True,**coverage,'note':'Completeness/format checks, not calibration accuracy'})

def view_dataset(dst,rgbd,poses,session,selection=None):
 dst.mkdir(parents=True,exist_ok=True);(dst/'pose').mkdir(exist_ok=True)
 for n in ['rgb','depth','camera_info.json','timestamps.json']:
  if not (dst/n).exists():(dst/n).symlink_to((rgbd/n).resolve(),target_is_directory=n in ['rgb','depth'])
 target=dst/'pose/poses.txt'
 if not target.exists():target.symlink_to(poses.resolve())
 ts=json.loads((dst/'timestamps.json').read_text());manifest={'session_id':session,'frames':len(ts),'nominal_fps':float(1/np.median(np.diff(ts))),'source_rgbd':str(rgbd),'selected_pose_method':selection,'independent_accuracy_verified':False};atomic(dst/'manifest.json',manifest)
```

</details>

<details>
<summary>展开当前的输入组装和校验脚本 dataset.py</summary>

[preprocessing/dataset.py](../../../archive-backup/new-system/preprocessing/dataset.py)

```python
"""Assemble/check per-session inputs; no invented poses, time samples or motion masks."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read_geometry(rgbd, pose_file):
    times = np.asarray(json.loads((rgbd/'timestamps.json').read_text()), dtype=float)
    camera = json.loads((rgbd/'camera_info.json').read_text())
    poses = np.loadtxt(pose_file).reshape(-1, 4, 4)
    if times.ndim != 1 or not len(times) or len(times) != len(poses):
        raise ValueError('Pose/time counts differ or dataset is empty')
    if not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
        raise ValueError('Timestamps must be finite and strictly increasing')
    rotations = poses[:, :3, :3]
    if (not np.isfinite(poses).all()
            or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6, rtol=0)
            or not np.allclose(rotations.transpose(0, 2, 1)@rotations, np.eye(3), atol=1e-4, rtol=0)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-4, rtol=0)):
        raise ValueError('Poses must be finite camera-to-world SE(3) matrices')
    k = np.asarray(camera['intrinsics'], dtype=float)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError('Invalid camera intrinsics')
    if camera.get('distortion_model') not in ('none', 'distortion.none') or any(camera.get('distortion', [])):
        raise ValueError('This prepared-input interface requires rectified pinhole images')
    return times, camera, poses


def check(rgbd, pose_file=None):
    times, camera, poses = read_geometry(rgbd, pose_file or rgbd/'pose/poses.txt')
    width, height = int(camera['width']), int(camera['height'])
    if width <= 0 or height <= 0:
        raise ValueError('Invalid image dimensions')
    for i in range(len(times)):
        for part, suffix in [('rgb', 'png'), ('depth', 'npy')]:
            path = rgbd/part/f'{i:06d}.{suffix}'
            if not path.is_file():
                raise FileNotFoundError(path)
    samples = sorted({0, len(times)//2, len(times)-1})
    for i in samples:
        with Image.open(rgbd/'rgb'/f'{i:06d}.png') as im:
            size = im.size
        depth = np.load(rgbd/'depth'/f'{i:06d}.npy', allow_pickle=False)
        if (size != (width, height) or depth.shape != (height, width)
                or depth.dtype.kind != 'f' or not np.isfinite(depth).all() or (depth < 0).any()):
            raise ValueError(f'Invalid prepared RGB-D sample at frame {i}')
    return {'frames': len(times), 'width': width, 'height': height,
            'span_s': float(times[-1]-times[0]),
            'nominal_fps': float((len(times)-1)/(times[-1]-times[0])) if len(times) > 1 else None,
            'all_rgb_depth_paths_checked': True, 'finite_se3_and_times_checked': True,
            'image_depth_content_sample_frames': samples,
            'depth_unit_note': 'Metres required by contract; numerical values alone cannot prove physical units.',
            'motion_masks_required': False, 'independent_accuracy_verified': False}


def assemble(rgbd, pose_file, pose_timestamps, output, method):
    if output.exists():
        raise FileExistsError(output)
    summary = check(rgbd, pose_file)
    times = np.asarray(json.loads((rgbd/'timestamps.json').read_text()), dtype=float)
    pt = np.asarray(json.loads(pose_timestamps.read_text()), dtype=float)
    if pt.shape != times.shape or not np.isfinite(pt).all() or not np.allclose(pt, times, atol=1e-6, rtol=0):
        raise ValueError('Pose timestamps must match every RGB-D frame; refusing count-only matching')
    output.mkdir(parents=True)
    for name in ('rgb', 'depth', 'camera_info.json', 'timestamps.json'):
        (output/name).symlink_to((rgbd/name).resolve(), target_is_directory=(rgbd/name).is_dir())
    (output/'pose').mkdir()
    (output/'pose/poses.txt').symlink_to(pose_file.resolve())
    for name in ('frame-index.json', 'source-calibration.json', 'export-report.json'):
        if (rgbd/name).is_file():
            (output/name).symlink_to((rgbd/name).resolve())
    manifest = {**summary, 'session_id': rgbd.parent.name, 'source_rgbd': str(rgbd.resolve()),
                'source_poses': str(pose_file.resolve()), 'pose_timestamps': str(pose_timestamps.resolve()),
                'selected_pose_method': method, 'pose_timestamp_alignment_checked': True,
                'custom_motion_gate': False,
                'mapping_runner_note': 'For first-session mapping, generate motion masks for this dataset and pass both paths to the mapping runner.'}
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    c = sub.add_parser('check')
    c.add_argument('--dataset', type=Path, required=True)
    c.add_argument('--output', type=Path, help='Optional new JSON report path')
    a = sub.add_parser('assemble')
    a.add_argument('--rgbd', type=Path, required=True)
    a.add_argument('--poses', type=Path, required=True, help='Camera-to-world poses.txt')
    a.add_argument('--pose-timestamps', type=Path, required=True, help='One real timestamp per pose')
    a.add_argument('--pose-method', required=True, help='Provenance, e.g. droid or calibrated-external')
    a.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'assemble':
        report = assemble(args.rgbd, args.poses, args.pose_timestamps, args.output, args.pose_method)
    else:
        report = check(args.dataset)
        if args.output:
            with args.output.open('x') as handle:
                handle.write(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
```

</details>

<details>
<summary>展开建图入口的完整输入预检函数</summary>

[run_first_session.py#L47](../../../archive-backup/new-system/run_first_session.py#L47)

```python
def check_inputs(dataset, limit, *, motion_evidence_dir=SESSION/'mapping-1/motion-evidence'):
    """Check full pose/time coverage and selected RGB-D paths; never invent poses."""
    import numpy as np
    from PIL import Image
    manifest = json.loads((dataset/'manifest.json').read_text())
    timestamps = np.array(json.loads((dataset/'timestamps.json').read_text()))
    poses = np.loadtxt(dataset/'pose/poses.txt').reshape(-1, 4, 4)
    camera = json.loads((dataset/'camera_info.json').read_text())
    total = int(manifest['frames'])
    count = total if limit is None else min(limit, total)
    if count <= 0 or len(timestamps) != total or len(poses) != total:
        raise ValueError('Frame, pose or timestamp count mismatch')
    if not np.isfinite(timestamps).all() or not np.all(np.diff(timestamps) > 0) or not np.isfinite(poses).all():
        raise ValueError('Invalid poses or nonincreasing timestamps')
    if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError('Invalid homogeneous pose matrix')
    rotation = poses[:, :3, :3]
    if not np.allclose(np.transpose(rotation, (0, 2, 1))@rotation, np.eye(3), atol=1e-4) or not np.allclose(np.linalg.det(rotation), 1, atol=1e-4):
        raise ValueError('Invalid camera rotation')
    k = np.array(camera['intrinsics'])
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError('Invalid camera intrinsics')
    for i in range(count):
        for part, suffix in [('rgb', 'png'), ('depth', 'npy')]:
            path = dataset/part/f'{i:06d}.{suffix}'
            if not path.is_file():
                raise FileNotFoundError(path)
        motion = motion_evidence_dir/f'{int(float(timestamps[i])*1e9)}.bin'
        if not motion.is_file() or motion.stat().st_size != camera['width']*camera['height']:
            raise ValueError(f'Missing or invalid saved motion gate: {motion}')
    for i in sorted({0, count//2, count-1}):
        image = Image.open(dataset/'rgb'/f'{i:06d}.png')
        depth = np.load(dataset/'depth'/f'{i:06d}.npy')
        if image.size != (camera['width'], camera['height']) or depth.shape != image.size[::-1] or not np.isfinite(depth).all():
            raise ValueError(f'RGB-D shape/content mismatch at {i}')
    return {'session': manifest.get('session_id', SESSION.name), 'dataset': str(dataset),
            'motion_evidence_dir': str(motion_evidence_dir), 'available_frames': total,
            'selected_frames': count, 'width': camera['width'], 'height': camera['height'],
            'span_s': float(timestamps[count-1]-timestamps[0]), 'nominal_fps': manifest['nominal_fps'],
            'pose_method': manifest['selected_pose_method'], 'pose_sha256': digest(dataset/'pose/poses.txt'),
            'all_selected_rgb_depth_paths_present': True, 'finite_se3_poses_and_monotonic_times': True,
            'saved_motion_masks_checked': count, 'independent_map_accuracy_verified': False,
            'scope': 'Prepared RGB-D, camera poses and motion masks. Raw-bag export and pose estimation are separate stages.'}
```

</details>

<details>
<summary>展开历史建图入口的预检代码段</summary>

[../daaam-tools/run_selected_private_session.py#L37](../../../archive-backup/daaam-tools/run_selected_private_session.py#L37)

```python
status('input_preflight')
manifest=json.loads((DATA/'manifest.json').read_text());ts=np.array(json.loads((DATA/'timestamps.json').read_text()));poses=np.loadtxt(DATA/'pose/poses.txt').reshape(-1,4,4);N=manifest['frames'];assert len(ts)==len(poses)==N and N>100;assert np.isfinite(poses).all() and np.isfinite(ts).all() and np.all(np.diff(ts)>0)
K=np.array(json.loads((DATA/'camera_info.json').read_text())['intrinsics']);resolution=json.loads((DATA/'camera_info.json').read_text());assert K[0,0]>0 and K[1,1]>0
missing=[(i,part) for i in range(N) for part,ext in [('rgb','png'),('depth','npy')] if not (DATA/part/f'{i:06d}.{ext}').is_file()];assert not missing
checks=[]
for i in np.linspace(0,N-1,45,dtype=int):
 depth=np.load(DATA/'depth'/f'{i:06d}.npy');image=Image.open(DATA/'rgb'/f'{i:06d}.png');assert image.size==(resolution['width'],resolution['height']) and depth.shape==image.size[::-1]
 checks.append({'frame':int(i),'usable_depth_fraction':float((np.isfinite(depth)&(depth>.25)&(depth<8)).mean()),'zero_depth_fraction':float((depth==0).mean())})
rot=poses[:,:3,:3];orth=float(np.max(np.abs(np.einsum('nji,njk->nik',rot,rot)-np.eye(3))));assert orth<1e-4
row=next(r for r in csv.DictReader((R/'multi-session-20261031/session-audit.csv').open()) if r['session']==SID)
if POSE_METHOD=='saved_trajectory':assert float(row['max_speed_mps'])<5 and float(row['z_range_m'])<3
elif POSE_METHOD=='batch_selected':
 max_camera_speed=float(np.max(np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=1)/np.diff(ts)))
 assert max_camera_speed<5, f'Full-trajectory camera speed spike {max_camera_speed:.3f} m/s; cached selection is not sufficient'
 selection=json.loads(Path(manifest['pose_selection_report']).read_text());selected=selection['selected_candidate'];assert selected and selection['methods'][selected]['eligible_for_mapping_trial'];assert manifest['pose_selection_passed'] is True
else:raise ValueError('Unsupported pose provenance: '+POSE_METHOD)
audit={'session_id':SID,'scope':'Complete selected private recording in an isolated output','frames':N,'recording_span_s':float(np.ptp(ts)),'all_rgb_depth_files_present':True,'monotonic_timestamps':True,'finite_camera_poses':True,'rotation_orthogonality_max_error':orth,'camera_endpoint_distance_m':float(np.linalg.norm(poses[-1,:3,3]-poses[0,:3,3])),'raw_body_trajectory_audit':row,'sampled_depth_frames':checks,'usable_depth_fraction_median':float(np.median([r['usable_depth_fraction'] for r in checks])),'pose_sha256':hashlib.sha256((DATA/'pose/poses.txt').read_bytes()).hexdigest(),'source_manifest_sha256':hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest(),'independent_geometry_accuracy_verified':False,'notes':['No severe trajectory divergence flagged, not a guarantee of map accuracy','Camera poses from dataset manifest; no forced loop closure in this mapping stage','Source transfer/preparation is audited by the enclosing new-session job']}
(ROOT/'input-preflight.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
assert audit['usable_depth_fraction_median']>.3
```

</details>

### 2.6 生成第一期使用的运动掩码

第一期历史配置对每个时间戳生成一张掩码。脚本找相隔约 0.3 秒的参考帧，用双向光流匹配像素，结合两帧深度和 DROID 位姿扣除相机运动，再用三维残差与图像残差筛出候选像素。掩码用 `uint8` 存储，按秒值转成的纳秒整数命名。Khronos 读取掩码并继续按自身条件判断动态区域。 [../daaam-tools/run_selected_private_session.py#L56](../../../archive-backup/daaam-tools/run_selected_private_session.py#L56) · [../data/processed-recordings/20260813_152548/mapping-1/dynamic-configuration.json](../../../data/processed-recordings/20260813_152548/mapping-1/dynamic-configuration.json) · [../data/processed-recordings/20260813_152548/mapping-1/motion-evidence/report.json](../../../data/processed-recordings/20260813_152548/mapping-1/motion-evidence/report.json)

<details>
<summary>展开历史入口生成掩码及配置 Hydra 的代码段</summary>

[../daaam-tools/run_selected_private_session.py#L56](../../../archive-backup/daaam-tools/run_selected_private_session.py#L56)

```python
if MOTION_GATE_OVERRIDE:
 status('motion_evidence',frames=N)
 proc=run([sys.executable,str(TOOLS/'prepare_rgbd_motion_evidence.py'),'--dataset',str(DATA),'--output',str(ROOT/'motion-evidence')],'motion-evidence.log')
 try:code=proc.wait(timeout=max(600,N*2))
 except subprocess.TimeoutExpired:
  proc.kill();proc.wait();raise RuntimeError('RGB-D motion evidence preparation timed out')
 if code:raise RuntimeError('RGB-D motion evidence preparation failed')
 hydra_settings['active_window']['motion_detector']['verification_mask_dir']=str((ROOT/'motion-evidence').resolve())
 HYDRA_CONFIG=ROOT/'hydra-motion-verified.yaml';HYDRA_CONFIG.write_text(yaml.safe_dump(hydra_settings,sort_keys=False))
```

</details>

<details>
<summary>展开完整运动掩码生成代码，与第一期实际执行的脚本相同</summary>

[preprocessing/motion_evidence.py](../../../archive-backup/new-system/preprocessing/motion_evidence.py)

```python
"""Camera-compensated RGB-D motion evidence, independent of flat-ground assumptions.

Conservative gate for native ever-free-space seeds, not semantic object detection.
Raw frames are untouched. File names use the exact same float-seconds-to-ns
conversion as the Hydra integration.
"""
import argparse, json, time
from pathlib import Path
import cv2
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--max-frames',type=int,default=1000000);p.add_argument('--lag',type=float,default=.3)
p.add_argument('--force-static-control',action='store_true');a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(4)
ts=np.array(json.loads((a.dataset/'timestamps.json').read_text()));N=min(len(ts),a.max_frames)
T=np.loadtxt(a.dataset/'pose/poses.txt').reshape(-1,4,4);K=np.array(json.loads((a.dataset/'camera_info.json').read_text())['intrinsics'])
samples=[];cache={};started=time.monotonic()
def load(i):
    if i not in cache:
        gray=cv2.imread(str(a.dataset/'rgb'/f'{i:06d}.png'),cv2.IMREAD_GRAYSCALE)
        z=np.load(a.dataset/'depth'/f'{i:06d}.npy').astype(np.float32)
        cache[i]=(gray,z)
    return cache[i]
gray,z=load(0);h,w=z.shape;yy,xx=np.mgrid[:h,:w].astype(np.float32)
rays=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],axis=-1)
flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
flow.setUseSpatialPropagation(True)
kernel=np.ones((3,3),np.uint8)
for i in range(N):
    gray,z=load(i);mask=np.zeros((h,w),np.uint8)
    j=int(np.searchsorted(ts,ts[i]-a.lag,side='right')-1)
    row={'frame':i,'timestamp_ns':int(float(ts[i])*1e9),'reference_frame':j,'moving_pixels':0}
    if j>=0 and .18<=ts[i]-ts[j]<=.8:
        pg,pz=load(j)
        if a.force_static_control:pg,pz=gray,z
        back=flow.calc(gray,pg,None);forward=flow.calc(pg,gray,None)
        rx=xx+back[:,:,0];ry=yy+back[:,:,1]
        refz=cv2.remap(pz,rx,ry,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
        refgray=cv2.remap(pg,rx,ry,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        roundtrip=back+cv2.remap(forward,rx,ry,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        valid=(z>.3)&(z<8)&(refz>.3)&(refz<8)&(rx>=2)&(rx<w-2)&(ry>=2)&(ry<h-2)
        valid &= np.linalg.norm(roundtrip,axis=-1)<.8
        valid &= np.abs(gray.astype(float)-refgray)<25
        # A mismatch across a foreground/depth boundary is not evidence of motion.
        spread=cv2.dilate(z,kernel)-cv2.erode(z,kernel)
        pspread=cv2.dilate(pz,kernel)-cv2.erode(pz,kernel)
        valid &= spread<np.maximum(.12,.035*z)
        valid &= cv2.remap(pspread,rx,ry,cv2.INTER_NEAREST)<np.maximum(.12,.035*refz)
        valid = cv2.erode(valid.astype(np.uint8),kernel).astype(bool)
        prev_rays=np.stack([(rx-K[0,2])/K[0,0],(ry-K[1,2])/K[1,1],np.ones_like(rx)],axis=-1)
        oldT=T[i] if a.force_static_control else T[j]
        prev_world=(prev_rays*refz[:,:,None])@oldT[:3,:3].T+oldT[:3,3]
        curr_world=(rays*z[:,:,None])@T[i,:3,:3].T+T[i,:3,3]
        delta=curr_world-prev_world
        if np.count_nonzero(valid)>1000:
            # Remove the dominant residual translation caused by small pose errors.
            offset=np.median(delta[valid],axis=0)
            error=np.linalg.norm(delta-offset,axis=-1)
            med=float(np.median(error[valid]));mad=float(np.median(np.abs(error[valid]-med)))
            threshold=max(.10,med+4*1.4826*mad)
            predicted=(prev_world+offset-T[i,:3,3])@T[i,:3,:3]
            safe_z=np.maximum(predicted[:,:,2],.01)
            ex=K[0,0]*predicted[:,:,0]/safe_z+K[0,2]-xx
            ey=K[1,1]*predicted[:,:,1]/safe_z+K[1,2]-yy
            image_error=np.hypot(ex,ey)
            imed=float(np.median(image_error[valid]));imad=float(np.median(np.abs(image_error[valid]-imed)))
            ithreshold=max(1.5,imed+4*1.4826*imad)
            moving=valid&(error>threshold)&(image_error>ithreshold)
            mask[moving]=255
            # Remove isolated flow noise, while retaining coherent small moving regions.
            mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
            n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
            for k in range(1,n):
                if stats[k,cv2.CC_STAT_AREA]<40:mask[labels==k]=0
            row.update(valid_correspondences=int(valid.sum()),world_residual_threshold_m=threshold,
                image_residual_threshold_px=ithreshold,background_offset_m=offset.tolist(),moving_pixels=int(np.count_nonzero(mask)))
    mask.tofile(a.output/f'{row["timestamp_ns"]}.bin')
    samples.append(row)
    for k in list(cache):
        if k<max(0,j-1):del cache[k]
    if i%50==0:print(json.dumps({'frames':i+1,'total':N,'moving_pixels':row['moving_pixels'],'elapsed_s':time.monotonic()-started}),flush=True)
report={'frames':N,'width':w,'height':h,'dataset':str(a.dataset),'lag_s':a.lag,'force_static_control':a.force_static_control,
        'elapsed_s':time.monotonic()-started,'frames_with_motion_evidence':sum(s['moving_pixels']>0 for s in samples),
        'motion_pixels_total':sum(s['moving_pixels'] for s in samples),'samples':samples,
        'limitations':'Conservative image+depth motion evidence, not object identity or surveyed motion truth. A zero gate does not prove absence.'}
(a.output/'report.json').write_text(json.dumps(report,indent=2));print('Motion evidence complete',report['frames_with_motion_evidence'],flush=True)
```

</details>

[../daaam-tools/prepare_rgbd_motion_evidence.py](../../../archive-backup/daaam-tools/prepare_rgbd_motion_evidence.py)

### 分阶段命令入口

<details>
<summary>展开当前的分阶段命令入口 run.py</summary>

[preprocessing/run.py](../../../archive-backup/new-system/preprocessing/run.py)

```python
"""Single dispatcher for per-session preprocessing; expensive stages are explicit."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STAGES = {
    'inspect': ('inspect_recording.py', 'Check source files and metadata'),
    'audit': ('audit_streams.py', 'Audit source timestamps and bag indexes'),
    'export': ('export_rgbd.py', 'Native-size consecutive RGB-D, color optical Z in metres'),
    'poses': ('estimate_poses.py', 'Estimate camera poses with external DROID-SLAM'),
    'orient': ('orient_world.py', 'Apply one fixed world coordinate transform'),
    'assemble': ('dataset.py', 'Assemble and validate a prepared dataset'),
    'check': ('dataset.py', 'Check a prepared dataset without running models'),
    'compare-poses': ('compare_poses.py', 'Optional internal candidate ranking'),
    'motion': ('motion_evidence.py', 'Optional CUSTOM motion gate; not an official prerequisite'),
    'legacy-export': ('legacy/export_rgbd.py', 'Historical stride/resize/source-Z reproduction ONLY'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog='After STAGE, use --help for its arguments.')
    parser.add_argument('--python', default=str(Path.home()/'.venvs/daaam/bin/python'),
                        help='Interpreter containing the SDK and DAAAM dependencies')
    parser.add_argument('--gpu', help='Optional CUDA_VISIBLE_DEVICES value, e.g. 4')
    parser.add_argument('stage', choices=STAGES, help='; '.join(f'{k}: {v[1]}' for k, v in STAGES.items()))
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    python = Path(args.python).expanduser()
    if not python.is_file():
        parser.error(f'Interpreter missing: {python}; provide --python before STAGE')
    env = os.environ.copy()
    if args.gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = args.gpu
    project = HERE.parents[1]
    libraries = [Path.home()/'daaam-ws/install/lib', project/'daaam-runtime/env/lib']
    env['LD_LIBRARY_PATH'] = os.pathsep.join([*(str(p) for p in libraries), env.get('LD_LIBRARY_PATH', '')])
    extra = [args.stage] if args.stage in ('assemble', 'check') else []
    return subprocess.call([str(python), str(HERE/STAGES[args.stage][0]), *extra, *args.arguments], env=env)


if __name__ == '__main__':
    sys.exit(main())
```

</details>

## 3. 处理好的数据与实际读入样例

第一期正式建图输入共有 **9,940 组 640×360 RGB-D**，每组都关联一个实际采集时间和相机到地图的位姿，整期共用一套内参。额外运动掩码按各组时间从同一期结果目录读取。 [../data/processed-recordings/20260813_152548/droid-dataset/manifest.json](../../../data/processed-recordings/20260813_152548/droid-dataset/manifest.json) · [../data/processed-recordings/20260813_152548/mapping-1/command.json](../../../data/processed-recordings/20260813_152548/mapping-1/command.json)

### 3.1 三组实际的 RGB-D

下面三行样本每行是一组数据。同一行的两张图用同一个组号。用第一行的 `000032` 举例，对应关系如下。

| 导出文件 | 文件里存什么 | 在图中怎么找到 |
|---|---|---|
| [../data/processed-recordings/20260813_152548/rgbd/rgb/000032.png](../../../data/processed-recordings/20260813_152548/rgbd/rgb/000032.png) | 导出索引 `32` 对应的 640×360 彩色图。 | 左边第一张图。 |
| [../data/processed-recordings/20260813_152548/rgbd/depth/000032.npy](../../../data/processed-recordings/20260813_152548/rgbd/depth/000032.npy) | 同一组的 360 行 × 640 列深度数字表，单位为米。 | 右边第一张图是这张数字表的着色预览。白圈 `(u=450,v=240)` 处从数组 `[240,450]` 读取，约为 `5.353 米`。 |
| [../data/processed-recordings/20260813_152548/rgbd/camera_info.json](../../../data/processed-recordings/20260813_152548/rgbd/camera_info.json) | 导出图的 `width=640`、`height=360` 和适用于这套像素网格的内参。第一期各组共用。 | 图的顶部标着 `640×360`。这些内参供 DAAAM 解释图上每个像素的观察方向。 |
| [../data/processed-recordings/20260813_152548/rgbd/timestamps.json](../../../data/processed-recordings/20260813_152548/rgbd/timestamps.json) | 从 0 开始索引的一组采集时刻，单位为秒。 | 第一行标的「距首组 3.196 秒」取 `timestamps[32] − timestamps[0]`，即 `1786605961.6882262 − 1786605958.4922664`，四舍五入得 `3.196`。 |

按第 2 章的参数从原包重导过前 3 组，图像像素、深度、内参和时间均与第一期历史文件一致。各组对应的相机位姿在第 2.4 节生成，下面的样本表也给出了位姿文件的行号。[../data/processed-recordings/20260813_152548/rgbd/export-report.json](../../../data/processed-recordings/20260813_152548/rgbd/export-report.json)

#### 开头、中段和末尾的三组实际输出

![第一期实际导出的 000032、004970、009939 三组彩色图和米制深度图](../../../archive-backup/new-system/results/first-session/processed-samples/rgbd-groups.png)

每行是一组 **640×360** 的彩色图和深度图。白圈标在各组的同一图像坐标 `(u=450, v=240)`，可以直接从对应的 PNG 和 NPY 读出颜色和深度。右图的黑色表示深度原值 `0`，超过 8 米的值用色条上限的颜色显示。

| 导出组号 | 包内彩色 / 深度帧号 | `timestamps.json` 中的时间（秒） | 白圈深度（米） | 实际文件 |
|---|---:|---:|---:|---|
| `000032` | `104 / 96` | `1786605961.6882262` | 5.353 | [../data/processed-recordings/20260813_152548/rgbd/rgb/000032.png](../../../data/processed-recordings/20260813_152548/rgbd/rgb/000032.png) · [../data/processed-recordings/20260813_152548/rgbd/depth/000032.npy](../../../data/processed-recordings/20260813_152548/rgbd/depth/000032.npy) · [../data/processed-recordings/20260813_152548/droid-dataset/pose/poses.txt#L33](../../../data/processed-recordings/20260813_152548/droid-world/pose/poses.txt#L33) |
| `004970` | `14922 / 14914` | `1786606456.220799` | 4.575 | [../data/processed-recordings/20260813_152548/rgbd/rgb/004970.png](../../../data/processed-recordings/20260813_152548/rgbd/rgb/004970.png) · [../data/processed-recordings/20260813_152548/rgbd/depth/004970.npy](../../../data/processed-recordings/20260813_152548/rgbd/depth/004970.npy) · [../data/processed-recordings/20260813_152548/droid-dataset/pose/poses.txt#L4971](../../../data/processed-recordings/20260813_152548/droid-world/pose/poses.txt#L4971) |
| `009939` | `29835 / 29827` | `1786606953.9217942` | 1.456 | [../data/processed-recordings/20260813_152548/rgbd/rgb/009939.png](../../../data/processed-recordings/20260813_152548/rgbd/rgb/009939.png) · [../data/processed-recordings/20260813_152548/rgbd/depth/009939.npy](../../../data/processed-recordings/20260813_152548/rgbd/depth/009939.npy) · [../data/processed-recordings/20260813_152548/droid-dataset/pose/poses.txt#L9940](../../../data/processed-recordings/20260813_152548/droid-world/pose/poses.txt#L9940) |

三组共用这一期的 `camera_info.json`，每组各取自己在 `timestamps.json` 里的时间值。表里的位姿来自 DROID 和坐标定向，按组号对应到最终建图输入。三组的包内帧号也通过 SDK 回读确认，按历史步骤重新处理后，彩色和深度都与保存文件逐像素一致。[../data/processed-recordings/20260813_152548/rgbd/camera_info.json](../../../data/processed-recordings/20260813_152548/rgbd/camera_info.json) · [../data/processed-recordings/20260813_152548/rgbd/timestamps.json](../../../data/processed-recordings/20260813_152548/rgbd/timestamps.json)

<details>
<summary>展开同一组原包图像与正式导出图像的像素对照</summary>

![原包彩色与深度以及正式导出 RGB-D 的同组对照](../../../archive-backup/new-system/results/first-session/preprocessing-comparison/rgbd-comparison.png)

[results/first-session/preprocessing-comparison/comparison-evidence.json](../../../archive-backup/new-system/results/first-session/preprocessing-comparison/comparison-evidence.json)

</details>

### 3.2 内参和三维反投影样例

下面的内参值来自与 640×360 输出图匹配的 `camera_info.json`。同一组的完整矩阵和相机反投影的实际像素见下方。

| 对应图像 | 尺寸 | `fx` | `fy` | `cx` | `cy` |
|---|---|---:|---:|---:|---:|
| bag 内的原始彩色 | 1280×720 | 644.1136474609375 | 642.5847778320312 | 643.2470092773438 | 361.23974609375 |
| bag 内的原始深度 | 848×480 | 433.8808898925781 | 433.8808898925781 | 425.736328125 | 239.91839599609375 |
| **导出后供 DAAAM 使用的 RGB-D** | **640×360** | **322.05682373046875** | **321.2923889160156** | **321.3735046386719** | **180.369873046875** |

#### 具体像素怎样变成一条视线

![第一期实际彩色画面上的主点和像素，以及内参怎样决定水平和竖直视线](../../../archive-backup/new-system/results/first-session/raw-samples/camera-intrinsics-explained.png)

图里是第一期历史导出索引为 32 的 **640×360** 彩色帧，四个数来自上面表格的**第三行**，也就是截图里的 `camera_info.json`。[#四个内参的逐项代入](#四个内参的逐项代入) · [../data/processed-recordings/20260813_152548/rgbd/rgb/000032.png](../../../data/processed-recordings/20260813_152548/rgbd/rgb/000032.png) · [../data/processed-recordings/20260813_152548/rgbd/camera_info.json](../../../data/processed-recordings/20260813_152548/rgbd/camera_info.json)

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

#### 为什么建图用深度反投影

深度反投影是**标准相机几何**。像素和内参给出观察方向，深度确定这条视线上的三维位置。RealSense SDK 也提供这项操作，例如从深度图生成三维点。第一期建图时，DAAAM 的几何后端 Hydra 会用内参和深度执行这一步，再结合该帧位姿把观测放进地图。预处理要交给它的是时间和像素对应的 RGB-D、与图像匹配的标定，以及对应的相机位姿。三维点由建图时的相机模型计算。[https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0#intrinsic-camera-parameters](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0#intrinsic-camera-parameters) · [https://github.com/MIT-SPARK/Hydra/blob/main/src/input/camera.cpp](https://github.com/MIT-SPARK/Hydra/blob/main/src/input/camera.cpp)

#### 3.2.1 注释版 camera_info.json

下面展示这份历史预处理输出。同一期 `droid-dataset/camera_info.json` 指向它。下面是带行注释的阅读版，数值沿用原文件。[../data/processed-recordings/20260813_152548/rgbd/camera_info.json](../../../data/processed-recordings/20260813_152548/rgbd/camera_info.json)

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

<details>
<summary>展开第一期处理前后的标定对照图</summary>

![第一期原始两路标定与最终 RGB-D 内参对照](../../../archive-backup/new-system/results/first-session/preprocessing-comparison/calibration-comparison.png)

</details>

### 3.3 逐组读取时间、位姿和运动掩码

**本项目的第一期 DAAAM 入口接收 `droid-dataset/` 目录**，使用本地版本的 `ImageSequenceDataset`。源 `realsense.bag` 由前面的 RealSense 导出器读取。官方运行说明提供离线图像序列启动示例和 CODa 的 ROS 2 播放接入示例。 [官方运行说明](https://github.com/MIT-SPARK/DAAAM/blob/main/RUNNING.md#5-running-without-ros-2) · [第一期加载代码](../../../archive-backup/new-system/first-session/pipeline.py#L42)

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

第 `000032` 组的相机到地图变换保存在第 33 行。将 16 个数按行排列成下面的矩阵，显示到小数点后 9 位。前三行最后一列是相机在地图中的位置，单位为米。 [../data/processed-recordings/20260813_152548/droid-dataset/pose/poses.txt#L33](../../../data/processed-recordings/20260813_152548/droid-world/pose/poses.txt#L33)

```text
 0.999156819   0.031114787  -0.026786602   0.000194688
 0.029714342  -0.097798505   0.994762540  -0.001317750
 0.028332135  -0.994719721  -0.098640599  -0.000347168
 0             0            0             1
```

同一组还对应 `1786605961688226304.bin`，参考帧是 `000028`。实际文件有 230,400 个 `uint8` 像素，1,236 个值为 `255`，标记允许进一步检查的候选运动位置。白圈像素 `(450,240)` 的掩码值为 `0`。 [../data/processed-recordings/20260813_152548/mapping-1/motion-evidence/1786605961688226304.bin](../../../data/processed-recordings/20260813_152548/mapping-1/motion-evidence/1786605961688226304.bin) · [results/first-session/preprocessing-comparison/comparison-evidence.json#L167](../../../archive-backup/new-system/results/first-session/preprocessing-comparison/comparison-evidence.json#L167)

![第一期 000032 组实际保存的候选运动掩码及对照](../../../archive-backup/new-system/results/first-session/preprocessing-comparison/motion-gate-comparison.png)

### 3.4 Python 文件入口与 ROS 2 入口

两种官方入口都把 RGB-D 和相机位姿交给 DAAAM 与 Hydra 建图，主要区别在于**建图程序怎么接收数据**。

| 入口 | 输入怎么进程序 | 时间从哪里来 |
|---|---|---|
| **Python 文件入口** `scripts/run_pipeline.py` | `ImageSequenceDataset` 从目录读取已导出的彩色图、深度图、相机内参和位姿。 | 原版按帧率生成等间隔时间，例如 10 FPS 时相邻两组间隔 0.1 秒。 |
| **ROS 2 入口** `ros2 launch …` | 订阅彩色图、深度图、相机标定和位姿消息。消息可以由正在拍摄的设备和定位程序发布，也可以来自已有 ROS 2 bag 的回放。 | 图像消息携带时间戳，位姿通过 `/tf` 提供。 |

[官方 ROS 2 运行说明](https://github.com/MIT-SPARK/DAAAM/blob/main/RUNNING.md#4-running-with-ros-2) · [官方 Python 运行说明](https://github.com/MIT-SPARK/DAAAM/blob/main/RUNNING.md#5-running-without-ros-2) · [官方图像加载器](https://github.com/MIT-SPARK/DAAAM/blob/main/src/daaam/datasets/loaders/image_sequence.py#L199-L235)

**第一期用本地 Python 入口直接读取已准备好的文件。** 这次处理的是已录好的 RealSense ROS 1 bag。RealSense SDK 先导出配对的彩色和深度图，DROID-SLAM 再估计相机位姿。这样复跑或做消融时可以直接复用同一批图像和位姿。本地入口还读 `timestamps.json`，用实拍时间找到第一期保存的额外运动掩码。如果改走 ROS 2 入口，就要把同一批 RGB-D、标定和带时间的位姿发布成对应的 ROS 2 消息。要复现第一期的掩码设置，还需要接入同一套掩码。官方一般推荐 ROS 2 入口，因为离线入口所用的 Hydra Python 绑定维护较少。 [历史建图命令](../../../data/processed-recordings/20260813_152548/mapping-1/command.json) · [当前第一期入口](../../../archive-backup/new-system/run_first_session.py#L47) · [官方 ROS 2 消息示例](https://github.com/MIT-SPARK/DAAAM/blob/main/RUNNING.md#3-creating-ros-bags) · [官方入口说明](https://github.com/MIT-SPARK/DAAAM/blob/main/RUNNING.md#5-running-without-ros-2)

**用同一段录像也可能得到不同的地图。** 要单独比较两种入口，应确认实际送到建图的图像组、顺序、时间、内参和位姿一致，并用相同的模型、掩码和建图配置。比如 ROS 2 回放依赖图像和位姿消息的同步，官方离线入口则按目录顺序取帧，并默认用帧率推算时间。只要实际送入的帧或深度有效范围不同，参与融合的三维点就会不同。这次第一期消融都走文件入口，尚无两种入口在相同条件下的建图对照。 [ROS 2 同步与队列说明](https://github.com/MIT-SPARK/DAAAM/blob/main/RUNNING.md#4-running-with-ros-2) · [第一期建图配置](../../../archive-backup/new-system/first-session/config/pipeline.yaml)

### 3.5 用留出帧评估深度误差和覆盖率

**深度误差中位数和有效深度像素覆盖率是本项目为预处理消融计算的局部几何指标。** DAAAM 发布的 OC-NaVQA 评估关注场景图能否回答问题，报告是非题正确率、物体位置误差和时间误差。 [本地评估代码](../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/score_geometry.py#L134) · [DAAAM 官方评估说明](https://github.com/MIT-SPARK/DAAAM/blob/main/EVAL.md)

用前 180 组建图，然后取三张没有参与地图融合的 RGB-D 图（`000180`、`000185`、`000190`）检查结果。用 DROID-SLAM 估计的相机位姿，从每张图的拍摄位置看重建网格，取同一像素最先看到的地图表面深度，与 RealSense 实测深度比较。

- **覆盖率**衡量地图里有多少实测表面能看到。先选出实测深度有效的像素，本次取 0.25–8 米，再数其中有多少像素在地图里也能得到深度。三张图共 **416,237** 个有效实测像素，半尺寸组覆盖 **46,510** 个（**11.17%**），原尺寸组覆盖 **146,738** 个（**35.25%**）。
- **深度误差中位数**衡量地图预测的深度离实测值有多远。比如实测 2.00 米、地图预测 2.20 米，这个像素的绝对误差就是 20 厘米。半尺寸和原尺寸在两张地图共同覆盖的 **43,411** 个有效像素上比较，误差中位数从 **54.8 厘米**降到 **36.7 厘米**。地图上缺失的表面会降低覆盖率。 [三张留出图的完整结果](../../../archive-backup/new-system/outputs/first-session-preprocessing-ablation/geometry-comparison.json)

下图单独展示 `000180`。右上图的蓝色是只有原尺寸地图覆盖的地方。右下图只在两张地图都有深度的地方比较误差，蓝色表示原尺寸更接近实测，红色表示原尺寸误差更大。这次对照用的是同一台 RealSense 的深度和估计的相机位姿，结论限于这段地图和实测画面的一致性。整张地图的绝对精度需要独立参考数据。

![留出帧 000180 的 RealSense 实测深度、半尺寸和原尺寸地图的覆盖与误差对照](../../../archive-backup/new-system/results/first-session/preprocessing-comparison/depth-error-000180.png)
