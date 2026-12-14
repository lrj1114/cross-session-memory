# 第一期原始录制接入 DAAAM：试跑与 CODa 对比

本页仅指原始1280×720包的二维接入试验；另一次基于已有9940帧RGB-D/位姿的三维运行见 [总入口说明](../../../first-session/README.md)。

日期：2026-11-19（北京时间）。输入：`data/original-recordings/20260813_152548/`。本次没有更改源文件或已有地图。

## 实际运行到了哪里

**已跑通 120 组连续原尺寸 RGB-D 的 DAAAM 分割与二维跟踪；完整三维 DAAAM 尚未跑通，DAM 描述也未执行。** 这是接入诊断，不是全期建图或性能验收。

1. 用本机 DAAAM 官方入口 `scripts/run_pipeline.py --dry-run` 直接读取原始目录，实际返回 `RGB directory not found`。原始 RealSense 包需要适配；改名为 CODa 或改扩展名不能解决。
2. 用新模块读取全部时间 CSV 和完整包索引，提取包内相机内外参与深度单位。
3. 显式导出前 120 组 SDK 同步 RGB-D：源彩色帧号 8–127、深度帧号 0–119，时长 3.962643 秒。段内没有源帧号跳跃、深度复用或重复彩色帧组。RGB 与深度时间域都是 SDK `global_time`，配对差最大 0.034571 毫秒。开始同步前的未配对帧不在此段内，不能外推为全包没有丢帧。
4. 导出保持彩色 1280×720，深度按标定投影到同一像素坐标，使用 SDK 的实际 Inverse Brown-Conrady 模型校正；没有时间抽帧或图像缩小。深度最近邻采样，不填洞。输出为 float32 米。SDK 对齐本身复制源相机的 Z 值，新模块进一步用 color→depth 外参换算为彩色相机光轴 Z；仍保留 SDK 像素覆盖与遮挡处理近似。
5. 转换后官方 `--dry-run` 能加载 120 帧，但它的检查不足以证明具备可建图位姿。新入口检查得到 120 帧全部 `transform=None`。本机 `daaam/hydra/integration.py` 对缺位姿输入会使用单位旋转与零平移，所以本次没有调用三维融合，避免制造相机始终静止的地图。
6. 实际调用 DAAAM 的 `SegmentationService` 中 FastSAM-x 适配器与 `TrackingService`（BoT-SORT + CLIP ReID）。所有 120 帧都有检测和跟踪输出。实际 FastSAM 张量为 `1×3×736×1280`：原 720 行按模型步长补边到 736 行，没有缩小；ReID 的对象裁剪仍按该模型要求处理。本次只验证前端，不是完整流水线。

最终彩色光轴 Z 版本前端试跑用时 23.88 秒，约 5.02 帧/秒，包含首次推理，不含模型构造与原始包导出；远未证明满足原始约 30Hz 的实时要求，也不能当作完整 DAAAM 吞吐。计数与耗时见 [最终前端报告](../../../../../archive-backup/artifacts/first-session-workspace-archive/outputs/20260813_152548-probe/frontend-color-z/report.json)。二维轨迹 ID 数量不等于真实物体数，身份精度尚未验收。

可查看 [第 60 帧分割与跟踪叠图](../../../../../archive-backup/artifacts/first-session-workspace-archive/outputs/20260813_152548-probe/frontend-color-z/overlay-000060.png)。最终结果不借用旧地图或历史缓存；第三方运行环境则复用已有 DAAAM 安装，该安装有历史修改，不能称为干净的官方原版复现。

## 整期帧数与时间口径

| 流 | 采集日志行数 | 日志唯一帧号 | 完整包索引消息数 | 配置 |
|---|---:|---:|---:|---|
| Color | 29,834 | 29,827 | 29,827 | 1280×720，30Hz |
| Depth | 29,834 | 29,826 | 29,832 | 848×480，30Hz |
| Accel | 99,780 | 99,780 | 99,780 | 100Hz |
| Gyro | 198,672 | 198,672 | 198,672 | 200Hz |

日志有重复、帧号回退和非递增时间；不能把 CSV 每一行当作独立图像，也不能直接按第 N 行配对 RGB-D。深度日志唯一帧号数量与包索引不相同，更说明采集回调日志和包内录制消息是不同口径。完整索引消息数不等于最终可用同步帧对数量；本次只解码了短段，没有逐帧解码整份 107GB 包。

相机元数据录制进程时长 999.076 秒，SDK 包时长 996.260 秒，彩色源时间跨度 995.735 秒。这些来自不同计时位置，不用其中一个数冒充所有传感器共同覆盖区间。完整统计见 [stream-audit-v2.json](../../../../../archive-backup/artifacts/first-session-workspace-archive/outputs/20260813_152548-probe/checks/stream-audit-v2.json)。包索引时间接近零起算，而 SDK 图像时间为绝对 `global_time`，不能直接用 bag record time 对齐机器人轨迹。

## 和官方 CODa 相比是否一样

这里指 **UT Campus Object Dataset**。以下区分原始公开输入与 DAAAM ROS 示例的预处理，避免把 640×480 当成 CODa 原始相机分辨率。

| 项目 | 我们第一期源录制 | CODa 第 0 序列 / 官方说明 |
|---|---|---|
| 彩色传感器 | 一路 RealSense D455 彩色 | cam0 / cam1 两路 FLIR 彩色双目 |
| 原始彩色分辨率 | 1280×720，16:9，约 0.92MP | 1224×1024，约 1.25MP/相机 |
| 彩色采集频率 | 约 30Hz | 10Hz |
| 本序列彩色帧数 | 包中 29,827 条图像消息 | 本机官方 seq0 文件：8,213 张/相机及 8,213 个时间戳 |
| 彩色时间跨度 | 995.735 秒，约 16分36秒 | 821.271 秒，约 13分41秒 |
| 深度 | 包内已有 848×480、30Hz、29,832 条深度图消息；需几何对齐和彩色光轴 Z 转换 | DAAAM 示例用 FoundationStereo 从 cam0/cam1 生成对应深度；不是直接用其他 RGB-D 相机的 `3d_raw` 深度 |
| 相机位姿 | 源目录只有 FastLIO `odom→body` 轨迹，没有逐彩色帧的已验证相机轨迹 | 提供 `dense_global` 位姿与雷达到相机外参，可合成为相机位姿；这些是优化后的伪真值，不是全部独立测量真值 |
| 相机与雷达同步 | RGB-D 短段时间一致；雷达使用另外的日志与时间，尚未验收共同同步 | cam0/cam1 与 Ouster 雷达由硬件触发同步 |
| DAAAM 示例输入尺寸 | 本次导出和掩码均保留 1280×720 | 官方 ROS loader 默认裁剪后缩放到 640×480，默认 stride=1 |

**分辨率、频率、总帧数均不相同，也不要求相同才能运行。** 总帧数由每段长度决定，8,213 只是 CODa 第 0 段，不是所有 CODa 序列的固定值。我们的约 30Hz 是采集速度；官方 loader 的 `framerate=1000.0` 是回放速度，不是 CODa 相机采集频率。不同长宽比也意味着不能直接照搬 CODa 的裁剪和内参。

CODa 也有其他 RGB-D 传感器，但 DAAAM 官方示例主要使用上述同步双目与与之匹配的深度。我们的彩色左右双目原图没有录制（实际启用流为 color/depth/accel/gyro），所以不能原样套用 CODa 的 FoundationStereo 脚本；已有 RealSense 深度足以建立另一条输入链，不需要为了“像 CODa”另外补一套双目数据。

来源：[DAAAM RUNNING.md](https://github.com/MIT-SPARK/DAAAM/blob/main/RUNNING.md)、[CODa 官方 DATA_REPORT](https://github.com/ut-amrl/coda-devkit/blob/main/docs/DATA_REPORT.md)、[CODa 官方主页](https://amrl.cs.utexas.edu/coda/)。CODa 官方还指出 8、14、15 段缺少全局一致位姿，应使用可能漂移的 `dense`，不能认为所有段都拥有等价的定位质量。本机 seq0 实数见 [本地对比记录](../../../../../archive-backup/artifacts/first-session-workspace-archive/outputs/20260813_152548-probe/checks/coda-local-comparison.json)。

## 缺什么、如何补

| 项目 | 本次证据 | 补齐方法 |
|---|---|---|
| 可用的逐帧相机位姿 | 新导出 120/120 帧缺少 `T_world_camera`；完整源目录只有 7,338 行 FastLIO body 位姿 | 用完整 RGB-D 估计相机轨迹，或校验机体与相机外参及时间偏移后，把机体位姿插值到图像时间，再合成相机位姿 |
| 全期 RGB-D 适配与输入完整性 | 已完成短段，不是全期 | 对完整包读到 EOF，记录所有接受、重复、未配对、超时及时间异常；默认不抽帧、不缩小，不能把缺帧悄悄忽略 |
| 全期深度质量 | 短段非零深度比例中位数约 90.54%；若沿用 0.25–8m 范围，可用像素比例中位数只有约 51.16% | 核对距离分布、遮挡边缘与雷达表面一致性；基于证据选距离阈值，不靠填零或随意放宽远距阈值冒充有效深度 |
| DAAAM 的传感器与分辨率配置 | CODa 默认 640×480、毫米深度和10Hz，与本次输入不同 | 使用本次相机 K、1280×720、米深度 `depth_scale=1`、真实时间戳及相符的模型尺寸；ROS 路线需发布自己的 Image/CameraInfo/TF |
| 几何、身份与速度验收 | 本次只证明短段前端可运行 | 位姿覆盖、速度突变、SE(3) 合法性、保留帧背景重投影/表面残差通过后，再做原生融合、DAM、对象身份和整期性能验证 |

历史目录已有可利用资料，不能说“项目完全没有位姿或外参”：

- `data/processed-recordings/20260813_152548/droid-dataset/` 有 9,940 帧的旧 10Hz、640×360 位姿；清单明确 `independent_accuracy_verified=false`。可以重跑定位，或把旧轨迹作为显式标记的插值候选，但不能声称简单插值就是重新估计的 30Hz 轨迹，也不能保证补回快速运动细节。
- `data/processed-recordings/20260813_152548/lidar-input-audit/calibration-report.json` 有这一期的 `T_body_camera` 与约 +0.1 秒偏移估计，历史内部表面一致性门槛通过，独立测绘精度未验证。应在新原尺寸数据上复核其安装关系、时间偏移、深度一致性和轨迹支持区间，再接入，而不是把机体当作相机。
- 合成方向为 `T_world_camera(t) = T_world_body(t + offset) @ T_body_camera`，其中矩阵把相机坐标中的点变换到世界坐标。旋转用 SE(3) 合法插值；轨迹覆盖外和长时间缺口不外推静止位姿。第一组图像早于机体轨迹开始，已有轨迹不能无条件覆盖全部开头。

不要求额外下载 CODa，不要求先运行 FoundationStereo，也不要求 DAAAM 直接接收相机 IMU 或雷达。IMU可供定位使用；若选择重新运行 FastLIO，还需另核对雷达逐点时间、扫描字段、雷达与 IMU 标定及驱动支持，本次保存的点云不自动等价于雷达原始包。

## 复现与产物

在项目根目录执行，输出路径必须是新路径；第三方依赖使用已有独立环境。

```bash
source daaam-runtime/activate.sh
python3 new-system/preprocessing/run.py audit data/original-recordings/20260813_152548 \
  --output artifacts/first-session-workspace-archive/outputs/my-trial/stream-audit.json
python3 new-system/preprocessing/run.py export data/original-recordings/20260813_152548 \
  --output artifacts/first-session-workspace-archive/outputs/my-trial/rgbd --max-frames 120
CUDA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python artifacts/first-session-workspace-archive/input-tools/probe_daaam.py artifacts/first-session-workspace-archive/outputs/my-trial/rgbd \
  --output artifacts/first-session-workspace-archive/outputs/my-trial/frontend
```

去掉 `--max-frames 120` 会读取完整包，可能产生约 150GB 量级导出；应以实际输出为准。本次保留原包，未启动全期导出。第三方 DAAAM、Python、模型权重 SHA256 与历史源改动分别见 [environment.json](../../../../../archive-backup/artifacts/first-session-workspace-archive/outputs/20260813_152548-probe/checks/environment.json) 和 [provenance.json](../../../../../archive-backup/artifacts/first-session-workspace-archive/outputs/20260813_152548-probe/frontend-color-z/provenance.json)。

| 产物 | 验证范围 |
|---|---|
| `rgbd-color-z/source-calibration.json` | 原包内参、畸变、depth scale 与 RGB-depth 外参 |
| `rgbd-color-z/frame-index.json` | 每个导出帧的源帧号、时间域与 RGB-D 配对差 |
| `rgbd-color-z/export-report.json` | 限制范围、原尺寸、连续性、无效深度、坐标转换与残差 |
| `official-raw-dry-run.log` / `official-color-z-dry-run.log` | 官方入口实际读取失败 / 转换后读取成功；dry-run 不等于建图成功 |
| `frontend-color-z/frames.json` / `report.json` | 实际分割与跟踪结果、缺位姿状态、模型张量尺寸 |
| `frontend-color-z/labels-*.png` / `overlay-*.png` | 第 0、60、119 帧掩码与跟踪叠图 |
| `numerical-validation.json` | 120 份深度完整性；1,000 个坐标变换 SDK 数值回检，最大 Z 误差约 5.9e-7m；不是传感器测量精度 |

SDK 对齐 Z 值处理依据：[librealsense align.cpp](https://github.com/realsenseai/librealsense/blob/master/src/proc/align.cpp)。探索性初版 `archive/rgbd-prefix/` 和 `archive/frontend/` 保留作记录；后续使用 `rgbd-color-z/` 与 `frontend-color-z/`。当前新目录另已整理基于历史9940帧输入的三维DAAAM复现入口，见 [README](../../../first-session/README.md)；原始30Hz全帧定位与跨期更新尚未实现。
