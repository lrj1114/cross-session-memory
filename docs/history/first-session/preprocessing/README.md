# 第一期从 RealSense 原包到 DAAAM 输入

第一期采用 `stride=3`、`scale=0.5`，得到约 10 帧/秒、640×360 的 RGB-D。下面是已选中的各个步骤。完整命令和建图调用见上一级入口。 [../README.md](../README.md) · [../FIRST_SESSION_DATA_FLOW_BRIEF.md](../FIRST_SESSION_DATA_FLOW_BRIEF.md)

| 阶段 | 输入 → 输出 | 代码 |
|---|---|---|
| `legacy-export` | 原包 → PNG 彩色、米制 NPY 深度、内参和采集时间 | [legacy/export_rgbd.py](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py) |
| `poses` | RGB-D 和相机内参 → DROID 相机轨迹、对应时间和完成报告 | [estimate_poses.py](../../../../archive-backup/new-system/preprocessing/estimate_poses.py) |
| `orient` | RGB-D 和相机轨迹 → 统一原点和向上方向的轨迹 | [orient_world.py](../../../../archive-backup/new-system/preprocessing/orient_world.py) · [floor_plane.py](../../../../archive-backup/new-system/preprocessing/floor_plane.py) |
| `assemble` | RGB-D、位姿和位姿时间 → 已校验的 DAAAM 图像序列目录 | [dataset.py](../../../../archive-backup/new-system/preprocessing/dataset.py) |
| `motion` | 图像序列 → 第一期配置使用的逐帧运动掩码 | [motion_evidence.py](../../../../archive-backup/new-system/preprocessing/motion_evidence.py) |

从项目根目录用 `python3 new-system/preprocessing/run.py 阶段名 --help` 查看参数。入口默认调用 `~/.venvs/daaam/bin/python`，可在阶段名前指定 `--python`、`--gpu`。DROID 默认位于 `daaam-runtime/odometry-comparison-20261106/`，可通过 `PARK_DROID_RUNTIME` 指定。新产物要输出到尚未存在的路径。 [run.py](../../../../archive-backup/new-system/preprocessing/run.py)

其他工具用于核对这一期的输入和方法：

- `inspect`、`audit` 检查原包文件、消息和采集时间，`check` 核对已准备的输入。 [inspect_recording.py](../../../../archive-backup/new-system/preprocessing/inspect_recording.py) · [audit_streams.py](../../../../archive-backup/new-system/preprocessing/audit_streams.py) · [dataset.py](../../../../archive-backup/new-system/preprocessing/dataset.py)
- `compare-poses` 用深度观测和覆盖率核对备选相机轨迹。第一期实际用的是定向后的 DROID 轨迹。 [compare_poses.py](../../../../archive-backup/new-system/preprocessing/compare_poses.py) · [../../data/processed-recordings/20260813_152548/pose-selection.json](../../../../data/processed-recordings/20260813_152548/pose-selection.json)
- `export_rgbd.py` 提供原包标定回读和对照图使用的去畸变实现。直接调用 `export` 会导出原尺寸连续帧。第一期全期建图使用上表的 `legacy-export`。 [export_rgbd.py](../../../../archive-backup/new-system/preprocessing/export_rgbd.py) · [../results/first-session/preprocessing-comparison/README.md](../results/first-session/preprocessing-comparison/README.md)

预处理的公式、依据和历史版本差别，可结合保存的验证记录查看。 [../../docs/PREPROCESSING.md](../../november-workspace/docs/PREPROCESSING.md) · [source-files.json](../../../../archive-backup/new-system/preprocessing/source-files.json) · [verification.json](../../../../archive-backup/new-system/preprocessing/verification.json)
