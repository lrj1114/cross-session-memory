# 第一期从原始录制到 DAAAM 三维建图

第一期 `20260813_152548` 已用 **9,940 组 640×360 的 RGB-D** 完成三维融合和 DAM 描述。建图前，从 RealSense 原包导出 RGB-D 和标定，用 DROID-SLAM 估计相机位姿，再组装输入。逐项数据说明、完整预处理源码和真实帧样例见流程文档，原始展开版也可查阅。 [FIRST_SESSION_DATA_FLOW_BRIEF.md](FIRST_SESSION_DATA_FLOW_BRIEF.md) · [FIRST_SESSION_DATA_FLOW.md](FIRST_SESSION_DATA_FLOW.md)

## 1. 用已保存的输入复跑完整一期

以下命令均从项目根目录执行。第一条检查全期的图像、时间、位姿和运动掩码。第二条默认处理全部 9,940 组，输出目录须为新目录。将 `--gpu 4` 换成空闲的 GPU，先加 `--max-frames 120` 可以验证短段。

~~~bash
python3 new-system/run_first_session.py --check-only
python3 new-system/run_first_session.py --gpu 4 \
  --output new-system/outputs/first-session-full
~~~

入口读取已准备的 `droid-dataset/` 和同一批数据的运动掩码。建图代码调用 FastSAM 分割、BoT-SORT 跟踪、Hydra/Khronos 融合和 DAM 描述，结果写入输出目录的 `map/`。结束时核对输入、处理和原生融合的帧数，并写入 `result.json`。 [run_first_session.py](../../../archive-backup/new-system/run_first_session.py) · [first-session/pipeline.py](../../../archive-backup/new-system/first-session/pipeline.py) · [first-session/config/](../../../archive-backup/new-system/first-session/config/) · [../data/processed-recordings/20260813_152548/droid-dataset/](../../../data/processed-recordings/20260813_152548/droid-dataset/)

## 2. 从原始包重新生成输入并建图

下面沿用第一期成功建图时的导出比例和 DROID 路线。各阶段依次写到同一个新目录，源包和历史输入仍从 `data/` 读取。位姿候选比较的历史结论是选用 DROID，这里直接重做选中的路线。 [../data/processed-recordings/20260813_152548/pose-selection.json](../../../data/processed-recordings/20260813_152548/pose-selection.json)

~~~bash
(
  set -e
  session=20260813_152548
  gpu=4
  replay_dir="new-system/outputs/first-session-replay/$session"

  # 解码、抽帧、对齐、去畸变，再按历史尺寸写出 RGB-D 与标定。
  python3 new-system/preprocessing/run.py legacy-export \
    --bag "data/original-recordings/$session/realsense.bag" \
    --output "$replay_dir/rgbd" --stride 3 --scale 0.5

  # 从 RGB-D 估计逐帧位姿，再统一地图原点和向上方向。
  python3 new-system/preprocessing/run.py --gpu "$gpu" poses \
    --dataset "$replay_dir/rgbd" --output "$replay_dir/droid"
  python3 new-system/preprocessing/run.py orient \
    --dataset "$replay_dir/rgbd" --poses "$replay_dir/droid/pose/poses.txt" \
    --output "$replay_dir/world"

  # 组装 DAAAM 图像序列，生成第一期动态检测配置所用的运动掩码。
  python3 new-system/preprocessing/run.py assemble \
    --rgbd "$replay_dir/rgbd" --poses "$replay_dir/world/pose/poses.txt" \
    --pose-timestamps "$replay_dir/droid/timestamps.json" \
    --pose-method droid --output "$replay_dir/dataset"
  python3 new-system/preprocessing/run.py motion \
    --dataset "$replay_dir/dataset" --lag 0.3 --output "$replay_dir/motion-evidence"

  # 使用刚生成的数据建图。入口启动模型前会核对两处输入。
  python3 new-system/run_first_session.py --gpu "$gpu" \
    --dataset "$replay_dir/dataset" --motion-evidence-dir "$replay_dir/motion-evidence" \
    --output "$replay_dir/mapping"
)
~~~

预处理调用已安装的 RealSense SDK 和 DROID-SLAM。建图复用 `~/.venvs/daaam/`、`~/DAAAM/` 中的模型和 `~/daaam-ws/`、`daaam-runtime/` 中的原生依赖。逐阶段源码和输出见预处理入口说明。 [preprocessing/README.md](preprocessing/README.md)

## 3. 看结果和核对运行范围

- **历史全期运行。** 已融合全部 9,940 组，地图网格有 864,314 个顶点和 1,182,281 个三角面。可看地图预览和离线交互地图。 [results/first-session/summary.json](../../../archive-backup/new-system/results/first-session/summary.json) · [results/first-session/map-overview.png](../../../archive-backup/new-system/results/first-session/map-overview.png) · [results/first-session/map-viewer.html](../../../archive-backup/new-system/results/first-session/map-viewer.html)
- **整理后的建图入口。** 已有前 120 组的三维融合与 DAM 复跑记录。历史全期输入可以用 `--check-only` 核对。 [outputs/first-session-smoke/result.json](../../../archive-backup/new-system/outputs/first-session-smoke/result.json)
- **论文步骤对照。** 本期建图覆盖分割、跟踪、三维融合和描述。与论文 Figure 2 的差别、后处理和精度核对边界见复现范围说明。 [first-session/REPRODUCTION_SCOPE.md](first-session/REPRODUCTION_SCOPE.md)

入口和配置在 `run_first_session.py`、`first-session/`，原包到建图输入的阶段代码在 `preprocessing/`，样本和地图在 `results/first-session/`，运行输出写入 `outputs/`。
