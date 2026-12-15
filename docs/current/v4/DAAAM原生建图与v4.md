# DAAAM 原生建图与 v4

DAAAM 负责感知和语义，Hydra/Khronos 负责建图，Spark-DSG 保存可读取的 3D 场景图。全尺寸实验沿用这条链路，加上在线特征同步、关联配置和对象合并审计。后续有一条离线实验把分割前端换成 GroundingDINO + SAM2，仍由 Hydra/Khronos 写出 Spark-DSG。

跨期对账读取两期原生场景图和观测证据，整理出审定账本。v4 从已有底图索引和审定账本出发，对新录像逐帧定位、跟踪和更新观测，再构建 SQLite 检索图。这样可以独立评测跨期记忆更新的速度和识别质量。新一期的原生场景图由建图入口生成，v4 输出增量账本、轨迹、事件和检索索引。

| 操作 | 入口 | 输出 |
| --- | --- | --- |
| 全尺寸原生建图 | [run_261130.py](../../../mapping/run_261130.py) | `map/dsg.json`，启用后处理后另有 `semantics/clustered_dsg_with_summaries.json` |
| GroundingDINO + SAM2 离线首期建图 | [run_phase1_gdino_sam2.py](../../../mapping/261202-gaijin/run_phase1_gdino_sam2.py) | `map/dsg.json` 等原生结果 |
| 两期图与观测对账 | [reconcile_session.py](../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/reconcile_session.py) | SQLite 审定历史和来源证据 |
| v4 跨期巡检和检索 | [run_realtime.py](../../../realtime/run_realtime.py)、[build_memory.py](../../../realtime/build_memory.py) | 独立运行账本、增量轨迹和检索索引 |

## 已生成的原生场景图

本机项目数据仍有以下原生结果。公开 GitHub 源码仓库提供建图入口和补丁，实采场景图、网格、RGB-D 和模型权重由获授权的运行环境提供。

- 全尺寸首期原生图 `new-system/261130/full-9940/map/dsg.json`，语义后处理图 `new-system/261130/full-9940/semantics/clustered_dsg_with_summaries.json`。已用 Spark-DSG 打开两份图，后处理图有 8,618 个节点和 9,821 条边。
- 两期对账输入 `new-system/261202-gaijin/phase1-gdino-sam2-v2-9940/map/dsg.json` 和 `new-system/261202-gaijin/phase2-gdino-sam2-5989/map/dsg.json`。实际输入来源见 [session_inputs.json](../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/session_inputs.json)。
- 已有运行环境可打开 [全尺寸原生建图查看器](http://localhost:8789/web/%E5%85%A8%E6%9C%9F%E5%9C%B0%E5%9B%BE-20260813_152548-261130%E5%85%A8%E5%B0%BA%E5%AF%B8%E7%89%88.html) 或 [v4 跨期巡检](http://localhost:8766/guide/latest.html#v4)。远程使用时将相应端口转发到本地。

## 上游源码和增量补丁

以下为验收机工作树的上游提交和已跟踪源码差异。在独立的上游检出中应用补丁，再按各工程的依赖环境构建。原生图的精确复跑还取决于编译环境和运行时资产。

[`mapping/upstream/DAAAM/`](../../../mapping/upstream/DAAAM/) 已收录 DAAAM 基础提交的全部 128 个跟踪文件，含本项目对其中 21 个文件的局部改动和上游许可证。在已有 DAAAM 运行环境中可选择把该目录作为 editable 安装。该副本已包含 DAAAM 补丁。

```bash
python -m pip install -e mapping/upstream/DAAAM
```

| 上游工程 | 基础提交 | 本项目的增量 |
| --- | --- | --- |
| [DAAAM](https://github.com/MIT-SPARK/DAAAM) | `159f8daf1cf508b316c813890bdc164626842ff4` | [DAAAM.patch](../../../archive-backup/upstream-patches/DAAAM.patch) |
| [Hydra](https://github.com/MIT-SPARK/Hydra) | `f9fc834b07f1c9d3207fee674747f17c41a75262` | [Hydra.patch](../../../archive-backup/upstream-patches/Hydra.patch) |
| [Khronos](https://github.com/nicogorlo/Khronos) | `3b961d6c6b43ef7a351c103190e3aec21ae8cb95` | [Khronos.patch](../../../archive-backup/upstream-patches/Khronos.patch) |
| [Spark-DSG](https://github.com/MIT-SPARK/Spark-DSG) | `39f1c2e28789620c968aa44d35d2938616385e32` | 按该提交构建 |
| [config_utilities](https://github.com/MIT-SPARK/config_utilities) | `1df5f6b5444f8823232cfdb1cef69c2bd41ada96` | 按该提交构建 |

补丁目录也包含用于原生工作区的 [pose_graph_tools](../../../archive-backup/upstream-patches/pose_graph_tools.patch) 和 [Spatial-Hash](../../../archive-backup/upstream-patches/spatial_hash.patch) 构建适配，以及对应的上游许可证。两份补丁的基础提交分别是 `965dfe864487be9040195c598fd89718563c348c` 和 `8045892f34978d78870d806a50f8e5aefdbe52fc`。原生安装的包和依赖见 [DAAAM 安装说明](../../../mapping/upstream/DAAAM/INSTALL.md)。

在项目根目录执行。示例假定上游目录已检出到表中的提交。

```bash
patch_dir="$PWD/archive-backup/upstream-patches"
git -C "$HOME/DAAAM" apply --check "$patch_dir/DAAAM.patch"
git -C "$HOME/daaam-ws/src/hydra" apply --check "$patch_dir/Hydra.patch"
git -C "$HOME/daaam-ws/src/khronos" apply --check "$patch_dir/Khronos.patch"
git -C "$HOME/DAAAM" apply "$patch_dir/DAAAM.patch"
git -C "$HOME/daaam-ws/src/hydra" apply "$patch_dir/Hydra.patch"
git -C "$HOME/daaam-ws/src/khronos" apply "$patch_dir/Khronos.patch"
```

## 复跑原生入口

先准备 [原生插件](../../history/261130-full-resolution/原生插件编译.md)、已构建的 DAAAM/Hydra/Khronos 运行环境、模型和已预处理的 RGB-D 与运动掩码。历史脚本使用本机 Python 虚拟环境、Hydra 工作区路径、模型与标定配置。跨机器复现时应把 `config/pipeline.yaml` 的路径及运行器里的 DAM 验证文件路径改成实际位置。全尺寸实验使用独立安装的 `daaam-runtime/recovery-quality-20261110/native/lib/libkhronos.so`。

在配置目录缺少伪语义标签表时，通过原有生成器补齐。下面运行短段并生成原生 `map/dsg.json`，将 GPU 编号和输入目录设为本机值。

```bash
python mapping/scripts/generate_labelspace.py
python mapping/run_261130.py \
  --dataset /path/to/rgbd-dataset \
  --motion-evidence-dir /path/to/motion-masks \
  --output /tmp/daaam-native-short --max-frames 180 \
  --cv-gpu 1 --grounding-gpus 4,5 --skip-postprocess
```

如需层次图和语义摘要，可在准备好后处理环境时去掉 `--skip-postprocess`。现有入口从 `daaam-runtime/performance-completion-20261030/native-build/` 调用 `cluster_places` 和 `build_hierarchy`，并从同级目录读取 [`building-only.yaml`](../../../mapping/config/building-only.yaml)。工具源码在 [native_scene_tools/](../../../mapping/native_scene_tools/)。完整实验记录见 [261130 全尺寸建图](../../history/261130-full-resolution/README.md)。
