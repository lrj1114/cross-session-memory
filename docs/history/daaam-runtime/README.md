# 独立 DAAAM 运行环境

详细的地图查看方法、数据处理原理、复现命令和限制说明见
[《相机 RGB-D 录制运行 DAAAM：实验汇报与地图查看指南》](DAAAM完整流程与地图查看指南.md)。

当前全段实验已完成，结果在 `full-recording-20261029/map/`，但存在约 37.03 米的首尾未闭合问题，定位质量尚未通过。最新帧数、显存、耗时与全段复现命令见上面的主汇报；本 README 下方的 600 帧命令与结果为首轮 60 秒历史实验。

环境和数据都位于 `/home/jialianzheng`，未修改系统 Python、CUDA 驱动或其他用户环境。

## 激活与重跑

```bash
source /home/jialianzheng/daaam-runtime/activate.sh
python /home/jialianzheng/daaam-tools/run_realsense_daaam.py \
  --max-frames 600 \
  --output /home/jialianzheng/daaam-runtime/output/my-new-run
```

输出目录必须是新目录。首次结果使用 `output/daaam-realsense-60s`。
任务在前台运行，关闭终端前应使用 tmux 或独立后台进程。

## 组成

- Python 环境：`~/.venvs/daaam`，Python 3.12、PyTorch 2.9 / CUDA 12.8。
- C++ 依赖环境：`daaam-runtime/env`，由用户目录中的 micromamba 管理。
- 原生源码、编译、安装：`~/daaam-ws/{src,build,install}`。
- DAAAM 源码：`~/DAAAM`；ROS 配置源码：`~/DAAAM-ROS`。
- 本次使用独立的非 ROS 入口，原生 Hydra/Khronos/Spark-DSG 均从源码构建。
- 分割和跟踪在 GPU 0；本地 DAM 描述模型在 GPU 1。
- PyTorch/CUDA Python 包由本机已验证的安装独立复制而来，记录在
  `local-torch-provenance.json`；之后不依赖原环境。

本次选择 FastSAM + 通用 CLIP ReID + DAM，不启用 TensorRT、其他 SAM 后端或
Perception Encoder。依赖版本记录见 `requirements-runtime.txt` 和最终 freeze 文件。

## 权重

- FastSAM-x：`~/DAAAM/checkpoints/fastsam/FastSAM-x.pt`。
- 通用 CLIP ReID：`~/DAAAM/checkpoints/reid_weights/clip_general.pt`，按上游
  vanilla CLIP 导出方式生成 PyTorch state_dict，使用已校验的 OpenAI ViT-B-16。
- DAM-3B：`~/DAAAM/checkpoints/dam/DAM-3B`，固定 revision
  `0797bedd98d645cd021379a4661ee233da279bba`。
- DAM 所有 safetensors 的 SHA256 均与官方仓库 LFS SHA256 比对，记录在权重目录下的
  `download-verification.json`；CLIP 的校验记录在 `models/clip-verified`。
- 权重原有许可证保留在各自源码和模型目录中。

来源：
https://github.com/MIT-SPARK/DAAAM
https://huggingface.co/nvidia/DAM-3B
https://github.com/ultralytics/assets
https://github.com/openai/CLIP

## 输入数据

使用录制的前约 60 秒，600 组 RGB-D，约 10 Hz：`data/realsense-60s`。
相机位姿来自前一步独立 RGB-D 视觉里程计；不使用雷达点云或本体轨迹。
颜色和深度已对齐，利用 SDK 的实际畸变模型去畸变，深度单位为米。
原始相机时间戳由扩展后的 ImageSequenceDataset 读取。

世界坐标只做了名义轴变换（x 前、y 左、z 上），尚未用 IMU 对齐重力。
相机 VO 没有回环或全局优化，因此结果是试验地图，不能作为已验证的测绘结果。
整段约十分钟录制尚未在此运行中处理。

## 输出

本次验收：600/600 帧融合成功，网格 41,167 个顶点、57,770 个三角面；原生对象层
58 个节点均写入了描述，描述文件共有 155 条有效描述。另有 193 条自动 unknown
记录，不能计作模型描述。语义队列已空，但有 2 条请求记录未匹配到结果，报告中
保留了该状态。地点、房间、建筑层在此次运行中为空，当前成果是网格和对象层。

- `hydra_output/backend/mesh.ply`：RGB 三维网格，可用 MeshLab 或 CloudCompare 打开。
- `dsg.json`：应用 DAAAM 描述修正后的场景图。
- `corrections.yaml`：物体描述和时间信息。
- `background_objects.yaml`：未进入原生对象层的对象记录。
- `end-to-end-report.json`：处理帧数、原生融合成功数和语义队列排空状态。
- `object-descriptions.csv`：58 个三维物体节点的位置和描述，便于直接检查。
- `map-preview.png`：地图预览；`map-viewer.html`：可离线旋转、缩放的地图。

可重新导出预览：

```bash
source /home/jialianzheng/daaam-runtime/activate.sh
cd /home/jialianzheng/daaam-runtime
python ~/daaam-tools/render_map.py \
  output/daaam-realsense-60s/hydra_output/backend/mesh.ply \
  --output output/daaam-realsense-60s/map-preview.png \
  --title 'DAAAM: first 60 seconds' \
  --dsg output/daaam-realsense-60s/dsg.json
python ~/daaam-tools/view_map_html.py output/daaam-realsense-60s
```

上述相对路径应在 `~/daaam-runtime` 下运行。
CLIP/T5 查询嵌入和后续房间总结不在本次地图生成阶段计算。

## 适配修复

- 原生依赖：glog CMake 查找方式，较新编译器所需的 cstdint 显式包含。
- Python：spawn worker 的循环导入、标准 CUDA 设备字符串的跟踪器传递。
- 数据加载：实际时间戳支持。
- Hydra：保持插件和其原生对象相同的生命周期，删除 ROS 专用可视化 sink。
- 描述模型：为首轮实验提供可配置的输出长度（128 tokens）。

`reproducibility/` 保存源代码 revision、必要源码差异和环境清单。
`geometry-validation` 和 `geometry-60s` 是没有语义推理的底层检查，不应与完整结果混淆。
