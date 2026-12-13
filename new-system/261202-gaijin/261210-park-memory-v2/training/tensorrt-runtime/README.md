# TensorRT 10.13.3.9 Linux 推理运行时

本目录包含官方 Python 3.12 x86-64 绑定和 `libnvinfer.so.10`、`libnvinfer_plugin.so.10`、`libnvonnxparser.so.10`。三个库均出现在 TensorRT Python 扩展的 ELF 直接依赖中。运行时约 709 MiB，随附的 `TENSORRT-LIBS-LICENSE.txt` 及 Python 绑定 `.dist-info` 保留原厂许可证。

从 v2 根目录使用现有 DAAAM Python 3.12、PyTorch/Ultralytics 和宿主 CUDA。驱动和 NVIDIA CUDA Toolkit 由宿主提供。当前 `.engine` 以 RTX 4090 和 TensorRT 10.13.3.9 构建。

```bash
park_python=/home/jialianzheng/.venvs/daaam/bin/python
park_trt_runtime="$PWD/training/tensorrt-runtime"
PYTHONPATH="$park_trt_runtime" \
LD_LIBRARY_PATH="$park_trt_runtime/tensorrt_libs:/usr/local/cuda-12.4/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
YOLO_CONFIG_DIR=/tmp/park-v2-yolo-config YOLO_AUTOINSTALL=false \
  "$park_python" -B perception.py \
  --weights training/yolo11m-weak-label/weights/best-fp16.engine --device 0 benchmark \
  ../../261130/dataset-1280x720 ../261208-cross-session-memory/sessions/20260827_151638 \
  --frames 500 --output audit/perception-tensorrt-v2-recheck.json
```

如需重新编译，另行安装 NVIDIA 官方完整 Linux CUDA 12 发布版的 `tensorrt-cu12==10.13.3.9`，按执行明细中 `export-onnx` 和 `export-engine` 复现。

[详细执行与编译方法](../../audit/感知与定位.md) · [库校验清单](../../audit/tensorrt-runtime.sha256) · [随 v2 运行时复测](../../audit/perception-tensorrt-local-runtime.json)
