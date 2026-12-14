# DAAAM 性能优化、语义分层与本地问答实验

本目录与原始全段地图分开保存。当前原几何地图仍采用相机 RGB-D VO + 离线回访约束，不使用雷达/本体位姿，无真值精度验证。

- `semantics/clustered_dsg_with_summaries.json`：原完整地图的语义补充版；2,388 个可通行地点、5 个自动语义区域、1 个建筑容器。自动区域不是经验证的真实房间，建筑容器不是识别出了一栋真实建筑。
- `semantics/map-viewer.html`：可直接下载打开的分层地图。新增地点、区域、建筑显示与悬停说明。
- `semantics/region_summaries.json`：已验收的受限提取式摘要，文本来自已有对象描述。`*-rejected-*` 是幻觉失败样例，不能作为有效结果。
- `semantics/retrieval-smoke-hybrid.json`、`http-query-validated-smoke.json`：已有检索/受限问答验证。Qwen3-4B 已部署，9 项本地/HTTP 冒烟检查通过；见 `local-qwen3-validation.json`。
- `full-fast-v9/summary.json`：全段 5,997 帧性能结果：稳态 8.726 FPS，含启动/语义等待/保存 912.8 秒。未计离线 VO/回访与后处理，尚未稳定复现论文 10 Hz。语义请求仍有 14 项未匹配，不能说全部完成。
- `gpu-job-summary.json`：该建图作业进程树的显存采样峰值 GPU0 4,152 MiB、GPU1 11,368 MiB、GPU4 11,670 MiB；不含其他用户任务、独立检索/LLM 服务。2 秒采样不是分配器峰值。
- `native-throttle-odd/report.json`：只用于几何隔离验证，151 输入全部融合；12.81 Hz 不是完整 DAAAM 吞吐。
- `end-to-end-streaming-v10/`：下一轮短段测试；所有输入参与融合，场景图/网格约 5 Hz 输出。与论文配置有差异，必须单独说明。
- `qwen3-download-job.json`、`logs/qwen3-gguf-download.log`：官方 Qwen3-4B Q4_K_M 权重下载日志；已完成 SHA256 校验并启动 GPU3 本地服务。

问答服务仅监听服务器本机 `127.0.0.1:8766`。自己电脑执行：

    ssh -p 2222 -N -L 8766:127.0.0.1:8766 jialianzheng@10.29.0.54

然后浏览器打开 http://127.0.0.1:8766 。`query-service.json` 保存服务 PID 和日志。不要把模型输出的常识当成地图事实；坐标必须来自对应对象节点。

优化涉及：ROI 深度/轮廓计算、批量 ReID 裁剪、FP16 视觉模型、RGB-D 预取、视觉与 Hydra 重叠、Hydra 前后端并行、有界队列背压、DAM 双工作进程批量与空闲残批刷新。快速配置把图像缩至 640×360、体素改为 0.25 米，牺牲部分细节；当前使用多张 RTX4090，不是论文的单 RTX5090 同条件复现。

重现配置和命令见 `full-fast-job.json`、`streaming-job.json`、各输出 `config.yaml`；全部日志在 `logs/`。更详细的历史说明见上级《DAAAM完整流程与地图查看指南.md》。

更新：`full-streaming-v11/summary.json` 全段 5,997 帧全部融合，稳态 **9.314 FPS**，总作业 **807.3 秒**，语义未匹配 **0**。请求提交到描述中位 5.35 秒 / p95 7.98 秒 / 最大 10.00 秒；首次观察到描述中位 9.72 秒 / p95 23.16 秒。GPU0/1/4 作业进程采样显存峰值 4152/10478/11368 MiB。后续 512×288 全段测试见 `full-streaming-512-job.json`。

本地模型验证后显存快照约 4030 MiB，独立 CLIP 检索进程约 1092 MiB；不是分配器峰值。服务重启：`source daaam-runtime/activate.sh` 后执行 `python daaam-tools/start_scene_services.py`。

最终全段 v12：`full-streaming-512-v12/summary.json`，5997/5997 帧融合，稳态 **11.9915 FPS**、总作业 **647.51 秒（10.79 分钟）**，未匹配语义请求0。配置512×288、0.25米体素、场景图约5Hz、三张4090；不含VO与区域后处理。交互地图位于该目录 `map-viewer.html`，用于和原几何图比较，不是当前问答的分层图。

严格单卡 v14：仅GPU5，1200/1200帧，稳态12.760 FPS，作业进程显存采样峰值11862 MiB，语义收尾0未匹配；只验证前120秒，不代表单卡全段。请求到描述p95 12.05秒，仍有语义延迟长尾。源配置与结果：`single-visible-gpu-job.json`、`single-visible-gpu-512-v14/summary.json`。
