# 园区 4D 记忆与问答 v2

首页沿用已发布的两期巡检页面，可以按期查看 2026-08-13 与 2026-08-27 的地图、轨迹、物体、事件和审核内容。新增的记忆问答读取独立 `master_memory.sqlite3`，可以从回答定位到地图点和原图。其余期次的准入与定位结果在 `audit/`。实施步骤、实测数值与验收状态见 [执行记录](执行记录.md)。

## 打开查看器

在本目录运行。项目现有环境的 Python 是 3.12。

```bash
park_python=/home/jialianzheng/.venvs/daaam/bin/python
"$park_python" -B viewer/serve_viewer.py
```

浏览器打开 [4D 记忆查看器](http://127.0.0.1:8783/)。如果通过 VS Code Remote SSH 使用远程工作区，先在「端口」面板转发 `8783`，再打开面板给出的本地地址。[远程访问说明](viewer/README.md)

点击期次栏的「记忆问答」可输入“大巴有什么变化”“08-13 和 08-27 两期有什么变化”，也可选实体后追问。结果附来源期次、地图点及原图卡。点击「录制验收」可查看 26 期的准入、定位和入库情况。

点击同一期次栏的「全帧重建地图」可查看通过几何核验的全分辨率加权结果并下载完整 PLY。「快速重建试验」显示抽帧、半分辨率的试验结果及待复核语义候选。原巡检页提供历史网格、物体、事件和原图证据。[全帧重建与质量对照](fast-remap/quality-restored/执行记录.md)

本机 Qwen 可作为补充。启动服务前设置 `PARK_MEMORY_VLM_URL=http://127.0.0.1:8799/v1/chat/completions` 以启用原图细查，设置 `PARK_MEMORY_AGENT_URL` 为同一地址以启用自然语言 Skill 选择。具体工作流、P01–P13 的字段和 CLI 示例见 [检索与问答](检索与问答.md)。

## 检索与核验

```bash
"$park_python" -B skills.py '08-13 和 08-27 两期有什么变化？'
"$park_python" -B retrieval.py P02 '{"fields":{"class_name":"bus"}}'
"$park_python" -B ledger.py counts
"$park_python" -B verify_v2.py
(cd backup && sha256sum -c SHA256SUMS)
```

`retrieval.py` 同时接受工具编号和工具名。多步程序在同一个 `Retrieval` 实例内调用 `call(tool, query, scope, output_format)`。先用 `collection` 取得 `result_set_id`，下一步在 `scope` 使用句柄。`focused` 返回有限明细和 `evidence_refs`。图片检索 P09/P10 的 CLI 使用 `--image` 读图。

## 重跑与入库

```bash
"$park_python" -B ingestion.py
"$park_python" -B localization.py --device cuda:0 build
"$park_python" -B lidar_localization.py build
"$park_python" -B localization.py --device cuda:0 replay 20260814_094002 --limit 360
"$park_python" -B audit_full_replays.py
"$park_python" -B review_worker.py --limit 10
```

底图构建命令会重新生成本目录的索引。GPU 可以通过 `CUDA_VISIBLE_DEVICES` 绑定。所有采集输入由现有录制和历史解包产物提供。单次回放的 `localized` 状态只表明该帧通过了定位器的数值门槛。全程轨迹还要单独验收覆盖、参考坐标、错误闭环与失锁片段。

获验收的感知包可用 `admit_perception.py <感知报告> <定位复核> <RGB-D 目录>` 预览入库清单，附 `--commit` 提交至账本。定位复核记录同一期 `session_id`、`perception_sha256`、`localization` 和完整巡检确认。`localization` 包含 `accepted`、`map_version`、`method`、`median_residual_m` 和 `T_master_from_session`。已经在 `map_v1` 的位姿使用单位变换，并在复核记录中保留坐标来源。可直接用 `ledger.py apply-session <清单>` 重放同一期。`ledger.py decide` 支持 `accept`、`reject` 和身份确认 `same`。审核记录含模型意见和人工决定。`index_confirmed.py <期号>` 为审核已接受的新实体异步生成 CLIP/T5 冷索引。

### 处理新一期与检查入口标牌

新一期用当前代码生成感知报告。下例从已导出并对齐的 RGB-D 开始，采用视觉定位分支。将变量换成实际的录制 ID、导出目录和审定清单。其他定位分支同样需要供感知使用的 `map_v1` 相机位姿。[定位分支与复现](audit/感知与定位.md)

```bash
park_session=YYYYMMDD_HHMMSS
park_rgbd=/path/to/recording/rgbd
park_output="audit/new-visits/$park_session"
mkdir -p "$park_output"
park_frames=$("$park_python" -c 'import json,sys; from pathlib import Path; print(len(json.loads((Path(sys.argv[1])/"timestamps.json").read_text())))' "$park_rgbd")
"$park_python" -B localization.py --device cuda:0 replay "$park_session" \
  --source "$park_rgbd" --limit "$park_frames" --stride 1 --output "$park_output/poses.ndjson"
"$park_python" -B perception.py --weights models/yolo11m-seg.pt --device 0 replay \
  "$park_session" "$park_rgbd" --visual-poses "$park_output/poses.ndjson" \
  --limit "$park_frames" --output "$park_output/tracks.json"
```

`perception.py replay` 默认对两个已登记的入口标牌组分别做局部重检，并在 `tracks.json` 写出 `entrance_sign_reviews`。两个回放显式传入全程帧数，覆盖路线后段和回程。位置可信时，每块牌至少需要两个独立视角，组图要有同框证据。入库前逐组看 `status`、成员落点和原帧。`verified` 可更新当期组观测，`partial` 或 `unobserved` 保留既有已核实观测并记待核。入口范围内尚未核实的普通可移动标牌候选留在该组的候选证据中，由同组复核处理。[两个点位及历史验收](执行记录.md#9-入口标牌修正与新一期接入)

定位和感知复核完成后，用 `admit_perception.py "$park_output/tracks.json" "$park_accepted_review" "$park_rgbd"` 预览，再附 `--commit` 写入。预览时核对两个点位的报告。需要补证时可先回读遗漏路段，复核同框、成员身份、逐帧落点和遮挡，再提交本期定稿。已提交记录按原清单重放可幂等通过，更换输入的重放会被拒绝。待核状态记录在组的观测历史。新入库录制可在 [动态查看器](http://127.0.0.1:8783/workspace) 选择，巡检首页和 8766 仍使用独立发布的两次录制视图。

新一期的正向物体观测必须有同一期可读取的原始 RGB 帧，以及落在该帧像素范围内的目标框。主证据不可用时，入口尝试轨迹内已有的其他原图和目标框。仍缺证据时，预览和入库会列出待补证的轨迹 ID，复核候选也必须通过相同检查才能成为正式观测。普通物体组的缩略图采用已观测的代表成员，并保留各成员各自的框和原图。入口标牌组另外校验同框图和成员原图。

人物入库和查询均默认关闭。`person_memory.py` 接收同一期经跟踪的人物框、地图位置、可见关键点标注以及已确认的事件 ID。配置本机 SCRFD、3D 关键点和 ArcFace ONNX 权重后，可显式运行 `--enable-person-memory`。只有符合门槛的轨迹才形成匿名人物 ID 和人物图边。HTTP 页面以 `--allow-person-search` 显式开启匿名人物元数据查询，人脸向量留在冷库本机文件中。

### 从视频提取物体证据和单期事件

在仓库根目录运行下例，从 08-27 的 RGB-D 重新生成物体轨迹和人物检测。回放使用已审定位姿隔离感知误差，产物保存到独立目录。档案草稿保留原始帧、目标框、各视角的观察依据及待核的地图位置。人物事件直接读这次新提取的人物框，多帧画面支持后才标识交互。

```bash
park_python=/home/jialianzheng/.venvs/daaam/bin/python
park_gaijin=new-system/261202-gaijin
park_v2="$park_gaijin/261210-park-memory-v2"
park_stage4="$park_gaijin/261208-cross-session-memory/stage4/build_session_events.py"
park_session=20260827_151638
park_rgbd="daaam-runtime/multi-session-20261031/datasets/$park_session"
park_align="$park_gaijin/verification/phase1-gdino-sam2/align-0827-to-0813.json"
park_output="$(mktemp -d /tmp/park-evidence-replay.XXXXXX)"

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1 \
  "$park_python" -B "$park_v2/perception.py" --backend grounding-dino-sam2 --device 0 replay \
  "$park_session" "$park_rgbd" --historical-alignment "$park_align" --start 5340 --limit 85 \
  --output "$park_output/tracks.json" --humans-log "$park_output/humans.ndjson"
"$park_python" -B "$park_v2/describe_tracks.py" "$park_output/tracks.json" "$park_rgbd" \
  --output "$park_output/dossier-drafts.json"
"$park_python" -B "$park_stage4" human-review --strict-human-events --session-id "$park_session" \
  --dataset "$park_rgbd" --align-json "$park_align" --humans-log "$park_output/humans.ndjson" --output "$park_output"
"$park_python" -B "$park_stage4" humans --session-id "$park_session" --dataset "$park_rgbd" --output "$park_output"
```

该片段覆盖 08-27 的扶门事件。`human-review.json` 保存各帧判定，`human-events.json` 保存事件和原图证据。全期回放从帧 0 开始并显式给出完整帧数。车辆分支用同一录制和配准运行 `vehicles`。两支都有全期产物后可用 `combine` 汇总。`dossier-drafts.json` 中描述冲突、缺少独立视角和仅有截断视角的记录都留待复核。
