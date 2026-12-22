# 新区域事件账本与 QA 同步

**2026 年 12 月 21 日更新**　[当前地图与实物计数](当前园区地图与实物计数.md)已上线。[巡检总览与问答合并验收](巡检总览与问答合并验收.md)记录了 C2 路锥误报修正、期次选择、问答解释和现场检查。8766 已使用合并索引，原扩图库和复核库保留供对照。

## 数据从哪里来，应该把哪个库交给 QA

第 8 期在原底图 P10 标牌·消防柜段附近发现一条支路。第 4596 至 4786 帧连续 191 帧超出原有地图覆盖，第 4932 帧回到已知区域并确认对齐，新增 39 个关键帧和 11,493 个点。第 20 期的第 4607 至 4627 帧再次匹配到同一区域，保留复访事件。两次记录共用 `area:20260818_164820:004596`。这里的帧号从 0 开始。

- 第 8 期的[事件与帧段](../../../realtime/runs/patrol-expanded/20260818_164820/live/exploration/events.json)、[第 4722 帧证据](../../../realtime/runs/patrol-expanded/20260818_164820/live/exploration/004722.jpg)、[更新后的底图清单](../../../realtime/runs/patrol-expanded/20260818_164820/live/exploration/map_index/manifest.json)。
- 第 20 期的[事件与匹配关键帧](../../../realtime/runs/patrol-expanded/20260827_105939/live/exploration/events.json)、[第 4627 帧证据](../../../realtime/runs/patrol-expanded/20260827_105939/live/exploration/004627.jpg)。

下列路径均相对于 `/home/jialianzheng/park-memory`。**续建图读 `ledger.sqlite3`，QA 服务的 `--qa-db` 读 `memory.sqlite3`。** 两个库的用途不同。

| 用途 | 路径 |
| --- | --- |
| 原始第 1 至 26 期连续账本，只读输入 | `realtime/runs/patrol-08-26/20260914_111154/live/memory.sqlite3` |
| 原始定位底图，只读输入 | `realtime/map_index/` |
| 第 8 期输出的扩展底图 | `realtime/runs/patrol-expanded/20260818_164820/live/exploration/map_index/` |
| 期次顺序 | `realtime/runs/patrol-expanded/all.txt` |
| 各期正式轨迹与时间戳 | `realtime/runs/patrol-expanded/<session_id>/live/{poses.ndjson,timestamps.json}` |
| 各期扩图、待核候选和父图版本 | `realtime/runs/patrol-expanded/<session_id>/live/exploration/{events.json,summary.json}` |
| 当前实物与停车区复核版账本，截止第 26 期 | `realtime/runs/patrol-current/parking/ledger.sqlite3` |
| 8766 正在使用的合并问答索引 | `realtime/runs/patrol-current/memory.sqlite3` |
| [停车区与规律摘要](两轮车停车区与巡逻规律.md)及当前校验值 | [release.json](../../../realtime/runs/patrol-current/parking/release.json) |
| 前一版实物清单、校验值与排除项 | [release.json](../../../realtime/runs/patrol-current/fused/release.json) |
| 12 月 19 日的扩图账本 | `realtime/runs/patrol-expanded/ledger.sqlite3` |
| 12 月 19 日的扩图 QA 索引 | `realtime/runs/patrol-expanded/memory.sqlite3` |
| 来源、逐期帧数、地图版本、路径、SHA-256 和问答校验 | `realtime/runs/patrol-expanded/qa-sync.json` |
| 12 月 20 日原片复核索引，保留供回退 | `realtime/runs/memory-multi-26.sqlite3` |
| 当前 8766 问答与纠错日志 | `realtime/runs/qa-history.sqlite3` |

**数据边界**　首期沿用底图 552 个关键帧。第 2 至 26 期使用新版定位、探索和回填得到的逐帧轨迹。原有物体、人物、车辆、物体组和关系保留历史身份与坐标，不把第 10、11、13 期各自重跑的独立分支拼接进来。旧证据没有按新轨迹重新关联，不能据此声称物体定位和事件定位都已经重算。QA 的历史观测和事件带有 `position_source=historical_ledger`，前端在记录和证据弹窗标注“历史坐标”。合并版保留以上数据边界，另隔离了误识别的长椅框及派生告警。

## 12 月 19 日扩图基线的验收结果

2026 年 12 月 19 日已在独立目录完成建库及网页实测。当日 8766 尚未切换。下表中的短号和摘要只对应当时的扩图基线。 下方截图取自临时本机服务。该服务验证后已退出。存档目录 `before-anchor/` 只供对照。

| 验收项 | 结果 |
| --- | --- |
| 期次及轨迹 | 第 1 至 26 期连续且唯一，网页显示 26 条轨迹。第 2 至 26 期逐帧记录 159,047 条，其中最终定位 158,503 帧 |
| 轨迹与区域 | 逐一核对 51,075 个新版轨迹显示点，加上首期 552 个关键帧，共 51,627 个视角。核对 286 条分区到访统计，只有第 11 期的 P02 未记录到访 |
| 历史证据 | 原有 1,750 个事件短号保持不变。与原 QA 库比较，1,750 条事件和 1,896 条物体观测的坐标、证据引用均相同 |
| 新区域 | 第 8 期 E1751 首次扩图，第 20 期 E1752 复访。QA 共 1,752 条事件，两条新引用都能在 Firefox 定位地图并打开证据原图 |
| 断流分段 | 共核对 26 处轨迹断点。第 22 期在 4397、4434、4479、4827、4863 帧前各有一次超过 0.5 秒的时间间隔，五处均未跨段连线 |

第 22 期采用最终补跑结果，已核对该期 `runtime.json` 中的定位代码 SHA-256 与构建时文件一致。各期采用的代码版本以各自的 `runtime.json` 为准。正式产物的 SHA-256 如下。

| 文件 | SHA-256 |
| --- | --- |
| `ledger.sqlite3` | `5f0caafcfc7ffc7d2d07e91f93c7db96fb7933ad0608da46671778e524bdd0b9` |
| `memory.sqlite3` | `6e12f0a264c0d4c3232fd9b0b0ec443c71583c1962f18f489dbede5c318b0104` |

[建库与来源清单](../../../realtime/runs/patrol-expanded/qa-sync.json) · [轨迹、分段和旧证据核对](../../../realtime/runs/patrol-expanded/qa-route-audit.json) · [Firefox 与问答结果](../../../realtime/runs/patrol-expanded/qa-browser/check.json) · [网页答复截图](../../../realtime/runs/patrol-expanded/qa-browser/answer.png) · [第 8 期证据定位](../../../realtime/runs/patrol-expanded/qa-browser/map-E1751.png) · [第 20 期证据定位](../../../realtime/runs/patrol-expanded/qa-browser/map-E1752.png)

## 事件怎样进入账本和检索库

1. [探索模块](../../../realtime/exploration.py)在满足回环对齐和地图扩展条件后写出 `new_area`。首次扩图的 `metadata.status` 为 `confirmed`，再次定位到已扩展区域为 `revisit`。按 `area_id` 去重统计区域，按 `event_id` 保留每次证据。候选和单纯失锁只保存在探索报告里。几何确认与人工审核独立，`human_review=pending` 表示等待人工核图。
2. [账本写入](../../../realtime/area_events.py)将事件写入 `events` 和 `details_json`。保留帧段、确认帧、证据图、父图版本和新图版本。相同事件重复提交不会重复计数或覆盖人工复核，内容冲突会报错。人物和车辆重放不能修改这类事件。在线增量模式另在 `live_map.json.area_events` 展示，活动计数保持独立。
3. [账本结构](../../../realtime/backup/schema.sql)中的 `session_poses` 以期次和帧号为主键，保存时间戳、状态、算法和最终 4×4 位姿。未定位帧保留空矩阵值。要核对当时能否实时定位，请查各期的 `poses_live.ndjson`，最终回填轨迹只用于复盘。原 `sessions.map_version` 表示坐标基准。新底图版本、父图、绝对路径和轨迹散列写入 `sessions.metadata_json.localization_replay`，后续增量建图按所选历史读取最新底图。
4. [多期索引构建](../../../realtime/build_multi_memory.py)从逐帧轨迹统计 `coverage`，只计入已定位且落入原分区的帧。QA 地图的 `View` 每五帧取样，另保留地图锚点和连续轨迹的首尾点。遇到失锁，或相邻原始帧时间戳相差超过 **0.5 秒**，索引会把下一段首点标为 `segment_start`，网页按 `route_breaks` 分段绘制。这样即使断流前后都成功定位，也不会用直线跨过缺失的路段。没有定位点的区域只能说未记录到访。原来的 11 个分区边界保持不动，新区域单列，最近的底图关键帧只提供方位参照。
5. [QA 服务](../../../realtime/web/qa_service.py)对新区域、轨迹覆盖的纯文本询问直接查账本生成的索引，可在本地模型离线时回答。其他问题沿用原有引擎。事件在检索库中为 `kind='Episode'`、`class_name='new_area'`，普通 P02 可筛选 `area_id`、`area_status` 或 `map_revision`。多期工具可传 `event_type="new_area"`。网页图层菜单中可切换“新区域探索与复访”，点击引用会定位证据点，右侧只列出同一个 `area_id` 的历史。

## 扩图基线的重建和核验

网页下方的期次图例可以单击切换单条轨迹。按住 Shift 点击某一期可单独查看，再按住 Shift 点击同一期恢复全部。选中新区域事件时会突出该期轨迹。

从项目根目录运行。首次正式构建使用下面的命令。[同步脚本](../../../realtime/sync_exploration.py)只读打开历史源库，在新副本中迁移表结构。所有期次、输入时间戳、地图版本链、新区记录与底图成员都须对应。脚本还会逐行比较历史实体、观测、边和原事件，并校验新账本与 QA 索引的关联。目标库或报告已存在时不会覆盖。

```bash
cd /home/jialianzheng/park-memory
PY="$HOME/.venvs/daaam/bin/python"
RUN="$PWD/realtime/runs/patrol-expanded"
"$PY" realtime/sync_exploration.py --runs "$RUN"
```

已有产物用只读核验。要复现整套构建，可另传 `--out "$RUN/qa-rebuild-01"`，下游路径随之调整。

```bash
"$PY" realtime/sync_exploration.py --runs "$RUN" --verify-only
"$PY" realtime/park_qa.py --db "$RUN/memory.sqlite3" '有哪些新区域，哪一期发现或复访？'
"$PY" realtime/park_qa.py --db "$RUN/memory.sqlite3" '第 11 期到过哪些区域？'
"$PY" realtime/park_qa.py --db "$RUN/memory.sqlite3" '哪些期到过区域 02？'
"$PY" realtime/verify_exploration_qa.py --db "$RUN/memory.sqlite3"
```

[网页核验脚本](../../../realtime/verify_exploration_qa.py)会在临时空闲端口启动本机服务，用临时问答库和复核库校验地图、回答、事件编号、坐标、证据图片与快照散列，然后退出。加上 `--browser-dir "$RUN/qa-browser-01"` 可用 Firefox 和 geckodriver 自动点开每个引用、核对原图并把截图保存到新目录。

若仅需要从**已经含有改进轨迹和事件**的账本刷新索引，可运行下列命令。重建会替换 `--out` 指定的索引，因此用单独的新文件名验证后再切换。

```bash
"$PY" realtime/build_multi_memory.py --ledger "$RUN/ledger.sqlite3" --out "$RUN/qa-candidate.sqlite3"
"$PY" realtime/verify_exploration_qa.py --db "$RUN/qa-candidate.sqlite3"
```

## 复现当前合并版

保留 `patrol-expanded` 和 `memory-multi-26.sqlite3` 两份输入。用[合并脚本](../../../realtime/prepare_patrol_release.py)在新的空路径构建。脚本会核对历史帧、框和事件 ID，保留账本的只追加约束，检查复核包摘要和变更范围。单独用扩图账本新建索引会缺少 126 条原片补录。

```bash
PY="$HOME/.venvs/daaam/bin/python"
RUN="$PWD/realtime/runs/patrol-current"
"$PY" realtime/prepare_patrol_release.py --out "$PWD/realtime/runs/patrol-verify-copy"
"$PY" realtime/verify_exploration_qa.py --db "$RUN/memory.sqlite3"
```

## 在 8766 之外试用

启动独立本机实例，打开 [预览页](http://127.0.0.1:18766/guide/qa.html)。使用不同的日志库，试问不会混入已有问答历史。按 Ctrl+C 停止这个预览进程。

```bash
"$PY" -u realtime/web/serve_temporal_scene.py --static --port 18766 \
  --qa-db "$RUN/memory.sqlite3" --qa-log "$RUN/qa-preview.sqlite3" \
  --v4-review-db "$RUN/preview-annotations.sqlite3"
```

## 正式切换与回退

本机已完成切换。以下为后续重启步骤。当前正式进程使用端口 8766 和本机 8799 模型。正式切换同时需要载入新版 Python 代码和新索引。先核对端口占用与进程参数，在维护窗口停止对应的旧网页进程，保留模型服务和问答日志。

```bash
ss -ltnp '( sport = :8766 )'
ps -eo pid,args | grep '[s]erve_temporal_scene.py'
export PARK_VLM_URL=http://127.0.0.1:8799/v1/chat/completions
export PARK_VLM_MODEL=Qwen2.5-VL-7B-Instruct-Q4_K_M
export DAAAM_QA_CLIP_DEVICE=cuda:2
QA_DB="$PWD/realtime/runs/patrol-current/memory.sqlite3"
"$PY" -u realtime/web/serve_temporal_scene.py --port 8766 \
  --index-root "$PWD/daaam-runtime/improvements-20261102/multimodal-index" \
  --qa-db "$QA_DB" --qa-log "$PWD/realtime/runs/qa-history.sqlite3"
```

打开 [正式问答页](http://127.0.0.1:8766/guide/qa.html)，强制刷新并新建对话。核对期数、扩图与复访记录，打开引用检查原图。可从另一终端对比 `/api/qa/map` 的 `snapshot` 与本地索引 SHA-256，避免读错数据库。

```bash
sha256sum realtime/runs/patrol-current/memory.sqlite3
curl -fsS http://127.0.0.1:8766/api/qa/map | "$HOME/.venvs/daaam/bin/python" -c \
  'import json,sys; d=json.load(sys.stdin); print(d["snapshot"],len(d["sessions"]),sum(bool(s["route"]) for s in d["sessions"]))'
```

如需回退到实物复核前的快照，可把上述 `QA_DB` 改为 `"$PWD/realtime/runs/patrol-current/before-current-state/memory.sqlite3"` 并重启网页进程。原始总览仍在 `realtime/runs/full-0827-v42/live/instances/latest_showcase.html`，将 `technical-guide/latest.html` 的链接指回该文件即可。历史库和日志保留不动。重新发布当前总览用 `"$PY" realtime/sync_current_showcase.py`。

## 下一期如何衔接

### 随录制完成更新问答

从工程根目录运行。新一期使用独立输出目录。下面命令读取当前问答索引记录的来源账本，核对 SHA-256 和各期编号，按上一期的地图修订号自动选择底图。当前会选到第 26 期历史和第 8 期扩展底图。增量、动态前景过滤和探索默认开启。现场接流时可再传 `--follow`。必须保留每期输出目录中的账本、扩展底图和证据。

```bash
PY="$HOME/.venvs/daaam/bin/python"
RUN="$PWD/realtime/runs/patrol-current"
"$PY" realtime/run_realtime.py --dataset "${NEXT_DATASET:?}" --out "${NEXT_OUT:?}" \
  --continue-qa "$RUN/memory.sqlite3" --cache-lost-detections
```

采集结束后，程序从 `$NEXT_OUT/memory.sqlite3` 增量账本重建问答索引，沿用旧复核记录，验证后原子替换指定的问答文件。服务下次取快照时重新读取。第 28 期起继续传同一个 `--continue-qa` 路径，程序读取更新后的 `source_ledger`。不要与手动指定账本、期次、地图或 `--qa-index` 同用。

问答页刷新后可查新一期。正式索引同时调用 `realtime/sync_current_showcase.py`，沿账本中的轨迹路径与校验值追加新期次，生成「最新园区」和「分期对照」。若总览发布失败，可单独执行 `"$PY" realtime/sync_current_showcase.py` 重试。独立试验库不会自动替换正式总览。

### 先在独立目录验收第 27 期

下面是另一种运行方式，保留线上文件。仅适用于以第 26 期为起点。第 28 期以后请改用实际上一期输出账本和相应序号。

```bash
PY="$HOME/.venvs/daaam/bin/python"
RUN="$PWD/realtime/runs/patrol-current"
"$PY" realtime/run_realtime.py --dataset "${NEXT_DATASET:?}" --out "${NEXT_OUT:?}" \
  --reviewed-db "$RUN/parking/ledger.sqlite3" --prior-seq 26 --incremental --dynamic-filter --exploration
"$PY" realtime/build_multi_memory.py --ledger "$NEXT_OUT/memory.sqlite3" \
  --previous-index "$RUN/memory.sqlite3" --out "$NEXT_OUT/qa.sqlite3"
"$PY" realtime/verify_exploration_qa.py --db "$NEXT_OUT/qa.sqlite3"
```

`$NEXT_OUT/memory.sqlite3` 是建图账本，`$NEXT_OUT/qa.sqlite3` 是独立问答索引。录制前检查 [8799 模型服务](http://127.0.0.1:8799/health)。采集后检查 `exploration/summary.json`、`runtime.json`、`activity/zone_review.json` 中的复核、失败和丢弃记录。识别故障、短时遮挡和录制空档均可能漏记事件。
