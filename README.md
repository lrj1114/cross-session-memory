# 园区 4D 跨期记忆巡检

当前版本为 **v4**，以 08-13 为定位底图，完整回放 08-27 的 5,989 帧。运行结果已放回原 8766 网页。[实施与验收说明](docs/current/v4/v4实施与验收.md) 汇总五项改动、复现命令、评测口径、未解决问题与数据目录。

## 两条核心流程

- [首期建图](mapping/) 以 [`run_261130.py`](mapping/run_261130.py) 和 [GroundingDINO + SAM2 入口](mapping/261202-gaijin/run_phase1_gdino_sam2.py) 生成 Spark-DSG 原生场景图。目录包含完整的 [DAAAM Python 源码](mapping/upstream/DAAAM/)、配置和原生插件。[建图和运行依赖](docs/current/v4/DAAAM原生建图与v4.md)
- [跨期更新](realtime/) 从首期底图和审定账本出发，执行定位、物体关联、活动复核、地区聚类和检索。新检出可运行 `python realtime/smoke_demo.py` 验证合成数据的建索引和检索。[v4 运行说明](docs/current/v4/从源码运行.md)

## 查看效果

- [地点与问答](http://localhost:8766/guide/latest.html#memory) 可以点地图或输入“这里有什么物体”“这里发生过什么”“哪里有变化”。[地点 12 的大巴](http://localhost:8766/guide/latest.html?place_id=place%3Amap_v1%3A012#memory) 可查看跨期图像证据。
- [v4 实时识别巡检](http://localhost:8766/guide/latest.html#v4) 在地图下方复核全部 884 条期末轨迹、两轮变化候选和本次重提取的活动及车辆候选，也可看两期的历史事件。可筛选优先复核的 396 条，每张卡片都能保存人工标注。
- [v4 物体错误与复核](docs/current/v4/v4物体错误与复核.md) 可查人工标注汇总、错例和复核记录。
- [两期地图原入口](http://localhost:8766/guide/latest.html) · [26 期视频对比](http://localhost:8766/guide/compare-videos.html) · [v3 历史页](http://localhost:8766/guide/v3-showcase.html)
- [地点截图](realtime/runs/full-0827-v4-reviewed/memory-browser.png) · [轨迹截图](realtime/runs/full-0827-v4-reviewed/tracks-browser.png)

## 本次实测

| 项目 | 结果 |
|---|---|
| 08-27 全期回放 | 当帧定位 94.84%，验证回填后 96.88%，失锁帧进入轨迹 0。实测前端平均 13.87 FPS，P95 耗时 154.49 ms，未达到逐帧 100 ms 保证 |
| 物体 | 期末全部轨迹命中 102/132，召回 77.3%，对审定集精确率 11.5%。优先复核子集命中 94/132，召回 71.2%，精确率 23.7% |
| 跨期关联 | 在 72 个两期共享单体中，与相同历史 ID 关联且距离在 2.8 m 内的数量由 v3 的 55 个提升到期末 60 个 |
| 变化 | 严格一对一匹配下，流式候选 3/4、模型确认 0/4。期末另用 54.9 秒，候选 3/4、模型确认 2/4。原 v3 报告仅按距离计数，按新标准重算为 1/4、0/4 |
| 地点和检索 | 17 个固定地点，332 条物体观测、67 条事件，记录状态和证据可查。自动预测与审定历史分开 |
| 容量 | 按两期数据模拟 30 期，账本与检索库共 117.48 MiB，单地点跨期查询 P95 10.77 ms。另存后续 28 期同等密度的 RGB 和深度图预计新增约 1.02 TiB |

## 直接查询已构建的记忆

从项目根目录执行。当前图索引位于 `realtime/runs/memory-v4.sqlite3`，读取时无须重新运行建图或启动模型服务。

```bash
PY="$HOME/.venvs/daaam/bin/python"
"$PY" realtime/retrieval.py --place 玻璃门入口
"$PY" realtime/retrieval.py --place 区域12 --session 20260827_151638
"$PY" realtime/retrieval.py --place 长椅
```

[实时前端](docs/current/v4/v4实时前端.md) · [跨期对账](docs/current/v4/v4跨期对账.md) · [地区聚类](docs/current/v4/v4地区聚类.md) · [检索工具 P01 至 P11](docs/current/v4/v4记忆检索.md) · [存储压测](docs/current/v4/v4存储压测.md) · [流式验收](docs/current/v4/v4流式验收.md) · [期末验收](docs/current/v4/v4期末验收.md)

## 目录

| 路径 | 内容 |
|---|---|
| [`mapping/`](mapping/) | 首期建图、RGB-D 预处理、场景图后处理与 DAAAM 源码 |
| [`realtime/`](realtime/) | v4 前端、跨期更新、检索、网页服务、测试、模型、定位底图和验收结果 |
| [`docs/`](docs/README.md) | [当前 v4](docs/current/v4/) · [历史版本](docs/history/) · [数据和参考资料](docs/reference/) |
| [`archive-backup/`](archive-backup/) | 旧版代码、工具、实验及仍供旧版展示或复现使用的文件 |
| `data/`、`daaam-runtime/` | 原始与处理后录制、模型、索引和发布产物。VS Code 默认隐藏这些数据目录 |

`new-system/`、`daaam-tools/` 保留为旧路径入口，供已有证据引用、运行脚本和展示页使用。当前网页服务入口为 [`realtime/web/serve_temporal_scene.py`](realtime/web/serve_temporal_scene.py)。
