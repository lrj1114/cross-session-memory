# 园区 4D 跨期记忆巡检

**当前 8766**　[当前园区地图与实物计数](docs/current/v4/当前园区地图与实物计数.md) · [总览与问答合并验收](docs/current/v4/巡检总览与问答合并验收.md) · [下一期续建](docs/current/v4/新区域事件账本与QA同步.md#下一期如何衔接) · [26 道题原片复核](docs/current/v4/qa-eval-q1-q26/Q1-Q26原片复核与验收.md) · [两轮车停车区与巡逻规律](docs/current/v4/两轮车停车区与巡逻规律.md)

**全期定位与扩图**　[复验结果、耗时和续建入口](docs/current/v4/全期重定位复验与新区域建图.md) · [支路发现与复访](docs/current/v4/新区域探索与底图扩展.md) · [动态目标过滤](docs/current/v4/动态目标定位过滤.md) · [修复后的账本与 QA 同步](docs/current/v4/新区域事件账本与QA同步.md)

**在线增量巡检**　[原建图页面](http://localhost:8766/guide/latest.html) · [26 期建图实测与汇总](docs/current/v4/全期跨期在线建图实测.md) · [第 3 至 7 期实测与逐帧记录](docs/current/v4/第3至7期跨期在线建图实测.md) · [录像复测、机器人接入与验收](docs/current/v4/在线增量更新.md)。在「建图期次」按日期和时分查看各次巡检，也可叠加对照。接入机器人时可单独查看[运行中的地图](http://localhost:8769/)。

**V4.1 巡检纠错**　[井盖格栅与首期复核](docs/current/v4/v4.1井盖格栅与首期复核.md) · [护栏与整帧复核](docs/current/v4/v4.1护栏与整帧复核.md) · [前次纠错与遮挡验收](docs/current/v4/v4.1巡检纠错与遮挡验收.md) · [全流程与事件提取](docs/current/v4/v4.1全流程与事件提取.md) · [前版单体重建](docs/current/v4/v4.1单体重建与两期验收.md) · [网页对照](http://localhost:8766/guide/physical-comparison.html)

当前版本为 **v4.1**，以 08-13 为定位底图，完整回放 08-27 的 5,989 帧。运行结果已放回原 8766 网页。[实施与验收说明](docs/current/v4/v4.1实施与验收.md) 汇总物体纠错、地图与问答、复现命令、评测口径、未解决问题与数据目录。

## 两条核心流程

- [首期建图](mapping/) 以 [`run_261130.py`](mapping/run_261130.py) 和 [GroundingDINO + SAM2 入口](mapping/261202-gaijin/run_phase1_gdino_sam2.py) 生成 Spark-DSG 原生场景图。目录包含完整的 [DAAAM Python 源码](mapping/upstream/DAAAM/)、配置和原生插件。[建图和运行依赖](docs/current/v4/DAAAM原生建图与v4.md)
- [跨期更新](realtime/) 从首期底图和审定账本出发，执行定位、物体关联、活动复核、地区聚类和检索。新检出可运行 `python realtime/smoke_demo.py` 验证合成数据的建索引和检索。[v4.1 运行说明](docs/current/v4/从源码运行.md)

## 查看效果

- [多期地区地图](http://localhost:8766/guide/latest.html#areas) 按[环路结构划成 11 区](docs/current/v4/v4地区聚类.md)。左栏可分别勾选物体、事件和地区，点地图或地点编号查看各期证据。[玻璃门入口](http://localhost:8766/guide/latest.html?place_id=place%3Amap_v1%3A001#areas)
- [园区记忆问答](http://localhost:8766/guide/qa.html) 可从 2.5D 地图选点、上传图片或直接提问。回答直接显示证据图，点击图片放大，点击编号定位。当前 8766 的问答索引含 26 次巡逻、11 个底图区、1 个新区域、115 个当前物体、2 处当前两轮车停车区和 1,877 条历史事件，并持久化四类巡逻规律摘要。首期长椅事件已归并，[旧 #42 链接](http://localhost:8766/guide/latest.html?session_id=20260813_152548&event_id=event%3Aep%3A008832-008929#events) 仍可查看两段证据。[改造过程、截图与复测](docs/current/v4/园区记忆问答地图改造记录.md) · [旧版问答与标注](docs/current/v4/v4.1问答.md)
- [v4.1 实时识别巡检](http://localhost:8766/guide/latest.html#v4) 可复核 278 条轨迹。点击物体查看整帧。[格栅 #1251](http://localhost:8766/guide/latest.html?session_id=20260827_151638&track=1251#v4) 已收纳 #1274 的局部观测。[历史 #39](http://localhost:8766/guide/latest.html?session_id=all&object_id=master%3Aentity%3A20260813_152548%3Adsg%3A5692549928996307102) 可切换两期整框。[车棚护栏](http://localhost:8766/guide/latest.html?track=1137#v4)和[局部遮挡的柜体](http://localhost:8766/guide/latest.html?track=1094#v4)可展开右侧「完整画面」。[入口灭火器箱](http://localhost:8766/guide/latest.html?track=950#v4)另有遮挡对比图。入口每块标牌和每只路锥都有独立坐标，组框可关闭。[家具复核](docs/current/v4/v4.1自动家具.md) · [分组与图层说明](docs/current/v4/v4.1成排实例定位.md) · [旧例对照](http://localhost:8766/guide/latest.html#regression) · [前版 301 条](http://localhost:8766/guide/v41-assets-showcase.html#v4) · [原 417 条](http://localhost:8766/guide/v41-instances-showcase.html#v4)
- [v4 物体错误与复核](docs/current/v4/v4物体错误与复核.md) 可查人工标注汇总、错例和复核记录。
- [两期地图原入口](http://localhost:8766/guide/latest.html) · [26 期视频对比](http://localhost:8766/guide/compare-videos.html) · [v3 历史页](http://localhost:8766/guide/v3-showcase.html)
- [地点截图](realtime/runs/full-0827-v41-ground/memory-browser.png) · [轨迹截图](realtime/runs/full-0827-v41-ground/tracks-browser.png) · [入口标牌组截图](realtime/runs/full-0827-v41-ground/entrance-left-a-frame-browser.png)

## v4.1 初次发布实测

下表保留原 v4.1 验收口径。08-27 当前回放命中原审定集 86/126，旧版 87/126 中有一次格栅重复计分。使用归并后的同一份参考，两版均为 86/117。[两种口径复算](realtime/runs/full-0827-v41-ground/physical-scores.json) · [当前验收](realtime/runs/full-0827-v41-ground/验收报告.md)

| 项目 | 结果 |
|---|---|
| 08-27 全期回放 | 当帧定位 94.46%，验证回填后 97.13%，失锁帧进入轨迹 0。实测前端平均 12.09 FPS，P95 耗时 167.99 ms，未达到逐帧 100 ms 保证 |
| 物体 | 期末全部轨迹命中 97/132，召回 73.5%，对审定集精确率 16.8%。优先复核子集命中 91/132，召回 68.9%，精确率 27.9% |
| 跨期关联 | 在 72 个两期共享单体中，与相同历史 ID 关联且距离在 2.8 m 内的数量由 v3 的 55 个提升到期末 60 个 |
| 变化 | 严格一对一匹配下，流式候选 2/4、模型确认 1/4。期末另用 58.1 秒，候选 3/4、模型确认 2/4。原 v3 报告仅按距离计数，按新标准重算为 1/4、0/4 |
| 地点和检索 | 17 个固定地点，332 条物体观测、67 条事件，记录状态和证据可查。自动预测与审定历史分开 |
| 容量 | 按两期数据模拟 30 期，账本与检索库共 105.29 MiB，单地点跨期查询 P95 10.79 ms。另存后续 28 期同等密度的 RGB 和深度图预计新增约 1.02 TiB |

## 直接查询已构建的记忆

从项目根目录执行。当前 8766 问答服务使用 `realtime/runs/patrol-current/memory.sqlite3`。命令行显式指定同一份索引即可查看 11 区结果。

```bash
PY="$HOME/.venvs/daaam/bin/python"
DB=realtime/runs/patrol-current/memory.sqlite3
"$PY" realtime/retrieval.py --db "$DB" --place 玻璃门入口
"$PY" realtime/retrieval.py --db "$DB" --place 区域08 --session 20260827_151638
"$PY" realtime/retrieval.py --db "$DB" --place 下方左段
"$PY" realtime/park_qa.py --db "$DB" '有哪些新区域，哪一期发现或复访？'
```

[在线识别](docs/current/v4/v4.1在线检测.md) · [实例融合](docs/current/v4/v4.1实例融合.md) · [跨期对账](docs/current/v4/v4跨期对账.md) · [地区聚类](docs/current/v4/v4地区聚类.md) · [检索工具 P01 至 P11](docs/current/v4/v4记忆检索.md) · [存储压测](docs/current/v4/v4存储压测.md) · [流式验收](realtime/runs/full-0827-v41/验收报告.md) · [期末验收](realtime/runs/full-0827-v41-reviewed/验收报告.md)

## 目录

| 路径 | 内容 |
|---|---|
| [`mapping/`](mapping/) | 首期建图、RGB-D 预处理、场景图后处理与 DAAAM 源码 |
| [`realtime/`](realtime/) | v4.1 前端、跨期更新、检索、网页服务、测试、模型、定位底图和验收结果 |
| [`docs/`](docs/README.md) | [当前 v4.1](docs/current/v4/) · [历史版本](docs/history/) · [数据和参考资料](docs/reference/) |
| [`archive-backup/`](archive-backup/) | 旧版代码、工具、实验及仍供旧版展示或复现使用的文件 |
| `data/`、`daaam-runtime/` | 原始与处理后录制、模型、索引和发布产物。VS Code 默认隐藏这些数据目录 |

`new-system/`、`daaam-tools/` 保留为旧路径入口，供已有证据引用、运行脚本和展示页使用。当前网页服务入口为 [`realtime/web/serve_temporal_scene.py`](realtime/web/serve_temporal_scene.py)。
