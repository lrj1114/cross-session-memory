# 工作区与目录说明

更新：2026-11-19（北京时间）。当前主要目录已归入 `/home/jialianzheng/park-memory/`，源码、工具、模型与运行资料分别管理；完整源录制因容量存放在NVMe。功能完成情况见 [当前进展](PROJECT_STATUS.md)，逐文件用途见 [代码说明](CODEBASE.md)。

## 当前目录

```text
park-memory/
├── new-system/              第一期DAAAM复现入口、源包工具和结果
├── src/park_memory/         已有系统核心模块、页面与共享交互
├── scripts/                 操作、评估、发布与下载脚本
├── integrations/            外部系统接入与来源索引
├── tests/                   已有系统测试和浏览器验证
├── configs/                 类别、阈值及复核配置
├── daaam-tools/             已有配准、融合、导出和服务工具，实体目录
├── daaam-runtime/           模型、环境、地图、数据库和发布成果，实体目录
├── data/
│   ├── original-recordings/ 完整源录制，链接到NVMe
│   ├── processed-recordings/26期处理成果，实体目录
│   ├── processing-records/  批处理记录，实体目录
│   └── README.md            数据目录逐项说明
├── artifacts/               实验、检查、下载进度和文档渲染证据
├── docs/                    方法、状态、接口和流程图
└── 参考文献/                论文 PDF 及校验清单
```

代码、测试、启动脚本和环境职责不同，保留目录边界；不把所有文件混成一个脚本。`daaam-runtime/`并非全部是自有算法，里面的第三方依赖、环境和历史实验不能直接当作新代码。

`README.md`是项目入口；`pyproject.toml`是安装与依赖配置；`.gitignore`排除数据、模型和生成结果。`src/park_memory/`是Python包，`src / park_memory`合并显示来自编辑器紧凑文件夹功能，实际仍为两层目录。

## 原始与处理数据分开

完整源录制入口 [data/original-recordings/](../../../../archive-backup/data/original-recordings) 指向 `/nvme/jialianzheng/original-recordings/`。下载前项目分区可用约1.25TB，NVMe可用约3.78TB，因此约1.635TB完整下载放在NVMe。它不是另一个数据副本，两个入口访问同一份源文件。

[data/processed-recordings/](../../../../data/processed-recordings)集中保存26期原导出RGB-D、位姿候选、单期网格与语义后处理。[data/processing-records/](../../../../data/processing-records)保存批处理计划、版本、来源、日志、试运行和历史临时目录。原始包与派生结果格式和信息不同，不合并为同一个版本；详见 [数据说明](DATA_GUIDE.md)。

完整源录制已完成传输和逐期校验，`verified_sessions` 列出全部26期。见 [下载状态](../../../../archive-backup/artifacts/original-recordings-download/status.json) 和 [逐期原始数据清单](ORIGINAL_RECORDINGS.md)。

## 为什么仍有少量兼容入口

本轮将同分区的实际目录重命名移入项目，没有复制608GB运行资料。迁移后主要项目入口都是实体目录，只有完整源录制使用外盘入口。

历史程序、运行服务、模型环境和来源报告写有旧绝对路径，因此保留以下兼容关系：

| 历史路径 | 当前实体位置 |
|---|---|
| `/home/jialianzheng/daaam-tools/` | `/home/jialianzheng/park-memory/daaam-tools/` |
| `/home/jialianzheng/daaam-runtime/` | `/home/jialianzheng/park-memory/daaam-runtime/` |
| `daaam-runtime/all-sessions-20261106/` | `data/processing-records/` |
| 上一行下的各期目录 | `data/processed-recordings/<期次>/` |

这些是迁移兼容链接，不是多份文件；暂时删除会让既有服务和来源失效。归档中的期次兼容入口和重复原始入口已在编辑器隐藏。第三方环境与数据集内部也保留原有链接结构，本轮没有将它们全部展开复制。新目录 `new-system/`通过显式参数访问输入，不新增这些历史依赖。

迁移记录见 [physical-consolidation.json](../../../../archive-backup/artifacts/workspace-audit/physical-consolidation.json)。后续要彻底去掉旧路径，需先迁移所有生产配置和持久化来源引用并逐项验证；本轮未宣称完成。

## 工作区名称不是服务器目录名

[园区记忆开发.code-workspace](../../../../../园区记忆开发.code-workspace)是编辑器工作区配置文件。它给真实目录 `park-memory/`设置显示名称“园区记忆核心”，因此服务器不需要存在“园区记忆开发/”或“园区记忆核心/”目录。

默认工作区只展示本项目；[完整源码工作区](../../../../../园区记忆完整源码.code-workspace)另外展示DAAAM、LT-Mem等上游入口。空的 `.agents/`、`.aws/`、`.codex/`已通过项目和工作区 `files.exclude`隐藏，没有删除，也没有把其中空配置当作算法功能。

## 哪些上游仍在项目之外

| 位置 | 作用 |
|---|---|
| `../DAAAM/src/daaam/` | 原生分割、跟踪、选帧、描述和单期场景图 |
| `../LT-Mem/ltmem/` | 原生实体记忆与状态适配 |
| `../daaam-ws/` | Hydra/Khronos等C++与ROS依赖及构建安装环境 |
| `../.venvs/`等 | Python和推理环境 |
| `../demo-l3/`等 | 早期源录制入口及原有副本；本轮未擅自删除 |

本次整合不等于整个上游环境已经成为可独立复制的项目包，也不等于严格复现论文。

## 新代码与已有代码怎样配合

[new-system/README.md](../../first-session/README.md)描述新的开发入口。已整理第一期成功的三维DAAAM运行入口和配置，并复用已有RGB-D/位姿完成120帧三维与DAM重跑；源包适配工具完成原分辨率120帧二维试验。输出按结果、日志、检查和归档分组，逐文件用途见README。未复制模型或完整第三方环境；原始全帧定位、第二期更新及连续26期仍待完成。

已有代码的静态用途审计覆盖498项，证据等级和未找到直接引用项见 [CODEBASE.md](CODEBASE.md)。没有据此删除脚本。历史清理记录仍在 [cleanup-manifest.json](../../../../archive-backup/integrations/cleanup-manifest.json)，其中日期和数量属于当时快照，不能当作当前目录统计。
