# 26期数据预处理的实际做法

核对日期：2026-11-20。本页总结历史26期实际采用的处理方法，不制定新的默认方法，也不据此评价旧方法好坏。此前“今后默认不抽帧、不缩小、不加门控”的表述超出了用户要求，已撤回；新原尺寸方案仅作为[候选方案](CANDIDATE_METHOD.md)保留。

## 历史流程

```text
本期RealSense原始包及其标定、时间
  → SDK离线读取同步RGB-D，跳过重复彩色帧
  → 每3个彩色帧保留1个（约30Hz→约10Hz）
  → 深度按设备比例转米，SDK对齐到彩色网格
  → 按设备畸变模型重映射为针孔图像
  → RGB和深度缩到彩色原尺寸的0.5倍，调整内参
  → 保存RGB、米制深度、内参和保留帧的真实时间
  → DROID估计对应相机位姿，固定变换设置世界原点/朝向
  → 内部候选轨迹筛选，组织选中的DAAAM输入集
  → 部分运行另生成并使用自定义运动证据
```

历史彩色1280×720导出为640×360；不同期次的原始深度尺寸、标定参数和IMU启用情况并不完全相同。各期按自身包内标定对齐，而不是复制第一期参数。深度缩放使用最近邻，RGB缩放使用面积插值；内参随像素坐标变化，时间仍来自保留帧的实际记录。

上述是数据流概览，精确执行顺序和变量以[历史导出代码](../../../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py)为准；源文件与SHA256见[source-files.json](../../../../../../archive-backup/new-system/preprocessing/source-files.json)。单位换算、对齐和去畸变的逐项原因、公式及来源见[详细说明](../../../docs/PREPROCESSING.md)。

## 26期记录核对结果

以批处理计划的26个期次为范围，逐期读取已有JSON记录，详见[逐期记录](../../../../../../archive-backup/artifacts/first-session-workspace-archive/preprocessing/history-26-audit.json)。本次没有重新解码26个原包，也没有独立测量深度或轨迹精度。

| 项目 | 保存记录能确认的情况 |
|---|---|
| RGB-D导出及覆盖检查 | 26期均有记录 |
| 时间抽样和尺寸缩放 | 26期均记录stride=3、scale=0.5 |
| DROID估计 | 26期均有完成记录 |
| 选中位姿来源 | 26期选择记录均选中DROID |
| 固定世界坐标定向 | 26期均有报告 |
| 外部运动证据 | 扫描的 `mapping-*/motion-evidence/report.json` 路径中，8期找到报告 |

找到运动报告不等于验证收益或证明每次建图都启用；未找到报告也不能证明其他位置从未有过实验。应按各期具体命令和配置判断，不能将第一期的门控设置推定给全部26期。

## 历史输入与新试验的区别

历史导出没有新适配器显式增加的“源深度相机Z→彩色光轴Z”转换；不能把这一新增步骤写成26期以前都做过。新[export_rgbd.py](../../../../../../archive-backup/new-system/preprocessing/export_rgbd.py)是原尺寸连续帧适配试验版本，历史复现使用[legacy/export_rgbd.py](../../../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py)。两者均保留，不互相覆盖。

第一期新适配器验证过120组前缀；代码整合后另读6组与前次结果逐像素核对一致。整合后的固定坐标变换重算了历史9,940个位姿，与保存结果一致；输入组装也检查了这9,940组。这不等于重新估计全期位姿或重新建图。

不能仅据抽帧、缩小或门控就判定旧处理不好。目前没有同输入、同配置对照证明原尺寸/更高帧率一定更好，也没有对照证明自定义门控一定有益或有害。

## 代码整合完成了什么

[preprocessing目录](../../../../first-session/preprocessing/README.md)已集中保存历史导出、原包检查、新适配试验、DROID包装、局部平面、固定定向、轨迹筛选、输入组装和运动证据代码。旧路径保留兼容或历史参考，第三方SDK、DROID和权重仍从现有环境读取。

统一入口[run.py](../../../../../../archive-backup/new-system/preprocessing/run.py)按阶段调用；工具的参数默认值是对应实现的事实，不表示用户已选定新的项目处理策略。没有批量重新处理26期，也没有改变已有录制、RGB-D、地图或历史建图配置。验证范围见[verification.json](../../../../../../archive-backup/new-system/preprocessing/verification.json)。

## 完成与待完成

- 已完成：历史26期JSON记录核对、代码集中、逐项处理说明、第一期对照图/PDF及短段适配和搬迁一致性验证。
- 未完成：原尺寸全帧26期处理、同条件方法优劣对照、深度/标定/位姿及地图等独立精度验收。
- 尚未决定：未来是否替换历史抽帧缩小设置、是否改用其他位姿来源、是否继续采用自定义门控。

项目总进展见[PROJECT_STATUS.md](../../../docs/PROJECT_STATUS.md)，论文步骤边界见[复现范围](../../../../first-session/first-session/REPRODUCTION_SCOPE.md)。
