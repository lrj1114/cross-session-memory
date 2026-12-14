# 共同三维地图：当前版本与核验

更新：2026-11-14。本页只保留当前采用的地图、最优开发候选、检查口径和复现入口。旧实验结论不再与当前状态并列；原始实验数据仍保留，便于追溯失败原因。

## 当前地图

[26期共同三维表面](http://localhost:8766/#fusion) 使用 `../daaam-runtime/shared-tsdf-road-26-20261113/shared-mesh.ply`。位姿来自 `unified-registration-road-core-20261113/joint`，版本以对应清单和 SHA256 为准。

26期共33,805帧 RGB-D，以各期自己的相机标定和 SDK 畸变模型融合到同一 TSDF：体素0.15米，截断距离0.45米，1,210,076顶点、1,973,782三角面。移动类别在融合时遮挡；网页只使用简化网格，原网格保留。空白是未重建表面，不能解释为没有建筑或物体。

**已有共同几何表面，尚未通过可靠合图验收。** 局部通过、轨迹接近、实体能显示，都不能替代全图验收。

| 检查 | 当前正式网格使用的冻结位姿结果 | 含义 |
|---|---|---|
| 保留画面地标对应 | 尝试1,842对；1,441对证据足够，其中1,435对通过、6对超差；401对证据不足 | 缺少匹配不算通过；最大中位三维差约1.588米 |
| 实际融合表面回投深度 | 2,882次检查，2,473次通过、409次未通过 | 检查网格局部深度与覆盖，不是测绘精度 |
| 整区域留出 | 25个非参考期均未通过既定全部区域门槛 | 排除某区域及附近跨期约束后，仍不能可靠预测所有留出区域 |
| 原始深度前后代理检查 | 26期均通过既定采样门槛 | 局部深度一致不保证整图可靠 |

保留画面没有用于本轮跨期约束拟合，也不在每5帧融合抽样中；但原始 SLAM 可能使用过这些图像。阴影、植被和重复纹理可能误配，它们不是独立测绘真值。原验收集后来用于诊断的结果应称为开发比较，不能反复当作新盲测。

## 最新开发候选

`../daaam-runtime/unified-registration-blended-controls-20261113/joint` 对局部修正窗口使用8秒真实时间平滑过渡。在原1,441对开发观测中通过1,439对、2对超差，最大中位差约0.502米。`joint-angular-mild` 同为2对超差，最大约0.515米。

这些候选尚未重新融合成当前正式表面，也没有完成新画面验收。不能把“开发候选剩2对超差”写成“正在显示的网格剩2对超差”。其余局部修改、LiDAR和时间外参试验若使留出误差退化，均未替换正式版本。

## 页面选项的作用

| 选项 | 用途与限制 |
|---|---|
| 共同彩色表面 | 看实际融合后的道路与周边结构；颜色来自画面 |
| 26期轨迹 | 检查录制路线覆盖和错位；不是26条对象轨迹 |
| 多期共识参考路线 | 用26期观测拟合参考路线；不是地标真值或规划的巡逻路线 |
| 保留画面核验 | 通过原图和对应地标检查跨期对齐；圆点是检查位置，不是实体 |
| 分组表面分歧 | 比较两个互斥13期组分别重建的表面；颜色不是风险等级 |
| 二维俯视 / 三维视角 | 只改变观察方向，不改变数据或精度 |

共识参考路线有839个采样点，其中833点至少有14期支持。每期一票，在5米邻域和方向相容条件下求几何中位中心。P90分散中位数约0.98米，混合了实际走法差异与估计误差，不能当作设施定位精度。

两个13期组使用互斥 RGB-D、共同冻结位姿分别重建。双向最近表面距离中位数0.079/0.071米，P90为0.406/0.375米；84.6%/86.5%的采样在另一组表面30厘米内。位姿由全26期拟合，因此这是表面重复性检查；沿平面位移、植被和真实变化都可能影响结果。

额外出入口附近主要由 `20260818_164820`、`20260827_105939` 两期覆盖。采集者确认这是人为加入的真实变化样本，记录在 `shared-tsdf-road-26-20261113/user-confirmations.json`，该确认不等于几何精度通过。该区域不会因外形突出被删除。

## 实现与复现

核心工具位于 `../daaam-tools/`，当前仍在使用，不能整体当作过期脚本删除：

| 代码 | 实际作用 |
|---|---|
| `register_latest_background.py` | 版本核对、动态类别排除、每期标定、双深度对应与刚性检查 |
| `anchor_support.py` / `check_anchor_temporal_support.py` | 多帧背景支撑，排除孤立外观匹配 |
| `optimize_session_graph.py` | 跨期、回环和单期约束的共同位姿图优化 |
| `rgbd_rectification.py` | 按实际标定重采样图像与深度 |
| `fuse_shared_rgbd_map.py` | 将26期原始 RGB-D 融合为一个 TSDF 表面 |
| `check_reserved_landmarks.py` | 保留画面的跨期地标核验 |
| `check_shared_mesh_landmarks.py` | 共同网格回投原始深度核验 |
| `fit_consensus_route.py` | 多期参考路线 |
| `park-memory/scripts/publish_shared_geometry.py` | 发布共同表面、轨迹、分歧和核验原图 |

在 `/home/jialianzheng/` 激活 `daaam-runtime/activate.sh` 后运行。生成新实验时指定新输出目录，保留冻结网格与输入哈希。

```bash
python daaam-tools/optimize_session_graph.py --root daaam-runtime/unified-registration-road-core-20261113 --no-local --output-name NEW_JOINT --cross-sigma .02 --cross-rotation-sigma .005
python daaam-tools/check_reserved_landmarks.py --root daaam-runtime/unified-registration-road-core-20261113 --joint NEW_JOINT --output NEW_CHECK_DIR --offset 17 --cell-size 10 --per-cell 6
python daaam-tools/fuse_shared_rgbd_map.py --manifest daaam-runtime/unified-registration-road-core-20261113/input-manifest.json --poses daaam-runtime/unified-registration-road-core-20261113/NEW_JOINT --output NEW_MESH_DIR --stride 5
python daaam-tools/check_shared_mesh_landmarks.py --mesh NEW_MESH_DIR/shared-mesh.ply --measurements NEW_CHECK_DIR --poses daaam-runtime/unified-registration-road-core-20261113/NEW_JOINT --output NEW_MESH_DIR/mesh-holdout.json
```

`offset 17` 是复算既有检查的示例，不能因此称为新盲测；新的独立验收应另行固定未用于开发的画面。

## 原始证据索引

以下路径均相对 `/home/jialianzheng/daaam-runtime/`：

- `shared-tsdf-road-26-20261113/`：正式网格、参考路线、表面分歧和额外出入口审计。
- `road-final-holdout-20261113/`：当前正式位姿的保留画面检查。
- `shared-tsdf-split-20261113/group-{0,1}/`：两个13期组的实际网格。
- `unified-registration-blended-controls-20261113/`：当前2对超差的开发候选。
- `unified-registration-road-core-20261113/`：正式联合位姿、输入清单和损失函数对照。
- `trajectory-review-20261113/`：8月19日、21日、31日单期修正来源；几何候选与旧实体坐标分开记录。

对象原坐标属于其源地图版本；迁移到共同表面必须有明确的源/目标版本和映射依据。实体身份、位置精度与是否发生安全事件分别核验，不通过地图显示自动升级。

## 总地图中的对象迁移

[园区总地图](http://localhost:8766/#overview) 在同一冻结共同表面上展示安全对象与历史。`src/park_memory/shared_coordinates.py` 用观测帧的 `P_shared @ inverse(P_source)` 变换源对象中心，再汇总多个实际观测帧的结果。目标位姿/网格哈希固定，源与目标按真实传感器时间戳匹配，并核对RGB来源；不会把删帧后的下标当作同一帧，也不会用一个刚性矩阵搬动整张已修正地图。

对象中心来自原单期融合，以上方法仍是局部近似，未重新从对象掩码三角化。局部修正分散过大、原图不符、缺少帧支持等情况拒绝发出地图位置，证据继续可查询。变换分散小仅表示局部修正相容，不是绝对定位误差小的证明。图像语义和跨期身份沿用各自的复核状态，不因显示在总地图中自动确认。

区域依据最新一期观测到的地点分组和覆盖范围显示，保留源区域ID与原始语义名称。9个参考分区分别查看3张原图，共27张，以机器辅助图像复核补充中文候选名称、描述和具体帧号；结果保存于 `unified-safety-20261114/unified-region-reviews.json`。这些仍非官方区域名称或已验收边界，不虚构未观测区域边界。

产物、逐条迁移指标与汇总在 `unified-safety-20261114/unified-safety-data.json`、`unified-safety-validation.json`。原始库和正式共同网格均未改写。重建后加 `--publish-entry` 同步固定入口与旧安全地图地址；完整命令见主目录 [README](../../../../README.md)。
