# 帧完整性修复与原生动态路径核验（2026-11-05）

## 用户问题：静态/动态到底是什么

静态物体在世界中的位置不变；相机移动会使它在图像中的像素位置改变，例如墙、路灯。动态物体在世界中运动，如行人、行驶车辆；同一ID需要带时间的三维位置序列。静态节点也能有观测时间，不能仅凭有没有时间戳判断静态/动态。一辆停着的车可以是本次观测中的静态对象。

跨期灭火器由3个变2个是状态/数量变化，未必拍到器材移动过程，不能仅靠动态运动检测解决；它还需要跨期同物关联、可见性核验、状态历史。

当前官方CODa配置选ExternalTracker：沿外部分割跟踪ID关联semantic_clusters，track.is_dynamic固定false，动态簇引用=-1。active_window没有配置motion_detector时实例化空基类检测器。Khronos库已公开FreeSpaceMotionDetector、MaxIouTracker及MeshObjectExtractor动态轨迹提取代码，因此确有可接通的原生代码。是否等同论文某一动态实验配置仍未证明。

## 本轮已开始实施

保留20261104原结果、pristine sources；实际实验工作区另存patch。新增改动：

1. DAAAM-ROS新增可配置input_queue_size、exact_rgbd_sync，显式订阅QoS深度。默认仍10和近似同步，新实验100及精确同步；只用于源RGB/深度时间戳确实相同的数据。
2. 每帧记录raw RGB/depth接收、同步配对、前端开始/完成、标签发布、失败、TF不可用，保留原始整数纳秒时间戳。
3. Hydra-ROS将同步配置队列实际传给各路图像/深度/语义订阅；记录几何配对的三个时间戳和timestamp过滤。
4. Khronos可选记录active_window_integrated：在运动检测、跟踪、updateMap完成后写入原始输入stamp及动态簇/动态轨迹数。这是活跃窗口积分完成，不等于所有后端持久化/语义任务完成；不更改算法结果。
5. 新离线播放器只保留一帧未完成：发布真实TF、内参、RGB/深度，等待此帧原生积分记录后再发下一帧。等待超过120秒即失败，不跳过，不人为改时间戳。该模式验证完整性，不是10Hz实时成绩。
6. 自动逐级对照同一组原始stamp：原始输入→每路接收→配对→前端→标签→几何→原生活跃窗口积分，检查缺失、重复和意外帧。
7. 原生动态对照仅单独改配置：FreeSpaceMotionDetector + MaxIouTracker + tracking map。保留静态主基线不混算；观察真实动态簇、轨迹及最终对象轨迹字段，不只翻一个bool。

编译：3包构建通过，35秒；初次新驱动exports作用域错误和QoSProfile漏导入已纠正，失败记录保留，不能计作通过。运行结果见static300/status.json及frame-integrity-report.json（生成后）。

## 验收和后续

先300帧逐级对照；通过后完整8213帧同样对照。每帧都必须有终态，主动过滤须明确原因。另跑原生动态300帧对照，非零输出也不等于准确：需要真实移动片段和标注核对运动/静止混淆、ID切换和轨迹误差。

完整性通过后才能冻结基线扩展六序列与性能评测。尚未下载另外六个序列、构建TensorRT、验证单卡10Hz或宣称完成动态质量验收。

代码入口：/home/jialianzheng/daaam-tools/replay_rgbd_with_completion.py、run_integrity_experiment.py。所有更改在本目录patches保存；官方基线Python核心DAAAM未改，仅ROS收发与观测、Khronos观测记录有改动。


## 已通过的实际短段证据

static300/frame-integrity-report.json：所有8个阶段各300个唯一原始时间戳，缺失/意外/重复0；TF不可用0、前端异常0。新短段已正常保存退出。动态对照正在运行，已有非零动态簇/track计数，只说明链路收到输入，尚未做误检/轨迹精度验收。有限后台续跑见continuation-status.json和continuation-process.json；动态对照之后完整8213核对。

## 动态对照和整段启动的实测补充

- dynamic300逐级300帧完整通过，三路几何时间戳不一致0、TF失败0、前端异常0。235帧有动态簇、254帧有动态track状态；不等同这些数量的物体，也未标注真假。
- 原生保存的Hydra/Khronos图中有4个含trajectory_positions/trajectory_timestamps的节点，轨迹点数分别7、6、20、59；数组长度一致、坐标有限、时间非递减。相对首点最大位移约1.29、1.56、1.40、1.84米。这是结构与链路验证，不是轨迹精度真值；可能包含深度/配准误差造成的伪运动。
- native-trajectory-audit.json记录原生轨迹，未新增假轨迹或把相机轨迹替作物体轨迹。动态关联算法与提取沿用Khronos；此配置是原生可用路径对照，尚未证明等同DAAAM论文的具体动态实验。
- 已实际启动full8213独立后台实验，使用静态主配置和逐帧完成确认，检查修复后的整段覆盖。当前不是“已全段通过”，以full8213/frame-integrity-report.json生成后的结论为准。


### 问题95：原始DAAAM是否包括跨期变化，现在完整复现了吗？（2026-11-05）

需要区分DAAAM自身的时间观测、底层Khronos时空变化机制，以及跨独立录制的实际业务。原生DAAAM保存temporal_history/观测时间，可跨时间查询；Khronos原生另有SequentialChangeDetector、RayObjectChangeDetector、Reconciler及对象存在/缺失证据区间、候选合并。这些机制代码存在，不能笼统说“跨时间变化都是本地新增”。但当前DAAAM CODa配置没有显式启用Khronos那套变化后端/检测配置；动态运动短段接通不等于跨日期场景协调后端也接通。

把8月、9月各自独立建图再刚性配准，不会自动解决同一坐标系、跨期实物ID、可见性、存在/缺失证据和状态历史。原生机制可以作为基础，不能未经集成与验收承诺不同视频自动得到同一灭火器数量变化结论。当前还未完整复现：静态/动态短段逐级帧测试均300/300，动态原生图保存4条候选轨迹；完整8213逐帧确认仍在运行。六序列、完整协议评分、单卡10Hz和动态/跨期变化质量验收未完成。新增传输/审计补丁与可选原生动态配置不等于已完整复现论文。


后台有限测试链已结束；逐项实际结果见continuation-status.json。完整性结论为True；不能等同完整论文复现。
