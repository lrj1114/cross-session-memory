# 第一期 DAAAM 数据预处理：原始数据、实际代码、原因与边界

第一期用到的数据、雷达的用途和逐步代码位置见 [第一期建图用到的数据与预处理](../../first-session/FIRST_SESSION_DATA_FLOW.md)。

核对日期：2026-11-20（北京时间）。对象：`20260813_152548` 从原始录制到 DAAAM 建图输入的处理。本文说明已经采用的处理，不把建议、短段试验或其他候选轨迹当作历史全期已经采用的步骤。

历史26期采用的实际流程见 [历史处理总结](../artifacts/first-session-workspace-archive/preprocessing/METHOD.md)，其中区分历史记录与新试验验证范围。本文解释第一期细节，不决定替换历史处理方法。

**DAAAM要求输入的几何、时间、单位相互一致，不要求必须运行我们写的这些脚本。** 历史抽帧、缩小、DROID选择、初始地面方向估计和额外运动门控，都是本机的实现选择，不能写成DAAAM的强制要求。几何一致性处理也不等于已经提高或验收了数据精度。

阅读顺序：先看第1—3节，再按第4节逐项查代码。已有[四页对照PDF](../../first-session/results/first-session/preprocessing-comparison/comparison.pdf)只是样本展示，完整操作清单以本文和所链接的源代码、命令记录为准。

代码现集中于 [new-system/preprocessing/](../../first-session/preprocessing/README.md)，由 [run.py](../../../../archive-backup/new-system/preprocessing/run.py)分阶段调用；第一期各阶段的命令和文件用途见入口说明。下文的历史脚本链接用于核对当时的实现和命令。历史抽帧、缩小和门控记录保留；工具能力与未来处理策略不是同一件事。

## 1. 到底需要什么，哪些是原有的

### 1.1 “像素＋内参＋深度＋位姿”说明的是一个三维点怎么算

在已经校正的针孔图像中，像素 `(u,v)`、相机内参 `fx,fy,cx,cy` 和光轴深度 `Z` 得到：

```python
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
p_world = R_world_camera @ [X, Y, Z] + t_world_camera
```

“针孔”可以理解成：每个像素对应一条从相机出发的直线。`fx,fy`描述像素尺度与观察方向的关系，`cx,cy`描述光轴落在图上的位置；它们不是每个像素的深度，也不是相机在地图中的位置。上式使用的是沿相机Z轴的深度，不是直接沿观察射线量得的斜距。

**运行DAAAM整套系统还需要RGB图像、逐帧时间戳、匹配的图像尺寸与标定、有效深度约定、正确方向的位姿，以及模型和配置。** 原始RGB和深度来自不同成像器时，还需要两者的外参、畸变参数和时间对应，先建立同一个像素指向同一个表面的关系。不能把上面的单点公式理解为全部工程输入只有三项。

| 项目 | 原包是否已有 | 本机做了什么 | 是否重新估计 |
|---|---|---|---|
| RGB图像 | 有，1280×720、设置30Hz | 解码、去畸变；历史版另缩小和抽帧 | 没有生成新场景图像 |
| 深度 | 有，848×480、设置30Hz，设备深度输出 | 单位换算、投到彩色像素、去畸变、历史缩小；新试验另转换Z参考轴 | 没用大模型重估深度；重采样也不等于原值逐像素不变 |
| 内参、畸变、RGB/深度外参 | 有，包中设备标定 | 沿用、解释畸变、调整输出像素坐标对应的内参 | 没重新做一套相机标定；原标定精度未独立验收 |
| 深度每单位对应多少米 | 有，SDK从包中设备信息读出 | Z16乘深度单位 | 没通过画面猜比例 |
| 时间戳、源帧号 | 有 | 毫秒转秒、同步检查；历史抽帧后保留选中帧真实时间 | 没按固定10Hz伪造时间 |
| 每帧相机在地图中的位姿 | 选定RGB-D路线所需的这套轨迹原来没有 | DROID-SLAM根据RGB-D估计，再作固定坐标变换 | **有，属于估计结果** |
| 初始“向上”方向 | 没有一份经独立确认的重力真值用于此路线 | 从初始局部深度平面估计一个方向 | **有，只是坐标选择的依据** |
| 额外运动掩码 | 没有 | 用光流、深度和估计位姿生成 | **有，是本机自定义推断，不是运动真值** |

原包有IMU，另有FastLIO相关轨迹；**选中的DROID入口没有使用IMU、雷达或机体到相机外参作为定位输入**。包中的相机内部静态外参也不是逐帧运动轨迹。

### 1.2 时长与数量口径

包索引有29,827条彩色、29,832条深度消息。源彩色首尾时间跨度约995.734秒（16分35.734秒）；SDK包时长约996.260秒；采集进程元数据约999.076秒。它们统计的起止事件不同。

历史导出是9,940组，640×360，首尾跨度995.430秒，平均约9.988Hz。导出报告记录扫描到29,819个不同彩色帧；SDK同步帧组与包索引消息的起止范围不完全相同，不能把两个数量混称“原始总帧数”。少导出的数据没有凭空补齐。

## 2. DROID是什么

这里的DROID指外部开源程序 **DROID-SLAM**，用途是从连续图像估计相机走过的路线和每一时刻的朝向；SLAM意为“同时定位与建图”。它结合学习到的视觉对应关系和几何优化，支持RGB-D输入，不是聊天语言大模型。

我们把RGB、深度和内参交给它，得到每帧相机位姿，再交给DAAAM。它不是DAAAM官方CODa示例必须使用的程序；CODa已有轨迹，因此那条路线读取已有位姿。我们也可以采用其他经验证的定位来源。

选择它的依据是本地候选轨迹筛选，不代表已证明它在本数据上最准确。选定全期有934个关键帧，最终为全部9,940帧输出位姿；非关键帧由DROID的轨迹补全流程处理，不是我们把关键帧位姿简单重复。来源：[DROID-SLAM官方仓库](https://github.com/princeton-vl/DROID-SLAM)、[官方跟踪及terminate实现](https://github.com/princeton-vl/DROID-SLAM/blob/main/droid_slam/droid.py)。

## 3. CODa的校正与我们是否一样

**目标相近，具体方法和参数不完全一样。** CODa开发工具的[图像生成脚本](https://github.com/ut-amrl/coda-devkit/blob/main/scripts/gen_rectified_rgb.py)调用[`rectify_image`](https://github.com/ut-amrl/coda-devkit/blob/main/helpers/geometry.py)，使用相机矩阵K、畸变D、校正旋转R、投影矩阵P，通过OpenCV的 `initUndistortRectifyMap` 和 `remap` 生成 `2d_rect`。因此DAAAM读取这个目录时，图像已经处理过，不是从未校正的原图直接建图。

我们从RealSense包读到 `inverse_brown_conrady` 模型，用SDK反投影解释它，再数值反求重采样位置；保留彩色相机光学坐标方向，没有套用CODa的双目标定R/P。两套传感器的参数不能通用。

| 项目 | 官方CODa示例 | 本机第一期路线 |
|---|---|---|
| 图像几何 | 先有 `2d_rect`，使用CODa的K/D/R/P | RealSense SDK射线与自定义逆映射，详见4.5 |
| 深度来源 | DAAAM运行说明提供FoundationStereo，从校正后的左右图计算匹配深度 | 使用包中已有的D455深度流；包中没有录制可直接用于同一流程的左右红外图 |
| RGB/深度对应 | 需要匹配彩色视角的深度，官方提醒不能直接使用其他坐标系的原深度 | 用SDK align、重映射及版本相关的Z处理建立对应 |
| 输出尺寸 | 示例预处理默认裁剪/缩放640×480 | 历史保持16:9缩到640×360；新试验保留1280×720 |
| 位姿 | 读取数据集轨迹和传感器外参 | DROID估计相机位姿 |
| 额外外部运动掩码 | 不是该官方输入要求 | 历史本机增加，尚无收益对照证明 |

“与CODa保持一致”应当指接口含义一致：颜色和深度对应、米制几何正确、内参匹配、位姿时间一致；不是把不同传感器的像素、参数、帧数硬改成一样。来源：[DAAAM RUNNING](https://github.com/MIT-SPARK/DAAAM/blob/main/RUNNING.md)、[CODa加载器](https://github.com/MIT-SPARK/DAAAM-ROS/blob/main/src/daaam_ros/nodes/dataloader/loaders/coda_loader.py)。

## 4. 逐项处理：代码、原因、替代办法与后果

下列代码块摘录或按原变量含义展开，省略文件遍历和报告部分，**不是一份可以从头直接运行的独立脚本**。每项都有完整源文件链接；真实历史参数以保存的命令记录为准。

### 4.1 检查原包与时间流

代码：[inspect_recording.py](../../../../archive-backup/new-system/preprocessing/inspect_recording.py)、[audit_streams.py](../../../../archive-backup/new-system/preprocessing/audit_streams.py)、[prepare_rgbd.py](../../../../archive-backup/new-system/preprocessing/export_rgbd.py)。输入原目录、CSV、bag索引；输出检查报告，不改变数据。新导出器的实际时间检查：

```python
row['color_timestamp_s'] = color.get_timestamp() / 1000
row['depth_timestamp_s'] = depth.get_timestamp() / 1000
row['color_minus_depth_ms'] = (
    row['color_timestamp_s'] - row['depth_timestamp_s']) * 1000
if row['color_timestamp_domain'] != row['depth_timestamp_domain'] or abs(row['color_minus_depth_ms']) > 17:
    raise RuntimeError('RGB-D pair exceeds half-frame synchronization tolerance')
if frames_info and row['color_timestamp_s'] <= frames_info[-1]['color_timestamp_s']:
    raise RuntimeError('Nonincreasing color timestamps')
```

- **为什么做：** 避免重复帧、时间倒退、不同时间域误配，以及把不同时刻的RGB和深度当成同时拍摄。
- **不做的后果：** 运动时颜色、深度和位姿可能错配，影响三维融合和时间查询；不意味着每段一定都会出错。
- **为何此方法：** 读取真实设备时间并拒绝不合格输入，比自行补固定频率时间更可追溯。17ms约为30Hz半帧周期，是本机检查阈值，不是DAAAM规定；不能不加判断用于所有频率。
- **来源与替代：** SDK同步帧组和时间API，加本地一致性检查；也可以显式按共同时间轴匹配并记录容差。历史导出只检查保存时间递增，没有新版本这套完整时间域和17ms拒绝检查。

### 4.2 回放、解码与历史每三帧取一帧

代码：[export_realsense_rgbd.py](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py)；实际参数：[export_rgbd-command.json](../../../../data/processed-recordings/20260813_152548/export_rgbd-command.json)。

```python
playback.set_real_time(False)
last = color.get_frame_number()
seen += 1
if (seen - 1) % args.stride:
    continue
```

历史 `stride=3`，从约30Hz取成约10Hz；`real_time=False`表示离线按处理能力回放，不是改录制频率。重复彩色帧号在前面的分支跳过。

- **为什么当时这样做：** 减少解码后存储、分割、位姿估计与建图开销。这是工程取舍，不是修正传感器错误。
- **不抽帧可以吗：** 可以；更多帧增加相邻视角重叠，也增加资源消耗。抽帧可能漏短暂观察或快速运动，不能仅因CODa约10Hz就认定两者效果等价。
- **来源与替代：** 本机脚本的自选参数。新[prepare_rgbd.py](../../../../archive-backup/new-system/preprocessing/export_rgbd.py)没有时间步长参数，默认读到末尾；`--max-frames`仅显式截取试验前缀。目前新版本实际验证的是120组，不是已经全包导出。

### 4.3 原始深度整数转成米

代码：上述两个导出器。输入Z16整数和包内深度单位，输出float32米制深度：

```python
depth_unit_m = profile.get_device().first_depth_sensor().get_depth_scale()
depth_m = np.asanyarray(depth.get_data()).astype(np.float32) * depth_unit_m
```

第一期实际读到 `0.0010000000474974513` 米/单位，因此原始数值1000约为1米。**这个比例来自设备/录制标定，通过SDK读取；不是认为所有深度图都必然除1000。** 0保留为无效深度，不代表表面在相机中心。

- **为什么做：** 下游距离、位姿、体素使用米，要统一单位。
- **不做可以吗：** 可以在加载接口设正确 `depth_scale`，不必预先保存米制；如果直接把1000当1000米，地图尺度和距离阈值就会严重错误。已经是米的数据也不能再除1000。
- **为何此方法：** 按每个设备实际深度单位换算，避免硬编码。它只改单位，不提高测距精度。
- **来源：** [RealSense `get_depth_scale` API](https://github.com/realsenseai/librealsense/blob/master/include/librealsense2/hpp/rs_sensor.hpp)；DAAAM运行说明也区分毫米与米输入的 `depth_scale`。

### 4.4 深度与RGB几何对齐

代码：两个导出器均调用SDK：

```python
align = rs.align(rs.stream.color)
aligned = align.process(frames)
color = aligned.get_color_frame()
depth = aligned.get_depth_frame()
```

输入848×480深度、1280×720彩色及传感器标定，输出投到彩色像素网格的深度。原理是：深度像素反投影为三维点，经深度到彩色外参变换，再投到彩色图；遮挡、视野差与离散像素会带来空洞和边界误差。

- **为什么做：** DAAAM当前使用的输入表示按同一像素取RGB、深度和分割标签；“当前接口”指我们喂入DAAAM/Hydra的这套对齐RGB-D输入，不是说必须用这个SDK函数。
- **不做的后果：** 不能把未对齐的两张图按同一 `(u,v)` 直接配对，尺寸也不同；可能把人的外观配到墙的距离。可用支持分离相机模型、外参及投影的接口替代预先对齐。
- **为何此方法：** SDK直接理解本机标定，减少手工实现投影。它是几何适配，不是增加原传感器分辨率或保证深度更准。
- **来源：** [RealSense align实现](https://github.com/realsenseai/librealsense/blob/master/src/proc/align.cpp)。SDK会把原始深度Z16写到目标像素，其Z参考轴还需见4.6。

### 4.5 去畸变：让图像对应针孔模型

代码：[prepare_rgbd.py 的 rectification_map](../../../../archive-backup/new-system/preprocessing/export_rgbd.py)，历史导出器有相同核心。输入包中的彩色内参和 `inverse_brown_conrady` 畸变，输出像素重采样映射。

```python
rays = np.array([
    rs.rs2_deproject_pixel_to_point(intr, [float(x), float(y)], 1.)
    for y in range(h) for x in range(w)
], dtype=np.float32).reshape(h, w, 3)
fx = rays[:, :, 0] * intr.fx + intr.ppx
fy = rays[:, :, 1] * intr.fy + intr.ppy
mx, my = gx.copy(), gy.copy()
for _ in range(12):
    mx += gx - cv2.remap(fx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    my += gy - cv2.remap(fy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
image = cv2.remap(image, mx, my, cv2.INTER_LINEAR)
depth_m = cv2.remap(depth_m, mx, my, cv2.INTER_NEAREST)
```

先用SDK得知原像素实际观察方向，再求目标针孔像素应从原图哪里采样。完整函数另检查映射残差小于0.08像素及采样边界；不合格位置置无效。新版本还要求有效映射面积至少90%。这些迭代次数和门限是本机实现选择。

- **为什么做：** 本次三维反投影按第1节针孔公式计算，不再在每个像素上解释原畸变。必须让图像与声明的模型一致。
- **不做可以吗：** 如果接口正确支持原始畸变模型，可保留原图；不能保留畸变却直接声明为无畸变针孔。后者会产生方向误差，常在边缘更明显，误差程度取决于畸变与深度。
- **为何用SDK射线：** 包中是inverse Brown-Conrady模型，不能不核对模型就把系数当作另一个方向的Brown模型套入OpenCV。SDK负责正确解释设备模型，数值逆映射是本机编写。
- **来源：** [RealSense反投影实现](https://github.com/realsenseai/librealsense/blob/master/src/rs.cpp)及本机代码；不是复制CODa的校正函数。色彩图线性采样，深度最近邻，避免跨前景/背景直接混合出一个不存在的中间深度；代价是锯齿、孔洞及离散采样误差。
- **验证边界：** 映射残差只检验数值求逆是否一致，不能验证原标定准确。图像肉眼差别小不代表毫无几何位移，也不证明地图质量提升。

### 4.6 新试验的深度Z参考轴转换——历史全期没有这一步

仅在[新prepare_rgbd.py](../../../../archive-backup/new-system/preprocessing/export_rgbd.py)中。SDK对齐后的数值仍沿源深度相机Z轴；我们希望下游针孔公式使用沿彩色相机Z轴的深度。

令 `p_depth = R @ p_color + t`，`p_color = Z_color * [(u-cx)/fx, (v-cy)/fy, 1]`，可解出：

```python
rotation = np.array(ext.rotation).reshape(3, 3, order='F')  # 彩色到深度外参
translation = np.array(ext.translation)
z_denominator = (rotation[2, 0] * (gx-intr.ppx) / intr.fx
                 + rotation[2, 1] * (gy-intr.ppy) / intr.fy + rotation[2, 2])
valid = distance > 0
color_z = np.where(valid, (distance-translation[2]) / z_denominator, 0).astype(np.float32)
```

- **为什么做：** 让深度数值参考轴与所用彩色相机模型一致。此处 `distance` 是已对齐并去畸变的源相机Z，不是欧氏斜距。
- **不做的后果：** 两个光轴有小旋转/平移时，存在随像素方向变化的Z偏差。历史完整一期保留了这种近似；不能声称旧深度已经做了新版本的转换。
- **为何此方法：** 从包中外参和针孔公式直接推导，未重新学习或标定。也可以完整反投影、变换、再栅格化，并明确处理遮挡。
- **来源与限制：** SDK align复制源Z的实现与刚体变换公式。本地转换仍继承SDK像素覆盖和最近邻误差，不保证每个目标像素就是精确测得的表面点，更不是独立验收。
- **执行状态：** 新版 `artifacts/first-session-workspace-archive/outputs/20260813_152548-probe/rgbd-color-z/` 已验证前120组；历史9,940组没有重新替换，也没有用新Z版本重新完成全期位姿与地图。

### 4.7 历史缩小与内参适配

代码：[旧导出器](../../../../archive-backup/new-system/preprocessing/legacy/export_rgbd.py)，历史 `scale=0.5`；在1280×720去畸变和对齐后，RGB及深度输出640×360。

```python
rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
depth = cv2.resize(depth, (nw, nh), interpolation=cv2.INTER_NEAREST)
sx, sy = nw / w, nh / h
K_out = [[intr.fx*sx, 0, (intr.ppx+.5)*sx-.5],
         [0, intr.fy*sy, (intr.ppy+.5)*sy-.5], [0, 0, 1]]
```

原 `fx=644.113647`，输出 `322.056824`；原 `cx=643.247009`，输出 `321.373505`。畸变设为0是因为已做图像重映射，不是重新测出相机无畸变。

- **为什么当时做：** 像素量降到四分之一，降低存储、传输、分割及融合开销；不是提高细节质量，也不是适配官方640×480 TensorRT模型的准确表述。
- **不缩小可以吗：** 可以，只要模型、相机参数和算力配置支持。缩小会损失小物体/边缘细节，原尺寸也不保证整条链路精度更高，需要同输入对照；新导出器默认不缩小。
- **为何此方法：** 保持16:9视野、不另裁成4:3；RGB面积重采样，深度最近邻；内参按像素中心约定换算。它是本机方案，不是DAAAM只支持640×360。
- **与官方区别：** 官方[图像工具](https://github.com/MIT-SPARK/DAAAM-ROS/blob/main/src/daaam_ros/nodes/dataloader/image_utils.py)也会调整内参，但裁剪/缩放及插值配置不同；其主点缩放写法也不同，本机半像素约定在0.5倍时相对直接缩放有0.25像素偏移，不能说逐项完全相同。这不单独证明哪种输出更准。

### 4.8 写入可追溯的文件格式

代码：两个导出器；新版本另存源帧索引和源标定。

```python
if color.profile.format() == rs.format.rgb8:
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
cv2.imwrite(str(output/'rgb'/f'{index:06d}.png'), image)
np.save(output/'depth'/f'{index:06d}.npy', distance)
timestamps = [r['color_timestamp_s'] for r in frames_info]
(output/'timestamps.json').write_text(json.dumps(timestamps)+'\n')
```

- **为什么做：** 本机加载器按帧号读取PNG、米制NPY、K及时间数组；新版本 `frame-index.json` 将输出序号回连到原包帧号/时间，`source-calibration.json`保留来源。
- **不做可以吗：** 可以写直接读bag的加载器，或用官方兼容格式。格式转换不是DAAAM算法本身必需；若直接换目录但不改加载器，会读不到文件或错配。RGB转BGR是适应OpenCV文件API的通道顺序，不是改变物体颜色。
- **来源与限制：** 本机Python入口的数据格式约定。PNG压缩不额外丢失8位RGB样本；此前抽帧、缩小和重映射已改变采样，不能称整个预处理无损。

### 4.9 DROID估计相机位姿及入口筛选

代码：[run_droid_dataset.py](../../../../archive-backup/new-system/preprocessing/estimate_poses.py)；执行证据：[droid_trial_1-command.json](../../../../data/processed-recordings/20260813_152548/droid_trial_1-command.json)、[droid-1/completed.json](../../../../data/processed-recordings/20260813_152548/droid-1/completed.json)。输入历史RGB-D/K，输出 `droid-1/pose/poses.txt`，每帧一个4×4相机到世界变换。

```python
h, w = meta['height']//8*8, meta['width']//8*8
im = im[:h, :w].copy()
z = np.load(depth_path)[:h, :w].copy()
z = np.where(np.isfinite(z) & (z >= .25) & (z <= 8), z, 0).astype(np.float32)
native.track(i, im, depth=dep, intrinsics=k)
traj = native.terminate(stream())
P[:, :3, :3] = Rotation.from_quat(traj[:, 3:]).as_matrix()
P[:, :3, 3] = traj[:, :3]
```

代码块按控制流简化：`dep`为 `torch.from_numpy(z)`，`k`是该帧内参，`track`在循环内，`terminate`在循环后。8的整倍数裁边适配DROID网络；**640×360本来就是8的倍数，第一期这一步实际没有裁掉像素**。0.25—8米为本机使用深度约束的范围，范围外置无效，不修改磁盘原始深度；不是传感器精度已在此范围内验收。

- **为什么做：** 融合不同时刻的观察，需要知道相机位置和朝向；源RGB-D本身没有选定路线的逐帧地图位姿。
- **不估计可以吗：** 已有可靠相机轨迹就直接读取；如果既无轨迹也不做定位，只能做单帧/二维处理，不能把相机一直当作不动来正确融合走动视频。
- **为何选DROID：** 支持现有RGB-D，不依赖尚待核对的机器人外参；本地候选内部一致性筛选选中它，见4.11。选择不等于真值认证，也不等于DAAAM论文要求此算法。
- **来源：** DROID官方实现负责跟踪、优化和非关键帧轨迹补全；本机包装负责数据、范围筛选及格式转换。原始估计不称“测得的真实相机位置”。

### 4.10 固定世界坐标变换：只选原点和“上”方向

代码：[orient_visual_world.py](../../../../archive-backup/new-system/preprocessing/orient_world.py)；记录：[orient_visual_world-command.json](../../../../data/processed-recordings/20260813_152548/orient_visual_world-command.json)、[world-orientation.json](../../../../data/processed-recordings/20260813_152548/droid-world/world-orientation.json)。

```python
C = np.eye(4)
C[:3, :3] = Q
C[:3, 3] = -Q @ P[0, :3, 3]
out = C @ P
old_delta = np.linalg.inv(P[:-1]) @ P[1:]
new_delta = np.linalg.inv(out[:-1]) @ out[1:]
error = float(np.max(abs(old_delta-new_delta)))
assert error < 1e-8
```

`Q`把选定向上方向转到世界+Z，`C`对全部帧相同。方向来自初始0、10、……290帧的局部地面候选：变到同一坐标系后取法向中位数；散布过大则退回初始相机的约定向上方向。第一期采用了前一种；它未使用IMU重力真值。

局部平面估计的具体方法是：从画面下部48%—98%高度范围取有效深度点，排除深度边缘，随机三点提出平面，按4.5厘米内点距离评分，再用内点的奇异值分解细化。下面是被提取的 `fit` 函数核心：

```python
ix = rng.integers(0, len(P), (240, 3))
V = P[ix]
norm = np.cross(V[:, 1]-V[:, 0], V[:, 2]-V[:, 0])
norm /= np.maximum(np.linalg.norm(norm, axis=1)[:, None], 1e-12)
scores = (np.abs(P @ norm.T + dist) < .045).sum(0)
# dist为完整函数算出的各候选平面偏移；候选已按法向和相机离地距离筛选
Q = P[inside]
center = Q.mean(0)
_, _, vh = np.linalg.svd(Q-center, full_matrices=False)
n = vh[-1]
```

这是随机采样一致性拟合平面与最小二乘平面细化的本地实现；候选筛选假设地面法向接近相机约定向上、相机离地约0.55—1.9米。选择它是为了利用已有深度估计一个初始方向，不依赖尚未接入的惯性姿态；这些假设与阈值不是DAAAM给出的要求，坡道、桌面或相机大幅倾斜都可能使结果不可靠。

- **为什么做：** 下游地点/可通行区域算法用高度及竖直方向，需要按其坐标约定工作；同时让原点易解释。
- **不做可以吗：** 如果输入轨迹已符合约定，就不需要；也可用可靠IMU或已标定世界坐标替代初始地面估计。仅显示网格时任意刚体朝向都可，但不能让依赖重力方向的算法误把墙当水平面。
- **为何此方法：** 用一个固定刚体变换适配坐标，不改变相邻运动。初始局部地面可能有坡度，不能称已确定真实重力。
- **来源与限制：** 刚体变换代数＋本机初始平面估计；不是官方指定预处理。代码只从[correct_visual_height.py](../../../../archive-backup/daaam-tools/correct_visual_height.py)提取 `fit` 函数，没有执行那个实验脚本的逐帧高度修正。**没有沿整条路线压平地面、改比例或强制首尾闭合。**
- **验证：** 对全部9,940帧，变换后相邻位姿与变换前的最大矩阵差约 `5.684e-14`；这证明坐标变换保持几何，不证明原轨迹准确。

### 4.11 候选轨迹筛选与输入清单组装

代码：[evaluate_batch_pose_candidates.py](../../../../archive-backup/new-system/preprocessing/compare_poses.py)、[run_all_private_sessions.py](../../../../archive-backup/daaam-tools/run_all_private_sessions.py)；证据：[pose-selection.json](../../../../data/processed-recordings/20260813_152548/pose-selection.json)、[droid-dataset/manifest.json](../../../../data/processed-recordings/20260813_152548/droid-dataset/manifest.json)。

```python
T = np.linalg.inv(P[j]) @ P[i]
ds, _ = tree.query(points @ T[:3, :3].T + T[:3, 3], workers=2)
pair_error = float(np.median(ds))
```

这里在约0.5秒间隔的帧间，按候选位姿变换深度点，测到另一帧点云的近邻距离；避开下方地面为主的区域，结合时间覆盖和速度等筛选。第一期比较到68对共同有效样本，最终选择DROID。`droid-dataset/`把已有RGB-D、标定、时间及选中位姿链接为同一输入集，不再生成另一套图像。

- **为什么做：** 拒绝明显断裂、覆盖不足或局部几何不一致的候选；同时记录实际用哪套位姿。
- **不做的后果：** 仍可直接指定某条轨迹，但更容易漏掉明显异常；筛选并不是运行DAAAM的必需算法。
- **为何此方法：** 可用现有深度作内部检查，不要求真值；代价是与输入深度共享误差，无法独立衡量全局漂移。速度和误差门限为本机启发式，不是公认精度标准。
- **边界：** 没有通过“路线看起来平”“起终点接近”证明轨迹正确。当前脚本后续增加的诊断字段不应反过来当作历史命令已经输出的证据；历史状态看对应JSON。

### 4.12 额外运动证据：本机自定义门控，不是官方必需输入

代码：[prepare_rgbd_motion_evidence.py](../../../../archive-backup/new-system/preprocessing/motion_evidence.py)；输出历史 `mapping-1/motion-evidence/` 的9,940个uint8二进制掩码和 `report.json`。输入RGB-D、K、时间和选中位姿。简化核心：

```python
back = flow.calc(gray, pg, None)
forward = flow.calc(pg, gray, None)
prev_world = (prev_rays*refz[:, :, None]) @ T[j, :3, :3].T + T[j, :3, 3]
curr_world = (rays*z[:, :, None]) @ T[i, :3, :3].T + T[i, :3, 3]
delta = curr_world - prev_world
offset = np.median(delta[valid], axis=0)
error = np.linalg.norm(delta-offset, axis=-1)
threshold = max(.10, med + 4*1.4826*mad)
moving = valid & (error > threshold) & (image_error > ithreshold)
mask[moving] = 255
```

完整流程：找约0.3秒前参考帧 → DIS双向光流找像素对应 → 排除往返不一致、光照差、深度边缘及无效深度 → 用位姿补偿相机运动 → 扣除主导残余平移 → 同时检查三维残差和重投影像素残差 → 形态学开运算及删除小于40像素连通块。`med/mad`是有效残差的中位数/中位绝对偏差；本机3D门限至少0.10米，像素门限至少1.5像素。它不是“检测到人就一定运动”。

**怎么实际起作用：** 本地修改的Khronos自由空间运动检测器在建立候选动态点时读取同时间戳掩码，黑色像素直接跳过；白色像素仍要通过原生检测条件。门控同时限制动态种子和聚类支持点，不是直接删除RGB、深度或整个物体。

```cpp
if (!verification_mask_.empty() && verification_mask_.at<unsigned char>(v, u) == 0) {
  continue;
}
```

本地使用点：[free_space_motion_detector.cpp](/home/jialianzheng/daaam-ws/src/khronos/khronos/src/active_window/motion_detection/free_space_motion_detector.cpp)。对比[官方实现](https://github.com/MIT-SPARK/Khronos/blob/main/khronos/src/active_window/motion_detection/free_space_motion_detector.cpp)，外部验证掩码是本机增加的逻辑。

- **为什么当时增加：** 试图减少相机运动、深度边缘误差等导致的假动态，用额外证据限制自由空间检测候选。这是动机，不是已证实收益。
- **不做可以吗：** **可以通过不带自定义门控的原生检测接口运行。** 这说明可替代性，不是已决定取消历史门控。 关闭门控不等于关闭所有运动检测；需同步取消配置中的掩码目录。当前历史/复现配置仍启用，本文没有更改配置，所以不能只删文件后直接跑。
- **为什么此方法：** 无须人工运动标签，利用已有RGB-D和位姿做几何一致性筛选；但误差也来自同一套深度、位姿、光流，会漏检或误检。
- **来源与状态：** OpenCV DIS光流、刚体运动补偿、稳健残差统计加本机启发式组合；不是DAAAM论文要求的方法。**未做同输入开/关对照证明净收益，也未证明它有害；是否保留尚未决定。** 白色不表示已确认运动，黑色不保证静止。

## 5. 数据、代码和证据在哪里

以下路径均相对项目根目录；大数据不复制进新目录。

| 阶段 | 实际路径 | 含义 |
|---|---|---|
| 原包 | `data/original-recordings/20260813_152548/realsense.bag` | NVMe入口，原始录制保留 |
| 历史RGB-D | `data/processed-recordings/20260813_152548/rgbd/` | 9,940组640×360；没有新版彩色Z转换 |
| 原始DROID轨迹 | `data/processed-recordings/20260813_152548/droid-1/pose/poses.txt` | 已估计的相机轨迹，不是源包真值 |
| 固定坐标后的轨迹 | `data/processed-recordings/20260813_152548/droid-world/` | 位姿及固定C、方向估计报告 |
| 历史选中输入集 | `data/processed-recordings/20260813_152548/droid-dataset/` | 链接RGB-D和选中位姿，manifest记录来源 |
| 自定义运动门控 | `data/processed-recordings/20260813_152548/mapping-1/motion-evidence/` | 按时间戳命名的掩码；不是官方原始数据 |
| 新原尺寸试验 | `artifacts/first-session-workspace-archive/outputs/20260813_152548-probe/rgbd-color-z/` | 120组原尺寸连续RGB-D，新Z处理，无完整轨迹 |
| 对照与数值证据 | `new-system/results/first-session/preprocessing-comparison/` | 同时间戳原始/处理样本、全部位姿前后、证据JSON、四页PDF |

同帧对照采用历史索引32、起点后3.196秒；从原包重新计算历史处理后，与保存RGB和深度样本最大差均为0，K差为0。[证据JSON](../../../../archive-backup/new-system/results/first-session/preprocessing-comparison/comparison-evidence.json)和[对照说明](../../first-session/results/first-session/preprocessing-comparison/README.md)可核对。**这只证明该样本来源和计算可重现，不是全期传感器精度证明。**

历史导出报告有一条“use calibrated body odometry”文字，是导出器的旧提示；导出器本身不生成位姿。实际选中哪套位姿，应查DROID命令、`pose-selection.json`与manifest，不能据此旧提示误称使用了机体轨迹。

## 6. 不在此次预处理清单内的操作

分割、跟踪、TSDF融合、DAM描述、CLIP/Sentence-T5特征、对象合并和区域摘要属于DAAAM运行或后处理，不能用“已预处理”替代这些步骤的复现证明。模型内部张量填充/缩放也不同于把磁盘输入永久缩小。

地图展示图的点云采样、缩略图和层级节点抬高只为显示；没有回写建图输入。其他雷达/地面轨迹候选、逐帧高度修正实验、跨期配准或共同地图第二次抽帧，不是本次选定DROID单期输入链路的已采用步骤。本文不声称审计完全部历史实验；更广范围见[数据指南](DATA_GUIDE.md)和[复现范围](../../first-session/first-session/REPRODUCTION_SCOPE.md)。

## 7. 哪些必须一致，哪些可选，哪些仍未验收

| 类别 | 操作 | 判断 |
|---|---|---|
| 必须满足的输入含义 | 深度单位、时间与位姿对应、相机模型匹配、RGB/深度几何对应、位姿方向 | 必须正确；可以换实现，不必用本机脚本 |
| 取决于接口 | 预先去畸变、预先对齐、存米制NPY、固定世界坐标变换 | 接口能正确处理原始表示时可在加载阶段做；已有一致输入可省 |
| 本机工程取舍 | stride3、scale0.5、DROID、初始平面定向、候选评分、深度范围 | 可替换；不是DAAAM规定或最优参数证明 |
| 自定义未证明收益 | 额外运动门控 | 官方输入不要求；本机历史使用情况需注明，未来是否保留未决定 |

“精度仍待独立验收”不限于位姿：还包括设备深度及标定误差、RGB-D边界对应、全局地图形变、动态/静态判别、对象身份与重复、语义描述和区域划分。现有维度/单位/时间检查、内部点云一致性、样本重算和坐标不变量检查，不能代替真值或独立人工/测量验收。

本文只补充说明和核对来源，没有重新导出全包、重新估计全期轨迹、启停门控或重新完成Figure 2全部步骤。
