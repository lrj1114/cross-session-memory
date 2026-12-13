"""Prepare a small code-only project snapshot and factual progress report.

Never reads credential stores or copies datasets, weights, databases or run logs.
The snapshot is separate from all live experiment repositories.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import ast, csv, hashlib, json, re, shutil, subprocess

B=Path('/home/jialianzheng');R=B/'daaam-runtime';T=B/'daaam-tools'
O=B/'github-export-20261109/daaam-private-mapping'
O.mkdir(parents=True,exist_ok=False)
for name in ['tools','docs','reports','configs','patches','upstream','scripts']:(O/name).mkdir()
groups={
'mapping':'''run_all_private_sessions.py run_selected_private_session.py run_realsense_daaam.py export_realsense_rgbd.py run_droid_dataset.py orient_visual_world.py evaluate_batch_pose_candidates.py run_batch_orb_dataset.py semantic_request_accounting.py monitor_mapping_job.py audit_map.py view_map_html.py prepare_scene_features.py summarize_local_regions.py'''.split(),
'pose_geometry':'''rgbd_vo.py rgbd_keyframe_vo.py estimate_camera_body_handeye.py refine_depth_lidar_calibration.py prepare_new_private_dataset.py prepare_lidar_camera_dataset.py build_lidar_ground_reference.py register_lidar_sessions.py audit_session_inventory.py audit_private_geometry_inputs.py validate_camera_lidar_geometry.py check_private_depth_ranges.py find_rgbd_loops.py optimize_rgbd_loops.py correct_visual_height.py compare_all_odometry_methods.py evaluate_lidar_common_floor.py'''.split(),
'dynamics':'''prepare_rgbd_motion_evidence.py audit_native_dynamic_trajectories.py build_dynamic_review_page.py dynamic_review_template.html publish_private_dynamic_validation.py watch_private_dynamic_full.py'''.split(),
'retrieval':'''build_multimodal_index.py build_temporal_scene_index.py build_object_view_bank.py merge_temporal_dsg.py temporal_scene_query.py temporal_tool_agent.py local_scene_reasoner.py local_responses_bridge.py serve_temporal_scene.py serve_scene_queries.py start_scene_services.py start_local_scene_llm.py query_scene.py'''.split(),
'application_prototypes':'''daaam_ltmem_bridge.py reconcile_session_entities.py lifelong_memory_api.py rebuild_lifelong_views.py patrol_memory.py patrol_memory_http.py patrol_memory_review.py run_patrol_memory.py fire_detector.py fire_vision_core.py run_fire_vision.py fire_checkpoint_alignment.py test_fire_vision.py test_patrol_memory.py test_ltmem_integration.py'''.split(),
'evaluation':'''run_integrity_experiment.py replay_rgbd_with_completion.py continue_native_reconciliation.py run_complete_seq0_local_baseline.py run_droid_recorded_comparison.py run_orb_comparison.py evaluate_additional_rgbd_slam.py evaluate_orb_odometry_comparison.py evaluate_visual_height.py evaluate_private_geometry_ablation.py'''.split()}
for names in groups.values():
 for name in names:
  src=T/name;assert src.is_file(),src;shutil.copy2(src,O/'tools'/name)
shutil.copytree(T/'native_scene_tools',O/'tools/native_scene_tools',ignore=shutil.ignore_patterns('__pycache__','build'))
# Explicitly de-identify transport configuration in the distributable snapshot.
p=O/'tools/run_all_private_sessions.py';s=p.read_text();s=s.replace("REMOTE='baorui@10.208.40.14:/mnt/raid5-01/baorui/g1/demo-l3'","REMOTE=os.environ['DAAAM_DATA_REMOTE']");assert '10.208.40.14' not in s;p.write_text(s)
repositories=[('DAAAM',B/'DAAAM'),('DAAAM-ROS',B/'DAAAM-ROS'),('Hydra',B/'daaam-ws/src/hydra'),('Khronos',B/'daaam-ws/src/khronos'),('spark_dsg',B/'daaam-ws/src/spark_dsg')]
provenance=[]
for name,repo in repositories:
 head=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
 patch=subprocess.check_output(['git','-C',str(repo),'diff','--binary','HEAD'])
 (O/'patches'/f'{name}.patch').write_bytes(patch)
 entry={'name':name,'base_commit':head,'patch':f'patches/{name}.patch','patch_bytes':len(patch),'patch_sha256':hashlib.sha256(patch).hexdigest()}
 provenance.append(entry)
 # Preserve original third-party licenses, without relicensing the user's project.
 for license in sorted(repo.glob('LICENSE*')):
  if license.is_file():shutil.copy2(license,O/'upstream'/f'{name}-{license.name}')
 if name=='DAAAM':
  dest=O/'upstream/DAAAM';dest.mkdir()
  paths=subprocess.check_output(['git','-C',str(repo),'ls-files','-z'],text=True).split('\0')
  for rel in filter(None,paths):
   path=Path(rel)
   if (path.parts[0] in ['src','config','scripts'] or rel in ['README.md','LICENSE','pyproject.toml']) and (repo/path).is_file():
    q=dest/path;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(repo/path,q)
(O/'upstream/source-manifest.json').write_text(json.dumps(provenance,indent=2))
configs={
 'hydra-static.yaml':R/'multi-session-20261031/hydra-grounded.yaml',
 'hydra-native-dynamic.yaml':R/'private-dynamics-20261107/hydra-native-dynamic.yaml',
 'hydra-rgbd-verified.template.yaml':R/'private-dynamics-20261107/hydra-rgbd-verified.yaml',
 'pipeline-single-gpu.yaml':R/'all-sessions-20261106/20260814_094002/mapping-1/pipeline-single-gpu.yaml',
 'fastsam-half.yaml':R/'performance-completion-20261030/fastsam-half.yaml',
 'building-only.yaml':R/'performance-completion-20261030/building-only.yaml',
 'cluster-config.yaml':R/'performance-completion-20261030/cluster-config.yaml',
 'labels-8192.yaml':R/'performance-completion-20261030/labels-8192.yaml'}
for name,src in configs.items():shutil.copy2(src,O/'configs'/name)
shutil.copy2(R/'private-dynamics-20261107/false-motion-fix-report.json',O/'reports/dynamic-counterexample-check.json')
shutil.copy2(R/'private-dynamics-20261107/projection-review-validation.json',O/'reports/projection-review.json')
shutil.copy2(R/'private-dynamics-20261107/fixed-review-interaction-validation.json',O/'reports/review-interaction-check.json')
# Strip source machine paths from numerical report snapshots.
for f in (O/'reports').glob('*.json'):
 s=f.read_text().replace('/home/jialianzheng','${WORKSPACE}');f.write_text(s)
summary=json.loads((R/'all-sessions-20261106/summary.json').read_text());rows=[]
for x in summary['rows']:
 p=R/'all-sessions-20261106'/x['session_id'];cfgs=sorted(p.glob('mapping-*/dynamic-configuration.json'));cfg=json.loads(cfgs[-1].read_text()) if cfgs else {}
 rows.append({'recording':x['session_id'],'state':x['stage'],'frames':x.get('map_frames',x.get('rgbd_frames')),'main_loop_fps':x.get('main_loop_fps'),'pose_method':x.get('selected_pose_method'),'dynamic_mode':'rgbd_verified' if cfg.get('verified_rgbd_motion_enabled') else 'native_unverified' if cfg.get('native_dynamics_enabled') else 'static','independent_quality_passed':False})
with (O/'reports/recordings.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
good=[x for x in rows if x['state']=='complete'];import statistics
metrics={'snapshot_date':'2026-11-09','batch_finished_at':summary['updated_at'],'recordings':26,'complete':len(good),'failed':summary['failed'],'fused_frames_complete_recordings':sum(x['frames'] for x in good),'main_loop_fps_median':statistics.median(x['main_loop_fps'] for x in good),'complete_by_mode':{mode:sum(x['dynamic_mode']==mode for x in good) for mode in ['static','native_unverified','rgbd_verified']},'failed_recordings':[x['recording'] for x in rows if x['state']=='failed'],'independent_quality_passed':False,'cross_session_identity_verified':False}
(O/'reports/current-status.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
(O/'reports/code-groups.json').write_text(json.dumps(groups,ensure_ascii=False,indent=2))
(O/'.gitignore').write_text('''# Code-only repository; local recordings and secrets stay outside Git.
__pycache__/
*.py[cod]
.env
.env.*
!.env.example
.venv/
env/
build/
dist/
*.egg-info/
data/
datasets/
checkpoints/
models/
runs/
output/
staging/
*.bag
*.npz
*.npy
*.ply
*.4dmap
*.pt
*.pth
*.onnx
*.engine
*.gguf
*.safetensors
*.so
*.sqlite*
*.db
*.log
*.mp4
*.avi
*.pem
*.key
id_rsa*
id_ed25519*
''')
(O/'.env.example').write_text('''# Load values in your shell; never commit .env.
DAAAM_DATA_REMOTE=user@data-host:/path/to/recordings
DAAAM_SESSION_ID=recording_id
DAAAM_DATASET=/path/to/prepared/rgbd
DAAAM_PHYSICAL_GPU=0
# Optional local/private endpoints only; configure credentials outside Git.
''')
(O/'README.md').write_text('''# DAAAM 私有RGB-D建图：主要代码与进展

这是当前工作的**代码与状态快照**，不是“DAAAM论文已经完整复现”的声明。数据、模型权重、地图、原始画面、数据库及登录凭据不在仓库中。

截至 **2026-11-09**：26期私有录制的有限批处理已结束，**24期完成、2期建图崩溃，成功结果累计157,245帧**。完成指输入/前端/原生几何帧数、语义请求收尾及区域后处理通过，不代表测绘精度、对象识别或动态准确率合格。

| 工作 | 已有结果 | 仍存在的问题 |
| --- | --- | --- |
| 私有数据建图 | 24期独立地图、对象描述与区域层次 | 2期段错误；地图缺面、深度覆盖与几何质量待验收 |
| 位姿准备 | 统一RGB-D导出，逐期比较可用候选；本轮成功结果均选择DROID | 选择依据是内部一致性，无独立定位真值；不保证每期绝对最优 |
| 运行速度 | 主循环中位数约9.13 FPS，共享4090 | 不含下载、位姿计算、运动证据预计算、完整后处理；不是论文同条件总性能 |
| 动态入口 | 15期静态、1期早期原生动态、8期加入RGB-D运动证据 | 各期配置不同，不能把所有24期都算作动态能力验收 |
| 误检修正 | 门框反例的7次记录无运动支持；同600帧由14候选变为1段11点，目视跟随蓝衣行人 | 数量减少不是准确率；有漏检/断轨/位置抖动，物体描述仍有错误 |
| 整期动态检查 | 独立5,240帧修正版本完成，保存2段候选 | 两段未全部逐帧核验；这是同一期新版本，不增加录制期数 |
| 跨期记忆/巡检 | 原三期23组身份候选、0组可靠确认；器材计数/事件/规则原型 | 尚未把24期统一接入实体历史；不能可靠自动判定同物移动或消失 |
| 官方数据对照 | seq0 8,213帧完整性通过，本地小模型问答30题可解析 | 质量不合格；其余6序列和论文指定模型/硬件协议未完成 |

## 当前怎样运行

```text
原始RealSense录制 → 彩色图＋对齐深度＋内参＋真实时间
                              ↓
保存轨迹候选／DROID RGB-D → 每帧相机位置和朝向
                              ↓
DAAAM分割、跟踪 → Hydra/Khronos几何融合 → DAM-3B对象描述
                              ↓
本地特征处理、区域聚类 → Qwen3-4B区域摘要 → 独立地图和查询
```

本轮24期采用DROID相机位姿，不需要相机—机器人外参或机器人时钟偏移来换算该位姿。保存机器人轨迹的备选路径才需要估计安装外参、时间偏移，并可用雷达地面辅助校正。雷达不是这个RGB-D建图入口的强制输入。

## 从哪里看代码

- `upstream/DAAAM/`：固定版本上的实际DAAAM Python核心快照，保留原作者与许可证。
- `patches/`：DAAAM、Hydra、Khronos等相对固定上游提交的实际补丁。
- `tools/`：本地输入适配、候选选择、批处理、动态核验、检索及应用原型；分组见 `reports/code-groups.json`。
- `configs/`：当时使用的主要配置快照，仍含本地路径，需按自己的环境调整。
- `docs/`：详细进展、问题、修改边界、运行与后续计划。
- `reports/recordings.csv`：26期逐项状态，`reports/current-status.json`：机器可读汇总。

建议阅读顺序：本页 → [详细进展](docs/STATUS.md) → [改了什么](docs/CHANGES.md) → [运行说明](docs/RUNNING.md) → [下一步](docs/NEXT_STEPS.md)。

## 使用边界

这是服务器代码快照，**不是已经验证过的跨机器一键安装包**。原始录制、校准结果、原生编译依赖、第三方SLAM权重和模型需另行准备。上传前的检查覆盖Python语法、补丁适用性、代码/数据范围与凭据扫描，不替代在新机器上完整重跑。

新增RGB-D运动证据门槛和时间关联检查是本地扩展；不能把扩展结果写成未修改原版的论文成绩。上游版本和许可证见 [来源说明](docs/THIRD_PARTY.md) 与 `upstream/source-manifest.json`。
''')
(O/'docs/STATUS.md').write_text('''# 当前进展与问题（2026-11-09快照）

## 1. 你的数据已做了什么

检查的实际录制总数是26，不是30个日期。原始bag合计约1.57TB，批量按期下载、导出并检查覆盖；在RGB-D核对通过后只清理本任务新建的临时bag，远端和预先已有原始文件保留。该流程不等于26期原始bag均完整备份到了本机。

24期完成157,245帧，2期失败：`20260821_093123`（5277帧输入）和`20260827_093335`（6465帧输入）。两者在建图子进程退出-11，尚未定位段错误根因；不能写成“数据本身坏了”。逐期记录见 `../reports/recordings.csv`。

成功运行的24期均选择DROID候选，但选择仅依据可用覆盖、运动合理性和同批非地面深度时序一致性。该分数不是测绘真值，不能证明DROID绝对优于所有其他方法。其余候选及失败原因保存在服务器原实验目录中，仓库不携带大日志。

## 2. 地图质量

几何与语义均为原型质量。部分区域缺面、重影、对象分割碎片、描述错误尚在。原三期抽样有效深度覆盖约52%～55%（0.25～8米口径）提示输入限制，不是所有期的统一质量分数。没有独立测绘真值，内部一致性好不等于绝对位置准确。

早期RGB-D VO做过视觉回环，直接优化输入首尾26.67米降至1.70米；37.03米属于更早基线。后来的保存轨迹路径和本轮DROID是不同版本，不能把早期VO数字套到当前全部地图。

## 3. 动态能力与反例修正

完成的批次不是同一配置：15期静态、1期仅原生动态、8期加入RGB-D运动证据。原静态ExternalTracker不会输出真实动态簇历史；后续接通FreeSpaceMotionDetector、MaxIouTracker和tracking layer。

启用后曾在门框处输出伪运动：前两次水平仅约2.7厘米变化而高度跳约92.9厘米，后面又有约7秒间隔。新增双向图像光流、深度稳定性和相机运动补偿，对动态种子/簇生长做证据门槛，并限制关联时间间隔和速度。该改进是本地扩展。

同一600帧，原14条候选，修正后1段11次记录，经目视投影核对跟随同一蓝衣提黑袋行人。门框原7次观测均无独立运动支持。120帧冻结图像/位姿的合成控制运动像素0；不能把该控制当作实景精确率。运动证据预计算约55秒，需单独计时。

独立5240帧修正整期运行完成，保存2段候选；前端/几何计数通过。准备运动证据约7.6分钟、建图进程约11.8分钟，整个驱动约19.7分钟，主循环约9.72 FPS。这些不是同一计时口径。轨迹还会在人体不同部位间抖动，存在漏检、断轨、ID变化；描述曾将该行人误写成树，未修复。未完成全场景动态精度验收。

## 4. 跨期、巡检与区域

三期旧查询索引5552条是对象观测片段，不是5552件实物。23组跨期身份候选、0组可靠确认，仍是该旧链的状态，不能推广为24期的新统计。独立地图能够通过关联接续历史，但目前还未可靠接通统一身份、可见性检查、变化判定和历史更新。

原生DAAAM/Hydra确有对象片段合并与描述历史，Khronos有存在/缺失及变化协调机制；不能说原版完全没有。此前变化后端300帧实验能保存4D状态，但存在/缺失证据界限全零，未证明真实变化判断成功。LT-Mem适配、消防器材专项检测、计数、事件规则是独立应用原型，未形成可靠自动跨期巡检。

区域聚类采用CLIP文本特征、本地摘要及几何关联，与论文BOTH特征配置有差异。跨期相同区域编号不是同一区域的认证。

## 5. 官方数据与论文复现边界

官方CODa seq0完整8213帧逐级完整性通过。使用本地Qwen3-4B量化模型做过30题对照，首轮28题可解析、两道格式失败题重试后30题可解析，答案质量未通过。4道是非题仅2道与当前重建参考一致，位置/时间参考口径本身也有差异，不能把可解析率当正确率或论文成绩。

其余6序列、完整论文配置/指定模型评分、严格单卡实时性、真实动态质量均未全部完成。用户允许先用本地小模型；因此未等待GPT服务，但未用Qwen成绩冒充论文模型结果。
''')
(O/'docs/CHANGES.md').write_text('''# 改动边界与代码入口

## 复用的原生部分

DAAAM的分割、BoT-SORT跟踪、选帧、DAM对象描述及场景图处理框架；Hydra/Khronos几何融合、地点/区域与原生动态模块。第三方算法版权与许可证保留，非本地重新发明。

## 改过的DAAAM源码

当前主工作树21个已跟踪文件有差异，347行增加/69行删除。完整补丁见 `patches/DAAAM.patch`。

- `datasets/loaders/image_sequence.py`：优先读取实际timestamps.json，检查数量、有限数值与严格递增；不代表硬件同步已经验证。
- `pipeline/orchestrator.py`及assignment/grounding接口：语义请求ID、回执、残批刷新、生命周期及显存拆批处理。
- `hydra/runner.py`、`hydra/integration.py`：预取/视觉几何重叠、完整性/收尾；隔离动态插件路径及实际映射核对，插件寿命保持。
- 分割/跟踪/描述模型配置和服务：批量裁剪、混合精度与设备选择。
- 检索工具/特征工具：零权重和兼容处理。

这些是实际工程修改，不是所有改动都经过完整“原版/改版”同条件质量对照，因此不能保证每处无回归。

## 原生依赖改动

- Hydra：2个文件，53行增加/1行删除，Python几何入口、队列收尾、实际积分计数。
- Khronos：6个文件，71行增加；其中活跃窗口计数/刷新是既有改动，新增4个文件的可选RGB-D运动掩码与时间关联检查。默认无掩码/门槛关闭时保留原行为。
- 主工作树DAAAM-ROS与spark_dsg无tracked差异。隔离ROS实验工作区另有传输/QoS/观察补丁，不应与主工作树混淆。

## 新增仓库外代码

- 主批次：`run_all_private_sessions.py`、`run_selected_private_session.py`、`run_realsense_daaam.py`。
- 相机位姿：`run_droid_dataset.py`、`evaluate_batch_pose_candidates.py`、`orient_visual_world.py`及保存轨迹备选适配脚本。
- 动态修正：`prepare_rgbd_motion_evidence.py`，配合Khronos补丁；`build_dynamic_review_page.py`提供真实画面和投影核对。
- 检索/证据：日期索引、原帧关联与工具查询脚本。
- LT-Mem/消防/巡检：适配及原型，不等于DAAAM原版完整功能。

## 发布快照的轻微整理

仅在发布副本中将批处理脚本的远端地址改为必填环境变量 `DAAAM_DATA_REMOTE`，不上传实际远端地址/登录信息。主服务器仍保留原运行文件。数值报告将本机路径替换成`${WORKSPACE}`，代码中的服务器目录结构暂保留以便追溯，后续再做可移植入口。未将所有历史生成HTML、PPT制作工具、大型运行产物收进仓库。
''')
(O/'docs/RUNNING.md').write_text('''# 如何阅读与运行这个快照

## 环境边界

Python核心要求3.12；PyTorch/CUDA、OpenCV、RealSense SDK、Hydra/Khronos及其C++依赖、FastSAM、BoT-SORT、DAM-3B、DROID与本地文字模型需另外准备。参考固定源版本见 `upstream/source-manifest.json`。该仓库不包含模型或编译库。

`upstream/DAAAM`已经是带本地修改的Python快照，**不要再对它重复应用DAAAM.patch**。如果自行获取指定上游提交，则应用对应补丁。Hydra/Khronos补丁对相应上游提交应用后重新编译；动态修正版需要显式设置 `DAAAM_KHRONOS_PLUGIN_PATH` 到新库，不能仅假定LD_LIBRARY_PATH已生效。

## 每期输入

```text
dataset/
  rgb/000000.png ...
  depth/000000.npy ...       # 对齐彩色，单位米
  camera_info.json           # 分辨率与内参
  timestamps.json            # 实际拍摄秒数，严格递增
  pose/poses.txt             # 每帧4×4 T_world_camera，按行展平
  manifest.json              # 帧数、帧率、位姿来源/限制
```

彩深文件数量、分辨率、深度单位、K与缩图比例、位姿帧数和时间对应必须一致；仅数量正确不能证明内容和设备同步正确。保存本体轨迹不是相机位姿，需要另外换算；DROID RGB-D直接提供相机位姿。

## 主要入口示例

先在源码树和Python路径中配置好依赖及模型，调整配置中的本地路径。在已经可用的运行环境中：

```bash
python tools/export_realsense_rgbd.py --bag /path/to/realsense.bag --output /path/to/rgbd --stride 3 --scale .5
python tools/run_droid_dataset.py --dataset /path/to/rgbd --output /path/to/droid
python tools/prepare_rgbd_motion_evidence.py --dataset /path/to/prepared-dataset --output /path/to/motion-evidence
```

运动掩码按输入时间戳命名，每帧宽×高个uint8，目录写入动态配置的`verification_mask_dir`。没有证据的帧也保存零掩码；缺失或尺寸不符应失败，不静默退化为“通过”。

```bash
export CUDA_VISIBLE_DEVICES=0
export DAAAM_KHRONOS_PLUGIN_PATH=/absolute/path/to/patched/libkhronos.so
python tools/run_realsense_daaam.py --dataset /path/to/prepared-dataset --output /path/to/fresh-map --max-frames 600 --pipeline-config /path/to/pipeline.yaml --hydra-config /path/to/hydra-motion-verified.yaml --parallel-hydra --overlap-hydra --prefetch --drain-timeout 300
```

必须使用新输出目录。模型子进程的设备配置需与CUDA可见设备一致。`run_selected_private_session.py`还依赖服务器的运行期配置、审计清单与验证报告，不能在空目录不准备这些文件直接跑。

## 批处理与已有文件

`run_all_private_sessions.py`是本轮固定26期有限计划，不是任意数据集通用CLI：依赖remote-inventory.json、已有目录布局、校准种子、验证过的动态配置和原生后处理工具。它不会自动生成全部这些前置资产。发布副本必须先设置 `DAAAM_DATA_REMOTE`；凭据由SSH标准机制提供，不写进代码。

目前脚本仍含原服务器路径。新机器建议先统一workspace配置、将路径移到配置文件，再做一段数据的完整回归；本次上传不冒称已经完成该可移植性改造。

## 验证与计时

至少核对输入/前端/原生几何全部帧数、语义请求收尾、真实原帧/投影、静态反例和真实运动正例。主循环FPS、进程含初始化时间、光流预计算、输入准备与全流程总耗时分别报告。网页只是证据查看器，不能代替精度验收。
''')
(O/'docs/NEXT_STEPS.md').write_text('''# 下一步与优先级

1. 定位两期建图-11崩溃，保存原失败输出；按发生帧重放、取得原生栈后修复并完整重跑，不能简单跳帧计完成。
2. 对24期做质量筛查：固定结构重访、深度完整性、留出帧表面误差、对象识别/分割与描述。建立明确验收样本，再决定哪些能用于业务。
3. 统一动态配置并评估漏检、误检、ID切换和轨迹误差。原门框反例只证明局部修正；补充静止结构、移动相机、遮挡重现和不同日期。
4. 修复动态对象的错误描述与语义关联；不能把文字相似当作物理同一身份。
5. 将新各期地图明确接入统一索引，建立跨期实体ID和可见性证据后再判移动/缺失，并保存可撤销的历史更新。旧23组候选需核验，不能直接改成已确认。
6. 梳理服务器路径/依赖/模型配置，形成可重跑的入口；对下载、CPU准备、GPU建图与语义收尾分别计时，再决定并行策略。
7. 若继续做论文复现，再补齐其余官方序列、模型/特征配置、问答协议与严格性能评测；私有地图生成与论文全面复现分开报告。
''')
third='''# 第三方代码与许可证

本仓库保留实际使用的第三方Python核心与源码补丁。第三方许可证仍适用于其代码；仓库上传不表示重新授予本地适配代码任何额外开源许可。

| 组件 | 上游 | 本仓库内容 |
| --- | --- | --- |
| DAAAM | https://github.com/MIT-SPARK/DAAAM | 带修改的Python源码、配置、许可证、补丁 |
| DAAAM-ROS | 见固定提交与原项目引用 | 主工作树补丁快照（为空表示无tracked改动） |
| Hydra/Khronos/spark_dsg | MIT-SPARK对应项目 | 固定提交、补丁及原许可证 |
| DROID-SLAM | https://github.com/princeton-vl/DROID-SLAM | 仅本地调用适配，不包含其权重/源码 |
| LT-Mem | https://github.com/yumin1102/LT-Mem | 仅本地桥接，不包含其完整实现或数据 |

精确版本：`../upstream/source-manifest.json`。模型权重、数据集与额外SLAM代码的使用条款需各自遵守。`tools/native_scene_tools`中改自上游的代码保留其原作者说明。
'''
(O/'docs/THIRD_PARTY.md').write_text(third)
# Record a complete content manifest before Git metadata is introduced.
files=[]
for p in sorted(O.rglob('*')):
 if p.is_file():files.append({'path':str(p.relative_to(O)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
manifest={'prepared_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'target_account':'lrj1114','proposed_repository':'daaam-private-mapping','intended_visibility':'private','code_only':True,'files':files,'total_bytes':sum(x['bytes'] for x in files),'source_groups':groups,'publication_adjustments':['Batch remote address replaced by DAAAM_DATA_REMOTE in copied script only','Numerical report workspace paths de-identified'],'uploaded':False}
(O/'reports/export-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
for p in O.rglob('*.py'):ast.parse(p.read_text(),filename=str(p))
print(json.dumps({'directory':str(O),'files':len(files)+1,'bytes':manifest['total_bytes'],'syntax':'all Python sources parsed','status':metrics},ensure_ascii=False,indent=2))
