"""Generate editable native draw.io cells and matching SVGs from one diagram specification.
No images are baked into the draw.io document: every box, label and connector is editable.
"""
from pathlib import Path
import xml.etree.ElementTree as E
import json,html,textwrap
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/technical-guide');R.mkdir(exist_ok=True)
COLORS={'data':('#EAF2FF','#3971AD'),'prep':('#F1EBFF','#8363B5'),'core':('#E9F6EC','#368751'),'post':('#E4F6F5','#2E8584'),'file':('#F8FAFC','#8492A6'),'limit':('#FFF1D9','#B47A25'),'bad':('#FDECEC','#BD5454')};pages=[]
class Page:
 def __init__(self,key,title,subtitle,lanes):self.key=key;self.title=title;self.subtitle=subtitle;self.lanes=lanes;self.nodes=[];self.edges=[];pages.append(self)
 def n(self,id,col,row,title,lines,kind='file'):
  node=dict(id=id,x=40+col*450,y=160+row*220,w=410,h=184,title=title,lines=lines,kind=kind);self.nodes.append(node);return id
 def e(self,s,t,label='',kind='normal',via=None):self.edges.append(dict(source=s,target=t,label=label,kind=kind,via=via))
p=Page('01-overview','01｜系统总览：输入、处理、输出','当前实现：三期已有录制 → 位姿准备 → DAAAM → 分期合图 → 时间检索；不是全套实时导航系统',['传感器与已有记录','本次新增的离线准备','单期 DAAAM 与语义后处理','多期结果与用户入口'])
p.n('O1',0,0,'输入① RealSense录制',['realsense.bag：RGB + 深度','相机内部参数、时间戳','8月27日 / 9月11日 / 9月14日','原始约30组/秒；bag不改写'],'data')
p.n('O2',0,1,'输入② 雷达与本体轨迹',['lidar/frames/*.npz','lidar/trajectory.csv：位置/朝向','原始坐标系逐次检查','所选三期点云已经在odom系'],'data')
p.n('O3',0,2,'输入③ 旧局部相机VO运动',['仅用于估计固定相机—本体外参','不使用旧VO的全局轨迹建新图','平地先验来自用户说明','这些准备不属于原始DAAAM输入'],'data')
p.n('O4',0,3,'远端26次先筛查',['完整轨迹CSV + 元数据 + 点云样本','11次轨迹异常，不直接建图','15次候选，仅三次完整处理','原始文件保留，不删除'],'prep')
p.n('O5',1,0,'A｜读取并准备RGB-D',['SDK深度对齐彩色；去畸变','约30Hz每3组取1组 → 约10Hz','640×360；深度转成米','输出 rgbd/ 与相机内参'],'prep')
p.n('O6',1,1,'B｜外参、时间与地面参考',['运动估计T_body_camera及+0.10s','实际深度—雷达独立几何核对','雷达拟合地面，校正缓慢漂移','跨次刚性yaw+XY配准'],'prep')
p.n('O7',1,2,'C｜生成逐帧相机世界位姿',['T_ref_cam = T_reg × C_floor','                  × T_world_body × T_body_cam','插值本体与地面变换','不外推位姿，排除无时间支持帧'],'prep')
p.n('O8',1,3,'统一输入 datasets/<日期>/',['RGB图像 / 深度npy（米）','camera_info.json / timestamps.json','pose/poses.txt：逐帧4×4矩阵','manifest.json：来源、帧数、限制'],'file')
p.n('O9',2,0,'D｜分割、跟踪与两路并行',['FastSAM → BoT-SORT跟踪','几何路：Khronos/Hydra融合','语义路：选帧选掩码 → DAM批描述','描述异步回填场景图'],'core')
p.n('O10',2,1,'E｜各期建图输出 maps/',['网格mesh.ply、原生dsg.json','corrections.yaml与跟踪时间','对象CSV、运行/显存报告','18141组输入完成原生融合'],'file')
p.n('O11',2,2,'F｜语义分层 semantics/',['描述文本 → CLIP 512维向量','原生地点区域聚类，8/9/7区域','建筑容器、邻近区域归属','本地Qwen3引用证据写区域摘要'],'post')
p.n('O12',2,3,'当前质量限制',['语义请求未匹配70 / 101 / 325','对象无描述58 / 65 / 226','平地先验、估计外参、配准残差','没有测绘真值与完整论文评测'],'limit')
p.n('O13',3,0,'G｜合图 merged/',['重编号节点/标签/边/顶点引用','保留各期独立ID与来源','原生Spark DSG可加载','合并网格，不重新统一TSDF融合'],'post')
p.n('O14',3,1,'H｜时间索引 temporal-index/',['5281条描述及实际观测采样区间','保留日期、session、ID、位置质量','深度不可靠者禁用地图定位','没有跨日期同一物体身份确认'],'post')
p.n('O15',3,2,'I｜本地查询服务',['中文问题 → 日期范围 + 英文实体','CLIP+词项排序 → Qwen3选证据','程序读取日期/位置/观测时间','Qwen3仅翻译外观，原文仍保留'],'post')
p.n('O16',3,3,'输出｜用户查看与导出',['8766网页；按日期叠加/单独地图','候选标记、视频/静态帧回看','完整PLY + 场景图JSON + 报告','当前是带时间的三维语义图原型'],'file')
for s,t,l in [('O1','O5','彩色/深度'),('O2','O6','本体/雷达'),('O3','O6','局部运动'),('O4','O2','选三期'),('O5','O8','图像与内参'),('O6','O7','外参/校正/配准'),('O7','O8','相机位姿'),('O8','O9','逐帧输入'),('O9','O10','融合与回填'),('O10','O11','后处理'),('O11','O13','三期语义图'),('O13','O14','映射与时间'),('O14','O15','检索记录'),('O15','O16','回答与证据')]:p.e(s,t,l)
p.e('O10','O12','审计','warn')

p=Page('02-input-poses','02｜输入、相机位姿与高度校正：详细数据准备','此页是本次适配流程；DAAAM消费RGB-D与相机位姿，本身不替我们解决相机SLAM或外参标定',['原始文件、初筛与选期','相机数据准备','标定与雷达参考','相机位姿及质量检查'])
p.n('A1',0,0,'A1｜只读清单与抽样',['collect_remote_sessions.py','远端目录demo-l3：26次','取得完整CSV、元数据、最多12帧样本','输出 inventory/、remote-inventory.json'],'prep')
p.n('A2',0,1,'A2｜全轨迹初筛',['audit_session_inventory.py','检查有限值、速度跳变、高度跨度','pose_valid不是精度保证','11次明显异常，不直接使用'],'prep')
p.n('A3',0,2,'A3｜选三期并复制数据',['8月27日复用原目录软链接','9月11日/14日复制完整bag及雷达','新bag核对远端/本地SHA256','输出 demo-l3/<日期>/'],'prep')
p.n('A4',0,3,'A4｜原始点云坐标系',['所选三期为odom世界坐标','不能再重复乘本体位姿','较早录制有body系，需另行处理','原始点云≠已经正确的相机位姿'],'limit')
p.n('B1',1,0,'B1｜SDK读取同步帧',['export_realsense_rgbd.py','深度对齐彩色图 optical frame','读取内部标定和深度比例','保留实际相机时间戳'],'prep')
p.n('B2',1,1,'B2｜图像与深度处理',['SDK反投影/重映射去畸变','缩放至640×360并同步缩放K','每3组取1组，约10Hz','深度npy为浮点米，0代表无效'],'prep')
p.n('B3',1,2,'B3｜导出输入文件',['rgb/*.png + depth/*.npy','camera_info.json：K、尺寸','timestamps.json：相机epoch秒','8月27日复用之前已导出RGB-D'],'file')
p.n('B4',1,3,'B4｜深度、时间支持边界',['建图使用0.25～8米深度','SDK首组同步有短暂启动偏移','不要把深度变化当作相机运动','末尾缺本体支持的帧不外推'],'limit')
p.n('C1',2,0,'C1｜从配对局部运动估外参',['estimate_camera_body_handeye.py','旧相机VO运动 + 本体局部运动','估计T_body_camera与时间偏移','T_bc平移约0.136m，偏移+0.10s'],'prep')
p.n('C2',2,1,'C2｜独立几何核对与留出',['validate_camera_lidar_geometry.py','各取32帧RGB-D与邻近雷达比较','中位NN约0.109/0.080/0.089m','不是厂家标定真值或绝对误差'],'prep')
p.n('C3',2,2,'C3｜实际地面拟合校正',['build_lidar_ground_reference.py','5m邻域、低于本体0.55～2.2m','RANSAC平面+稳健拟合/平滑','输出逐时刻C_floor；物体高度保留'],'prep')
p.n('C4',2,3,'C4｜跨期静态环境配准',['register_lidar_sessions.py','8月27日为参考；多初值trimmed ICP','仅yaw与XY平移，不缩放或扭高','输出session-registration.json'],'prep')
p.n('D1',3,0,'D1｜插值到相机采样时刻',['prepare_lidar_camera_dataset.py','t_body = t_camera + 0.10s','姿态SLERP，平移线性插值','严格限制在本体时间支持内'],'prep')
p.n('D2',3,1,'D2｜组装最终相机位姿',['T_ref_cam(t) = T_reg','  × C_floor(t) × T_world_body(t)','  × T_body_camera','保留真实朝向和相机离地高度'],'prep')
p.n('D3',3,2,'D3｜排除无支持帧并建链接',['三期分别剔除8 / 2 / 6帧','保留5989 / 6223 / 5929帧','RGB/深度用软链接复用','数据清单记录来源和先验'],'prep')
p.n('D4',3,3,'D4｜DAAAM实际输入',['datasets/<日期>/','RGB + Depth + K + timestamps','pose/poses.txt：每帧4×4矩阵','manifest.json + 位姿/网格检查'],'file')
for s,t in [('A1','A2'),('A2','A3'),('A3','B1'),('B1','B2'),('B2','B3'),('A3','C1'),('C1','C2'),('C2','D1'),('C3','C4'),('C4','D2'),('D1','D2'),('D2','D3'),('D3','D4'),('B3','D4')]:p.e(s,t)
p.e('A4','C3','所选三期坐标约定','warn');p.e('B4','D3','不能补造位姿','warn');p.e('C3','D2','地面校正')

p=Page('03-mapping','03｜单期DAAAM内部：几何路与异步语义路','来源：当前实际pipeline YAML、Hydra配置、run_realsense_daaam.py；绿色为运行的原生主链路',['逐帧视觉前端','几何重建与图后端','异步语义描述工作线程','回填、输出与审计'])
p.n('M1',0,0,'M1｜逐帧读入与预取',['RGB、深度（米）、K、相机4×4位姿','输入约10Hz，640×360','过滤无效/0.25～8m外深度','运行器启用预取、并行与重叠'],'prep')
p.n('M2',0,1,'M2｜FastSAM分割',['FastSAM-x，输入imgsz 384×640','生成物体/背景二维掩码','小区域过滤阈值75像素','不等于已经知道物体类别'],'core')
p.n('M3',0,2,'M3｜BoT-SORT跟踪',['CLIP ReID特征，track_buffer=30','跨帧关联二维片段和语义label','记录实际逐帧timestamps','产生轨迹片段，不保证物理身份正确'],'core')
p.n('M4',0,3,'M4｜片段与观察窗口',['掩码+轨迹ID+RGB-D+相机位姿','几何与语义共享这些观察','足够观察才进入选帧任务','不是对每一张图单独调用大模型'],'core')
p.n('G1',1,0,'G1｜Khronos活动窗口',['外部跟踪ID和二维掩码投到3D','体素0.2m，截断0.6m','14m空间窗口，TSDF积分','逐帧融合；图/网格输出约5Hz'],'core')
p.n('G2',1,1,'G2｜三维对象与地点',['重建满足条件的对象片段','估计可通行表面并提取地点','从几何与观察关联语义ID','原生OBJECTS / TRAVERSABILITY'],'core')
p.n('G3',1,2,'G3｜Hydra/Khronos后端',['维护图节点、边、网格引用','配置启用对象节点合并/优化','本次loop_constraints_used=0','不能据此声称已验证全局回环精度'],'core')
p.n('G4',1,3,'G4｜几何输出',['hydra_output/backend/mesh.ply','dsg.json：节点、边、对象属性','网格顶点/面、相机观察关系','常规对象与背景节点区别统计'],'file')
p.n('S1',2,0,'S1｜异步选帧与掩码分配',['min_frames_max_size策略','最少8次观察；面积/位置评分','slack=1；每批目标16掩码','query_interval_frames=30'],'core')
p.n('S2',2,1,'S2｜DAM-3B批量描述',['dam_multi_image，2工作线程','同批处理多个图像/掩码','最多生成128 token','输出片段英文详细外观描述'],'core')
p.n('S3',2,2,'S3｜语义响应与标识匹配',['把worker响应匹配回请求ID','保存描述与实际跟踪时间历史','异步回填，无需等每帧标注完成','已请求、收到、已回填需要分别核对'],'core')
p.n('S4',2,3,'S4｜本次关闭的特征分支',['per-frame CLIP = false','selected-frame CLIP = false','sentence embedding为空','后面另算描述文本CLIP替代特征'],'limit')
p.n('E1',3,0,'E1｜回填场景图与背景记录',['描述回填原生图语义metadata','未进入三维对象的跟踪另存背景','背景深度位置可能不可靠','corrections.yaml / background YAML'],'core')
p.n('E2',3,1,'E2｜结束、排空、保存',['等待约119s语义收尾','三期队列均0，但未匹配非0','70 / 101 / 325，finished=false','队列空 ≠ 所有任务成功'],'prep')
p.n('E3',3,2,'E3｜对象与资源审计',['audit_map.py检查原生融合帧数','导出object-descriptions.csv','图中空/unknown对象58/65/226','GPU进程显存与整卡利用率分开'],'prep')
p.n('E4',3,3,'E4｜每期最终产物 maps/',['mesh.ply + dsg.json','跟踪时间、描述与background对象','end-to-end-report.json','gpu-job-summary.json + CSV'],'file')
for s,t in [('M1','M2'),('M2','M3'),('M3','M4'),('M4','G1'),('G1','G2'),('G2','G3'),('G3','G4'),('M4','S1'),('S1','S2'),('S2','S3'),('S3','E1'),('G4','E1'),('E1','E2'),('E2','E3'),('E3','E4')]:p.e(s,t)
p.e('S4','E4','特征替代在后处理页','warn')

p=Page('04-memory','04｜区域、合图与时间索引：哪些字段从哪里来','场景图的节点、边、时间记录是真实输出；各期独立身份保留，没有伪造跨日期同一对象的连续轨迹',['每期语义后处理','跨期合并图与网格','从真实记录构建时间索引','浏览、导出和边界'])
p.n('P1',0,0,'P1｜提取已有描述',['输入 maps/<日期>/dsg.json','从对象/背景metadata及corrections取描述','排除空、unknown、占位label','输出descriptions.json'],'post')
p.n('P2',0,1,'P2｜文本检索向量',['prepare_scene_features.py','本地CLIP ViT-B-16编码描述文本','归一化512维向量','不是论文局部图像CLIP+Sentence-T5'],'post')
p.n('P3',0,2,'P3｜原生区域与层次',['cluster_places：地点语义边权聚类','8 / 9 / 7个自动区域','build_hierarchy：每期建筑容器','暂不代表房间/建筑名称识别'],'post')
p.n('P4',0,3,'P4｜对象区域归属与摘要',['平地XY近邻，最多5m启发式','本地Qwen3选已有证据再写概述','保留原始引用，允许未关联','输出clustered_dsg_with_summaries.json'],'post')
p.n('U1',1,0,'U1｜三期已在同一参考系',['之前已把T_reg用于输入相机位姿','maps/semantics已在参考坐标','合图时不重复旋转或平移','输入为三个带来源的分期图'],'file')
p.n('U2',1,1,'U2｜原生场景图并集',['merge_temporal_dsg.py','重编号节点ID、语义label、边端点','重映射特征、来源和节点引用','每个节点保留session与原ID'],'post')
p.n('U3',1,2,'U3｜时间补齐与网格拼合',['原生已有first/last区间保持','缺区间节点取真实跟踪时间补齐','mesh顶点/面索引偏移后拼接','不把多期重叠表面重新TSDF融合'],'post')
p.n('U4',1,3,'U4｜校验与正式文件',['原生Spark DSG加载、ID/边校验','16153节点，21165边','1499771顶点 / 1915048面','merged/temporal_dsg.json + mesh.ply'],'file')
p.n('T1',2,0,'T1｜按日期读取描述与向量',['build_temporal_scene_index.py','records.json / embeddings.npy','5281条可检索描述片段','ID = session + source_node_id'],'post')
p.n('T2',2,1,'T2｜实际观测时间',['corrections.temporal_history.timestamps','取当前有效输入区间内采样','相邻采样间隔>0.25s则分段','保留原生区间、时间来源与样本数'],'post')
p.n('T3',2,2,'T3｜位置可靠性与回看定位',['常规重建对象保留估计位置','背景深度限0.25～8m，否则标不可靠','不可靠者禁标记/区域归属、降排序','真实采样时间匹配最近RGB帧'],'post')
p.n('T4',2,3,'T4｜索引输出',['records：日期/描述/坐标/质量/区间','sessions：各期范围、区域摘要','embeddings.npy：文本向量','node-id-map：对应合并图节点'],'file')
p.n('V1',3,0,'V1｜三期地图显示',['render_temporal_scene.py','各期网格采样最多60000点','相机轨迹、对象、地点、区域','独立HTML按日期过滤或叠加'],'post')
p.n('V2',3,1,'V2｜视频与图像证据',['按实际输入帧时间制作H264视频','640×360，约10Hz','对应日期视频支持Range拖动','附近时刻≠精确DAM掩码证据'],'post')
p.n('V3',3,2,'V3｜用户可拿走的产物',['temporal-map.html：查看','merged/*.json、mesh.ply：完整图/网格','temporal-index：时间检索','videos：彩色回看；报告/日志'],'file')
p.n('V4',3,3,'尚未验证的论文4D能力',['跨期物理对象统一身份','同一对象的变化/移动连续历史','可靠动态对象轨迹与场景重建','多步工具推理与论文协议准确率'],'limit')
for s,t in [('P1','P2'),('P2','P3'),('P3','P4'),('P4','U1'),('U1','U2'),('U2','U3'),('U3','U4'),('P4','T1'),('T1','T2'),('T2','T3'),('T3','T4'),('U4','V1'),('T4','V1'),('T4','V2'),('V1','V3'),('V2','V3')]:p.e(s,t)
p.e('U4','V4','合图不等于身份协调','warn')

p=Page('05-query','05｜用户问答、地图定位与证据回看','目前是固定检索流程 + 本地模型证据筛选/翻译；不是完整的论文工具调用代理',['用户与日期选择','检索与证据选择','事实读取与回答','用户操作与拒答'])
p.n('Q1',0,0,'Q1｜电脑浏览器入口',['SSH -L把本地8766转到服务器','浏览器访问127.0.0.1:8766','服务器仅监听回环地址','语言模型本地8767，不需云API'],'data')
p.n('Q2',0,1,'Q2｜问题与范围',['中文问题 + 可选英文关键词','下拉：自动 / 日期 / 历史 / 最新','最新=9月14日，不是今天','支持比较时选多期记录'],'data')
p.n('Q3',0,2,'Q3｜日期解析与限制',['select_sessions：规则读取日期','未知日期或今天无记录返回错误','楼层/经纬度/停留时长有明确限制','不偷偷切换到另一录制来作答'],'post')
p.n('Q4',0,3,'Q4｜实体关键词',['未手填关键词时Qwen3提英文实体','剔除日期、历史、现在等时间词','例如：glass door / palm tree','仅用于找对象，不让模型猜坐标'],'post')
p.n('R1',1,0,'R1｜CLIP文本检索',['用相同ViT-B-16编码查询','只在选中日期内检索','cosine + 英文词项覆盖','每个日期取前3个候选'],'post')
p.n('R2',1,1,'R2｜位置质量降权',['得分0.8×cos + 0.2×词项覆盖','背景位置可信时减0.04','背景深度不可靠时减0.20','降低粗略背景坐标的优先级'],'post')
p.n('R3',1,2,'R3｜本地模型筛证据',['Qwen3-4B Q4_K_M + llama.cpp','每期最多选2条已有ID','只能从候选ID中返回','没有可靠描述匹配时可不选'],'post')
p.n('R4',1,3,'R4｜证据选择边界',['候选存在≠对象真实存在','文本匹配≠原图识别正确','模型不赋予跨期同一对象身份','复杂数量/空间推理尚未验收'],'limit')
p.n('F1',2,0,'F1｜程序读取日期与时空字段',['由索引读取capture_date与ID','读取估计position_m及支持标记','读取实际observations区间','历史/最新由程序标注，不由模型猜'],'post')
p.n('F2',2,1,'F2｜外观翻译与原文并列',['Qwen3只翻译选中描述','保留英文原始描述供核对','不把日期/位置交给模型生成','多期对象依然独立，不声称变化'],'post')
p.n('F3',2,2,'F3｜结构化返回',['候选列表+日期范围+证据ID','回答+服务端耗时','每条时间来源、最近帧索引','位置不可靠者明确不可定位'],'file')
p.n('F4',2,3,'F4｜可审计记录',['production-validation.json旧样例','technical-guide/verification-latest.json','保存功能检查与原始响应','不是人工标注问答准确率'],'file')
p.n('W1',3,0,'W1｜地图日期过滤与标记',['选择一个日期可隔离看地图','查询后过滤到选中日期','仅支持定位的候选可标记','换日期清掉旧高亮避免混淆'],'post')
p.n('W2',3,1,'W2｜回看对应期视频',['点击附近时刻视频/静态画面','读取同session的实际RGB文件','视频时间=观测时刻−录制起点','需要人工确认画面与描述一致'],'post')
p.n('W3',3,2,'W3｜逐项验证入口',['当前日期玻璃门；历史日期玻璃门','三期对比；棕榈树观测时间','区域摘要；地图标记；视频拖动','未知日期/楼层/不存在对象拒答'],'prep')
p.n('W4',3,3,'没有接通的代理工具链',['任意半径场景查询','区域出入时间、停留时长','机器人轨迹推理、顺序任务定位','可靠全局数量与动态变化判断'],'limit')
for s,t in [('Q1','Q2'),('Q2','Q3'),('Q3','Q4'),('Q4','R1'),('R1','R2'),('R2','R3'),('R3','F1'),('F1','F2'),('F2','F3'),('F3','F4'),('F3','W1'),('F3','W2'),('W1','W3'),('W2','W3')]:p.e(s,t)
p.e('R3','R4','需要人工验收','warn');p.e('W3','W4','不列为已实现','warn')

p=Page('06-verification','06｜如何验证、如何理解当前4D、哪些仍需真值','自动检查只判断功能与来源一致性；人工核对和真值评测是独立验收，不能合并成一个“通过率”',['功能与来源：可自动复查','语义缺口：直接证据','几何：内部残差与真值区别','4D：当前能展示与未实现'])
p.n('C01',0,0,'C01｜输入与融合计数',['verify_current_system.py --live','每期RGB/深度软链接可访问','帧数=时间数=位姿数=原生融合数','旋转矩阵合法≠位姿准确'],'prep')
p.n('C02',0,1,'C02｜服务与日期一致性',['状态ready、三期加载正确','三期玻璃门返回各期ID','未加载日期返回错误','不支持楼层/经纬度不编答案'],'prep')
p.n('C03',0,2,'C03｜地图/视频/索引来源',['ID对应源图与合并图映射','区间在实际采样日期内','PNG和视频拖动接口可用','人工看候选画面判断语义是否对'],'prep')
p.n('C04',0,3,'自动输出≠质量全部通过',['verification-latest.json详细证据','manual-verification.csv人工记录表','保留失败与不确定项','不把17项功能检查当100%准确率'],'limit')
p.n('C05',1,0,'C05｜对象CSV真实缺描述',['8月27日：1030中58个空/unknown','9月11日：979中65个空/unknown','9月14日：1047中226个空/unknown','报告附原始CSV行号与节点ID'],'bad')
p.n('C06',1,1,'C06｜语义任务收尾状态',['pending_prompted_ids=70/101/325','queued四路均0但finished=false','与无描述节点不是同一统计总体','不能相加；不能只因队列空宣告完成'],'bad')
p.n('C07',1,2,'C07｜有描述也可能不正确',['人工对照RGB与物体外观','检查位置、时间、ID、区域归属','记录正确/错误/不确定','未知原因尚未定位到每个请求'],'prep')
p.n('C08',1,3,'语义精度仍未评测',['需人工标注代表性真实对象','统计准确率、召回与重复率','漏检对象不会自动出现在CSV中','5281条片段≠真实物体数量'],'limit')
p.n('C09',2,0,'C09｜实际网格地面抽样',['沿每期轨迹取80个局部位置','2.5m XY邻域拟合近地面平面','地面5%～95%范围约','0.305 / 0.160 / 0.290m'],'prep')
p.n('C10',2,1,'C10｜独立几何与跨期残差',['深度—雷达NN约8～11cm','跨期NN中位约0.104/0.180m','是采样、重叠、先验下的一致性','不是绝对测量误差或地图精度'],'prep')
p.n('C11',2,2,'C11｜人工看重影与漂浮',['各期单看和多期叠加比较','关注墙/门/地面重复与倾斜','可查看完整PLY或网格高度报告','相机z跨度不是网格地面精度'],'prep')
p.n('C12',2,3,'绝对几何精度仍未评测',['需要独立相机/物体/地面真值','平地先验可能抹掉真实地形','地面约1cm留出一致性不等于','重建网格或定位误差只有1cm'],'limit')
p.n('C13',3,0,'C13｜目前确有时间维度',['三维坐标 + 日期 + 观测区间','保留采样来源与每期独立节点','支持where/when和历史检索','称为带时间的三维语义场景图原型'],'post')
p.n('C14',3,1,'C14｜已能展示的论文式元素',['三维地图 + 对象文字描述','地点/区域层次与观察时间','按录制日期选择与证据回看','可做展示排版，质量需另验收'],'post')
p.n('C15',3,2,'C15｜不具备完整连续4D重建',['PLY只是静态三维网格','当前没有已验证的动态对象轨迹','跨日期没有确认同一物体身份','日期切换不是同物体变化重建'],'limit')
p.n('C16',3,3,'论文完整4D目标仍有差距',['需可靠片段协调、动态跟踪','一致的对象描述/位置历史','完整工具代理和同协议评测','不能给静态叠图加时间就称全复现'],'limit')
for s,t in [('C01','C02'),('C02','C03'),('C03','C04'),('C05','C06'),('C06','C07'),('C07','C08'),('C09','C10'),('C10','C11'),('C11','C12'),('C13','C14'),('C14','C15'),('C15','C16')]:p.e(s,t)

W,H=1840,1160
mxfile=E.Element('mxfile',host='app.diagrams.net',agent='Codex native XML generator',version='24.7.17',type='device');manifest=[]
for page in pages:
 d=E.SubElement(mxfile,'diagram',id=page.key,name=page.title);model=E.SubElement(d,'mxGraphModel',dx='1840',dy='1160',grid='1',gridSize='10',guides='1',tooltips='1',connect='1',arrows='1',fold='1',page='1',pageScale='1',pageWidth=str(W),pageHeight=str(H),math='0',shadow='0');root=E.SubElement(model,'root');E.SubElement(root,'mxCell',id='0');E.SubElement(root,'mxCell',id='1',parent='0')
 def cell(id,label,x,y,w,h,style):
  c=E.SubElement(root,'mxCell',id=id,value=label,style=style,vertex='1',parent='1');E.SubElement(c,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),**{'as':'geometry'});return c
 cell('page_title',page.title,40,20,1760,45,'text;html=0;align=left;verticalAlign=middle;fontSize=28;fontStyle=1;fontFamily=Noto Sans CJK SC;strokeColor=none;fillColor=none;')
 cell('page_subtitle',page.subtitle,40,68,1760,35,'text;html=0;align=left;fontSize=16;fontFamily=Noto Sans CJK SC;strokeColor=none;fillColor=none;')
 for i,lane in enumerate(page.lanes):cell('lane'+str(i),lane,40+450*i,115,410,35,'rounded=1;whiteSpace=wrap;html=0;align=center;fontSize=18;fontStyle=1;fontColor=#26354A;fillColor=#E7ECF3;strokeColor=none;')
 svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 Z" fill="#60748A"/></marker></defs>',f'<rect width="{W}" height="{H}" fill="white"/>']
 def st(x,y,text,size=15,bold=False,color='#223044'):return f'<text x="{x}" y="{y}" font-family="Noto Sans CJK SC, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{html.escape(text)}</text>'
 svg += [st(40,53,page.title,28,True),st(40,91,page.subtitle,16)]
 for i,lane in enumerate(page.lanes):svg += [f'<rect x="{40+450*i}" y="115" width="410" height="35" rx="6" fill="#E7ECF3"/>',st(54+450*i,139,lane,18,True)]
 nodes={n['id']:n for n in page.nodes}
 for idx,e in enumerate(page.edges):
  s,t=nodes[e['source']],nodes[e['target']];same=s['x']==t['x'];down=t['y']>=s['y']+s['h'];
  if same:
   if down and t['y']-s['y']<=220:points=[(s['x']+s['w']/2,s['y']+s['h']),(t['x']+t['w']/2,t['y'])];ports='exitX=0.5;exitY=1;entryX=0.5;entryY=0;'
   else:
    gutter=s['x']+s['w']+12;points=[(s['x']+s['w'],s['y']+s['h']/2),(gutter,s['y']+s['h']/2),(gutter,t['y']+t['h']/2),(t['x']+t['w'],t['y']+t['h']/2)];ports='exitX=1;exitY=0.5;entryX=1;entryY=0.5;'
  elif t['x']>s['x']:
   # Travel between rows in the 40px lane gutters; long links use a row gap.
   sx,sy=s['x']+s['w'],s['y']+s['h']/2;tx,ty=t['x'],t['y']+t['h']/2
   if abs(t['x']-s['x'])<451:mid=sx+20;points=[(sx,sy),(mid,sy),(mid,ty),(tx,ty)]
   else:
    yy=s['y']+s['h']+16;points=[(sx,sy),(sx+10,sy),(sx+10,yy),(tx-10,yy),(tx-10,ty),(tx,ty)]
   ports='exitX=1;exitY=0.5;entryX=0;entryY=0.5;'
  else:
   sx,sy=s['x'],s['y']+s['h']/2;tx,ty=t['x']+t['w'],t['y']+t['h']/2;yy=max(s['y']+s['h'],t['y']+t['h'])+14;points=[(sx,sy),(sx-10,sy),(sx-10,yy),(tx+10,yy),(tx+10,ty),(tx,ty)];ports='exitX=0;exitY=0.5;entryX=1;entryY=0.5;'
  style='edgeStyle=orthogonalEdgeStyle;rounded=0;html=0;endArrow=block;endFill=1;strokeColor=#60748A;strokeWidth=1.5;fontSize=12;labelBackgroundColor=#FFFFFF;'+ports+('dashed=1;strokeColor=#B47A25;' if e['kind']=='warn' else '')
  c=E.SubElement(root,'mxCell',id='edge'+str(idx),value='',style=style,edge='1',parent='1',source=e['source'],target=e['target']);geom=E.SubElement(c,'mxGeometry',relative='1',**{'as':'geometry'})
  if len(points)>2:
   arr=E.SubElement(geom,'Array',**{'as':'points'})
   for x,y in points[1:-1]:E.SubElement(arr,'mxPoint',x=str(x),y=str(y))
  svg.append('<polyline points="'+' '.join(f'{x},{y}' for x,y in points)+'" fill="none" stroke="#60748A" stroke-width="1.5" marker-end="url(#arrow)"'+(' stroke-dasharray="6,4"' if e['kind']=='warn' else '')+'/>')
  if False and e['label']:
   mid=points[len(points)//2];svg.append(st(mid[0]+3,mid[1]-6,e['label'],11,color='#42556D'))
 for n in page.nodes:
  fill,stroke=COLORS[n['kind']];label=n['title']+'\n'+'\n'.join(n['lines']);cell(n['id'],label,n['x'],n['y'],n['w'],n['h'],f'rounded=1;arcSize=8;whiteSpace=wrap;html=0;align=left;verticalAlign=middle;spacingLeft=14;spacingRight=10;fontSize=15;fontFamily=Noto Sans CJK SC;fillColor={fill};strokeColor={stroke};strokeWidth=1.4;')
  svg.append(f'<rect x="{n["x"]}" y="{n["y"]}" width="{n["w"]}" height="{n["h"]}" rx="9" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>');svg.append(st(n['x']+13,n['y']+29,n['title'],17,True))
  for j,line in enumerate(n['lines']):svg.append(st(n['x']+13,n['y']+59+j*24,line,15))
 legend='蓝：原始输入  紫：本次离线准备  绿：DAAAM主链路  青：后处理/查询  灰：文件输出  黄/红：限制或已发现缺口'
 cell('legend',legend,40,1060,1760,30,'text;html=0;align=left;fontSize=15;fontFamily=Noto Sans CJK SC;strokeColor=none;fillColor=none;');svg.append(st(40,1083,legend,15));svg.append(st(40,1115,'生成日期：2026-11-01｜图中每个框、文字、箭头均为可编辑draw.io对象；详细参数、证据与人工验证步骤见同目录说明文档。',14));svg.append('</svg>');(R/(page.key+'.svg')).write_text('\n'.join(svg));manifest.append(dict(page=page.key,title=page.title,nodes=len(page.nodes),edges=len(page.edges)))
path=R/'DAAAM当前技术流程.drawio';
if hasattr(E,'indent'):E.indent(mxfile)
E.ElementTree(mxfile).write(path,encoding='utf-8',xml_declaration=True)
# Structural verification of native editable pages and all edge endpoints.
tree=E.parse(path)
for diagram in tree.getroot().findall('diagram'):
 cells=diagram.findall('./mxGraphModel/root/mxCell');ids={c.get('id') for c in cells};assert len(ids)==len(cells)
 for c in cells:
  if c.get('edge')=='1':assert c.get('source') in ids and c.get('target') in ids
(R/'diagram-manifest.json').write_text(json.dumps(dict(drawio_file=path.name,pages=manifest,editable_shapes=True,embedded_images=0),ensure_ascii=False,indent=2))
links=''.join(f'<section><h2>{html.escape(p.title)}</h2><p><a href="{p.key}.svg">打开SVG</a> · <a href="{p.key}.png">打开PNG</a></p><img src="{p.key}.svg" alt="{html.escape(p.title)}"></section>' for p in pages)
(R/'流程图预览.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>DAAAM当前技术流程</title><style>body{font:16px system-ui;margin:24px;background:#f5f7fb}section{background:white;padding:20px;margin:24px 0;border:1px solid #d6deea}img{width:100%;height:auto}a{color:#1358a3}</style><h1>DAAAM当前技术流程（6页）</h1><p><a href="技术流程与逐项验证指南.md">详细图解与逐项验证指南</a> · <a href="4D时间切片演示.html">实际观测时间切片演示</a> · <a href="manual-verification.csv">人工验收表</a> · <a href="质量证据.png">语义缺口与几何残差证据图</a></p><p><a href="DAAAM当前技术流程.drawio" download>下载可编辑draw.io文件</a>；在diagrams.net打开后，用底部标签切换六页。SVG/PNG用于直接预览。</p>'+links+'</html>')
print(json.dumps(dict(file=str(path),pages=manifest),ensure_ascii=False,indent=2))

# Keep page 1 on the clearer seven-stage overview after regenerating the detailed pages.
import subprocess,sys
subprocess.run([sys.executable,str(Path(__file__).with_name('refine_overview_diagram.py'))],check=True)
