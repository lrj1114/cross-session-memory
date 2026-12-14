# 26期当前版实体记忆与区域候选命名（2026-11-12）

入口：[实体记忆与跨期历史](http://127.0.0.1:8766/guide/实体记忆与跨期历史.html)；[26期区域聚合](http://127.0.0.1:8766/guide/26期语义与地点聚合.html)；[持续更新的汇报](http://127.0.0.1:8766/guide/DAAAM与LT-Mem当前进展汇报.html)。原11月10日记忆与11月11日缓存检索保留，不混算。

## 本轮实际执行与结果

- 从current-versions.json指定的26期当前地图读取20865条对象片段，包含五期修复版；全量归档到SQLite。
- 2109条达到既有静态深度支持门槛的样本重算CLIP ViT-B/16图像与文本特征。样本生成仍每期最多180，不是全部对象穷举身份核对。
- 不限制相邻日期，不指定唯一参考期。覆盖26期全部325种录制组合；同推断类别、尺寸比<2.5、图像余弦>=.88、文本>=.86，并在每个另一录制内互为前2，产生5821对外观建议。
- 每对先用目标裁剪区域外的互向SIFT匹配及实测深度，在当前各期坐标下拟合无缩放刚体变换。对应点按固定索引拆训练/留出，RANSAC只拟合训练点；留出中位残差<12cm、15cm内比例>=65%、至少8个留出内点、背景跨度>70px、目标中心一致性<80cm。
- 初次通过后，另取至少间隔12帧的独立背景图像对，再拟合/验证。两组变换对目标位置预测差<30cm，才算“局部几何支持”。68对通过；没有把目标裁剪自身特征当背景证据，没有升级为整图配准。
- 一对一筛选剩67对，再采用完整关联约束：实体组内任意两条观测都要有支持，每期最多一条。得到25组跨期候选、55条观测；其余合格单期观测也有实体ID，共2079个持久化候选实体。部分通过的边因组冲突或完整关联约束不并组，但仍保存为替代建议。
- 真实重放未修改的LT-Mem MemorySystem、ReIDScorer、ReIDArbiter、UpdatePolicy、VolatilityPriorEstimator，2109条输入产生2079 NEW_TRACK、30 MATCH。变化证据未知，UpdatePolicy保留PENDING，Delta记2079 APPEAR、30 HOLD，无MOVE/DISAPPEAR。首次录入不是真实刚出现；MATCH是算法候选关联，不是人工身份真值。
- 原生状态和全部转换记录已持久化，可重新恢复。实体观察保留各期原始坐标；供原生评分使用的坐标只通过实体组内直接局部变换映射至该实体首观测的参考坐标，不能跨实体当统一世界坐标。

## 数据与接口

`memory.sqlite3`：

| 表 | 内容 |
|---|---|
| source_observations | 20865条原始对象片段归档 |
| entities | 2079个候选实体：实体ID、状态、各期观测ID、原生track ID |
| observations | 2109条合格观测，实体外键、录制、时间、原图/裁剪路径和原坐标 |
| associations | 5821对检查结果，包括未解决/拒绝原因和局部变换、留出统计 |
| native_transitions | 2109次实际原生ReID/更新决定 |
| native_state | 可恢复的Live/Delta/Meta快照 |
| metadata | 版本、参数与清单 |

`entities.json`、`native-state.json`、`native-transitions.json`、`verified-pairs.json`保留机器可读副本；`pair-checks/`允许中断续做。`query_current_entity_memory.py ENTITY_ID --as-of 录制ID`只读查询历史，过滤未来观测、关联和原生决定；离线构造过候选，所以这个显示过滤不等于严格在线因果复现。实体ID在本次冻结版本内稳定；以后增量输入需要版本化身份继承，不能直接重跑分组覆盖为同一历史。当前SQLite不是旧版API的原地替换；新页面和报告明确指向本版，旧版单独可查。

## 区域命名

26期212个区域，按相机位置最近所属小地点、3D距离<=3米选15/50/85百分位多视角RGB，得到633张不同原图。211区有样本，1区没有合格画面，保留待补画面。

使用已有CLIP ViT-B/16在8种宽泛场景文本中按平均余弦排序生成候选类型，非概率、非VLM自由识图命名；整体说明结合多视角预测一致性和已有对象描述类别。混合预测会提示视野跨区/边界可能混合。地图页与聚合页分别展示：候选名称（待核对）、整体描述、原图证据、正式名称状态。正式地名均未填写；不冒充现场核对或覆盖整个区域。

`region-names/region-names.json`记录每张原图、帧号、距离、分类余弦及方法。`region-names/<录制>/dsg_with_candidate_region_names.json`是单独的原生场景图副本，ROOMS原生region_label、region_description、description和name写入候选名称/描述，并保留原值、候选状态、证据和正式名称空值；原图层成员、几何与原始DSG不变。页面保留R编号以区分多个同类型区域，不把同名区域自动跨日期合并。

## 局限和验证

物理身份人工确认仍为0。类别来自自动描述，可能错误。几何门槛是内部一致性，不是定位真值；重复结构、物体中心偏差、遮挡、裁剪错误仍可能误关联/漏关联。未重新观察到不判定移走或消失；本轮没有放宽成只看外观就合并，也没有为增加数量强行制造历史。

`validation.json`检查SQLite完整性、20865源观测、2109转换、2079原生轨迹恢复、实体完整关联/一对一约束、所有通过边的两组留出指标、只读和截止时间隔离、区域画面来源，以及页面交互/HTTP。实际Firefox截图已查看；Firefox截图后退出超时单独记录，服务器无头WebGL未作为通过项，二维默认可用。

脚本在/home/jialianzheng/daaam-tools：build_current_entity_candidates.py、verify_all_pair_entities.py、replay_current_entities_ltmem.py、publish_current_entity_memory.py、query_current_entity_memory.py、name_current_regions_multiview.py、attach_region_names_to_graphs.py、validate_current_entity_delivery.py。无收费API、无新建图、无基础模型训练；本轮确实新运行CLIP与本地Qwen的LT-Mem辅助协议，不再沿用前一轮“无模型调用”的说明。

地图导出通过current_map_annotations.py读取已保存命名/实体注释，并检查地图路径、对象质量JSON和原始层次图SHA256；来源不一致时拒绝挂接。35次本地Qwen协议调用有请求/响应留档，未调用云服务。
