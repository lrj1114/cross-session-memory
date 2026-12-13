# 规范输入契约

这里是已有成果导入记忆库的规范，不是相机原始包的数据结构。完整源录制、RGB-D对齐、标定、位姿与DAAAM输入准备见 [DATA_GUIDE.md](DATA_GUIDE.md)。

`build --input canonical.json`允许其他建图/检测系统接入。顶层包含`sessions`、`observations`、`pairs`（可空）、`raw`（配准用的原坐标记录，可空）、`provenance`。

`sessions`：`id, dataset, map_root, coordinate_frame, first, last, frames, camera, regions`，时间为Unix秒，坐标为米。`camera`仅用于图集显示。区域ID只在该录制内部有意义。

`observations`：`id, source_id, native_object_id, entity_id, session_id, category, description, position, dimensions, coordinate_frame, first, last, samples, representative_frame, representative_time, rgb_path, crop_path, region_id, quality, depth_evidence, safety_relevant, legacy_entity_id, legacy_native_ltmem_track, source_graph, map_version`。

`samples`为实际`{frame,time}`列表，不填造未观测帧。`position_scope`说明中心位置来自单帧还是整期融合。实体ID与`source_id`必须可稳定恢复；身份不确定也可以先保存独立候选。不允许没有坐标系的三维点混入全球坐标。

当前采用全量导入，类别只作标签，不控制入库；未命中类别规则使用 `unclassified`，由应用视图选择所需类别。对外身份键统一为 `entity_id`，不再生成单独的对象ID或档案ID。`id` 是观测ID，用于区分同一实体的多次记录；`source_id`、`native_object_id` 是内部来源引用，不能当作另一套已去重实物身份。复核结果作为实体属性及显式关联依据导入；器材组用 `entity_scope=equipment_group` 表示。

缺少观测帧的源记录仍保留：`samples=[]`，`first`、`last`、`representative_frame`、`representative_time`、`rgb_path` 为 `null`，`evidence_status=missing_frames_and_time`。不得用录制起止时间代替对象观测时间，不生成虚构的代表照片；按历史截止时间查询时省略这些时间未知记录，全量查询仍可见。无有效位置时 `position=null`，不放置地图点。

`pairs`沿用本项目背景RGB-D验证结果：`source_id,target_id,source_session,target_session,geometry_verified,anchors`，每个被接受的anchor含`T_target_source_local,heldout_median_m,accepted`。矩阵方向是源到目标，必须有独立背景证据；一个局部矩阵不自动授权转换整个地图。

原图、数据库和模型置于输出/数据目录。核心算法不需读密钥，不调用收费服务，不发送图像到第三方。选择性记忆只记录外部文件引用和少量预览。

重跑相同快照应保持ID和行数；若改变版本或类别策略，使用新输出目录。本版实现离线导入与幂等更新，尚未实现跨版本地图修订的完整实体迁移与撤销重分组流程。
