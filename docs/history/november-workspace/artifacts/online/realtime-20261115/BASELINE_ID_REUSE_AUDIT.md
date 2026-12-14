# 第一期历史 ID 接续：只读证据抽查

审计时本期已处理到源帧 **4533**；发现 5 个第一期已有 ID 接入本期观测，本次检查其中最早接续的 3 组。读取使用 SQLite `mode=ro` 和读事务，没有修改运行中的数据库。

**结论：3 组都能在证据图中找到相容类别，未发现明显框错物体类别；确认实物身份的组数仍为 0。** 排水口的固定环境对应较合理，两组路锥存在同款重复、遮挡和视角差异。此处是助手看图抽查，不是独立人工标注真值或身份准确率验收。

|实体 ID 后缀|类别|首次接续分数|位置差|颜色相似度|记录候选数|次优差距|
|---|---|---:|---:|---:|---:|---:|
|17284b3c|traffic_cone|0.669023|1.165 m|0.888|1|无第二候选|
|cb26c719|traffic_cone|0.764872|0.463 m|0.847|2|0.263|
|ad19276d|drain|0.727159|0.758 m|0.871|1|无第二候选|

分数不是概率。当前规则门槛为总分 0.66、颜色相似度 0.83、存在次优候选时差距至少 0.10。三个结果的尺寸相似度均缺失；“仅一个候选”只表示当前局部候选库记录了一项，不排除实际场景中的相似物体。

## entity-e8688730f3495d5b17284b3c — traffic_cone

历史最新状态时间（北京时间）：2026-08-13T15:27:05.467+08:00；本期首次接续：2026-09-14T11:13:10.964+08:00。历史实际源图时间与状态入档时间可能不同，以下单独记录。

历史框在画面左边缘，框内为条纹路锥；新框内也为道路上的条纹路锥。两图道路、红色步行/骑行带、绿篱相容。附近存在多只外形相似路锥，历史目标还受到画面边缘截断，无法用两图证明是同一只实物。

分数0.669仅略高于0.66接续门槛；1.165米的位置差和通用颜色直方图不构成唯一身份。候选库只有1项也不意味着现场没有相似对象。

关联方法：`cross_session`；状态：`supported`；理由：`shared_position_and_features / distinct_best_candidate`。记录仍然是模型支持关联，`identity_confirmed=false`。

- 历史最新证据：帧 663，2026-08-13T15:27:04.867+08:00，bbox=[0.25505900382995605, 144.29869079589844, 32.980010986328125, 203.0687713623047]；[证据图](../../../../../../archive-backup/artifacts/online/raw-stream/evidence/bb9d80c6bebec7d48745656139ac2ba0194f5bec0a81637d690eb2a0f79dbf45.jpg)；[原始 RGB](/home/jialianzheng/daaam-runtime/all-sessions-20261106/20260813_152548/droid-dataset/rgb/000663.png)。
- 本期首次接续证据：帧 530，2026-09-14T11:13:10.964+08:00，bbox=[205.0, 153.0, 220.0, 185.0]；[证据图](../../../../../../archive-backup/artifacts/online/raw-stream/evidence/400e9f70eceeeb1266f383aac8612aefa5f42f834ad071a695c25b1fa09faf6a.jpg)；[原始 RGB](/home/jialianzheng/daaam-runtime/all-sessions-20261106/20260914_111154/rgbd/rgb/000530.png)。
- 历史匹配特征真正来源：帧 663，2026-08-13T15:27:04.867+08:00，bbox=[0.25505900382995605, 144.29869079589844, 32.980010986328125, 203.0687713623047]；[证据图](../../../../../../archive-backup/artifacts/online/raw-stream/evidence/bb9d80c6bebec7d48745656139ac2ba0194f5bec0a81637d690eb2a0f79dbf45.jpg)；[原始 RGB](/home/jialianzheng/daaam-runtime/all-sessions-20261106/20260813_152548/droid-dataset/rgb/000663.png)。

## entity-906aeb1698787b9acb26c719 — traffic_cone

历史最新状态时间（北京时间）：2026-08-13T15:35:14.524+08:00；本期首次接续：2026-09-14T11:13:17.772+08:00。历史实际源图时间与状态入档时间可能不同，以下单独记录。

历史最新证据像素落在道路第三只条纹路锥，新框同样框住条纹路锥。真正用于匹配的历史颜色特征来自更早帧777（左边缘有框），该特征在后来的无框观测之后被保留。已分别查看最新历史图、特征源图和新图；物体类别相容，但同款路锥较多，不能确认唯一实物身份。

匹配特征的源图与历史最新证据图不同，必须显式保留和展示特征来源；跨期ID接续还继承了第一期内部关联可能产生的误差。

关联方法：`cross_session`；状态：`supported`；理由：`shared_position_and_features / distinct_best_candidate`。记录仍然是模型支持关联，`identity_confirmed=false`。

- 历史最新证据：帧 5225，2026-08-13T15:34:41.751+08:00，pixel=[366, 231]（没有保存框，不补画虚构框）；[证据图](../../../../../../archive-backup/artifacts/online/raw-stream/evidence/58b70fecdc068f1d434b4fb9f6dc42ac03b8212e6057be4ca33ccd5d9fa84c6b.jpg)；[原始 RGB](/home/jialianzheng/daaam-runtime/all-sessions-20261106/20260813_152548/droid-dataset/rgb/005225.png)。
- 本期首次接续证据：帧 598，2026-09-14T11:13:17.772+08:00，bbox=[267.8362731933594, 136.82864379882812, 278.3534240722656, 157.72824096679688]；[证据图](../../../../../../archive-backup/artifacts/online/raw-stream/evidence/6db5a9958b7b9b5149c778addab65e935d9e44584371086c175e35f05b9845f8.jpg)；[原始 RGB](/home/jialianzheng/daaam-runtime/all-sessions-20261106/20260914_111154/rgbd/rgb/000598.png)。
- 历史匹配特征真正来源：帧 777，2026-08-13T15:27:16.280+08:00，bbox=[0.6805920600891113, 152.04632568359375, 45.3388786315918, 213.09730529785156]；[证据图](../../../../../../archive-backup/artifacts/online/raw-stream/evidence/96de1296963040d1e001e6d5cc4b1f336c97967d67edb752fadbfd24f9744dfa.jpg)；[原始 RGB](/home/jialianzheng/daaam-runtime/all-sessions-20261106/20260813_152548/droid-dataset/rgb/000777.png)。

## entity-929c1e67142a7ccdad19276d — drain

历史最新状态时间（北京时间）：2026-08-13T15:27:19.084+08:00；本期首次接续：2026-09-14T11:13:18.773+08:00。历史实际源图时间与状态入档时间可能不同，以下单独记录。

历史框和新框内均可见靠路缘的长方形排水格栅；查看新图局部放大后能辨认格栅条纹，不是仅框住树荫。红色路面、绿篱与路缘场景相容，固定设施对应较有解释性，但两张图和当前定位误差仍不足以独立验收身份。

新检测分数0.265和历史检测分数0.270均较低；同一路段也可能有重复格栅。约0.758米位置差不能直接解释为设施移动。

关联方法：`cross_session`；状态：`supported`；理由：`shared_position_and_features / distinct_best_candidate`。记录仍然是模型支持关联，`identity_confirmed=false`。

- 历史最新证据：帧 760，2026-08-13T15:27:14.578+08:00，bbox=[470.26861572265625, 332.7297668457031, 542.3363647460938, 357.4527893066406]；[证据图](../../../../../../archive-backup/artifacts/online/raw-stream/evidence/0e22a3a43028fefae145917a1493024054dbdd8e71cc18ce12f1b1a5e26735b4.jpg)；[原始 RGB](/home/jialianzheng/daaam-runtime/all-sessions-20261106/20260813_152548/droid-dataset/rgb/000760.png)。
- 本期首次接续证据：帧 608，2026-09-14T11:13:18.773+08:00，bbox=[454.20257568359375, 190.56427001953125, 556.3583374023438, 251.45025634765625]；[证据图](../../../../../../archive-backup/artifacts/online/raw-stream/evidence/7eb735871f147a543552cb5b6a040f918d9e3adc8db0d37d19a0f985758c5a39.jpg)；[原始 RGB](/home/jialianzheng/daaam-runtime/all-sessions-20261106/20260914_111154/rgbd/rgb/000608.png)。
- 历史匹配特征真正来源：帧 760，2026-08-13T15:27:14.578+08:00，bbox=[470.26861572265625, 332.7297668457031, 542.3363647460938, 357.4527893066406]；[证据图](../../../../../../archive-backup/artifacts/online/raw-stream/evidence/0e22a3a43028fefae145917a1493024054dbdd8e71cc18ce12f1b1a5e26735b4.jpg)；[原始 RGB](/home/jialianzheng/daaam-runtime/all-sessions-20261106/20260813_152548/droid-dataset/rgb/000760.png)。

## 未完成的验收

还需要独立跨期身份标注或稳定可辨认的设施特征，覆盖重复路锥、相邻排水口、遮挡、换位和替换。不能将连续跟踪的多帧记录计算成多次独立身份确认，也不能将位置估计差直接认定为实物移动。

完整候选分数、状态时间、观测时间、图片哈希、历史内部关联及真实特征源图见 [JSON 审计记录](../../../../../../archive-backup/artifacts/online/realtime-20261115/baseline-id-reuse-audit.json)。
