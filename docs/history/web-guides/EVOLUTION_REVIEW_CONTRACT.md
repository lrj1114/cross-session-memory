# 变化记忆的显式复核输入

`park-memory evolve --evidence review.json` 在新快照中读取证据包。所有引用必须属于输入全量库。以下为字段示意，**不是可用于真实数据的复核结果**；使用时必须替换观测ID、路径、SHA-256、时间和实际结论。

```json
{
  "identity_reviews": [{
    "source_observation_id": "obs-A",
    "target_observation_id": "obs-B",
    "verdict": "same_entity",
    "reviewer": "实际复核者",
    "evidence": [{"path": "/absolute/review-report.json", "sha256": "真实文件哈希"}]
  }],
  "state_reviews": [{
    "observation_id": "obs-A",
    "attribute": "function",
    "value": "operational",
    "reviewer": "实际复核者",
    "evidence": [{"path": "/absolute/function-test.json", "sha256": "真实文件哈希"}]
  }],
  "coordinate_reviews": [{
    "observation_id": "obs-A",
    "position": [1.0, 2.0, 0.5],
    "coordinate_frame": "survey:example-v1",
    "uncertainty_m": 0.05,
    "reviewer": "实际复核者",
    "evidence": [{"path": "/absolute/measurement.json", "sha256": "真实文件哈希"}]
  }],
  "negative_checks": [{
    "id": "revisit-check-001",
    "entity_id": "entity-A",
    "session_id": "后期实际录制ID",
    "start": 1780000000.0,
    "end": 1780000002.0,
    "evidence_ids": ["obs-实际复访画面来源"],
    "registered_view": true,
    "old_location_visible": true,
    "detector_opportunity": true,
    "negative_evidence": true,
    "reviewed": true,
    "reviewer": "实际复核者",
    "evidence": [{"path": "/absolute/negative-review.json", "sha256": "真实文件哈希"}]
  }]
}
```

身份结论支持 `same_entity / different_entity / uncertain`；明确复核后的身份分组作用于新状态链，原始实体和观测ID仍保留。组与个体不能合并；拒绝边与传递分组冲突会拒绝构建。缺乏复核的旧候选成员不会继承确认状态。

属性仅允许 `appearance / function / count`；数量必须为非负整数。前后两个状态的属性都要有真实复核依据才能生成支持的属性变化。坐标需要相同测量参考系与经过校准的误差界；内部位姿修正分歧不能充当这一误差界。

负证据需要实际存在的复访来源观测，录制ID与时间范围必须一致。没有拍到对象并不足以填写这几个布尔字段为真；必须有能支持它们的原图、覆盖/遮挡分析和检测机会说明。缺任一门槛则输出未知。

哈希验证解决文件一致性，不保证复核内容是真实现场事实；本接口不会把 `supported` 自动标成独立验收的 `confirmed`。撤销或修正复核时保留旧包，在新目录用修订后的证据包重新构建。
