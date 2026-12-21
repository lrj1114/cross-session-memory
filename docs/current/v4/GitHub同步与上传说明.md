# GitHub 同步与上传说明

仓库地址：`https://github.com/lrj1114/cross-session-memory`（SSH 远端：`git@github.com:lrj1114/cross-session-memory.git`，主分支：`main`）。

本项目没有单独的自动发布脚本，每次向 GitHub 同步时在本文件末尾追加一条**上传记录**即可，便于追溯每次提交包含了哪些代码、权重和文档。

## 一、上传范围约定

### 上传（当前流程仍在使用的内容）
- 根目录说明与配置：`README.md`、`.gitignore`、`docs/README.md`
- 跨期记忆与实时巡检主代码：`realtime/` 下的全部 `.py`、`.js`、`.css`、`.html`、`.sql`、`requirements.txt`、`park_place_aliases.json` 与单元测试（`test_*.py`）
- 复核与规则数据：`realtime/reviews/*.json`
- 自训园区检测权重：`realtime/models/yolo11n_park_p1.pt`（约 5.3 MB；已在 `.gitignore` 中放行）
- 当前版本文档与验收记录：`docs/current/v4/` 下的 Markdown 文档、结构化 JSON/CSV 验收结果、关键示意图与截图

### 不上传（归档、模板、大文件与运行产物）
- `毕业设计/`（学校通知与论文模板 PDF/DOCX）
- `前端模版/`（参考 HTML 模板）
- `archive-backup/`（历史版本代码、旧实验、归档截图与大文件）
- `docs/history/`、`docs/reference/papers/`（历史快照与参考论文 PDF）
- `data/`、`daaam-runtime/`、`realtime/map_index/`、`realtime/runs/`、`realtime/yolo_park_dataset/`、`*.sqlite3`（已被 `.gitignore` 忽略）
- `docs/current/v4/qa-eval-q1-q26/audit-unloading/*.mp4`（本地复核视频切片）

## 二、标准上传方法

在项目根目录 `/home/jialianzheng/park-memory` 执行：

```bash
# 1. 查看当前分支、远端和改动摘要
git status -s
git remote -v

# 2. 只暂存当前在用的代码、权重和文档（避免误用 git add .）
git add .gitignore README.md docs/README.md
git add realtime/
git add -- 'docs/current/v4/' ':!docs/current/v4/qa-eval-q1-q26/audit-unloading/*.mp4'

# 3. 检查待提交清单，确认没有误加归档/大文件
git diff --cached --stat

# 4. 提交并推送到 GitHub
git commit -m "简要说明本次核心改动"
git push origin main
```

> **提示**：如果需要再放行某个新的小体积模型权重（如未来的 `yolo11n_park_v2.pt`），在 `.gitignore` 中对应 `/realtime/models/*` 下方追加一行 `!/realtime/models/<文件名>.pt` 即可；超过 50–100 MB 的权重建议使用 GitHub Release 或 Git LFS。

## 三、上传记录

### 2026-12-21 · 26 期全量重定位与扩图、当前实物清单、QA 重构及 YOLO11n 权重
- **基线提交**：`0c57a39`（2026-12-18）
- **核心改动**：
  1. **26 期重定位复验与新区域扩图**：新增 `exploration.py`、`dynamic_mask.py`、`dynamic_occlusion.py`、`incremental_map.py`、`replay_exploration.py`、`replay_patrol_localization.py`、`audit_patrol_localization.py` 等；支持反向走、掉头、支路探索与闭合扩图（第 2–26 期最终覆盖率 94.560% → 99.658%，>10 m 偏差 1,113 → 0）。
  2. **11 区地图与当前实物计数**：更新 `places.py`、`publish_latest_showcase.py`，新增 `current_state.py`、`current_showcase.py/.js`、`sync_current_showcase.py`、`physical_instances.py`、`physical_audit.py`、`cone_instances.py`、`parking_instances.py`、`object_reviews.py`、`prepare_patrol_release.py` 等；统一 8766 总览与问答页的 `current_objects` 口径。
  3. **园区记忆问答（QA）与 2.5D 交互地图升级**：新增 `build_multi_memory.py`、`retrieval_v2.py`、`vlm_qa.py`、`qa_evidence.py`，重构 `realtime/web/qa.*`、`qa_map.*`、`qa_service.py`、`qa_image.py` 及 `live_map.html` / `serve_live_map.py`；同步 `docs/current/v4/qa-eval-q1-q26/` 的复核记录（排除 `.mp4` 切片）。
  4. **在线增量更新、事件提取与误报治理**：更新 `run_realtime.py`、`online_updater.py`、`scene_zone_events.py`，新增 `cart_review.py`、`landmark_diff.py`、`area_events.py`、`history_events.py`、`online_activity.py`、`online_vehicles.py`、`vehicle_passages.py`、`activity_episodes.py`、`evidence_quality.py`、`map_changes.py`、`backfill_missed_events.py`、`backfill_parking.py` 等及对应 `test_*.py`。
  5. **复核数据与权重**：纳入 `realtime/reviews/*.json` 与园区微调权重 `realtime/models/yolo11n_park_p1.pt`（5.3 MB）。
  6. **文档**：更新 `README.md`、`docs/README.md` 及 `docs/current/v4/` 当前文档，新增本上传说明文档。
- **已排除**：`毕业设计/`、`前端模版/`、`archive-backup/`、`docs/history/`、`docs/reference/papers/` 及 `docs/current/v4/qa-eval-q1-q26/audit-unloading/*.mp4`。
