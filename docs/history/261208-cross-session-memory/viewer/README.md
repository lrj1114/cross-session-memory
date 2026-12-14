# SQLite 4D 查看器

在仓库根目录运行服务，再打开 [园区 4D 记忆](http://127.0.0.1:8772/)。

```bash
python3 new-system/261202-gaijin/261208-cross-session-memory/viewer/serve_viewer.py
```

服务默认通过本机端口 8772 读取同级项目中的 `master_memory.sqlite3`。可用 `--db` 指定另一份具备同一模式的账本，用 `--port` 指定端口。使用浏览器地址中的 `session_id`、`entity_id`、`event_id` 可直接打开对应期次与详情。用浏览器打开本地 HTML 文件时无法调用账本 API。

## 备份与工作版

1. 以现有 GroundingDINO + SAM2 网页为源。将原网页目录下的 1,687 个文件，以及页面生成器、事件巡检页生成器、生成器所用的对象质量模块和一份网页模板，完整复制到 `viewer-backup/`。从旧发布目录和第 1 期查看器另补入 27 个区域证据帧和 1 个合并轨迹数据依赖。原始发布页与本地结果页的主 HTML 字节相同。[原网页备份](../../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/viewer-backup/web-gdino-sam2/)
2. 页面主文件原 SHA-256 为 `a7f7cd3549be008be4258a2d5f67ff77aeb338a3dcb90ebe74a23cd1c636bc63`。备份后先复制页面为 `viewer/index.html`，然后在副本中重新接入对象、事件和巡检轨迹。备份共 1,719 条文件校验记录，全部通过检查。[SHA256SUMS](../../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/viewer-backup/SHA256SUMS)
3. 工作版复用备份 HTML 的页头样式、本地 Plotly 和原二维页面的离屏网格绘制方法。新增组件从 SQLite 读取期次、状态、关系和原图索引。新版的证据链接只读，因此人工批注与账本状态分别通过现有复核流程和更新脚本维护。

## 空间底图与数据读取

从第 1 期 `phase1-gdino-sam2-v2-9940/map/hydra_output/backend/mesh.ply` 一次性生成冻结的 `map_v1.json`。PLY 的原始 SHA-256 为 `99e20d3ec0d49ea748c4a5cb819ef06b3dedd90cc02d192e48a1bf25a3de6b00`。929,605 顶点 / 1,274,815 三角面经原网页的 0.85 m 体素方法简化，浏览器渲染 15,296 顶点 / 35,477 三角面。各期的轨迹从 `sessions.metadata_json` 引用原位姿文件，每隔 10 帧取一个相机中心，以 `T_master_from_session` 变换到 `map_v1`。可在地图上单独开关路线、网格、点位。

- `/api/sessions` 读各期的时间、底图版本和 ICP 残差。
- `/api/session?session_id=...` 用追加记录重建截至该期的实体状态、最近观测和地图位置，并读取此期的四类事件。历史位置取当时已存在的最新有效 `seen`，组内 `member` 观测进入详情，组中心使用组的 `seen` 记录。
- `/api/entity?entity_id=...` 提供跨期演化、观察帧号、边界框、换新前后关系与所属组。查看实体时使用期次下拉框、滑块或播放按钮可保留选择。若选中的实体后续才出现，前期仍可读到演化时间线。
- `/api/evidence` 按观测 ID 或事件 ID 加图像序号返回实际图片。详情页的边框或橙色圆点取自观测框或跨期审核的投影位置，点击证据可打开原始尺寸图片。

重新生成页面和 3D 展示缓存时，用有 NumPy 的项目环境执行下列命令。该步骤只需在更新网页外壳或重新生成 `map_v1` 展示缓存时运行。

```bash
/home/jialianzheng/.venvs/daaam/bin/python new-system/261202-gaijin/261208-cross-session-memory/viewer/build_viewer.py
```

## 验证记录

- 第 1 期真实主库的 HTTP 查询返回 197 条物体记录（185 个基线物体和 12 个组）、41 条事件、994 个轨迹采样点。原图接口返回 1280 像素宽 RGB 图片。
- Firefox 133 无头浏览器检查了第 1 期目录、事件筛选、实体演化与图片加载，并确认三维画布创建 WebGL 图层。
- 两期测试库预先覆盖旧车从在库到换新、跟进换新关系、单体跨期位置、后出现实体在前期切片缺席、双图和期次播放器。HTTP 与浏览器检查通过。
- 第 2 期正式入库后，HTTP 查询返回 265 条历史实体记录（含仍在账的第 1 期实体、两条换新旧实体和组）、599 个轨迹采样点、25 条事件。3 条跨期变化的 8 张原图均返回成功。两个换新关系都可定位到新实体。
- Firefox 从第 2 期 25 条事件筛出 3 条跨期变化，打开大巴事件后读取了前后期共 4 张 1,280 像素宽原图。前期空位分别显示投影圈，后期显示大巴框。切回第 1 期后显示大巴尚未首次观测，可从历史按钮跳回第 2 期。组详情可展开和查看第 2 期原生节点的图片证据。[第 2 期大巴事件查看器截图](../../../../archive-backup/new-system/261202-gaijin/261208-cross-session-memory/viewer/phase2-bus-viewer.png)
- 从第 1 期主库复制到内存后，扩展到 100 期与 19,700 条观测，连续 8 次构建第 100 期的物体切片。197 条物体记录的中位读取时间为 129.6 ms，最慢为 132.1 ms。计时覆盖 Python 与 SQLite 读取和 JSON 字段解码，浏览器绘制与原图请求单独发生。
