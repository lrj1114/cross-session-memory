# 园区 4D 记忆 v2 查看器

从仓库根目录运行以下命令，然后打开 [园区 4D 记忆 v2](http://127.0.0.1:8783/)。

```bash
park_view=new-system/261202-gaijin/261210-park-memory-v2/viewer
/home/jialianzheng/.venvs/daaam/bin/python -B "$park_view/serve_viewer.py"
```

服务监听本机回环地址，以只读模式读取 v2 `master_memory.sqlite3`。可用 `--db`、`--cold-root`、`--port` 分别指定账本、冷数据目录和端口。请使用 HTTP 打开，直接用浏览器打开 `index.html` 无法查询账本。

使用 Windows 上的 VS Code Remote SSH 时，在远程窗口的「端口」面板转发 `8783`，再打开面板显示的本地地址。也可在远程终端运行 `code --openExternal http://127.0.0.1:8783/`，由当前 VS Code 连接转发并打开浏览器。已实测 Windows 浏览器通过当前连接加载首页、地图和期次接口。[VS Code Remote SSH 端口转发](https://code.visualstudio.com/docs/remote/ssh#_forwarding-a-port-creating-ssh-tunnel)

## 巡检首页

`/` 使用此前在 8766 发布的两期巡检页面。原有地图、图层、旋转、物体与事件卡片、跨期原图、审核和导出都沿用此前的页面及脚本。新增的「记忆问答」和「录制验收」放在期次栏，可按需要展开。期次巡检内容沿用两期发布快照，问答与验收读取 v2 账本和诊断文件。上一版即时列表仍可从 `/workspace` 打开。

完整旧页面、证据资源清单和基准录制的合并补充数据收录在 `backup/legacy-layout-source/`。运行 `python3 -B "$park_view/legacy_page.py"` 把 8766 的当前发布页和 v2 附加功能生成首页，构建时校验原图、地区帧、原生详情和历史核对页的资源地址。打开 08-27 对照录制会暂时关闭基准录制的「合并前节点」，返回基准录制或总览时恢复勾选状态。浏览器审核标记和备注按端口各自保存。

## 回放与问答

- 顶部切换物体巡检与事件巡检，中央地图可切换二维俯视和三维彩色表面，下方保留卡片、筛选和本地审核工具，右栏显示原图和详情。
- 顶部「录制验收」展示 26 期的数据分组、准入路由、激光与视觉报告以及正式入库状态。每次打开或刷新读取当时已完成的报告。同一期优先展示覆盖全程的激光车体候选和视觉结果，其余按短片段显示。[验收列表截图](../../../../archive-backup/new-system/261202-gaijin/261210-park-memory-v2/audit/viewer-recording-audit.png)
- 在「记忆问答」中输入「08-13 到 08-27 有什么变化？」或「大巴有什么变化？」。查询会携带当前录制和已选实体 ID，具体筛选由检索技能决定。
- 有坐标的结果用蓝色菱形标在地图上。点击点位或右栏关联记录可切换到记录所属期次并展开详情。点击「记忆问答」可返回原回答。
- 原图卡显示当前回答的证据图，可点击打开原图。观察框和历史空位投影采用账本保存的坐标。展示上限为 40 个点位、12 张去重原图，界面另显示实际匹配数。
- 问句明确询问「原图里」的细节时，已配置的本机 Qwen 读证据图，结果显示在右栏「原图细查」。本机服务通过 `PARK_MEMORY_VLM_URL` 指定。
- 问答覆盖已入库的地点历史、物体演变、期次比较和显式启用的人物轨迹。使用 `--allow-person-search` 可在本机显示匿名人物元数据和关联，专门的人物原图及人脸向量没有网页接口。历史匿名人物事件仍可在事件页回放。

## 数据与构建

工作版由旧查看器备份复制而来。v2 使用相同的 `map_v1` 显示缓存，SHA-256 为 `bf2838d86d7836550ce08b0375f9dadae9f3e6af257c31c2363b294200fc89ab`。缓存清单记录第 1 期原始网格的 SHA-256，历史轨迹按各期已有的定位矩阵加载。[旧查看器备份](../../../../archive-backup/new-system/261202-gaijin/261210-park-memory-v2/backup/viewer/)

编辑 `layout.html` 后运行 `python3 -B "$park_view/build_viewer.py"` 更新 `/workspace` 即时列表。构建从备份中复制包含本地 Plotly 的页头及样式。添加 `--mesh` 时只接受与基线 SHA-256 一致的原始 PLY 并重建显示缓存。

`POST /api/ask` 键为 `question`、可选的 `session_id` 和 `entity_id`。返回可展示的回答文本、匹配数量、`map_points`、`evidence` 和状态。原图只接受账本中的 `obs_id` 或 `event_id` 与序号，网页响应使用该稳定引用。

## 验收

在具备 Firefox、GeckoDriver 和 Xvfb 的本机，可对已运行的回环端口复测旧工具栏、图层、物体和事件证据、审核导出及新增入口。

```bash
LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a /home/jialianzheng/.venvs/daaam/bin/python -B \
  "$park_view/verify_legacy_v2.py" --base-url http://127.0.0.1:8783 --with-3d
```

[首页截图](../../../../archive-backup/new-system/261202-gaijin/261210-park-memory-v2/audit/viewer-legacy-overview.png) · [问答截图](../../../../archive-backup/new-system/261202-gaijin/261210-park-memory-v2/audit/viewer-legacy-qa.png) · [首页浏览器验收](../../../../archive-backup/new-system/261202-gaijin/261210-park-memory-v2/audit/viewer-legacy-verification.json) · [本机原图细查记录](../../../../archive-backup/new-system/261202-gaijin/261210-park-memory-v2/audit/legacy-layout-local-inspection.json)

浏览器实看大巴新增，加载两张前期空位图与两张后期目标图，四张图宽度均为 1280 px。验证了二维定位、三维 WebGL 图层、详情回跳与 390 px 宽窗口布局。[问答截图](../../../../archive-backup/new-system/261202-gaijin/261210-park-memory-v2/audit/viewer-qa.png) · [验证日志](../../../../archive-backup/new-system/261202-gaijin/261210-park-memory-v2/audit/viewer-verification.log) · [WebGL 验证日志](../../../../archive-backup/new-system/261202-gaijin/261210-park-memory-v2/audit/viewer-webgl.log)

原图细查首次发送四张 1280 px 图时，本机 Qwen 返回 4,880 tokens 超出 4,096 的上下文。完成兼容后，三张及以上的推理图片按两张 1280 px 图的总像素预算等比缩放。浏览器的四张原图卡仍按原始尺寸读取。复测确认 Qwen 答出大巴蓝白相间，答复同时标注实际使用的四张图及帧号。使用 `verify_viewer.py --base-url http://127.0.0.1:8783 --inspect-evidence` 可复测已配置本机 Qwen 的服务。[细查截图](../../../../archive-backup/new-system/261202-gaijin/261210-park-memory-v2/audit/viewer-p13.png) · [模型与浏览器日志](../../../../archive-backup/new-system/261202-gaijin/261210-park-memory-v2/audit/viewer-recording-audit.log)

录制验收列表核对了 26 行、A 组 15 期、B 组 11 期及两期正式账本。Firefox 显示 `20260814_094002` 全程回放定位 4,308 / 5,240 帧、待独立验收、待入库。缺少有效全程报告时回退短片段，关闭列表后可继续查看原问答。[录制验收日志](../../../../archive-backup/new-system/261202-gaijin/261210-park-memory-v2/audit/viewer-recording-audit.log)
