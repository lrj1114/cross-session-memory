# 两期重建查看页

从巡检主页进入「全帧重建地图」，或打开 [两期全分辨率重建](http://127.0.0.1:8783/fast-remap?geometry=weighted)。期次下拉框切换两期新网格。返回原巡检页时沿用当前期次，可继续查看已审定物体、事件和证据。页眉可切到同一期的 [快速重建试验](http://127.0.0.1:8783/fast-remap)。

页面读取独立重建的彩色 PLY 和同次融合的相机位置。重建阶段已将第 2 期对齐到 `map_v1`，展示构建直接使用该坐标。默认开启重建网格和本期融合轨迹，支持二维旋转、三维彩色表面及图层显隐。快速重建试验可单独开启「新语义候选」，用于查看早期语义重跑的待复核位置。

## 全分辨率重建

两期加权彩色网格各融合了完整 1280 × 720 RGB-D 序列。浏览器使用简化预览，右侧可直接下载未经显示简化的 PLY，也可查看来自同一批 120 帧的静态深度核验。[完整重建执行记录](../quality-restored/执行记录.md)

| 期次 | 原始三角面 | 浏览器三角面 | 融合帧 / 源帧 |
| --- | ---: | ---: | ---: |
| 08-13 | 4,391,404 | 170,814 | 9,940 / 9,940 |
| 08-27 | 3,963,342 | 223,666 | 5,989 / 5,989 |

## 快速重建试验

| 期次 | 原始三角面 | 浏览器三角面 | 融合帧 / 源帧 | 新语义候选 |
| --- | ---: | ---: | ---: | ---: |
| 08-13 | 3,586,755 | 148,528 | 3,688 / 9,940 | 94 |
| 08-27 | 3,151,999 | 127,790 | 1,945 / 5,989 | 56 |

两种重建的 TSDF 体素均为 0.075 m。快速试验的网页网格使用 0.344 m 显示体素。两种预览的每期轨迹采样至 1,800 点。原始彩色 PLY 分别保存在 `../quality-restored/<session_id>/weighted/mesh.ply` 和 `../results/<session_id>/mesh.ply`。浏览器缓存保存源 PLY 的 SHA-256 和简化前后顶点数、三角面数。

在 v2 项目根目录生成静态展示文件。生成器直接读取 Open3D 的彩色三角 PLY，无需加载 Open3D。

```bash
/home/jialianzheng/.venvs/daaam/bin/python -B fast-remap/render/build.py
/home/jialianzheng/.venvs/daaam/bin/python -B fast-remap/render/build.py --weighted
```

Firefox 实测覆盖两期切换、真网格校验、二维旋转与复位、WebGL、轨迹显隐、新候选点位和返回同一期历史地图。将验收命令中的端口换成正在运行的查看器。

```bash
LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a /home/jialianzheng/.venvs/daaam/bin/python -B \
  fast-remap/render/verify.py --base http://127.0.0.1:8783/fast-remap/ --with-3d
LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a /home/jialianzheng/.venvs/daaam/bin/python -B \
  fast-remap/render/verify.py --base http://127.0.0.1:8783/fast-remap/ --weighted --with-3d
```

[全分辨率版验收](../../../../../archive-backup/new-system/261202-gaijin/261210-park-memory-v2/fast-remap/render/weighted-verification.json) · [第 1 期三维](../../../../../archive-backup/new-system/261202-gaijin/261210-park-memory-v2/fast-remap/render/weighted-screenshots/remap-20260813_152548-3d.png) · [第 2 期三维](../../../../../archive-backup/new-system/261202-gaijin/261210-park-memory-v2/fast-remap/render/weighted-screenshots/remap-20260827_151638-3d.png) · [快速试验回归验证](../../../../../archive-backup/new-system/261202-gaijin/261210-park-memory-v2/fast-remap/render/trial-regression-verification.json)
