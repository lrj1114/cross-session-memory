(() => {
    'use strict';

    const node = id => document.getElementById(id);
    const selector = node('remap-period');
    const status = node('remap-status');
    const params = new URLSearchParams(location.search);
    const weighted = params.get('geometry') === 'weighted';
    const prefix = weighted ? 'weighted-' : '';
    const nameByClass = {
        barrier: '围挡', bench: '长椅', bicycle: '自行车', building: '建筑', bus: '大巴', car: '汽车',
        cart: '手推车', door: '门', drain_grate: '井盖 / 格栅', electrical_box: '配电箱',
        emergency_sign: '应急标识', fire_cabinet: '消防柜', fire_extinguisher: '灭火器', fire_hydrant: '消火栓',
        lamp_post: '路灯', pillar: '立柱', railing: '护栏', sign: '标牌', temporary_sign: '临时标牌',
        traffic_cone: '路锥', trash_can: '垃圾箱', tree: '树木', unclassified: '未分类'
    };
    const integer = new Intl.NumberFormat('zh-CN');
    let park = null;

    class RemapMap extends ParkMap {
        camera() {
            const camera = super.camera();
            const {x, y, z} = camera.eye;
            return {...camera, eye: {x: x * 1.3, y: y * 1.3, z: z * 1.3}};
        }
    }

    async function read(url) {
        const response = await fetch(`/fast-remap/${url}`, {cache: 'no-store'});
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.json();
    }

    function format(value, digits = 0, suffix = '') {
        if (!Number.isFinite(value)) return null;
        return `${digits ? value.toFixed(digits) : integer.format(value)}${suffix}`;
    }

    function pair(a, b) {
        return Number.isFinite(a) && Number.isFinite(b) ? `${integer.format(a)} / ${integer.format(b)}` : null;
    }

    function fields(target, lines) {
        const fragment = document.createDocumentFragment();
        for (const [label, value] of lines) {
            if (value === null || value === undefined) continue;
            const term = document.createElement('dt');
            const detail = document.createElement('dd');
            term.textContent = label;
            detail.textContent = value;
            fragment.append(term, detail);
        }
        target.replaceChildren(fragment);
    }

    function showStats(data) {
        const run = data.geometry;
        const mesh = data.mesh_info;
        fields(node('remap-geometry'), [
            ['坐标系', data.coordinates],
            ['TSDF 体素', format(run.voxel_m, 3, ' m')],
            ['融合图像', run.resolution?.join(' × ')],
            ['融合帧 / 源帧', pair(run.integrated_frames, run.source_frames)],
            ['源录制时长', format(run.source_duration_s, 1, ' 秒')],
            ['源路径长度', format(run.source_path_length_m, 1, ' m')],
            ['融合与导出耗时', format(run.wall_s, 2, ' 秒')],
            ['原始网格顶点', format(mesh.source_vertices)],
            ['原始三角面', format(mesh.source_faces)],
            ['预览三角面', format(mesh.display_faces)],
            ['预览简化体素', format(mesh.display_voxel_m, 3, ' m')]
        ]);
        if (data.full_mesh_download) {
            node('remap-download').href = data.full_mesh_download;
            node('remap-download-panel').hidden = false;
        }
        if (data.depth_check) {
            const depth = data.depth_check;
            node('remap-depth-sample').textContent = `${depth.frames} 帧 · ${integer.format(depth.rays)} 条深度射线 · 历史 → 重建`;
            const percent = value => format(value * 100, 1, '%');
            const cm = value => format(value * 100, 1, ' cm');
            fields(node('remap-depth'), [
                ['深度覆盖率', `${percent(depth.coverage_before)} → ${percent(depth.coverage_after)}`],
                ['10 cm 内吻合率', `${percent(depth.within_10cm_before)} → ${percent(depth.within_10cm_after)}`],
                ['深度误差中位数', `${cm(depth.median_error_before_m)} → ${cm(depth.median_error_after_m)}`]
            ]);
            node('remap-depth-panel').hidden = false;
        }
        if (data.semantic) {
            const stats = data.semantic;
            node('remap-method').textContent = stats.method || '';
            fields(node('remap-semantic'), [
                ['候选轨迹数', format(stats.candidate_count)],
                ['推理帧 / 源帧', pair(stats.inferred_frames, stats.dataset_frames)],
                ['语义重跑耗时', format(stats.wall_s, 2, ' 秒')],
                ['实际推理吞吐', format(stats.sampled_frames_per_wall_second, 1, ' 帧/秒')],
                ['源流推进速率', format(stats.input_frames_per_wall_second, 1, ' 帧/秒')],
                ['推理跟踪中位耗时', format(stats.tracking_median_ms, 2, ' ms')]
            ]);
            node('remap-semantic-panel').hidden = false;
        }
        document.querySelector('.remap-details').hidden = false;
    }

    function showCandidate(point) {
        node('remap-candidate-title').textContent = point.label;
        fields(node('remap-candidate'), [
            ['轨迹 ID', point.id],
            ['位置（米）', point.position.map(value => value.toFixed(2)).join('，')],
            ['支持帧数', format(point.support_count)],
            ['模型置信度', format(point.confidence, 2)],
            ['状态', point.truncated_only ? '边缘截断候选 · 待复核' : '待复核']
        ]);
        node('remap-candidate-panel').hidden = false;
    }

    function showMap(data, use3D) {
        const points = data.candidate_points.map(item => ({
            ...item, kind: 'candidate', label: nameByClass[item.class_name] || item.class_name, color: '#188483', size: 5
        }));
        const byId = new Map(points.map(point => [point.id, point]));
        node('map-viewport').hidden = false;
        park = new RemapMap(data, (_kind, id) => {
            const point = byId.get(id);
            if (!point) return;
            park.update(points, data.route, point);
            showCandidate(point);
        });
        park.update(points, data.route, null);
        for (const id of ['map-top', 'map-3d', 'map-fit', 'rot-ccw', 'rot-cw', 'rot-reset', 'layer-mesh', 'layer-route']) {
            node(id).disabled = false;
        }
        const catalog = node('layer-catalog');
        catalog.disabled = !points.length;
        catalog.closest('label').hidden = weighted;
        node('layer-catalog').addEventListener('change', () => {
            if (node('layer-catalog').checked) return;
            park.update(points, data.route, null);
            node('remap-candidate-panel').hidden = true;
        });
        node('map-note').textContent = `${data.coordinates} 坐标 · 浏览器简化预览 ${data.mesh_info.display_voxel_m} m`;
        if (use3D) park.toggle3D(true);
    }

    selector.onchange = () => {
        const url = new URL(location.href);
        url.searchParams.set('session_id', selector.value);
        if (park?.use3D) url.searchParams.set('view', '3d');
        else url.searchParams.delete('view');
        location.assign(url);
    };

    async function initialize() {
        if (weighted) {
            document.title = '园区两期全分辨率重建 · RGB-D';
            node('remap-title').textContent = '园区 4D 记忆巡检 · 全分辨率重建';
            node('remap-subtitle').textContent = '每期全部 RGB-D 帧 · 加权彩色网格';
            node('remap-version-link').textContent = '快速试验对照';
        }
        const manifest = await read(`${prefix}manifest.json`);
        for (const entry of manifest.sessions) {
            selector.add(new Option(`${entry.label}${entry.ready ? '' : ' · 等待结果'}`, entry.session_id));
        }
        const entry = manifest.sessions.find(item => item.session_id === params.get('session_id')) ||
            manifest.sessions.find(item => item.ready) || manifest.sessions[0];
        selector.disabled = !entry;
        if (entry) {
            node('remap-history-link').href = `/?session_id=${encodeURIComponent(entry.session_id)}`;
            const alternate = new URLSearchParams({session_id: entry.session_id});
            if (!weighted) alternate.set('geometry', 'weighted');
            node('remap-version-link').href = `/fast-remap?${alternate}`;
        }
        if (!entry?.ready) {
            if (entry) selector.value = entry.session_id;
            status.textContent = '尚未发布本期重建网格。';
            return;
        }
        selector.value = entry.session_id;
        const data = await read(`${prefix}${entry.session_id}.json`);
        showMap(data, params.get('view') === '3d');
        showStats(data);
        status.textContent = `${entry.label} · ${integer.format(data.geometry.integrated_frames)} 帧参与融合`;
    }

    initialize().catch(error => {
        status.classList.add('memory-error');
        status.textContent = `重建结果读取失败（${error.message}）。`;
    });
})();
