"""Render a paper-style figure from real first-session DAAAM artifacts.

Input: the saved first-session mesh, postprocessed graph, RGB-D, DROID poses.
Output: PNG/PDF figure plus JSON evidence (pose provenance, counts, object/time).
No models are run and no observations, descriptions or graph edges are invented.
Layer height offsets and preview sampling affect display only.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import textwrap

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import spark_dsg


PROJECT = Path(__file__).resolve().parents[2]
SESSION = PROJECT/'data/processed-recordings/20260813_152548'


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_poses(base):
    raw = np.loadtxt(base/'droid-1/pose/poses.txt').reshape(-1, 4, 4)
    final = np.loadtxt(base/'droid-dataset/pose/poses.txt').reshape(-1, 4, 4)
    orientation = read_json(base/'droid-world/world-orientation.json')
    transform = np.asarray(orientation['fixed_transform'])
    residual = float(np.max(np.abs(final-transform@raw)))
    before = np.linalg.inv(raw[:-1])@raw[1:]
    after = np.linalg.inv(final[:-1])@final[1:]
    relative_change = float(np.max(np.abs(before-after)))
    if residual > 1e-8 or relative_change > 1e-8:
        raise ValueError('Final poses do not match the saved single rigid world transform')
    timestamps = np.array(read_json(base/'droid-dataset/timestamps.json'))
    done = read_json(base/'droid-1/completed.json')
    if len(final) != len(timestamps) or len(final) != done['frames']:
        raise ValueError('Pose/time/DROID completed-frame count mismatch')
    return final, timestamps, {
        'pose_method': 'DROID-SLAM RGB-D, followed by one fixed world-coordinate transform',
        'poses': len(final), 'keyframes': done['keyframes'],
        'sensor_depth_constraint_entries': done['sensor_depth_constraints'],
        'raw_pose_sha256': digest(base/'droid-1/pose/poses.txt'),
        'mapping_pose_sha256': digest(base/'droid-dataset/pose/poses.txt'),
        'mapping_poses_resolve_to': str((base/'droid-dataset/pose/poses.txt').resolve()),
        'fixed_world_transform': transform.tolist(),
        'max_final_minus_fixed_transform_times_raw': residual,
        'max_relative_pose_change': relative_change,
        'world_up_source': orientation['source'],
        'floor_observation_frames': orientation['floor_observation_frames'],
        'uses_lidar_or_body_trajectory_for_selected_pose': False,
        'uses_camera_imu_for_selected_pose': False,
        'time_varying_floor_flattening': False, 'scale_fitting': False,
        'forced_endpoint_closure': False,
        'endpoint_separation_m': float(np.linalg.norm(final[-1, :3, 3]-final[0, :3, 3])),
        'path_length_m': float(np.linalg.norm(np.diff(final[:, :3, 3], axis=0), axis=1).sum()),
        'camera_z_span_m': float(np.ptp(final[:, 2, 3])),
        'independent_pose_accuracy_verified': False,
        'note': 'Complete optimized trajectory is not certification that every frame was tracked correctly. '
                'Endpoint separation is not a ground-truth drift metric.'}


def load_mesh(path, maximum):
    with path.open() as stream:
        count = faces = 0
        for line in stream:
            if line.startswith('format ') and 'ascii' not in line:
                raise ValueError('Expected ASCII PLY')
            if line.startswith('element vertex '):
                count = int(line.split()[-1])
            if line.startswith('element face '):
                faces = int(line.split()[-1])
            if line.strip() == 'end_header':
                break
        points = np.loadtxt(stream, max_rows=count, usecols=range(6))
    if len(points) != count or not np.isfinite(points).all():
        raise ValueError('Invalid mesh vertex count/content')
    return points[np.linspace(0, count-1, min(maximum, count), dtype=int)], count, faces


def collect_graph(graph):
    layers, nodes = {}, {}
    for name in ['OBJECTS', 'TRAVERSABILITY', 'ROOMS', 'BUILDINGS']:
        items = []
        for node in graph.get_layer(name).nodes:
            attrs = node.attributes
            meta = dict(attrs.metadata.get())
            item = {'id': int(node.id.value), 'name': str(node.id),
                    'position': np.asarray(attrs.position).reshape(3).tolist(),
                    'parent': node.get_parent(), 'description': str(meta.get('description') or '')}
            if name == 'OBJECTS':
                box = attrs.bounding_box
                item.update(semantic_id=int(attrs.semantic_label),
                    box_center=np.asarray(box.world_P_center).tolist(),
                    box_dimensions=np.asarray(box.dimensions).tolist(),
                    box_rotation=np.asarray(box.world_R_center).tolist(),
                    temporal_history=dict(meta.get('temporal_history') or {}))
            items.append(item)
            nodes[item['id']] = item
        layers[name] = items
    edges = [(int(edge.source), int(edge.target)) for edge in graph.interlayer_edges]
    # Only real graph edges with available endpoints are used in the picture.
    edges = [(a, b) for a, b in edges if a in nodes and b in nodes]
    return layers, nodes, edges


def box_corners(item):
    signs = np.array(list(itertools.product([-1, 1], repeat=3)))
    return (signs*np.array(item['box_dimensions'])/2)@np.array(item['box_rotation']).T+item['box_center']


BOX_EDGES = [(i, j) for i, a in enumerate(itertools.product([-1, 1], repeat=3))
             for j, b in enumerate(itertools.product([-1, 1], repeat=3))
             if i < j and sum(x != y for x, y in zip(a, b)) == 1]


def object_evidence(objects, timestamps, poses, camera):
    matches = [item for item in objects if 'orchid' in item['description'].lower()]
    if not matches:
        raise ValueError('No real orchid-description record found for the example')
    item = matches[0]
    history = item['temporal_history']
    observation_times = np.array(history['timestamps'])
    right = np.clip(np.searchsorted(timestamps, observation_times), 0, len(timestamps)-1)
    left = np.maximum(right-1, 0)
    indexes = np.where(abs(timestamps[right]-observation_times) < abs(timestamps[left]-observation_times), right, left)
    mismatch = float(np.max(abs(timestamps[indexes]-observation_times)))
    if mismatch > 1e-5:
        raise ValueError('Object observations do not match prepared-image timestamps')
    k = np.array(camera['intrinsics'])
    width, height = camera['width'], camera['height']
    corners = box_corners(item)
    best = None
    for index in indexes:
        pc = (corners-poses[index, :3, 3])@poses[index, :3, :3]
        if (pc[:, 2] <= .1).any():
            continue
        uv = pc@k.T
        uv = uv[:, :2]/uv[:, 2:]
        lo, hi = np.floor(uv.min(0)).astype(int), np.ceil(uv.max(0)).astype(int)
        lo, hi = np.maximum(lo, 0), np.minimum(hi, [width, height])
        area = int(np.prod(np.maximum(hi-lo, 0)))
        if best is None or area > best[0]:
            best = area, int(index), lo, hi
    if best is None or best[0] <= 0:
        raise ValueError('No visible object-box projection in its recorded source observations')
    _, index, lo, hi = best
    return {**item, 'keyword_matches_in_object_layer': len(matches),
            'first_observed_relative_s': float(observation_times[0]-timestamps[0]),
            'last_observed_relative_s': float(observation_times[-1]-timestamps[0]),
            'recorded_observation_count': len(observation_times),
            'source_frame_index': index, 'source_crop_xyxy': [*lo.tolist(), *hi.tolist()],
            'max_observation_to_image_timestamp_error_s': mismatch,
            'recorded_frame_id_minus_source_index_values': sorted(set((np.array(history['frame_ids'])-indexes).tolist())),
            'source_image': f'rgb/{index:06d}.png',
            'crop_method': 'Project saved 3D bounding box into a timestamp-matched recorded RGB image; not a newly inferred segmentation mask.',
            'query_demo': 'Read observation times for the identified saved node; deterministic data lookup, no LLM agent invoked.'}


def time_label(seconds):
    return f'{int(seconds)//60:02d}:{seconds%60:05.2f}'


def panel(fig, x, y, width, height, face, edge='none'):
    patch = FancyBboxPatch((x, y), width, height, boxstyle='round,pad=0.008,rounding_size=0.012',
                          transform=fig.transFigure, facecolor=face, edgecolor=edge,
                          linewidth=.8, zorder=0)
    fig.add_artist(patch)


def figure(base, output, layers, nodes, edges, mesh, poses, timestamps, sample, counts, pose_audit):
    font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font_manager.fontManager.addfont(font_path)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font_path).get_name(),
                         'axes.unicode_minus': False, 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(24, 13.5), facecolor='white')
    ink, muted = '#203344', '#617482'
    fig.text(.025, .956, '第一期 · DAAAM 场景记忆展示', fontsize=27, color=ink, weight='bold')
    fig.text(.025, .924, f'{base.name}  |  真实录制与已保存地图  |  640×360 · 约10Hz  |  外部 DROID-SLAM 位姿', fontsize=15, color=muted)
    stats = [(f'{len(poses):,}', '已融合 RGB-D 帧'), (f'{counts["OBJECTS"]:,}', '对象节点（含碎片）'),
             (f'{counts["described_objects"]:,}', '带模型描述的节点'),
             (f'{counts["TRAVERSABILITY"]:,}', '可通行地点节点'),
             (f'{counts["ROOMS"]} + {counts["BUILDINGS"]}', '自动区域 + 场景容器')]
    for i, (number, caption) in enumerate(stats):
        x = .025+i*.192
        panel(fig, x, .852, .178, .052, '#f1f5f7')
        fig.text(x+.010, .875, number, fontsize=18, weight='bold', color=ink)
        fig.text(x+.068, .874, caption, fontsize=12, color=muted)

    fig.text(.025, .816, '输入传感器画面', fontsize=16, color=ink, weight='bold')
    image_indexes = [0, len(poses)//4, len(poses)//2, len(poses)*3//4, len(poses)-1]
    for j, index in enumerate(image_indexes):
        y = .681-j*.132
        ax = fig.add_axes([.025, y, .118, .118], zorder=3)
        ax.imshow(Image.open(base/'droid-dataset/rgb'/f'{index:06d}.png'))
        ax.axis('off')
        fig.text(.025, y-.011, f'{time_label(timestamps[index]-timestamps[0])}  ·  导出帧 {index}', fontsize=11, color=muted)
    fig.text(.025, .105, 'RGB-D + 相机标定\n逐帧相机位姿', fontsize=12, color=muted, linespacing=1.7)
    fig.add_artist(FancyArrowPatch((.146, .45), (.182, .45), transform=fig.transFigure,
                                  arrowstyle='-|>', mutation_scale=35, color='#b6c2ca', linewidth=7))
    fig.text(.151, .48, 'DAAAM', fontsize=11, color=muted, rotation=90)

    # Render the 3D axes on its own canvas. Axes3D enforces a square box;
    # cropping only blank margins lets the full graph fit the wide page panel
    # without clipping any geometry or covering the statistics/header.
    graph_fig = plt.figure(figsize=(12, 12), dpi=180, facecolor='white')
    ax = graph_fig.add_subplot(111, projection='3d', computed_zorder=False)
    graph_fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    xyz, rgb = mesh[:, :3], mesh[:, 3:6]/255
    ax.scatter(*xyz.T, c=rgb, s=.48, alpha=.95, linewidths=0, rasterized=True, zorder=1)
    ax.plot(*poses[:, :3, 3].T, c='#b84040', linewidth=.55, alpha=.8, zorder=2)
    palette = plt.get_cmap('tab10')
    candidates = [item for item in layers['OBJECTS'] if np.all(np.isfinite(item['box_dimensions']))
                  and min(item['box_dimensions']) > .04 and max(item['box_dimensions']) < 12]
    chosen = [candidates[i] for i in np.linspace(0, len(candidates)-1, min(220, len(candidates)), dtype=int)]
    if not any(item['id'] == sample['id'] for item in chosen):
        chosen.append(sample)
    segments, segment_colors = [], []
    for item in chosen:
        corners = box_corners(item)
        for i, j in BOX_EDGES:
            segments.append(corners[[i, j]])
            segment_colors.append(palette(item['semantic_id']%10))
    ax.add_collection3d(Line3DCollection(segments, colors=segment_colors, linewidths=.55, alpha=.8, zorder=3))
    # Display all native region->building edges and sampled native place->region
    # edges. Objects have no saved native region parent: do not manufacture one.
    offsets = {item['id']: 7. for item in layers['TRAVERSABILITY']}
    offsets.update({item['id']: 44. for item in layers['ROOMS']})
    offsets.update({item['id']: 78. for item in layers['BUILDINGS']})
    region_ids = {item['id']: i for i, item in enumerate(layers['ROOMS'])}
    displayed_edges = []
    for region in layers['ROOMS']:
        children = [(a, b) for a, b in edges if a == region['id']]
        selected = [children[i] for i in np.linspace(0, len(children)-1, min(35, len(children)), dtype=int)] if children else []
        displayed_edges += selected
    displayed_edges += [(a, b) for a, b in edges if a in {item['id'] for item in layers['BUILDINGS']}]
    for source, target in displayed_edges:
        a, b = np.array(nodes[source]['position']), np.array(nodes[target]['position'])
        a[2] += offsets.get(source, 0)
        b[2] += offsets.get(target, 0)
        color = palette(region_ids.get(source, region_ids.get(target, 0))%10)
        ax.plot(*np.array([a, b]).T, c=color, alpha=.45, linewidth=.55, zorder=2)
    for item in layers['ROOMS']:
        p = np.array(item['position'])+[0, 0, 44]
        color = palette(region_ids[item['id']]%10)
        ax.scatter(*p, marker='^', s=70, c=[color], zorder=5)
        ax.text(*p+[0, 0, 3], item['name'], fontsize=9, color=color, zorder=6)
    for item in layers['BUILDINGS']:
        p = np.array(item['position'])+[0, 0, 78]
        ax.scatter(*p, marker='D', s=85, color='#3d5771', zorder=5)
        ax.text(*p+[0, 0, 4], f"{item['name']} 场景容器", fontsize=11, color=ink, ha='center', zorder=6)
    corners = box_corners(sample)
    ax.add_collection3d(Line3DCollection([corners[[i, j]] for i, j in BOX_EDGES],
                        colors='#db2777', linewidths=2., zorder=6))
    point = np.asarray(sample['position'])
    ax.scatter(*point, s=45, color='#db2777', zorder=7)
    ax.text(*point+[0, 0, 11], sample['name'], fontsize=12, color='#bd185e', weight='bold', zorder=8)
    ax.set_xlim(xyz[:, 0].min()-4, xyz[:, 0].max()+4)
    ax.set_ylim(xyz[:, 1].min()-4, xyz[:, 1].max()+4)
    ax.set_zlim(-7, 95)
    ax.set_box_aspect((np.ptp(xyz[:, 0]), np.ptp(xyz[:, 1]), 102), zoom=1.0)
    ax.view_init(elev=23, azim=-64)
    ax.set_axis_off()
    graph_fig.canvas.draw()
    canvas = np.asarray(graph_fig.canvas.buffer_rgba()).copy()
    foreground = np.any(canvas[:, :, :3] < 245, axis=2)
    yy, xx = np.where(foreground)
    padding = 24
    canvas = canvas[max(0, yy.min()-padding):min(len(canvas), yy.max()+padding+1),
                    max(0, xx.min()-padding):min(canvas.shape[1], xx.max()+padding+1)]
    graph_ax = fig.add_axes([.17, .166, .579, .595], zorder=2)
    graph_ax.imshow(canvas)
    graph_ax.axis('off')
    plt.close(graph_fig)
    fig.text(.188, .808, '真实 RGB 三维重建 + 对象框 + 离线层级图', fontsize=16, weight='bold', color=ink)
    fig.text(.188, .776, '彩色框：真实对象包围盒    彩色连线：已保存的区域—地点关系', fontsize=11, color=muted)
    fig.text(.188, .119, '层级节点仅为显示而抬高；高度不代表物理楼层。B(0) 是算法组织节点。', fontsize=11, color=muted)
    fig.text(.188, .095, f'网格显示 {len(mesh):,}/{counts["vertices"]:,} 个顶点；显示 {len(chosen)} 个对象框与 {len(displayed_edges)} 条真实父子边。', fontsize=11, color=muted)

    x, width = .765, .209
    panel(fig, x, .602, width, .211, '#fce9f1')
    fig.text(x+.009, .787, f'对象记忆 · {sample["name"]}', fontsize=17, weight='bold', color='#9e2456')
    source = Image.open(base/'droid-dataset'/sample['source_image'])
    crop = source.crop(sample['source_crop_xyxy'])
    crop_ax = fig.add_axes([x+.009, .632, .085, .132], zorder=3)
    crop_ax.imshow(crop)
    crop_ax.axis('off')
    fig.text(x+.102, .738, f'源图索引 {sample["source_frame_index"]}\n语义ID {sample["semantic_id"]}\n{sample["recorded_observation_count"]} 条已记录观测', fontsize=12, color=ink, linespacing=1.8)
    fig.text(x+.009, .615, '照片来自记录时间匹配的原始导出画面', fontsize=10, color=muted)
    panel(fig, x, .425, width, .151, '#eaf1fc')
    fig.text(x+.009, .55, 'DAM 保存的描述（节选）', fontsize=14, weight='bold', color='#365679')
    quote = textwrap.shorten(sample['description'], width=183, placeholder=' […]')
    fig.text(x+.009, .522, '\n'.join(textwrap.wrap(quote, 40)), fontsize=11, color=ink, va='top', linespacing=1.55)
    panel(fig, x, .305, width, .092, '#e7f3e9')
    fig.text(x+.009, .369, '查询示例', fontsize=14, weight='bold', color='#27633c')
    fig.text(x+.009, .339, f'什么时候观测到 {sample["name"]}？', fontsize=13, color=ink)
    panel(fig, x, .166, width, .111, '#e7f3e9')
    fig.text(x+.009, .249, '读取已有时间记录', fontsize=14, weight='bold', color='#27633c')
    fig.text(x+.009, .215, f'{time_label(sample["first_observed_relative_s"])} — {time_label(sample["last_observed_relative_s"])}', fontsize=19, color='#27633c', weight='bold')
    fig.text(x+.009, .182, '相对本段起点；不是完整物体可见时长', fontsize=10, color=muted)
    fig.text(x, .125, '此处为确定性图数据读取，未调用 LLM 代理。\n模型描述与对象身份仍需人工核实。', fontsize=10, color=muted, linespacing=1.7)
    panel(fig, .025, .025, .949, .043, '#fff3d9')
    fig.text(.036, .042, '范围：第一期主要建图流程已跑通；区域采用离线文本特征聚类。论文的完整问答基准、严格实时与独立精度验收尚未完成。', fontsize=12, color='#805816')
    fig.savefig(output/'paper-overview.png', dpi=160, facecolor='white')
    fig.savefig(output/'paper-overview.pdf', facecolor='white')
    plt.close(fig)
    return {'displayed_object_node_ids': [item['id'] for item in chosen],
            'displayed_native_interlayer_edges': [list(edge) for edge in displayed_edges],
            'mesh_display_vertices': len(mesh), 'layer_display_offsets_m': {'places': 7, 'regions': 44, 'scene_container': 78},
            'no_inferred_object_to_region_edges_drawn': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, default=SESSION)
    parser.add_argument('--output', type=Path, required=True, help='Must be a new directory')
    parser.add_argument('--overwrite', action='store_true', help='Replace only this renderer\'s three generated files in an existing output directory')
    args = parser.parse_args()
    base = args.session.resolve()
    poses, timestamps, pose_audit = check_poses(base)
    graph_path = base/'semantics/clustered_dsg_with_summaries.json'
    graph = spark_dsg.DynamicSceneGraph.load(str(graph_path))
    layers, nodes, edges = collect_graph(graph)
    sample = object_evidence(layers['OBJECTS'], timestamps, poses, read_json(base/'droid-dataset/camera_info.json'))
    mesh_path = base/'mapping-1/map/hydra_output/backend/mesh.ply'
    mesh, vertices, faces = load_mesh(mesh_path, 100000)
    historical = read_json(base/'mapping-1/map/end-to-end-report.json')
    if historical['native_fused_inputs'] != len(poses) or historical['mesh_vertices'] != vertices:
        raise ValueError('Historical fusion report and actual input/mesh mismatch')
    counts = {'vertices': vertices, 'faces': faces, **{name: len(items) for name, items in layers.items()},
              'native_interlayer_edges': len(edges),
              'described_objects': sum(bool(item['description'].strip()) and item['description'].strip().lower() != 'unknown'
                                       and not item['description'].startswith('label_') for item in layers['OBJECTS'])}
    if counts['described_objects'] != historical['described_object_nodes']:
        raise ValueError('Actual graph description count differs from historical mapping report')
    args.output.mkdir(parents=True, exist_ok=args.overwrite)
    display = figure(base, args.output, layers, nodes, edges, mesh, poses, timestamps, sample, counts, pose_audit)
    evidence = {'session': base.name, 'mesh_source': str(mesh_path), 'graph_source': str(graph_path),
                'counts': counts, 'pose_audit': pose_audit, 'selected_object_evidence': sample, 'display': display,
                'hierarchy_source': read_json(base/'semantics/hierarchy-report.json'),
                'limitations': ['Paper-style presentation of saved real artifacts, not a strict paper-experiment reproduction.',
                    'Graph upper layers use offline text CLIP features and local summaries, differing from paper BOTH features.',
                    'Query panel reads stored data deterministically; it is not an executed LLM-agent reasoning trace.',
                    'Object descriptions, identity and graph geometry are not independently certified.']}
    (args.output/'figure-evidence.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'output': str(args.output), 'counts': counts,
        'object': sample['name'], 'observation_interval_s': [sample['first_observed_relative_s'], sample['last_observed_relative_s']],
        'fixed_pose_transform_residual': pose_audit['max_final_minus_fixed_transform_times_raw']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
