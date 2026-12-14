"""Build an editable, self-contained two-page draw.io figure from saved results.

Input: first-session mesh/graph/RGB, paper-style figure-evidence.json and logs.
Processing: project actual geometry; make native draw.io text, nodes and edges.
Output: first-session.drawio, mesh-preview.png and execution-audit.json.
Validation: check all edge endpoints and that displayed parent edges exist.
No models run. Photos and the dense mesh remain embedded image assets.
"""
import argparse
import base64
from collections import Counter
import csv
import html
import io
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
from PIL import Image
import spark_dsg

from render_paper_overview import (PROJECT, SESSION, BOX_EDGES, box_corners,
                                   collect_graph, load_mesh, time_label)


INK, MUTED, GREEN, AMBER = '#203344', '#617482', '#e7f3e9', '#fff3d9'
FONT = 'Noto Sans CJK SC'


class Page:
    def __init__(self, mxfile, name, ident):
        diagram = ET.SubElement(mxfile, 'diagram', id=ident, name=name)
        model = ET.SubElement(diagram, 'mxGraphModel', dx='2000', dy='1120',
            grid='1', gridSize='10', guides='1', tooltips='1', connect='1',
            arrows='1', fold='1', page='1', pageScale='1', pageWidth='2000',
            pageHeight='1120', math='0', shadow='0', background='#ffffff')
        self.root = ET.SubElement(model, 'root')
        ET.SubElement(self.root, 'mxCell', id='0')
        ET.SubElement(self.root, 'mxCell', id='1', parent='0')
        self.counter = 0

    def cell(self, value, x, y, width, height, style='', ident=None):
        self.counter += 1
        ident = ident or f'cell-{self.counter}'
        cell = ET.SubElement(self.root, 'mxCell', id=ident, value=value,
            style=f'fontFamily={FONT};fontColor={INK};fontSize=20;html=1;'+style,
            vertex='1', parent='1')
        ET.SubElement(cell, 'mxGeometry', x=f'{x:.3f}', y=f'{y:.3f}',
                      width=f'{width:.3f}', height=f'{height:.3f}', attrib={'as': 'geometry'})
        return ident

    def text(self, value, x, y, width, height, size=20, color=INK, bold=False, align='left'):
        return self.cell(value, x, y, width, height,
            f'text;whiteSpace=wrap;overflow=hidden;fillColor=none;strokeColor=none;'
            f'align={align};verticalAlign=middle;fontSize={size};fontColor={color};'
            f'fontStyle={int(bold)};spacing=0;')

    def box(self, value, x, y, width, height, fill='#f1f5f7', stroke='none', size=20):
        padding = 6 if height <= 70 else 18
        return self.cell(value, x, y, width, height,
            f'rounded=1;arcSize=10;whiteSpace=wrap;overflow=hidden;'
            f'fillColor={fill};strokeColor={stroke};fontSize={size};spacing={padding};')

    def image(self, source, x, y, width, height):
        if isinstance(source, Path):
            source = Image.open(source)
        stream = io.BytesIO()
        source.convert('RGB').save(stream, format='PNG')
        data = base64.b64encode(stream.getvalue()).decode('ascii')
        return self.cell('', x, y, width, height,
            'shape=image;imageAspect=0;aspect=fixed;verticalAlign=top;'
            f'image=data:image/png,{data};')

    def edge(self, source, target, color='#aab7c2', width=2, arrow=False, dashed=False):
        self.counter += 1
        cell = ET.SubElement(self.root, 'mxCell', id=f'edge-{self.counter}', value='',
            style=f'endArrow={"block" if arrow else "none"};endFill=1;html=1;'
            f'strokeColor={color};strokeWidth={width};dashed={int(dashed)};'
            'rounded=0;exitPerimeter=1;entryPerimeter=1;',
            edge='1', parent='1', source=source, target=target)
        ET.SubElement(cell, 'mxGeometry', relative='1', attrib={'as': 'geometry'})


def audit(base):
    map_dir = base/'mapping-1/map'
    log = (map_dir/'logs/AssignmentWorker-0.log').read_text()
    pgmo = list(csv.DictReader((map_dir/'hydra_output/backend/pgmo/dsg_pgmo_status.csv').open()))
    stat = list(csv.DictReader((map_dir/'hydra_output/backend/layer_2_statistics.csv').open()))
    loops = list(csv.DictReader((map_dir/'hydra_output/backend/loop_closures.csv').open()))
    return {
        'session': base.name,
        'assignment_log': str(map_dir/'logs/AssignmentWorker-0.log'),
        'selection_status_counts': dict(Counter(re.findall(r'Optimization problem 2 status: ([^,\n]+)', log))),
        'selection_task_error_events': log.count('ERROR processing assignment task:'),
        'selection_no_qualified_track_messages': log.count('No qualified tracks found'),
        'selection_error_note': 'Historical log reports FileLogger.exception missing on 13 empty/no-qualified-track task paths; do not describe this run as error free.',
        'selection_glpk_fallback_messages': log.count('GLPK_MI failed'),
        'selection_greedy_fallback_messages': log.count('using greedy solution')+log.count('Using greedy solution'),
        'selection_solver_implementation': 'CVXPY GLPK_MI first; SCIPY only on exception (no fallback message in saved log). Historical dependency source is not a frozen binary provenance record.',
        'backend_loop_closure_records': len(loops),
        'backend_pgmo_status_rows': len(pgmo),
        'backend_max_total_lc': max(int(row['total_lc']) for row in pgmo),
        'backend_finite_optimize_time_records': sum(math.isfinite(float(row['optimize_time'])) for row in pgmo),
        'backend_object_statistics_max_nodes_merged': max(int(row['nodes_merged']) for row in stat),
        'backend_conclusion': 'Backend graph updates ran. Saved records do not establish a completed global optimization/closure or semantic object reconciliation; DROID trajectory optimization is separate.',
        'feature_modality': 'offline CLIP ViT-B/16 text-description embeddings (512 dimensions), not paper CLIP image + Sentence-T5-xl BOTH features',
        'region_summary_model': 'local Qwen3-4B-Q4_K_M evidence selection and text summarization; separate from paper tool-calling benchmark agent',
        'paper': 'https://arxiv.org/html/2512.00565v1',
    }


def projected_mesh(base, evidence, nodes, layers, display_edges, output):
    mesh, _, _ = load_mesh(base/'mapping-1/map/hydra_output/backend/mesh.ply', 80000)
    poses = np.loadtxt(base/'droid-dataset/pose/poses.txt').reshape(-1, 4, 4)
    fig = plt.figure(figsize=(12, 8), dpi=140, facecolor='white')
    ax = fig.add_subplot(111, projection='3d', computed_zorder=False)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    xyz = mesh[:, :3]
    ax.scatter(*xyz.T, c=mesh[:, 3:6]/255, s=.45, linewidths=0, zorder=1)
    ax.plot(*poses[:, :3, 3].T, c='#b84040', linewidth=.5, alpha=.7, zorder=2)
    objects = [nodes[ident] for ident in evidence['display']['displayed_object_node_ids']]
    segments, colors = [], []
    for obj in objects:
        corners = box_corners(obj)
        for i, j in BOX_EDGES:
            segments.append(corners[[i, j]])
            colors.append(plt.get_cmap('tab10')(obj['semantic_id'] % 10))
    ax.add_collection3d(Line3DCollection(segments, colors=colors, linewidths=.5, alpha=.8))
    ax.set_xlim(xyz[:, 0].min()-4, xyz[:, 0].max()+4)
    ax.set_ylim(xyz[:, 1].min()-4, xyz[:, 1].max()+4)
    ax.set_zlim(-7, 95)
    ax.set_box_aspect((np.ptp(xyz[:, 0]), np.ptp(xyz[:, 1]), 102), zoom=1.0)
    ax.view_init(elev=23, azim=-64)
    ax.set_axis_off()
    fig.canvas.draw()
    canvas = np.asarray(fig.canvas.buffer_rgba()).copy()
    offsets = {n['id']: 7 for n in layers['TRAVERSABILITY']}
    offsets.update({n['id']: 44 for n in layers['ROOMS']})
    offsets.update({n['id']: 78 for n in layers['BUILDINGS']})
    ids = {v for edge in display_edges for v in edge} | {evidence['selected_object_evidence']['id']}
    pixels = {}
    for ident in ids:
        point = np.asarray(nodes[ident]['position'])+[0, 0, offsets.get(ident, 0)]
        x, y, _ = proj3d.proj_transform(*point, ax.get_proj())
        px, py = ax.transData.transform((x, y))
        pixels[ident] = [float(px), float(canvas.shape[0]-py)]
    yy, xx = np.where(np.any(canvas[:, :, :3] < 245, axis=2))
    all_pixels = np.asarray(list(pixels.values()))
    x0 = max(0, int(min(xx.min(), all_pixels[:, 0].min()))-25)
    x1 = min(canvas.shape[1], int(max(xx.max(), all_pixels[:, 0].max()))+26)
    y0 = max(0, int(min(yy.min(), all_pixels[:, 1].min()))-25)
    y1 = min(canvas.shape[0], int(max(yy.max(), all_pixels[:, 1].max()))+26)
    image = Image.fromarray(canvas[y0:y1, x0:x1, :3])
    image.save(output/'mesh-preview.png')
    plt.close(fig)
    return image, {ident: [p[0]-x0, p[1]-y0] for ident, p in pixels.items()}


def header(page, title, subtitle):
    page.text(title, 40, 24, 1920, 54, 34, bold=True)
    page.text(subtitle, 40, 85, 1920, 32, 19, MUTED)


def overview(mxfile, base, evidence, image, pixels, nodes, layers, edges):
    p = Page(mxfile, '01 第一期真实结果', 'real-result')
    header(p, '第一期 DAAAM · 场景记忆',
        f'{base.name}  |  已保存的真实 RGB-D、地图与描述  |  640×360 · 约10Hz  |  外部 DROID-SLAM 位姿')
    counts = evidence['counts']
    stats = [('9,940', '已融合 RGB-D 帧'), (f'{counts["OBJECTS"]:,}', '对象节点（含碎片）'),
             (f'{counts["described_objects"]:,}', '带 DAM 描述'),
             (f'{counts["TRAVERSABILITY"]:,}', '可通行地点'), ('10 + 1', '离线区域 + 场景容器')]
    for i, (number, label) in enumerate(stats):
        p.box(f'<b>{number}</b>　{label}', 40+i*388, 135, 368, 58, size=21)
    p.text('输入传感器画面', 40, 211, 225, 35, 23, bold=True)
    timestamps = np.asarray(json.loads((base/'droid-dataset/timestamps.json').read_text()))
    for j, index in enumerate([0, 2485, 4970, 7455, 9939]):
        y = 260+j*147
        p.image(base/'droid-dataset/rgb'/f'{index:06d}.png', 40, y, 225, 126.56)
        p.text(f'{time_label(timestamps[index]-timestamps[0])} · 帧 {index}', 40, y+127, 225, 20, 15, MUTED)
    p.text('RGB-D + 标定 + 逐帧相机位姿', 40, 1000, 255, 30, 16, MUTED)
    p.text('真实重建 + 对象框 + 可编辑层级图', 305, 211, 1185, 35, 23, bold=True)
    p.text('底图来自实际网格；节点与父子边可单独编辑', 305, 250, 1185, 28, 17, MUTED)
    scale = min(1190/image.width, 655/image.height)
    w, h = image.width*scale, image.height*scale
    x0, y0 = 305+(1190-w)/2, 295+(655-h)/2
    p.image(image, x0, y0, w, h)
    # Image is inserted first; all hierarchy lines/nodes are separate native cells.
    ids = {ident for edge in edges for ident in edge}
    region_ids = {n['id']: i for i, n in enumerate(layers['ROOMS'])}
    room_set, building_set = set(region_ids), {n['id'] for n in layers['BUILDINGS']}
    for ident in sorted(ids):
        x, y = pixels[ident]
        x, y = x0+x*scale, y0+y*scale
        if ident in building_set:
            radius, color, shape = 10, '#3d5771', 'rhombus'
        elif ident in room_set:
            radius, color, shape = 8, to_hex(plt.get_cmap('tab10')(region_ids[ident]%10)), 'triangle'
        else:
            parent = nodes[ident]['parent']
            radius, color, shape = 2.5, to_hex(plt.get_cmap('tab10')(region_ids.get(parent, 0)%10)), 'ellipse'
        p.cell('', x-radius, y-radius, radius*2, radius*2,
               f'shape={shape};fillColor={color};strokeColor={color};', f'native-{ident}')
        if ident in room_set or ident in building_set:
            p.text(html.escape(nodes[ident]['name']), x-38, y-32, 90, 25, 17, color, True, 'center')
    for a, b in edges:
        color = to_hex(plt.get_cmap('tab10')(region_ids.get(a, region_ids.get(b, 0))%10))
        p.edge(f'native-{a}', f'native-{b}', color, .8)
    obj = evidence['selected_object_evidence']
    px, py = pixels[obj['id']]
    px, py = x0+px*scale, y0+py*scale
    p.cell('', px-7, py-7, 14, 14, 'ellipse;fillColor=#db2777;strokeColor=#db2777;', 'example-object')
    p.text(obj['name'], px+10, py-25, 120, 30, 20, '#bd185e', True)
    p.text('层级高度为显示偏移；B(0) 是算法组织节点，不代表已确认的物理建筑。',
           305, 969, 1185, 30, 16, MUTED)
    p.text('真实父子边为区域→地点、场景容器→区域；未补画对象→区域父子边。',
           305, 1000, 1185, 30, 16, MUTED)
    p.box('', 1530, 211, 430, 225, '#fce9f1')
    p.text(f'对象记忆 · {obj["name"]}', 1550, 225, 390, 38, 24, '#9e2456', True)
    crop = Image.open(base/'droid-dataset'/obj['source_image']).crop(obj['source_crop_xyxy'])
    p.image(crop, 1550, 281, 190, 121)
    p.text(f'源图索引 {obj["source_frame_index"]}<br>语义ID {obj["semantic_id"]}<br>{obj["recorded_observation_count"]} 条观测', 1760, 280, 180, 125, 19)
    p.box('', 1530, 460, 430, 220, '#eaf1fc')
    p.text('DAM 已保存的描述（节选）', 1550, 476, 390, 34, 23, '#365679', True)
    quote = obj['description'][:183].rsplit(' ', 1)[0]+' […]'
    p.text(html.escape(quote), 1550, 523, 390, 140, 19)
    q = p.box('<b>查询示例</b><br><br>什么时候观测到 O(7)？', 1530, 708, 430, 112, GREEN, size=23)
    a = p.box(f'<b>读取已有时间记录</b><br><br>{time_label(obj["first_observed_relative_s"])} — {time_label(obj["last_observed_relative_s"])}',
              1530, 850, 430, 118, GREEN, size=24)
    p.edge(q, a, '#8caf94', 3, True)
    p.text('确定性读取；未执行论文 LLM 代理。<br>时间段不是完整可见时长，模型描述须核实。', 1530, 980, 430, 52, 16, MUTED)
    p.box('范围：第一期主要链路已跑通；区域来自历史离线处理。全局优化/对象合并、论文问答基准、实时性与独立精度尚未完成验证。',
          40, 1050, 1920, 45, AMBER, size=18)


def workflow(mxfile, base, evidence, layers, edges, execution):
    p = Page(mxfile, '02 Figure 2 逐步核对', 'figure2-scope')
    header(p, 'Figure 2 · 实际做到了哪一步',
        '对应第一期历史完整运行；新入口另验证了120帧主链路。此页是流程图，节点排布不代表真实空间坐标。')
    p.box('绿色：有实际执行证据　　蓝色：深度模型　　黄色：配置不同／仅部分完成　　虚线：尚未按论文验证',
          40, 135, 1920, 48, size=20)
    input_box = p.box('', 40, 211, 225, 630, '#f8fafb', '#d8e0e6')
    p.text('输入传感器流', 60, 230, 185, 60, 25, bold=True, align='center')
    for j, index in enumerate([0, 4970, 9939]):
        p.image(base/'droid-dataset/rgb'/f'{index:06d}.png', 60, 310+j*145, 185, 104.06)
    p.text('RGB-D · K · 位姿<br>9,940组 · 约10Hz', 60, 755, 185, 63, 19, MUTED, align='center')
    active = p.box('', 310, 211, 470, 630, '#f8fafb', '#d8e0e6')
    p.edge(input_box, active, '#9aabb9', 3, True)
    p.text('A) 活动窗口', 335, 231, 420, 45, 26, bold=True)
    seg = p.box('<b>逐帧分割</b><br><br>FastSAM-x .pt<br>提取二维掩码', 335, 305, 195, 155, '#eaf1fc', size=22)
    track = p.box('<b>二维跟踪</b><br><br>BoT-SORT<br>CLIP ReID 外观匹配', 555, 305, 200, 155, '#eaf1fc', size=21)
    p.edge(seg, track, '#9aabb9', 2, True)
    khronos = p.box('<b>Khronos / Hydra</b><br><br>深度 + 位姿 + 掩码 → 三维融合<br>活动窗口、对象碎片与时间记录', 335, 525, 420, 154, GREEN, size=22)
    p.edge(track, khronos, '#9aabb9', 2, True)
    p.text('融合是几何处理，不调用语言大模型。<br>本机另用了保存的运动门控，配置有修改。', 335, 720, 420, 87, 18, MUTED)
    b = p.box('', 830, 211, 340, 282, GREEN, '#d8e0e6')
    p.text('B) 提示帧选择', 850, 229, 300, 40, 24, bold=True)
    p.text(f'贪心覆盖 + 整数优化<br>优先少帧、目标大且居中<br><br>日志：{execution["selection_status_counts"].get("optimal", 0)} 次 optimal<br>{execution["selection_task_error_events"]} 次任务异常，详见说明',
           850, 286, 300, 182, 21)
    c = p.box('', 1220, 211, 340, 282, AMBER, '#d8e0e6')
    p.text('C) 语义提升', 1240, 229, 300, 40, 24, bold=True)
    p.text('已用 DAM-3B 批量描述<br>1,202 个对象节点有描述<br><br>论文图像CLIP + Sentence-T5<br>未按同一组合运行；离线用文本CLIP',
           1240, 286, 300, 182, 20)
    d = p.box('', 830, 550, 340, 291, GREEN, '#d8e0e6')
    p.text('D) 地点提取', 850, 570, 300, 40, 24, bold=True)
    p.text('可通行表面 → 地点图<br>实际保存 4,312 个地点<br><br>原生几何流程有执行证据<br>地点语义使用本机特征配置', 850, 630, 300, 186, 21)
    e = p.box('', 1220, 550, 340, 291, AMBER, '#d8e0e6')
    p.text('E) 全局优化 / 区域', 1240, 570, 300, 40, 23, bold=True)
    p.text('后端图更新已执行<br>10 个区域来自离线聚类<br>Qwen3-4B 参与区域摘要<br><br>闭环记录0、对象合并计数0<br>未验证论文全局优化/合并效果',
           1240, 623, 300, 203, 20)
    p.edge(khronos, b, '#9aabb9', 3, True)
    p.edge(b, c, '#d9b97d', 3, True)
    p.edge(khronos, d, '#9aabb9', 3, True)
    p.edge(d, e, '#9aabb9', 3, True)
    p.edge(c, e, '#d9b97d', 3, True)
    final = p.box('', 1610, 211, 350, 630, '#f8fafb', '#d8e0e6')
    p.text('层级 4D 场景图', 1630, 229, 310, 45, 25, bold=True, align='center')
    rooms = layers['ROOMS'][:3]
    building = layers['BUILDINGS'][0]
    b_id = p.cell(building['name'], 1755, 310, 62, 44, 'ellipse;fillColor=#e1e9f0;strokeColor=#71899b;fontSize=16;', f'scope-{building["id"]}')
    actual = set(edges)
    for i, room in enumerate(rooms):
        x = 1640+i*100
        r_id = p.cell(room['name'], x, 420, 65, 44, 'ellipse;fillColor=#e7f3e9;strokeColor=#73a786;fontSize=16;', f'scope-{room["id"]}')
        if (building['id'], room['id']) in actual:
            p.edge(b_id, r_id, '#8daa98', 2)
        children = [target for source, target in edges if source == room['id']][:2]
        for j, ident in enumerate(children):
            pid = p.cell('', x+j*42, 530, 22, 22, 'ellipse;fillColor=#8bc5be;strokeColor=#639b94;', f'scope-{ident}')
            p.edge(r_id, pid, '#8daa98', 1.5)
    p.text('抽样的真实父子边<br>时间记录保存在对象节点中<br><br>图中未虚构对象→区域边<br>B(0) 是场景组织容器', 1630, 620, 310, 175, 20, MUTED, align='center')
    p.edge(e, final, '#9aabb9', 3, True)
    f = p.box('<b>论文 F / 开头展示中的 LLM Agent 与基准</b><br><br>工具调用、多步检索推理及 NaVQA / OC-NaVQA / SG3D 评测尚未按论文完成；第一页只做保存数据的确定性时间查询。',
              40, 894, 1920, 115, AMBER, '#c8a15f', size=23)
    # This is outside the A--E reconstruction diagram; avoid drawing a diagonal
    # connector across E that could imply an executed agent stage.
    f_cell = next(cell for cell in p.root if cell.get('id') == f)
    f_cell.set('style', f_cell.get('style')+'dashed=1;')
    p.text('执行证据：本目录 execution-audit.json；完整溯源：../figure-evidence.json；解释：first-session/REPRODUCTION_SCOPE.md。',
           40, 1047, 1920, 42, 17, MUTED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, default=SESSION)
    parser.add_argument('--evidence', type=Path, default=PROJECT/'new-system/results/first-session/paper-style/figure-evidence.json')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--overwrite', action='store_true', help='Replace only this script\'s three generated files')
    args = parser.parse_args()
    evidence = json.loads(args.evidence.read_text())
    if evidence['session'] != args.session.name:
        raise ValueError('Evidence belongs to a different session')
    graph = spark_dsg.DynamicSceneGraph.load(str(args.session/'semantics/clustered_dsg_with_summaries.json'))
    layers, nodes, edges = collect_graph(graph)
    displayed = [tuple(edge) for edge in evidence['display']['displayed_native_interlayer_edges']]
    if not set(displayed).issubset(set(edges)):
        raise ValueError('Preview would contain an invented parent edge')
    args.output.mkdir(parents=True, exist_ok=args.overwrite)
    execution = audit(args.session)
    image, pixels = projected_mesh(args.session, evidence, nodes, layers, displayed, args.output)
    root = ET.Element('mxfile', host='app.diagrams.net', agent='park-memory/build_drawio.py', version='32.7.4', type='device')
    overview(root, args.session, evidence, image, pixels, nodes, layers, displayed)
    workflow(root, args.session, evidence, layers, edges, execution)
    execution['drawio_validation'] = []
    for page in root.findall('diagram'):
        cells = page.findall('.//mxCell')
        ids = {cell.get('id') for cell in cells}
        if len(ids) != len(cells):
            raise ValueError('Duplicate draw.io IDs')
        for cell in cells:
            if cell.get('edge') == '1' and (cell.get('source') not in ids or cell.get('target') not in ids):
                raise ValueError('Dangling draw.io edge')
        execution['drawio_validation'].append({'page': page.get('name'),
            'vertices': sum(cell.get('vertex') == '1' for cell in cells),
            'edges': sum(cell.get('edge') == '1' for cell in cells),
            'all_edge_endpoints_exist': True})
    ET.indent(root, space='  ')
    ET.ElementTree(root).write(args.output/'first-session.drawio', encoding='utf-8', xml_declaration=True)
    (args.output/'execution-audit.json').write_text(json.dumps(execution, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'output': str(args.output), 'pages': execution['drawio_validation']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
