#!/usr/bin/env python3
"""Render the current, code-linked pipeline as a standalone SVG and Markdown."""
from html import escape
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from park_memory.pipeline_content import STEPS, OVERVIEW

COLORS={'online':'#087f83','historical':'#4d7094','retrospective':'#b77829','storage':'#246c50','presentation':'#246c50','input':'#193e48'}


def render_details():
    out=['''<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1660" viewBox="0 0 1600 1660" role="img" aria-labelledby="title desc">
<title id="title">园区记忆当前技术流程</title><desc id="desc">2026年11月17日实现。当前RGB-D经因果DROID定位和FastSAM、BoT-SORT跟踪，通过质量门槛后先提交源观测，再用原生选帧异步调用DAM并回写描述。事后SE3几何修正与候选组使用后续信息。26期历史地图和实体事件库为单独分支。SQLite与外部原图共同支撑统一工作台，不表示各库已经合并。</desc>
<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10z" fill="context-stroke"/></marker></defs>
<style>text{font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif;fill:#193e48}.title{font-size:34px;font-weight:700}.sub{font-size:19px;fill:#607b73}.node-title{font-size:23px;font-weight:700}.body{font-size:18px;fill:#4d6b65}.tag{font-size:15px;font-weight:600}.edge{fill:none;stroke:#7b9c96;stroke-width:2.5;marker-end:url(#arrow)}[data-step]{cursor:pointer}[data-step]:hover>rect{stroke-width:3}.note{font-size:17px;fill:#725b35}</style>
<rect width="1600" height="1660" fill="#f1f5ef"/><text x="70" y="60" class="title">园区记忆 · 当前实际技术流程</text><text x="70" y="96" class="sub">2026-11-17　｜　原始在线处理、事后修正、历史归档分别保留来源　｜　点击步骤查看输入、输出和代码</text>''']
    def path(d,color='#7b9c96',dash=False):
        out.append(f'<path class="edge" d="{d}" style="stroke:{color}'+(';stroke-dasharray:8 6' if dash else '')+'"/>')
    def node(key,x,y,w,h,title,lines,kind='online',tag=None):
        color=COLORS[kind]
        out.append(f'<g data-step="{key}" role="button" tabindex="0" aria-label="{escape(title)}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="white" stroke="{color}" stroke-width="1.5"/><rect x="{x}" y="{y+16}" width="5" height="{h-32}" rx="2" fill="{color}"/>')
        out.append(f'<text x="{x+22}" y="{y+35}" class="node-title">{escape(title)}</text>')
        offset=67
        if tag:
            out.append(f'<text x="{x+22}" y="{y+60}" class="tag" style="fill:{color}">{escape(tag)}</text>');offset=90
        for i,line in enumerate(lines):out.append(f'<text x="{x+22}" y="{y+offset+i*27}" class="body">{escape(line)}</text>')
        out.append('</g>')
    for x,title,color in [(70,'A　当前帧定位','#087f83'),(575,'B　对象感知与异步语义','#087f83'),(1080,'C　已有26期历史成果','#4d7094')]:
        out.append(f'<text x="{x}" y="268" class="tag" style="fill:{color}">{title}</text>')
    for x in [295,800,1305]:path(f'M{x} 230 V290')
    for x in [295,800,1305]:path(f'M{x} 440 V485')
    path('M295 660 V705 H360 V735');path('M800 660 V735');path('M1305 660 V735','#4d7094')
    path('M295 885 V960','#b77829',True);path('M800 885 V960')
    path('M1305 885 V960','#4d7094')
    path('M1025 1045 H1052 V805 H1025','#087f83',True)
    path('M295 1135 V1210','#b77829',True)
    path('M800 1135 V1172 H480 V1210','#b77829',True)
    path('M520 1300 H575','#b77829');path('M800 1135 V1210');path('M1305 1135 V1210','#4d7094')
    path('M1530 570 H1560 V1180 H1460 V1210','#4d7094',True)
    out.append('<text x="1042" y="972" transform="rotate(-90 1042 972)" class="tag" style="font-size:13px;fill:#087f83">精确源观测绑定后回写描述</text>')
    node('input',70,125,1460,105,'输入：当前第26期 RGB-D ＋ 26期历史归档',[
        'RGB、深度、相机内参、时间戳与源帧ID；当前回看输入 640×360、约10帧/秒、5,935帧。',
        '原始包与导出源图保留；当前处理结果、历史原生地图和26期共同地图使用不同版本与坐标参考。'],'input')
    node('reference',70,290,450,150,'第一期历史视觉地标',[
        '第一期RGB-D＋原生地图位姿',
        'SuperPoint关键帧与3D地标索引',
        '为当前运行复制独立种子分支'])
    node('perception',575,290,450,150,'FastSAM-X ＋ BoT-SORT',[
        '当前图像分割、掩码与逐帧跟踪',
        '保留track ID、目标框和深度支持',
        '不以旧DINO八类词表限制新版入口'])
    node('archive',1080,290,450,150,'26期历史 DAAAM 归档',[
        '每期RGB-D、原生地图与对象节点',
        '导入来源、描述和时间，修复缺失来源',
        '逐期页展示归档重建的累积覆盖'],'historical')
    node('localization',70,485,450,175,'因果 DROID ＋ 地图重定位',[
        '局部运动＋SuperPoint / LightGlue匹配',
        'PnP-RANSAC、深度与时序一致性门槛',
        '目标深度0.3–12米；失败不造世界坐标',
        '原始定位通过4,309/5,935帧'])
    node('quality',575,485,450,175,'像素证据与巡检范围',[
        '拒绝空框、过小、细碎与低细节暗图',
        '坏观测进入审计，不覆盖有效实体',
        '背景/部件/未命名候选另做展示筛选',
        '质量通过仍不等于语义类别正确'])
    node('map26',1080,485,450,175,'联合位姿优化 ＋ TSDF 融合',[
        '26期33,805帧RGB-D，0.15米体素',
        '约121万顶点、197万三角面',
        '冻结版本后迁移对象坐标并留审计',
        '总图对象层仍为历史安全子集'],'historical')
    node('storage',70,735,955,150,'SQLite事务：先提交源观测，保存实体、状态、事件和地图格子',[
        '同轮跟踪关系与位置/类别/外观候选参与关联；歧义与未定位身份隔离。',
        'online_entities / online_observations / online_events / online_map_cells；晚到描述另存修订。',
        'data字段保存JSON文本，原图独立文件以路径＋SHA-256引用；源帧、时间和框保持可追溯。'],'storage')
    node('events',1080,735,450,150,'历史实体、状态与来源库',[
        '20,865条观测；20,830个实体记录',
        '共同位置、原图、状态修订分别保存',
        '实体记录数不等于已去重实物数量'],'storage')
    node('retrospective',70,960,450,175,'事后米制 SE(3) 位姿图',[
        '已保存DROID运动＋独立PnP测量',
        '稳健优化与异常锚点拒绝，不改原库',
        '重建5,906/5,935帧；仍缺29帧',
        '明确使用后续帧，可切回原始定位'],'retrospective')
    node('semantics',575,960,450,175,'原生 MIP 选帧 → 异步 DAM-3B',[
        '至少8次观测、24帧窗、每12帧选一次',
        '每批至多2对象；有界队列、独立进程',
        '校验源track / frame / 时间 / SHA / 框',
        '1,508条描述；采集与返回时间分开'])
    node('events',1080,960,450,175,'跨期候选、状态对照与事件',[
        '检索候选与已确认身份分开保存',
        '1,561条普通观测、98条变化线索',
        '已确认物理变化仍为0',
        '建档/描述更新/没检测到不直接算变化'],'historical')
    node('groups',70,1210,450,180,'整体与成员：路锥／灭火器组',[
        '同帧、近距、不同框，排除包含重复',
        '数量取同帧目标，不累计重复轨迹',
        '11个待核实路锥组，成员可逐条查看',
        '独立entity-groups.sqlite3保存关系'],'retrospective')
    node('viewer',575,1210,955,180,'comparison.html · 统一成果工作台',[
        '默认保留：视频 ↔ 当前框 ↔ 地图 ↔ 实体／组 ↔ 原图和SQLite底层数据。',
        '页内标签：26期归档与事件、总地图、跨期变化、L0–L3、共同几何、存储说明与流程。',
        '查看已保存结果不启动模型；实时入口需明确点击开始。',
        '统一入口保留各份数据来源，未把历史安全对象层与新版DAM库强行合并。'],'presentation')
    out.append('''<rect x="70" y="1450" width="1460" height="155" rx="13" fill="#fff5e4" stroke="#e0c591"/>
<text x="92" y="1485" class="node-title" style="fill:#805c28">目前已经做到什么，以及结果的实际边界</text>
<text x="92" y="1520" class="note">第26期5,935帧全部处理；整链路约3.52fps，语义输入队列另丢弃4帧，尚未达到原始约10fps的全帧实时。</text>
<text x="92" y="1550" class="note">事后修正和候选组使用后续信息；跨期身份、逐只实物数量与绝对地图精度仍待独立核验。</text>
<text x="92" y="1580" class="note">现成模型负责感知；代码规则与数据库事务管理记忆。没有训练专门的SFT／GRPO记忆管理策略。</text>
<text x="70" y="1640" class="sub" style="font-size:15px">实线：原始处理／保存与查询　　金色虚线：事后分析　　蓝色：历史归档分支　　原始源观测和历史证据保留</text></svg>''')
    (ROOT/'docs/CURRENT_PIPELINE.svg').write_text('\n'.join(out))
    md=['# 园区记忆当前技术流程','更新：2026-11-17，北京时间。统一入口为 http://localhost:8766/online/comparison.html 。默认展示第26期新版DAM回看，其余成果在页内标签查看。各数据版本和坐标来源保持独立。','![当前技术流程](CURRENT_PIPELINE.svg)','## 实际流程与代码依据']
    for i,s in enumerate(STEPS,1):
        md.extend([f"### {i}. {s['title']}",f"输入：{s['input']}",s['method'],f"输出：{s['output']}",f"边界：{s['boundary']}",'代码：'+'、'.join('`'+name+'`' for name in s['code'])+'。'])
    md.extend(['## 结果入口与数据范围','| 结果 | 范围与来源 |','|---|---|','| 本期巡检 | 第26期新版原生DAM独立运行，含质量筛选、候选组和原始行 |','| 26期归档 | 历史DAAAM全量观测、每期原图、原生地图与事件 |','| 园区总地图 | 26期共同几何；对象层是旧版安全子集，未合入新版DAM实体 |','| 跨期变化 | 历史全量库的身份候选、状态与变化线索，尚未确认物理变化 |','| L0–L3 | 已有分层记忆快照，不是当前运行库的实时镜像 |','| 其他核验资料 | 保留配准、轨迹修复、图像复核与动态实验等旧成果 |','本图由 `scripts/render_current_pipeline.py` 根据 `src/park_memory/pipeline_content.py` 生成。数据指标对应现存完成运行，不是本次重新推理的性能实测。'])
    markdown = '\n\n'.join(md)+'\n'
    markdown = markdown.replace('|\n\n|', '|\n|')
    (ROOT/'docs/CURRENT_PIPELINE.md').write_text(markdown)


def render():
    render_details()
    docs=ROOT/'docs'
    (docs/'CURRENT_PIPELINE_DETAILS.svg').write_text((docs/'CURRENT_PIPELINE.svg').read_text())
    technical=(docs/'CURRENT_PIPELINE.md').read_text().split('## 实际流程与代码依据',1)[1]
    out=['''<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="1720" viewBox="0 0 1000 1720" role="img" aria-labelledby="title desc">
<title id="title">第一期底档到逐期更新：一条主线与当前完成状态</title>
<desc id="desc">八步自上而下的一条增量方案。当前已完成第一期底档接第26期的独立测试。实体跨期关联与地图更新只有部分完成；连续逐期读取累计底档尚未贯通。不是三种备选方法。</desc>
<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10z" fill="context-stroke"/></marker></defs>
<style>text{font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif;fill:#193e48}.title{font-size:29px;font-weight:700}.sub{font-size:18px;fill:#607b73}.node-title{font-size:24px;font-weight:700}.body{font-size:18px;fill:#4d6b65}.tag{font-size:16px;font-weight:600}[data-step]{cursor:pointer}[data-step]:hover>rect{stroke-width:3}</style>
<rect width="1000" height="1720" fill="#f1f5ef"/>
<text x="40" y="49" class="title">第一期建底档 → 后续每期更新 → 供下一期使用</text>
<text x="40" y="82" class="sub">同一个增量方案，按顺序向下看；当前没有把第1至26期连续跑通。</text>
<text x="40" y="112" class="sub">绿色：已有实现　　黄色：部分完成　　灰色虚线：尚未贯通</text>''']
    for i,s in enumerate(OVERVIEW):
        y=140+i*180
        color={'done':'#246c50','partial':'#b77829','pending':'#7c8589'}[s['state']]
        if i:
            dash=' stroke-dasharray="7 5"' if s['state']=='pending' else ''
            out.append(f'<path d="M500 {y-32} V{y-5}" fill="none" stroke="{color}" stroke-width="2" marker-end="url(#arrow)"{dash}/>')
        dash=' stroke-dasharray="7 5"' if s['state']=='pending' else ''
        out.append(f'<g data-step="{s["id"]}" role="button" tabindex="0" aria-label="{escape(s["title"])}"><rect x="40" y="{y}" width="920" height="148" rx="13" fill="white" stroke="{color}" stroke-width="1.5"{dash}/><text x="62" y="{y+30}" class="tag" style="fill:{color}">{i+1:02d}　{escape(s["status"])}</text><text x="62" y="{y+62}" class="node-title">{escape(s["title"])}</text>')
        for j,line in enumerate(s['lines']):
            out.append(f'<text x="62" y="{y+94+j*27}" class="body">{escape(line)}</text>')
        out.append('</g>')
    out.append('''<rect x="40" y="1600" width="920" height="90" rx="10" fill="#fff5e4"/>
<text x="60" y="1630" class="body">新增实测：前25期底库 → 第26期记忆增量；使用旧底库的冻结离线坐标。</text>
<text x="60" y="1662" class="body">原始图像链路未连续贯通；已有26期总图来自历史离线融合。</text></svg>''')
    (docs/'CURRENT_PIPELINE.svg').write_text('\n'.join(out))
    md=['# 第一期底档到逐期更新：一条主线与当前完成状态',
        '更新：2026-11-17。原图的A/B是定位与对象感知模块，C是历史成果；它们不是三种备选方案，不需要三选一。',
        '**已增加前25期底库接第26期已保存DAM输入的实际记忆更新测试，采用冻结离线坐标；尚未完成新版原始图像链路从第1至26期连续累积。** 实体关联具备规则，当前地图格子可轻量更新，但不能等同完整持久TSDF逐期扩张。',
        '![单线流程图](CURRENT_PIPELINE.svg)']
    for i,s in enumerate(OVERVIEW,1):
        md.extend([f'## {i}. {s["title"]}',f'当前状态：{s["status"]}。',s['method'],f'范围与限制：{s["boundary"]}','代码：'+'、'.join('`'+v+'`' for v in s['code'])])
    md.extend(['## SuperPoint是什么',
        'SuperPoint从图像中找可重复辨认的局部点，并给每个点生成数字描述。可以把这些点想成画面中的小图案，例如墙角或路面纹理。新旧画面匹配这些点，结合深度和已有三维地标，帮助确定相机位置。它本身不负责把路锥或灭火器认成同一个实体。',
        '[SuperPoint原论文](https://openaccess.thecvf.com/content_cvpr_2018_workshops/w9/html/DeTone_SuperPoint_Self-Supervised_Interest_CVPR_2018_paper.html)',
        '## 技术明细与历史辅助结果',technical])
    (docs/'CURRENT_PIPELINE.md').write_text('\n\n'.join(md)+'\n')


if __name__=='__main__':render()
