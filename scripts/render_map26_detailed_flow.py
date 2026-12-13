#!/usr/bin/env python3
"""Render the six-stage, code-audited map construction flow as SVG and PDF."""
from pathlib import Path
from html import escape
import json
import math
import re
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs'
AUDIT = ROOT / 'artifacts/map26-detailed-flow'
W, H = 2640, 5360
COL = dict(ink='#203b4c', muted='#536b7a', edge='#718591', blue='#326ca3',
           green='#287d70', orange='#aa7030', border='#c5d2dc', background='#ffffff')
FONTS = '/usr/share/fonts/truetype/'
pdfmetrics.registerFont(TTFont('FlowChinese', FONTS+'droid/DroidSansFallbackFull.ttf'))
pdfmetrics.registerFont(TTFont('FlowLatin', FONTS+'dejavu/DejaVuSans.ttf'))
pdfmetrics.registerFont(TTFont('FlowLatinBold', FONTS+'dejavu/DejaVuSans-Bold.ttf'))


def runs(value, bold=False):
    return [('FlowLatinBold' if bold else 'FlowLatin', part) if ord(part[0]) < 0x3000 else ('FlowChinese', part)
            for part in re.findall(r'[\u0000-\u2fff]+|[^\u0000-\u2fff]+', value)]


def width(value, size, bold=False):
    return sum(pdfmetrics.stringWidth(part, font, size) for font, part in runs(value, bold))


shapes, nodes, connections, labels = [], {}, [], []


def label(value, x, y, size=25, bold=False, fill=None, anchor='start', limit=None):
    if limit is not None and width(value, size, bold) > limit:
        raise ValueError(f'Text wider than {limit}: {value}')
    labels.append(dict(text=value, x=x, y=y, size=size, bold=bold, fill=fill or COL['ink'], anchor=anchor))


def panel(key, title, subtitle, x, y, w, h, tone='neutral'):
    color = COL['blue'] if tone == 'blue' else COL['green'] if tone == 'green' else COL['ink']
    shapes.append(dict(kind='rect', x=x, y=y, w=w, h=h, fill='#fbfcfd', stroke=COL['border'], radius=18, layer='panel'))
    shapes.append(dict(kind='circle', x=x+49, y=y+48, r=25, fill=color, layer='panel'))
    label(key, x+49, y+58, 29, True, '#ffffff', 'middle')
    label(title, x+92, y+59, 36, True)
    label(subtitle, x+w-30, y+56, 24, False, COL['muted'], 'end')


def node(key, title, lines, x, y, w, h, tone='neutral', title_size=27, body_size=24):
    color = COL['blue'] if tone=='blue' else COL['green'] if tone=='green' else COL['orange'] if tone=='warning' else COL['ink']
    fill = '#eff6fc' if tone=='blue' else '#eef8f4' if tone=='green' else '#fff7eb' if tone=='warning' else '#ffffff'
    nodes[key] = dict(x=x, y=y, w=w, h=h, title=title, lines=lines)
    shapes.append(dict(kind='rect',x=x,y=y,w=w,h=h,radius=12,fill=fill,stroke=color,layer='node'))
    label(title,x+22,y+39,title_size,True,color,limit=w-44)
    for i,line in enumerate(lines):
        yy=y+78+i*33
        if yy > y+h-16:
            raise ValueError(f'Node {key} text taller than box')
        label(line,x+22,yy,body_size,False,COL['ink'],limit=w-44)


def diamond(key, lines, x, y, w, h):
    nodes[key]=dict(x=x,y=y,w=w,h=h,title=' / '.join(lines),lines=lines)
    shapes.append(dict(kind='diamond',x=x,y=y,w=w,h=h,fill='#f4f8fb',stroke=COL['ink'],layer='node'))
    for i,line in enumerate(lines):
        yy=y+h/2+(i-(len(lines)-1)/2)*30+8
        label(line,x+w/2,yy,24,True,anchor='middle',limit=w*.77)


def at(key, side):
    n=nodes[key]
    return dict(L=(n['x'],n['y']+n['h']/2),R=(n['x']+n['w'],n['y']+n['h']/2),
                T=(n['x']+n['w']/2,n['y']),B=(n['x']+n['w']/2,n['y']+n['h']))[side]


def edge(points, kind='main', text=None, tx=None, ty=None):
    color=COL['blue'] if kind=='diagnostic' else COL['orange'] if kind=='reject' else COL['edge']
    connections.append(dict(points=points,color=color,dashed=kind!='main',kind=kind))
    if text:
        label(text,tx,ty,21,False,color)


def chain(keys, reverse=False):
    for a,b in zip(keys,keys[1:]):
        edge([at(a,'L' if reverse else 'R'),at(b,'R' if reverse else 'L')])


label('26期总地图构建详细总流程图',W/2,67,46,True,anchor='middle')
label('原始录制＋上游单期成果 → 共同XYZ几何与对象 → 当前二维俯视总图',W/2,112,27,anchor='middle',fill=COL['muted'])
label('实线：处理与依赖    金色虚线：拒绝或保留分支    蓝色虚线：附加诊断    A / C：跨区域复用端口',W/2,151,23,anchor='middle',fill=COL['muted'])

# 1. Two source branches merge into the pinned input manifest.
panel('1','整理原始资料与上游成果','输入：原始录制＋上游结果 → 输出：清单G、O',60,190,2520,420)
node('1a','1.1 原始传感器录制',[
    '26期彩色图＋深度图，共168,979帧',
    '附传感器时间戳与各期相机标定'],100,285,640,130)
node('1b','1.2 上游单期处理得到的成果',[
    '单期定位建图与修复 → 相机位置和朝向',
    'DAAAM处理 → 对象中心、描述与原图历史'],100,450,640,130)
node('1c','1.3 核对并修复来源',[
    '核对传感器时间、RGB指纹与源地图版本',
    '缺失来源回查原生轨迹或明确观测端点',
    '保留原始对象ID、实体ID与来源依据'],900,335,660,195)
node('1d','1.4 输出两份可追溯输入清单',[
    'G：RGB-D＋时间＋标定＋上游单期相机位姿',
    'O：源对象中心＋观测帧＋原图＋描述',
    '对象归档：20,865观测 / 20,830原始实体记录',
    '两份清单保留原始ID、版本与文件SHA-256'],1720,335,800,195)
edge([at('1a','R'),(820,350),(820,432.5),at('1c','L')])
edge([at('1b','R'),(820,515),(820,432.5),at('1c','L')])
edge([at('1c','R'),at('1d','L')])

# 2. One readable horizontal processing spine with explicit rejected candidates.
panel('2','让26期相机位置对齐','输入：G中的RGB-D、标定与单期位姿 → 输出：共同位姿P',60,675,2520,545)
xs=[100,516,932,1348,1764,2180]
node('2a','2.1 检索与关键点匹配',[
    '检索可能重叠的跨期画面',
    'SuperPoint提取局部特征',
    'LightGlue建立候选对应'],xs[0],775,360,270,title_size=25,body_size=22)
node('2b','2.2 排动态与几何核验',[
    '排除人车等移动关键点',
    '双深度≥20对；PnP-RANSAC',
    '≥20内点；内点比≥0.25',
    '3D残差<0.15米占比≥70%',
    '重估中位误差≤0.06米'],xs[1],775,360,270,title_size=25,body_size=21)
node('2c','2.3 多帧运动相容核验',[
    '参考与目标两侧12秒邻域',
    '另2个不同目标帧支持',
    '运动差<0.3米 / 3度',
    '筛除孤立的背景误匹配'],xs[2],775,360,270,title_size=25,body_size=22)
node('2d','2.4 构造联合位姿图',[
    '单期视觉运动4,146条',
    '回环149条；跨期2,973条',
    '跨期覆盖154组录制配对',
    '固定参考帧，建立坐标基准'],xs[3],775,360,270,title_size=25,body_size=21)
node('2e','2.5 优化与逐帧修正',[
    'GTSAM / LM迭代求解',
    '每60帧与约束帧设节点',
    '按时间插值旋转和平移',
    '得到整段逐帧共同位姿'],xs[4],775,360,270,title_size=25,body_size=22)
node('2f','2.6 冻结共同位姿',[
    '输出P：逐帧共同位姿',
    '核对输入与位姿文件指纹',
    '后续网格与对象绑定版本',
    '③④复用同一共同参考'],xs[5],775,360,270,tone='blue',title_size=25,body_size=22)
chain(['2a','2b','2c','2d','2e','2f'])
node('2x','未通过：丢弃该候选关系，保留核验记录',[
    '对应不足或多帧不相容的候选，不写成可靠跨期约束'],516,1110,1120,100,tone='warning',title_size=24,body_size=21)
node('2note','局部深度与支持点分布门槛',[
    '3×3≥5有效值，极差≤0.15米；支持跨度≥100×80像素'],1700,1110,840,100,title_size=24,body_size=21)
edge([at('2b','B'),(696,1080),(850,1080),(850,1110)],'reject')
edge([at('2c','B'),(1112,1110)],'reject')
edge([at('1d','B'),(2120,640),(30,640),(30,910),at('2a','L')])

# 3 and 4 run in parallel after the frozen common poses.
panel('3','融合共同三维几何','G＋P → 输出XYZ网格A',60,1320,1200,1920,'blue')
panel('4','历史对象迁入共同坐标','O＋源位姿＋P → XYZ位置或原因',1380,1320,1200,1920,'green')
label('同一套冻结共同位姿，分别进入两条分支',1320,1274,26,True,anchor='middle',fill=COL['blue'])
edge([at('2f','R'),(2610,910),(2610,1290),(1320,1290),(1320,1510),(1440,1510)])
edge([(1320,1290),(30,1290),(30,1475),(160,1475)])

node('3a','3.1 每期独立抽帧',[
    '输入：G中的原始RGB-D与标定，配共同位姿P',
    '每5帧取1帧，减少逐帧检测、校正与融合计算',
    '实际33,805帧；5是可调采样间隔，未证为最优'],160,1400,1000,180,'blue')
node('3b','3.2 标定校正、动态遮挡与深度清理',[
    '按实际SDK畸变模型校正并重采样RGB-D',
    '检测到的移动类别框内深度置零',
    '保留0.3至8米有效深度，剔除无效值'],160,1620,1000,180,'blue')
node('3c','3.3 从像素深度转入共同三维空间',[
    '利用焦距、主点与深度恢复相机坐标',
    '共同位姿用于融合；接口传入inverse(P_shared)'],160,1870,1000,150,'blue')
node('3d','3.4 在同一个TSDF中累积全部选中帧',[
    '体素边长0.15米；截断距离0.45米',
    '多视角更新截断距离，提取接近零的表面',
    'RGB提供颜色；参数尺度不等于测量误差'],160,2090,1000,180,'blue')
node('3e','3.5 提取完整网格并发布轻量表面',[
    '完整网格：1,210,076顶点 / 1,973,782三角面',
    '保存shared-mesh.ply、法向与重建状态',
    '网页另用简化顶点、三角面、RGB数据'],160,2340,1000,180,'blue')
for a,b in zip(['3a','3b','3c','3d'],['3b','3c','3d','3e']): edge([at(a,'B'),at(b,'T')])
node('3q','并行几何核验与问题记录',[
    '保留画面：1,441对可查，6对超差；另401对不足',
    '实际网格回投：2,473通过 / 409未过',
    '区域留出：25个非参考期未通过全部门槛',
    '记录的是核验结果，当前尚未通过可靠合图验收'],160,2630,1000,235,'blue',body_size=23)
edge([at('3e','B'),at('3q','T')],'diagnostic')
node('A','输出A：带XYZ、颜色与三角面的共同网格',[
    '完整PLY与简化XYZ网格保留；交给⑥投影成二维'],160,3090,1000,110,'blue',body_size=24)
edge([at('3e','R'),(1220,2430),(1220,3145),at('A','R')])

node('4a','4.1 核对源地图、位姿与对象版本',[
    '输入O：源对象中心、原图与实际观测样本',
    '源位姿来自G；核对源地图、相机快照与P版本',
    '保留源对象ID、实体ID与坐标来源'],1440,1410,1100,180,'green')
node('4b','4.2 按传感器时间匹配实际观测帧',[
    '时间误差≤1微秒；RGB路径或文件指纹相符',
    '代表图必须属于对象观测历史',
    '删帧按实际时间映射，保留可用样本与原因'],1440,1650,1100,180,'green')
node('4c','4.3 每个观测帧分别变换同一个源对象中心',[
    'p_shared(k) = P_shared(k) @ inverse(P_source(k)) @ p_source',
    '源世界 → 该帧相机 → 共同世界；位姿方向一致'],1440,1890,1100,155,'green',body_size=22)
node('4d','4.4 汇总迁移位置并检查基础门槛',[
    '取各坐标分量中位数，计算迁移结果P90与最大分歧',
    '帧映射覆盖≥80%；P90≤0.5米；最大分歧≤1.5米',
    '至少一个源观测相机距源中心≤12米'],1440,2105,1100,190,'green',body_size=23)
for a,b in zip(['4a','4b','4c'],['4b','4c','4d']): edge([at(a,'B'),at(b,'T')])
diamond('4check',['来源与迁移基础门槛','是否通过？'],1510,2355,640,130)
edge([at('4d','B'),(1990,2325),(1830,2325),at('4check','T')])
node('4u','未定位 unlocated',[
    '不输出共同位置',
    '保留照片与时间',
    '保留原始来源',
    '记录拒绝原因',
    '仍可查询证据'],2280,2520,260,300,'warning',title_size=22,body_size=23)
edge([at('4check','R'),(2410,2420),(2410,2520)],'reject','否',2190,2400)
edge([at('4a','R'),(2560,1500),(2560,2670),at('4u','R')],'reject')
edge([at('4b','R'),(2560,1740)],'reject')
label('来源不符则直接保留未定位原因',2500,2485,20,False,COL['orange'],'end')
diamond('4stable',['样本≥3且P90≤0.15米？'],1510,2545,640,110)
edge([at('4check','B'),at('4stable','T')],text='是',tx=1855,ty=2523)
node('4s','稳定局部 stable_local',[
    '迁移一致的近似位置'],1440,2740,360,105,'green',title_size=23,body_size=22)
node('4n','局部不确定 uncertain',[
    '基本门槛通过，稳定性不足'],1870,2740,370,105,'green',title_size=22,body_size=21)
edge([at('4stable','B'),(1830,2695),(1620,2695),at('4s','T')],text='是',tx=1580,ty=2677)
edge([at('4stable','R'),(2190,2600),(2190,2700),(2055,2700),at('4n','T')],text='否',tx=2200,ty=2675)
node('4diag','4.5 用显示表面追加诊断',[
    '距显示网格最近顶点>5米：降为局部不确定',
    '只追加诊断，基础坐标迁移可先独立完成'],1440,2900,800,150,'green',title_size=26,body_size=22)
edge([at('4s','B'),(1620,2870),(1840,2870),(1840,2900)])
edge([at('4n','B'),(2055,2870),(1840,2870),(1840,2900)])
edge([at('3e','R'),(1320,2430),(1320,2975),at('4diag','L')],'diagnostic')
label('表面诊断',1327,2910,21,False,COL['blue'])
node('B','B 带来源和位置质量的对象记录',[
    '输出：共同XYZ位置或未定位原因，附原图时间供⑤整理'],1440,3090,1100,110,'green',body_size=24)
edge([at('4diag','B'),(1840,3090)])
edge([at('4u','B'),(2410,3090)])

# 5. Clear hard-gate and score failures retain independent objects, while poor
# source pictures are kept in a separate exclusion ledger.
panel('5','筛选对象并整理重复记录','输入：对象位置、照片与设施定义 → 输出：对象历史层C',60,3320,2520,900,'green')
px=[100,610,1120,1630,2140]
node('5a','5.1 选安全对象与源图补录',[
    '按安全应用范围选来源',
    '漏收项可据真实源帧复核补入',
    '核对观测ID、原图指纹与裁剪'],px[0],3420,440,220,title_size=25,body_size=22)
node('5b','5.2 最终图像质量决策',[
    '逐条记录清晰、完整、目标正确',
    '个体需可读取的目标缩略图',
    '设施/组可用复核整体代表图',
    '新来源需补齐最终质量决策'],px[1],3420,440,220,title_size=25,body_size=22)
node('5c','5.3 目标局部CLIP外观',[
    '从真实局部裁剪提取向量',
    '归一化后比较余弦相似度',
    '保存裁剪、帧与特征指纹',
    '视觉复核补充子型/颜色/文字'],px[2],3420,440,220,title_size=25,body_size=22)
node('5d','5.4 明确设施与器材组边界',[
    '完整入口的组成来源挂接',
    '器材存放组与组内个体分开',
    '已有设施/组身份按定义保留',
    '普通来源进入新增关联检查'],px[3],3420,440,220,title_size=25,body_size=22)
node('5e','5.5 新关联的硬约束',[
    '同类/子型；stable共同位置',
    '距离≤2.5米；外观余弦≥0.78',
    '拒绝共现不同实例与文字颜色冲突',
    '不跨期并人车，不混设施/组/个体'],px[4],3420,440,220,title_size=25,body_size=21)
chain(['5a','5b','5c','5d','5e'])
node('5excluded','未入有效库存：保留排除理由与原始归档',[
    '范围不符或目标图未过；有效库存与排除账本分别保存'],100,3710,950,95,'warning',title_size=24,body_size=21)
node('5retain','不做新增合并：保留独立实体或已有设施／器材组归属',[
    '硬约束否决、分数不足或簇内冲突，均保留有效来源与原有关系'],1340,3710,1240,95,'warning',title_size=25,body_size=22)
edge([at('5a','B'),(320,3710)],'reject')
edge([at('5b','B'),(830,3710)],'reject')
edge([at('5d','B'),(1850,3710)],'reject')
edge([at('5e','B'),(2360,3710)],'reject')
label('拒绝',2390,3685,20,False,COL['orange'])
node('5f','5.6 合格候选计算规则分数',[
    'proximity=max(0,1-d/2.5)',
    'score=.85*cosine+.15*proximity',
    '默认≥0.82；另存0.72/0.90',
    '启发式分数，不是身份概率'],px[4],3880,440,220,title_size=25,body_size=21)
node('5g','5.7 全成员约束聚类',[
    '检查两个簇所有跨簇来源对',
    '最弱关系也需满足当前阈值',
    '阻止相似邻近对象链式误合并',
    '同帧可区分的三块A字牌保留分离'],px[3],3880,440,220,title_size=25,body_size=21)
node('5h','5.8 形成可追溯派生对象',[
    '来源位置中位数＋清晰代表图',
    '保留源ID、各期照片与合并依据',
    '组数量另存同帧证据与可见下限',
    '出现期数 / 来源条数 / 实物数分开'],px[2],3880,440,220,title_size=25,body_size=21)
node('5i','5.9 分别保存活动与排除项',[
    'JSON merge与多阈值结果',
    'SQLite实体、成员、观测和排除表',
    '保留元数据、版本及原始来源',
    '派生层可重建，原始档案保留'],px[1],3880,440,220,title_size=25,body_size=21)
node('C','C 有效对象与历史层',[
    '合并簇＋独立记录＋设施/器材组',
    '位置、代表图、原图、各期来源',
    '保留未定位与待核实身份状态',
    '交给⑥按位置与证据展示'],px[0],3880,440,220,'green',title_size=25,body_size=21)
chain(['5f','5g','5h','5i','C'],True)
edge([at('5e','R'),(2610,3530),(2610,3990),at('5f','R')],text='通过',tx=2490,ty=3860)
edge([at('5f','T'),(2360,3805)],'reject','分数不足',2420,3855)
edge([at('5g','T'),(1850,3805)],'reject','簇内不相容',1880,3855)
edge([at('5retain','L'),(1090,3757.5),(1090,3840),(1340,3840),(1340,3880)],'reject')
edge([at('5excluded','B'),(575,3840),(830,3840),(830,3880)],'reject','排除账本',tx=850,ty=3858)
edge([at('B','B'),(1990,3270),(30,3270),(30,3530),at('5a','L')])
label('第4步的未定位记录仍可进入有效证据层；新增合并要求稳定共同位置；各类“失败”保留各自原因。',100,4179,23,False,COL['muted'])

# 6. Region references, immutable geometry, evidence, and map interactions.
panel('6','投影并组合二维总地图','输入：XYZ网格A＋对象C与区域 → 输出：二维页面与证据',60,4300,2520,960)
node('6a','6.1 迁移地点并组织9个参考区',[
    '最新一期place用②共同位姿迁移',
    '3米格网；格子距观测地点≤3米',
    '原图辅助中文命名，保留原区域来源'],100,4410,740,185,title_size=27)
node('6b','6.2 给对象挂接参考区域',[
    '读取 C 对象层中的共同平面位置',
    '最近参考地点≤8米才分配区域',
    '超出保留未归属；区域不是官方边界'],950,4410,740,185,title_size=27)
node('6c','6.3 读取展示文件与证据索引',[
    'A 底图：unified-safety-mesh.json',
    'C 对象：unified-safety-data.json与派生SQLite',
    '再读取区域、录制、清晰代表图和原图入口'],1800,4410,740,185,title_size=27,body_size=23)
chain(['6a','6b','6c'])
node('6d','6.4 三维XYZ投影到二维画布',[
    '俯视只用x、y旋转45度，z不进入屏幕位置',
    '三角面投影填色，对象按同一规则落点',
    '斜视才把z加入纵向位置；仍是二维画布绘制'],1800,4720,740,185,title_size=27,body_size=23)
node('6e','6.5 筛选、聚合与跨期统计',[
    '按录制、类别、区域筛选对象与历史',
    'X期按独立录制ID计数，不重复累计同一期',
    '屏幕数字聚合可展开；另保留实体合并依据'],950,4720,740,185,title_size=27,body_size=23)
node('6f','6.6 对象详情回到原始证据',[
    '对象 → 录制 → 来源记录 → 历史完整原图',
    '查看源ID、时间、地图版本、位置质量与分数',
    '清晰代表图固定，当前历史整帧随来源切换'],100,4720,740,185,title_size=27,body_size=23)
edge([at('6c','B'),at('6d','T')])
chain(['6d','6e','6f'],True)
node('result','最终输出：二维俯视总地图与可追溯的对象历史',[
    '后台保留共同XYZ网格；页面显示其二维投影，再叠加对象、区域、清晰代表图和历次原图与来源。',
    '未定位来源仍可查证据；局部位置一致性、自动合并分数与绝对几何精度分别解释，保留当前核验状态。'],100,5040,2440,155,'blue',title_size=34,body_size=25)
edge([at('6f','B'),(470,5040)])
label('范围：历史26期离线联合构建。新版DAM原始图像的第1至26期连续在线累积验收另行保留。',W/2,5320,24,anchor='middle',fill=COL['muted'])

# Export one structured drawing to vector SVG and a vector PDF.
AUDIT.mkdir(parents=True,exist_ok=True)
OUT.mkdir(parents=True,exist_ok=True)
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
     '<title id="title">26期总地图构建详细总流程图</title>',
     '<desc id="desc">六阶段详细展开，第三和第四阶段并行。包括输入来源、背景配准、位姿图、TSDF、逐观测对象迁移、拒绝去向、图像质量、静态合并、文件产物、参考区域、历史证据和独立几何核验。</desc>',
     '<defs>']
for k,color in [('main',COL['edge']),('reject',COL['orange']),('diagnostic',COL['blue'])]:
    svg.append(f'<marker id="arrow-{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 Z" fill="{color}"/></marker>')
svg.extend(['</defs>',f'<rect width="{W}" height="{H}" fill="#ffffff"/>'])

def svg_shape(s):
    if s['kind']=='rect':
        return f'<rect x="{s["x"]}" y="{s["y"]}" width="{s["w"]}" height="{s["h"]}" rx="{s["radius"]}" fill="{s["fill"]}" stroke="{s["stroke"]}" stroke-width="2"/>'
    if s['kind']=='circle':
        return f'<circle cx="{s["x"]}" cy="{s["y"]}" r="{s["r"]}" fill="{s["fill"]}"/>'
    x,y,w,h=[s[k] for k in ('x','y','w','h')]
    return f'<polygon points="{x+w/2},{y} {x+w},{y+h/2} {x+w/2},{y+h} {x},{y+h/2}" fill="{s["fill"]}" stroke="{s["stroke"]}" stroke-width="2"/>'

for s in shapes:
    if s['layer']=='panel': svg.append(svg_shape(s))
for e in connections:
    pts=' '.join(f'{x},{y}' for x,y in e['points'])
    dash=' stroke-dasharray="10 7"' if e['dashed'] else ''
    svg.append(f'<polyline points="{pts}" fill="none" stroke="{e["color"]}" stroke-width="3" stroke-linejoin="round"{dash} marker-end="url(#arrow-{e["kind"]})"/>')
for s in shapes:
    if s['layer']=='node':svg.append(svg_shape(s))
for t in labels:
    svg.append(f'<text x="{t["x"]}" y="{t["y"]}" font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif" font-size="{t["size"]}" font-weight="{700 if t["bold"] else 400}" fill="{t["fill"]}" text-anchor="{t["anchor"]}">{escape(t["text"])}</text>')
svg.append('</svg>')
(OUT/'MAP26_BUILD_DETAILED.svg').write_text('\n'.join(svg))

scale=.5
c=canvas.Canvas(str(OUT/'MAP26_BUILD_DETAILED.pdf'),pagesize=(W*scale,H*scale))
c.setTitle('26期总地图构建详细总流程图')
c.setAuthor('园区记忆项目')
c.scale(scale,scale)
c.setFillColor(colors.white);c.rect(0,0,W,H,fill=1,stroke=0)

def pdf_shape(s):
    c.setFillColor(colors.HexColor(s['fill']))
    if 'stroke' in s:c.setStrokeColor(colors.HexColor(s['stroke']))
    c.setLineWidth(2)
    if s['kind']=='rect':c.roundRect(s['x'],H-s['y']-s['h'],s['w'],s['h'],s['radius'],stroke=1,fill=1)
    elif s['kind']=='circle':c.circle(s['x'],H-s['y'],s['r'],stroke=0,fill=1)
    else:
        x,y,w,h=[s[k] for k in ('x','y','w','h')]
        p=c.beginPath();p.moveTo(x+w/2,H-y);p.lineTo(x+w,H-y-h/2);p.lineTo(x+w/2,H-y-h);p.lineTo(x,H-y-h/2);p.close()
        c.drawPath(p,stroke=1,fill=1)

for s in shapes:
    if s['layer']=='panel':pdf_shape(s)
for e in connections:
    c.setStrokeColor(colors.HexColor(e['color']));c.setFillColor(colors.HexColor(e['color']));c.setLineWidth(3)
    c.setDash([10,7] if e['dashed'] else [])
    points=[(x,H-y) for x,y in e['points']]
    p=c.beginPath();p.moveTo(*points[0])
    for point in points[1:]:p.lineTo(*point)
    c.drawPath(p,stroke=1,fill=0)
    start,end=points[-2:];angle=math.atan2(end[1]-start[1],end[0]-start[0]);length,half=18,8
    bx=end[0]-length*math.cos(angle);by=end[1]-length*math.sin(angle)
    p=c.beginPath();p.moveTo(*end);p.lineTo(bx+half*math.sin(angle),by-half*math.cos(angle));p.lineTo(bx-half*math.sin(angle),by+half*math.cos(angle));p.close()
    c.setDash([]);c.drawPath(p,stroke=0,fill=1)
for s in shapes:
    if s['layer']=='node':pdf_shape(s)
for t in labels:
    x=t['x'];size=t['size']
    if t['anchor']=='middle':x-=width(t['text'],size,t['bold'])/2
    elif t['anchor']=='end':x-=width(t['text'],size,t['bold'])
    c.setFillColor(colors.HexColor(t['fill']));c.setStrokeColor(colors.HexColor(t['fill']))
    p=c.beginText(x,H-t['y'])
    for font,part in runs(t['text'],t['bold']):
        p.setFont(font,size);p.setTextRenderMode(2 if t['bold'] and font=='FlowChinese' else 0);c.setLineWidth(.3);p.textOut(part)
    c.drawText(p)
c.save()
(AUDIT/'drawing.json').write_text(json.dumps(dict(width=W,height=H,nodes=nodes,edges=connections,text=labels),ensure_ascii=False,indent=2))
print(f'Rendered {len(nodes)} detailed nodes and {len(connections)} arrows; {W} x {H}.')
