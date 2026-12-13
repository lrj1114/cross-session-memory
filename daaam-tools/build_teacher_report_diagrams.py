"""Editable report diagrams: preserve DAAAM method attribution and current limits.

Reuse the existing vector drawing class without executing the old diagram build.
"""
import ast
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/technical-guide')
backup=ROOT/'backups/teacher-before-sharing-20261104'
if not backup.exists():
    backup.mkdir(parents=True)
    for pattern in ['老师汇报-DAAAM基础扩展流程.drawio','汇报0[12]-*','teacher-diagram-manifest.json']:
        for path in ROOT.glob(pattern):
            if path.is_file():shutil.copy2(path,backup/path.name)
source=Path('/home/jialianzheng/daaam-tools/build_pictorial_workflow.py').read_text()
tree=ast.parse(source)
keep=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.ClassDef)) or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PALETTE' for t in n.targets)]
doc=ET.Element('mxfile',host='app.diagrams.net',version='24.7.17')
ns=dict(R=ROOT,A=ROOT/'diagram-assets',doc=doc)
exec(compile(ast.Module(body=keep,type_ignores=[]),'<existing-vector-helpers>','exec'),ns)
Diagram=ns['Diagram']

def heading(p,title,sub):
    p.text(40,20,title,32,True,w=p.W-80)
    p.text(40,72,sub,20,w=p.W-80)
    labels=[('blue','DAAAM及其依赖：复用底座'),('teal','本地新增或适配：已运行'),('amber','模型候选／待验收'),('gray','未接通／仅模拟：框内明确标注')]
    for i,(kind,label) in enumerate(labels):
        fill,stroke=ns['PALETTE'][kind];x=40+i*590
        p.rect(x,120,24,24,fill,stroke);p.text(x+35,118,label,18,w=545)

def arrow(p,points,label=None,x=None,y=None,dashed=False,color='#3B5269',source=None,target=None):
    anchors=''
    for node,point,kind in [(source,points[0],'exit'),(target,points[-1],'entry')]:
        if node:
            geom=next(c for c in p.root if c.get('id')==node).find('mxGeometry')
            gx,gy,gw,gh=[float(geom.get(k)) for k in ('x','y','width','height')]
            anchors+=f'{kind}X={(point[0]-gx)/gw};{kind}Y={(point[1]-gy)/gh};{kind}Dx=0;{kind}Dy=0;'
    p.line(points,arrow=True,dashed=dashed,color=color,source=source,target=target,anchors=anchors)
    if label:p.text(x,y,label,16,color=color,w=660)

def text(p,g,y,lines,size=18):p.lines(22,y,lines,size,parent=g,step=30,w=390)

p=Diagram('汇报01-DAAAM基础扩展总览','01｜DAAAM主干与本地巡检扩展',2400,1710)
heading(p,'基于DAAAM的多期巡检记忆系统｜当前实现','主功能总览：两条离线任务分支已共享输入、位姿和候选索引；模型复用权重，推理与对象ID尚未统一')
p.rect(435,185,1435,555,'#EDF4FF','#3C75B4',r=14)
p.text(455,194,'DAAAM复用主干：分割与跟踪 → 并行几何／语义 → 场景图与层次处理',22,True,w=1395)
a=p.card(40,185,350,555,'① 本地输入适配','teal')
p.camera(20,70,a,scale=.65);p.matrix(185,70,a)
p.image('rgb.png',20,200,150,85,a);p.image('depth.png',180,200,150,85,a)
text(p,a,305,['三期RealSense RGB-D','保存本体轨迹＋时间戳＋内参','估计相机—本体外参与时间偏移','雷达辅助地面校正／跨期配准','输出：RGB、D、K、t、T_world_cam'],17)
p.text(62,687,'外参和几何仍需独立精度验收',16,color='#986A20',w=320)
p.text(62,652,'首尾／高度处理：展开见第3页',16,color='#368F86',w=320)
b=p.card(465,260,355,395,'② 分割与跟踪','blue')
p.camera(35,75,b,scale=.75)
text(p,b,205,['FastSAM分割 → BoT-SORT跟踪','跨帧片段ID、掩码、关键帧','沿用DAAAM的前端选帧方法','本地修复请求匹配与OOM拆批'],17)
c=p.card(900,260,385,185,'③a 几何支路（当前静态路径）','blue')
p.cube(15,55,c);p.lines(160,58,['深度＋修正相机位姿','Khronos／Hydra融合','网格、对象、地点','动态轨迹链尚未接通'],16,c,w=220,step=26)
d=p.card(900,495,385,185,'③b 异步语义支路','blue')
p.chip(15,57,'DAM',d);p.lines(160,65,['优化选帧／批量描述','DAM-3B → 按ID回填','图像特征＋句向量'],17,d,w=220,step=29)
e=p.card(1365,260,465,420,'④ 每期层次场景图','blue')
p.graph(48,65,e,scale=1)
text(p,e,265,['对象／地点 → 自动区域 → 建筑容器','保存描述、位置和观测区间','三期图均已生成；区域名是候选','三期独立ID；跨期关联仍为候选'],17)
f=p.card(1915,185,445,555,'⑤ 本地多期检索与问答','teal')
p.timeline(20,75,f);p.magnifier(35,190,f);p.chip(230,190,'Qwen',f)
text(p,f,325,['5552条观测片段＋日期索引','图像／文本CLIP＋Sentence-T5','Qwen3-4B调用只读查询工具','输出：答案、坐标、时间、原帧证据','部分特征回退；不是5552件实物'],17)
arrow(p,[(390,440),(465,440)],source=a,target=b)
arrow(p,[(820,440),(860,440),(860,355),(900,355)],source=b,target=c)
arrow(p,[(820,440),(860,440),(860,590),(900,590)],source=b,target=d)
arrow(p,[(1285,355),(1325,355),(1325,450),(1365,450)],source=c,target=e)
arrow(p,[(1285,590),(1325,590),(1325,450),(1365,450)],source=d,target=e)
arrow(p,[(1830,450),(1915,450)],source=e,target=f)
p.rect(40,790,2320,40,'#EAF7F5','#368F86');p.text(58,793,'巡检离线分支：不是必须同时并行；共享输入／位姿／候选索引，DAM与CLIP复用权重；对象ID和事件历史尚未统一',19,True,w=2260)
g=p.card(40,890,350,465,'⑥ 器材专项视觉','teal')
p.camera(30,65,g,scale=.7)
text(p,g,205,['Grounding DINO检测','NMS去重＋RGB-D关联跟踪','DAM／CLIP同权重，独立复核','输入：真实RGB-D与相机位姿','输出：带来源的候选器材观测'],17)
h=p.card(465,890,385,465,'⑦ 检查点对齐与计数','teal')
p.magnifier(35,70,h)
text(p,h,205,['共同背景匹配＋三维RANSAC','检查视野、遮挡与范围一致性','同帧计数＋多视图重复支持','禁止累计轨迹片段当实物数量','输出：计数候选与可见性证据'],17)
i=p.card(925,890,465,465,'⑧ 独立巡检事件记忆','teal')
p.clock(20,75,i)
p.line([(135,105),(425,105)],i,arrow=True,color='#8064AD',width=3)
for x,label,color in [(150,'8月27日','#66A5DB'),(260,'9月11日','#E8B24D'),(370,'9月14日','#64AD8F')]:
    p.ellipse(x-7,98,14,14,color,'#FFFFFF',i)
    p.text(x-28,125,label,15,parent=i,w=95)
text(p,i,205,['SQLite：地点／批次／观测／状态','来源帧、位置、计数与规则版本','分别保存拍摄、可用和判定时间','真实自动结果17事件，独立保存','与合成测试分支严格区分'],17)
j=p.card(1465,890,415,465,'⑨ 受观测条件约束的比较','teal')
p.magnifier(30,70,j)
text(p,j,205,['同检查点＋可见性充分才比较','人工配置常态／历史观测基线','证据不足 → 不确定或待核对','规则支持：正常、减少候选、恢复','真实缺失准确率尚未验收'],17)
k=p.card(1955,890,405,465,'⑩ 输出与演示','amber')
p.graph(35,70,k,scale=.8)
text(p,k,260,['真实：停车场多帧计数2','真实跨期比较：不确定','合成：3→2告警逻辑已验证','通知／机器人回访：仅本地模拟'],17)
arrow(p,[(215,740),(215,890)],'已共享RGB-D、K、时间和修正位姿',250,840,source=a,target=g)
arrow(p,[(2135,740),(2135,765),(1895,765),(1895,875),(300,875),(300,890)],'已共享：地图索引辅助选择扫描帧，不提供计数答案',850,835,source=f,target=g)
for x1,x2,src,dst in [(390,465,g,h),(850,925,h,i),(1390,1465,i,j),(1880,1955,j,k)]:arrow(p,[(x1,1120),(x2,1120)],source=src,target=dst)
p.rect(40,1420,2320,145,'#FFF4DD','#B88429')
p.text(60,1433,'当前边界：工程扩展已运行，论文级改进效果尚未证明',23,True,w=2250)
p.lines(60,1480,['尚未完成：真实异常标注评测、统一跨期物理身份、动态物体轨迹、自动常态学习及真实机器人回访。','NaVQA第0段深度已完成，建图／问答未启动；共享架构与历史几何修正详见第3页。'],19,w=2250,step=34)
p.text(40,1600,'来源：DAAAM方法主干及第三方模型保留归属；新增颜色表示本地应用实现，不代表提出了新的基础模型或已证明研究创新。',18,w=2320)
manifests=[p.finish()]

p=Diagram('汇报02-巡检记忆与异常判定','02｜巡检记忆、计数与异常证据链',2400,1530)
heading(p,'巡检记忆与异常判定｜每个结论都能追溯到画面和时间','重点：未看到 ≠ 已消失；背景配准成功 ≠ 器材检查范围一致；模型候选 ≠ 已确认真值')
cards=[]
for x,w,title in [(40,330,'① 原始输入'),(430,330,'② 器材检测'),(820,330,'③ 跟踪与复核'),(1210,330,'④ 背景／范围对齐'),(1600,330,'⑤ 观测组计数'),(1990,370,'⑥ 带证据的输出')]:cards.append(p.card(x,220,w,430,title,'teal'))
a,b,c,d,e,f=cards
p.camera(30,60,a,scale=.7);text(p,a,200,['三期RGB-D、K、相机位姿','主分析3077张真实图像','各期日期、帧号、时间','只读原始数据'],16)
p.chip(25,65,'DINO',b);text(p,b,200,['灭火器／消防栓候选','分数阈值＋同帧NMS','保留原始框与分数','不把框总数当实物数量'],16)
p.clock(30,65,c);text(p,c,200,['深度投影＋跨帧关联','DAM描述＋CLIP裁剪复核','分开相邻器材／抑制重复','跟踪片段不等于跨期实体'],16)
p.magnifier(25,60,d);text(p,d,200,['SIFT或SuperPoint/LightGlue','RGB-D刚体RANSAC','排除器材区，用背景配准','另查器材位置与检查边界'],16)
p.cube(25,65,e);text(p,e,200,['同帧共同出现的复核框','多个时刻重复计数支持','检查深度、截断、遮挡','冲突／不完整视野则保留疑问'],16)
p.graph(25,65,f,scale=.75);text(p,f,240,['7组真实观测、6个检查点候选','停车场一组满足重复计数条件：2','入口范围不一致：uncertain'],16)
for n,(a1,b1) in enumerate([(370,430),(760,820),(1150,1210),(1540,1600),(1930,1990)]):arrow(p,[(a1,435),(b1,435)],source=cards[n],target=cards[n+1])
store=p.card(40,850,680,415,'⑦ SQLite情景记忆与状态账本','teal')
p.clock(25,65,store);p.timeline(145,75,store)
text(p,store,195,['检查点／类别／巡检批次 → 观测、计数、来源图像','规则与计数修订只追加新版本，不改写过去真值','拍摄时间、结果可用时间、判定时间分别记录','真实自动17事件；合成测试另库／分支'],18)
gate=p.card(800,850,730,415,'⑧ 历史比较：先核验条件，再作结论','teal')
p.magnifier(25,65,gate)
p.lines(160,75,['依据：人工常态规则，或最早真实观测组','同检查点、同检查范围、视野完整','计数重复支持，规则和证据当时已可用'],18,gate,w=540,step=32)
text(p,gate,230,['条件充分：正常／数量变化候选／恢复','缺深度、遮挡、未巡到、计数冲突：不确定／待核对','截至时刻回放仅显示当时已可用的证据与结论'],18)
out=p.card(1610,850,750,415,'⑨ 告警、证据核对与模拟任务','amber')
p.graph(25,65,out,scale=.7)
p.lines(290,90,['页面：时间、数量、来源帧与比较原因','人工核对入口：新规则／新确认版本','本地通知去重，保留历史告警','机器人回访与回执：仅模拟'],18,out,w=425,step=32)
text(p,out,260,['真实跨期结果：范围不一致，不发布器材缺失结论','合成3→2：可验证数量减少、恢复及告警去重','尚未连接物业通知或实机导航'],18)
arrow(p,[(2170,650),(2170,745),(380,745),(380,850)],'写入独立巡检记忆，保留模型候选状态',700,757,source=f,target=store)
arrow(p,[(720,1060),(800,1060)],source=store,target=gate)
arrow(p,[(1530,1060),(1610,1060)],source=gate,target=out)
arrow(p,[(1960,1265),(1960,1345),(390,1345),(390,1265)],'人工确认后追加版本；不伪造历史实时告警',750,1355,dashed=True,color='#368F86',source=out,target=store)
p.text(40,1440,'时间约束适用于巡检事件账本及回放；旧地图通用问答未自动继承所有账本规则。真实检测/计数准确率尚需独立人工标注评测。',18,w=2320)
manifests.append(p.finish())

p=Diagram('汇报03-共享模块与几何修正','03｜共用模块、独立部分与首尾／高度处理',2400,1570)
heading(p,'共享模块与几何修正｜当前事实与后续整合分开讲','上排解释两条任务的共享边界；下排展开原总览①输入位姿准备，区分旧VO回环实验与当前三期输入')
a=p.card(40,210,680,410,'A 已共享：输入数据与修正位姿','teal')
p.camera(25,65,a,scale=.65);p.matrix(185,65,a)
p.lines(22,215,['同一套datasets/<日期>：RGB、深度、内参、时间','同一份已做外参／地面校正／跨期配准的相机位姿','建图和器材深度定位均读取这些产物','巡检没有再独立运行一套视觉里程计'],18,a,w=630,step=34)
b=p.card(800,210,730,410,'B 已复用：模型代码／权重与地图索引','teal')
p.chip(25,65,'DAM',b)
p.lines(185,75,['DAM-3B、CLIP使用同源代码与相同权重','当前是不同任务加载／调用，非同一次推理','器材复核的框、提示与建图掩码不完全相同'],18,b,w=520,step=34)
p.lines(22,235,['建图描述和附近帧索引 → 选择器材加密扫描窗口','索引只提供候选位置，不提供数量答案','Grounding DINO补专项检出；不是复刻整套DAAAM'],18,b,w=680,step=34)
c=p.card(1610,210,750,410,'C 仍分离：对象身份与事件历史','amber')
p.graph(25,65,c,scale=.75)
p.lines(320,80,['DAAAM对象ID与器材轨迹ID未统一','自动检查点不是已确认的图中区域','SQLite事件未全部回写原生对象历史'],18,c,w=405,step=34)
p.lines(22,255,['可整合：对象／检查点ID映射＋统一时间查询接口','可复用有效视图／特征，但需核验掩码与版本一致','以上为待实现连接，本图未画成已经上线'],18,c,w=700,step=34)
p.rect(40,680,2320,45,'#EAF7F5','#368F86')
p.text(60,687,'首尾未闭合与高度差：主要在输入位姿准备处理（总览①），③a按修正位姿融合；不是最后把地图压平',21,True,w=2260)
geo=[]
for x,title in [(40,'D 选择保存的本体轨迹'),(640,'E 外参与时间对应'),(1240,'F 雷达局部地面校正'),(1840,'G 跨期配准与相机位姿')]:geo.append(p.card(x,785,520,310,title,'teal'))
d,e,f,g=geo
p.lines(22,75,['当前三期：保存的FastLIO本体位姿','筛查发散数据；按时间插值有效段','当前主图不再使用早期纯视觉VO','不向无位姿支持的首尾帧外推'],18,d,w=480,step=36)
p.lines(22,75,['估计相机—本体固定外参','原三期使用约＋0.10秒时间偏移','把本体位姿转为相机位姿','外参与时差并非工厂标定真值'],18,e,w=480,step=36)
p.lines(22,75,['拟合实际雷达地面，校正高度／倾斜漂移','保留物体高度及相机相对地面运动','使用近似平地先验；不适用于强行压平坡道','不把所有点或相机的Z直接设为0'],18,f,w=480,step=36)
p.lines(22,75,['静态背景刚性yaw＋XY配准','不缩放；保留各期对象独立身份','输出修正T_world_cam → 建图／器材定位','本地新增回环约束记录为0，非闭环验收'],18,g,w=480,step=36)
for n,(x1,x2) in enumerate([(560,640),(1160,1240),(1760,1840)]):arrow(p,[(x1,940),(x2,940)],source=geo[n],target=geo[n+1])
p.text(40,1135,'变换关系：T_参考_相机(t) = T_跨期 × C_地面(t) × T_世界_本体(t＋时间偏移) × T_本体_相机',21,True,w=2320)
h=p.card(40,1220,1130,230,'历史分支：早期VO回环优化','amber')
p.lines(22,70,['直接优化输入26.67米 → 1.70米；37.03米是更早基线','这是trajectory-fix历史实验，非当前三期主输入；仍未证明完全闭合','改进版改用本体轨迹；首尾位置是否同一点仍需独立核验'],19,h,w=1080,step=36)
i=p.card(1230,1220,1130,230,'高度效果：改善明显，仍有残差','amber')
p.lines(22,70,['8月27日网格地面P5～P95高度范围：约16.53米 → 0.305米','三期新网格地面范围约0.305／0.160／0.290米，不是绝对精度','相机Z跨度与网格高度误差不同，不能用轨迹平坦代替地图验收'],19,i,w=1080,step=36)
p.text(40,1500,'本图描述已运行的数据依赖；任务分支不表示必须并行。实体／检查点统一、共享推理服务和动态链路仍需另行接通验证。',18,w=2320)
manifests.append(p.finish())

if hasattr(ET,'indent'):ET.indent(doc,space='  ')
ET.ElementTree(doc).write(ROOT/'老师汇报-DAAAM基础扩展流程.drawio',encoding='utf-8',xml_declaration=True)
for diagram,page in zip(doc.findall('diagram'),manifests):
    single=ET.Element('mxfile',host='app.diagrams.net',version='24.7.17');single.append(ET.fromstring(ET.tostring(diagram)))
    key=page['page']
    ET.ElementTree(single).write(ROOT/(key+'.drawio'),encoding='utf-8',xml_declaration=True)
(ROOT/'teacher-diagram-manifest.json').write_text(__import__('json').dumps(dict(pages=manifests,source_attribution='DAAAM reused core and local engineering extensions; no proven novel algorithm claimed'),ensure_ascii=False,indent=2))
print('Created 3 editable pages, 3 individual drawio files and 3 SVG previews')
