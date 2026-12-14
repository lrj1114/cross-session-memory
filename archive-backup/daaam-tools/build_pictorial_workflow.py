"""Research-style editable architecture: real data thumbnails + native vector diagrams.
Replaces only page 1 and adds pages 7/8. No mapping/model results are changed.
"""
from pathlib import Path
import xml.etree.ElementTree as E
import json,html,base64,shutil,math
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/technical-guide');A=R/'diagram-assets';path=R/'DAAAM当前技术流程.drawio';tree=E.parse(path);doc=tree.getroot();backup=R/'backups/DAAAM当前技术流程-before-pictorial-20261102.drawio'
if not backup.exists():shutil.copy2(path,backup)
PALETTE={'blue':('#EDF4FF','#3C75B4'),'purple':('#F3EEFF','#8B65B2'),'green':('#EEF8EF','#4D9360'),'teal':('#EAF7F5','#368F86'),'amber':('#FFF4DD','#B88429'),'gray':('#F5F7FA','#8998AC')}
class Diagram:
 def __init__(self,key,title,W=2550,H=1500):
  self.key,self.title,self.W,self.H=key,title,W,H;self.n=0;self.groups={'1':(0,0)};self.module_count=0;self.edge_count=0
  old=next((x for x in doc.findall('diagram') if x.get('id')==key),None)
  if old is not None:self.d=old;self.d.clear()
  else:self.d=E.SubElement(doc,'diagram')
  self.d.set('id',key);self.d.set('name',title);m=E.SubElement(self.d,'mxGraphModel',dx=str(W),dy=str(H),grid='1',gridSize='10',guides='1',tooltips='1',connect='1',arrows='1',fold='1',page='1',pageScale='1',pageWidth=str(W),pageHeight=str(H),math='0',shadow='0');self.root=E.SubElement(m,'root');E.SubElement(self.root,'mxCell',id='0');E.SubElement(self.root,'mxCell',id='1',parent='0')
  self.svg=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<defs><marker id="arr" markerWidth="9" markerHeight="9" refX="8" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 Z" fill="#3B5269"/></marker></defs>',f'<rect width="{W}" height="{H}" fill="white"/>']
 def id(self):self.n+=1;return self.key+'_'+str(self.n)
 def cell(self,x,y,w,h,value,style,parent='1'):
  id=self.id();c=E.SubElement(self.root,'mxCell',id=id,value=value,style=style,vertex='1',parent=parent);E.SubElement(c,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),**{'as':'geometry'});return id
 def group(self,x,y,w,h,parent='1'):
  id=self.cell(x,y,w,h,'','group;container=1;collapsible=0;recursiveResize=0;',parent);px,py=self.groups[parent];self.groups[id]=(px+x,py+y);return id
 def rect(self,x,y,w,h,fill='#FFFFFF',stroke='#64788D',r=8,parent='1',sw=1.5,opacity=1):
  self.cell(x,y,w,h,'',f'rounded={1 if r else 0};arcSize=6;html=0;fillColor={fill};strokeColor={stroke};strokeWidth={sw};opacity={opacity*100};',parent);ox,oy=self.groups[parent];self.svg.append(f'<rect x="{x+ox}" y="{y+oy}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"/>')
 def ellipse(self,x,y,w,h,fill='#FFFFFF',stroke='#64788D',parent='1',sw=1.5):
  self.cell(x,y,w,h,'',f'ellipse;html=0;fillColor={fill};strokeColor={stroke};strokeWidth={sw};',parent);ox,oy=self.groups[parent];self.svg.append(f'<ellipse cx="{x+ox+w/2}" cy="{y+oy+h/2}" rx="{w/2}" ry="{h/2}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
 def text(self,x,y,s,size=18,bold=False,color='#253A50',parent='1',w=600,h=28):
  self.cell(x,y,w,h,s,f'text;html=0;align=left;verticalAlign=middle;whiteSpace=wrap;fontSize={size};fontStyle={1 if bold else 0};fontColor={color};fontFamily=Noto Sans CJK SC;strokeColor=none;fillColor=none;',parent);ox,oy=self.groups[parent];self.svg.append(f'<text x="{ox+x}" y="{oy+y+size+3}" font-family="Noto Sans CJK SC,sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{html.escape(s)}</text>')
 def lines(self,x,y,lines,size=18,parent='1',color='#344B61',step=29,w=400):
  for i,s in enumerate(lines):self.text(x,y+i*step,s,size,parent=parent,color=color,w=w)
 def line(self,points,parent='1',arrow=False,color='#3B5269',width=2,dashed=False,source=None,target=None,anchors=''):
  self.edge_count+=1;id=self.id();style=f'edgeStyle=none;html=0;rounded=0;strokeColor={color};strokeWidth={width};endArrow={"block" if arrow else "none"};endFill=1;'+('dashed=1;' if dashed else '');c=E.SubElement(self.root,'mxCell',id=id,style=style,edge='1',parent=parent);
  if source:c.set('source',source)
  if target:c.set('target',target)
  if anchors:c.set('style',c.get('style')+anchors)
  g=E.SubElement(c,'mxGeometry',relative='1',**{'as':'geometry'});E.SubElement(g,'mxPoint',x=str(points[0][0]),y=str(points[0][1]),**{'as':'sourcePoint'});E.SubElement(g,'mxPoint',x=str(points[-1][0]),y=str(points[-1][1]),**{'as':'targetPoint'});arr=E.SubElement(g,'Array',**{'as':'points'})
  for x,y in points[1:-1]:E.SubElement(arr,'mxPoint',x=str(x),y=str(y))
  ox,oy=self.groups[parent];self.svg.append('<polyline points="'+' '.join(f'{ox+x},{oy+y}' for x,y in points)+'" fill="none" stroke="'+color+'" stroke-width="'+str(width)+'"'+(' stroke-dasharray="7,5"' if dashed else '')+(' marker-end="url(#arr)"' if arrow else '')+'/>')
 def image(self,name,x,y,w,h,parent='1'):
  raw=base64.b64encode((A/name).read_bytes()).decode();self.cell(x,y,w,h,'',f'shape=image;imageAspect=0;aspect=fixed;image=data:image/png,{raw};',parent);ox,oy=self.groups[parent];self.svg.append(f'<image x="{ox+x}" y="{oy+y}" width="{w}" height="{h}" preserveAspectRatio="none" xlink:href="data:image/png;base64,{raw}"/>')
 def card(self,x,y,w,h,title,kind='gray'):
  self.module_count+=1;g=self.group(x,y,w,h);fill,stroke=PALETTE[kind];self.rect(0,0,w,h,fill,stroke,parent=g);self.text(18,18,title,22,True,parent=g,w=w-32);return g
 def camera(self,x,y,parent='1',scale=1):
  g=self.group(x,y,145*scale,105*scale,parent);s=scale;self.rect(5*s,22*s,124*s,70*s,'#DCEBFA','#3C75B4',parent=g);self.rect(22*s,7*s,49*s,20*s,'#DCEBFA','#3C75B4',parent=g);self.ellipse(50*s,32*s,50*s,50*s,'#FFFFFF','#3C75B4',g);self.ellipse(62*s,44*s,26*s,26*s,'#8CBDE7','#3C75B4',g);self.rect(15*s,35*s,15*s,10*s,'#3C75B4','#3C75B4',parent=g);return g
 def robot(self,x,y,parent='1'):
  g=self.group(x,y,160,120,parent);self.rect(25,38,105,48,'#DAE7ED','#567788',parent=g);self.ellipse(24,77,25,25,'#567788','#567788',g);self.ellipse(105,77,25,25,'#567788','#567788',g);self.rect(61,10,43,30,'#DCEBFA','#3C75B4',parent=g);self.line([(83,10),(83,0)],g);self.ellipse(78,-7,10,10,'#ECBA57','#B88429',g);self.line([(78,17),(130,0)],g,color='#B88429',dashed=True);self.line([(90,22),(150,15)],g,color='#B88429',dashed=True);return g
 def chip(self,x,y,label,parent='1',color='#8464B2'):
  g=self.group(x,y,145,110,parent);self.rect(20,16,100,78,'#F4EEFF',color,parent=g)
  for i in range(5):self.line([(9,25+i*13),(20,25+i*13)],g,color=color);self.line([(120,25+i*13),(132,25+i*13)],g,color=color)
  self.text(30,43,label,20,True,parent=g,w=90);return g
 def graph(self,x,y,parent='1',scale=1,temporal=False):
  g=self.group(x,y,340*scale,200*scale,parent);s=scale;pts=[(170,15),(80,75),(260,75),(25,150),(95,150),(175,150),(250,150),(315,150)];links=[(0,1),(0,2),(1,3),(1,4),(1,5),(2,6),(2,7)]
  for a,b in links:self.line([(pts[a][0]*s,pts[a][1]*s),(pts[b][0]*s,pts[b][1]*s)],g,color='#6B8396')
  for i,(xx,yy) in enumerate(pts):self.ellipse((xx-10)*s,(yy-10)*s,20*s,20*s,['#D9B9EE','#8FC5E8','#8FC5E8','#F6CB76','#A7D4AC','#E6A7BC','#A7D4AC','#F6CB76'][i],'#59768C',g)
  if temporal:self.line([(10,190*s),(325*s,190*s)],g,arrow=True,color='#7E68AF')
  return g
 def clock(self,x,y,parent='1'):
  g=self.group(x,y,90,90,parent);self.ellipse(5,5,70,70,'white','#8064AD',g,2);self.line([(40,17),(40,40),(60,48)],g,color='#8064AD',width=3);return g
 def matrix(self,x,y,parent='1'):
  g=self.group(x,y,145,120,parent);self.line([(15,10),(5,10),(5,105),(15,105)],g,color='#8464B2',width=3);self.line([(125,10),(135,10),(135,105),(125,105)],g,color='#8464B2',width=3)
  for i,row in enumerate(['R  R  R  x','R  R  R  y','R  R  R  z','0  0  0  1']):self.text(22,13+i*23,row,16,parent=g,w=115)
  return g
 def magnifier(self,x,y,parent='1'):
  g=self.group(x,y,125,110,parent);self.ellipse(5,5,65,65,'#E2F3EE','#368F86',g,3);self.line([(61,61),(105,103)],g,color='#368F86',width=7);return g
 def cube(self,x,y,parent='1'):
  g=self.group(x,y,140,125,parent);self.line([(10,40),(70,10),(130,40),(70,70),(10,40),(10,100),(70,125),(130,100),(130,40)],g,color='#48905D',width=2);self.line([(70,70),(70,125)],g,color='#48905D',width=2);self.line([(10,100),(70,70),(130,100)],g,color='#48905D',dashed=True);return g
 def timeline(self,x,y,parent='1',labels=None):
  g=self.group(x,y,390,100,parent);self.line([(12,25),(373,25)],g,arrow=True,color='#8064AD',width=3)
  for i,label in enumerate(labels or ['8月27日','9月11日','9月14日']):
   px=35+i*140;self.ellipse(px-8,17,16,16,['#66A5DB','#E8B24D','#64AD8F'][i],'#FFFFFF',g);self.text(px-27,43,label,16,parent=g,w=120)
  return g
 def finish(self):
  self.svg.append('</svg>');(R/(self.key+'.svg')).write_text('\n'.join(self.svg));return dict(page=self.key,title=self.title,width=self.W,height=self.H,modules=self.module_count,native_cells=self.n,editable_native_vectors=True,real_images_embedded=True)

# Page 1: paper-like architecture with real inputs/intermediate representations.
p=Diagram('01-overview','01｜图解总览：真实输入、并行建图、时空记忆与查询')
p.text(40,20,'当前系统的图解总览｜从传感器记录，到带时间的三维语义记忆',32,True,w=2450)
p.text(40,76,'①原始记录 → ②准备图像/位姿 → ③逐帧输入 → ④DAAAM → ⑤区域语义 → ⑥合并索引 → ⑦在线查询',22,w=2450)
p.rect(35,125,1980,40,'#EAF0F9','#EAF0F9');p.text(55,128,'离线建立地图与记忆：先做①～⑥；图示与文件一一对应',21,True,w=1940)
p.rect(2035,125,480,40,'#E2F3ED','#E2F3ED');p.text(2050,128,'在线使用：⑦读取已保存结果',21,True,w=450)
G=[]
for x,title,k in [(50,'① 原始传感器记录','blue'),(550,'②③ 离线准备与逐帧输入','purple'),(1050,'④ 每期DAAAM建图','green'),(1550,'⑤⑥ 语义层次与多期记忆','teal'),(2050,'⑦ 查询、地图与证据回看','teal')]:G.append(p.card(x,190,450,1090,title,k))
a,b,c,d,e=G
p.camera(35,90,a);p.robot(245,90,a);p.text(37,215,'RealSense RGB-D',18,True,parent=a,w=220);p.text(245,215,'本体轨迹 + 雷达',18,True,parent=a,w=200)
p.image('rgb.png',20,280,200,113,a);p.image('depth.png',235,280,195,113,a);p.text(24,405,'真实RGB，第5324帧',16,parent=a,w=210);p.text(240,405,'真实深度（米）',16,parent=a,w=200)
p.lines(24,465,['时间戳 / 内参K / 深度比例','bag保留原始数据，不改写','相机约30组/秒，建图每3组取1组'],18,a,w=410)
p.matrix(42,610,a);p.text(210,630,'trajectory.csv',21,True,parent=a,w=220);p.lines(210,675,['x / y / z','qx / qy / qz / qw','本体世界位姿，不是相机位姿'],16,a,w=220)
p.timeline(30,810,a);p.lines(24,945,['三次录制：共18141组建图输入','先筛26次记录，只完整处理三次'],18,a,w=410)
p.camera(25,95,b,scale=.65);p.text(145,105,'图像路',21,True,parent=b,w=250);p.lines(145,145,['SDK对齐、去畸变、缩放K','约10Hz、640×360、深度转米'],16,b,w=280)
p.line([(225,230),(225,265)],b,True)
p.matrix(28,285,b);p.text(185,288,'位姿路',21,True,parent=b,w=240);p.lines(185,330,['运动估计外参及+0.10秒','雷达实际地面漂移校正','跨期刚性配准到8月27日'],16,b,w=245)
p.line([(225,425),(225,460)],b,True)
p.cube(35,480,b);p.text(200,490,'按时间配对',21,True,parent=b,w=230);p.lines(200,535,['插值本体和地面变换','不外推；剔除边界帧'],17,b,w=230)
p.rect(22,665,405,220,'#FFFFFF','#A48BC3',parent=b);p.text(42,684,'每个输入组',22,True,parent=b,w=360);p.lines(42,733,['RGB + Depth + K + t','T_ref_cam：逐帧4×4相机位姿','datasets/<录制日期>/'],20,b,w=360)
p.lines(24,945,['平地假设、估计外参与配准非真值','这是新增适配，不是DAAAM自带SLAM'],17,b,w=410)
p.image('rgb.png',25,95,195,110,c);p.rect(68,112,43,66,'#AF7AC5','#8058A1',parent=c,opacity=.45);p.rect(126,128,72,38,'#53B598','#318E70',parent=c,opacity=.45)
p.lines(240,100,['FastSAM分割','BoT-SORT跟踪','跨帧片段ID'],18,c,w=195);p.text(25,215,'彩色掩码为流程示意，非本次保存输出',14,parent=c,w=420,color='#9B6C23')
p.line([(225,265),(225,302),(112,302),(112,335)],c,True);p.line([(225,302),(335,302),(335,335)],c,True)
p.rect(18,335,198,415,'#FFFFFF','#79A484',parent=c);p.rect(235,335,198,415,'#FFFFFF','#A58ABF',parent=c)
p.text(35,350,'几何路（逐帧）',18,True,parent=c,w=180);p.cube(47,405,c);p.lines(35,555,['Khronos / Hydra','TSDF体素0.2米','网格、对象与地点'],16,c,w=180);p.image('map.png',29,650,178,90,c)
p.text(249,350,'语义路（异步）',18,True,parent=c,w=180);p.chip(255,408,'DAM',c);p.lines(250,555,['选帧 / 选掩码','DAM-3B批描述','按片段ID回填'],16,c,w=175);p.rect(250,660,165,67,'#F3E8F7','#B48CC3',parent=c);p.lines(260,670,['“glass door...”','真实描述节选'],14,c,w=150)
p.line([(117,750),(117,790),(225,790),(225,820)],c,True);p.line([(334,750),(334,790),(225,790)],c)
p.graph(82,835,c,scale=.8);p.lines(28,1004,['输出 maps/：mesh.ply + dsg.json','对象描述、观察时间、统计与缺口'],17,c,w=410)
p.graph(55,100,d,scale=1,temporal=True);p.text(28,315,'层次结构示意：节点/边不是实际逐一布局',14,parent=d,w=420,color='#667A90')
p.lines(25,365,['建筑容器 → 自动区域 → 地点/对象','CLIP描述文本特征 + 区域聚类','当前为替代特征；不是论文组合特征'],17,d,w=410)
p.image('map.png',27,490,395,220,d);p.text(28,715,'真实单期累计网格缩略图（静态）',16,parent=d,w=410)
p.timeline(28,785,d);p.lines(25,910,['合图重编号，保留各期独立身份','merged/：完整图与网格','temporal-index/：描述、位置、观测区间'],17,d,w=420)
p.rect(22,70,405,105,'#FFFFFF','#77AFA6',parent=e);p.lines(38,89,['用户：9月14日玻璃门在哪里？','问题与日期 → 英文实体关键词'],18,e,w=380)
p.magnifier(53,220,e);p.chip(253,220,'Qwen3',e);p.text(40,345,'CLIP检索',19,True,parent=e,w=190);p.text(246,345,'证据筛选/翻译',19,True,parent=e,w=200)
p.line([(225,400),(225,440)],e,True)
p.rect(23,448,404,230,'#FFFFFF','#77AFA6',parent=e);p.text(40,467,'直接读取的源记录示例',20,True,parent=e,w=370);p.lines(40,513,['20260914_111154:O(995)','位置约 [3.21, -5.30, 2.12] 米','观测始于11:21:11（北京时间）','实际源记录，不是图标生成的事实'],16,e,w=370)
p.rect(30,740,390,230,'#FFFFFF','#6E8F9E',parent=e);p.rect(30,740,390,27,'#DFEAF0','#6E8F9E',parent=e);p.image('map-top.png',40,780,230,150,e);p.lines(280,805,['日期筛选','候选标记','视频回看','时间切片'],15,e,w=135)
p.lines(25,1000,['HTML / 视频 / 完整PLY与JSON','查询只读现有结果，不重新建图'],17,e,w=410)
for i in range(4):p.line([(500+i*500,710),(550+i*500,710)],arrow=True,width=3.5,source=G[i],target=G[i+1],anchors='exitX=1;exitY=0.47706422;entryX=0;entryY=0.47706422;')
p.text(40,1310,'实测缩略图：9月14日RGB/深度与累计网格；矢量相机/机器人/掩码/层次结构是流程图示，不是额外算法证据。',20,w=2450)
p.text(40,1360,'当前4D＝三维语义位置 + 实际观测时间。没有已验证动态对象轨迹，跨期同一物体身份尚未协调。图形更丰富不等于能力已补齐。',20,True,w=2450)
p.text(40,1412,'所有框、文字、图标、连接均可编辑；实测缩略图为可移动/替换的嵌入图片。矢量图标可右键取消组合逐项修改。更新：2026-11-02。',18,w=2450)
info=[p.finish()]

# Detailed visual frontend: paper-style fast and slow branches with explicit actual-vs-concept labels.
p=Diagram('07-visual-core','07｜图解DAAAM内部：快速几何路与慢速批描述路',2550,1470)
p.text(40,20,'DAAAM内部图解｜同一批RGB-D观察，走几何和异步语义两条路线',32,True,w=2450)
p.text(40,78,'参考论文图2的表达方式；本页画的是当前实际配置，关闭项、示意掩码和真实数据均单独标注。',21,w=2450)
g1=p.card(40,180,430,1070,'输入与逐帧视觉前端','blue');g2=p.card(540,180,580,1070,'快速路｜Khronos / Hydra','green');g3=p.card(1190,180,580,1070,'慢速路｜选帧 + DAM批描述','purple');g4=p.card(1840,180,660,1070,'汇合｜场景图、区域、时间记忆','teal')
p.image('rgb.png',25,90,380,214,g1);p.image('depth.png',25,340,185,105,g1);p.matrix(240,338,g1);p.lines(24,475,['RGB + Depth（米）+ K','t + 每帧相机位姿T_ref_cam'],20,g1,w=390)
p.rect(25,600,380,180,'#FFFFFF','#76A3CC',parent=g1);p.text(45,620,'FastSAM → BoT-SORT',23,True,parent=g1,w=340)
for x,y,col in [(50,680,'#AB73BD'),(155,694,'#D6B94F'),(270,675,'#56AC93')]:p.rect(x,y,70,55,col,col,parent=g1,opacity=.65)
p.text(45,752,'掩码/轨迹的示意图，非真实输出',15,parent=g1,w=350,color='#9B6C23');p.lines(25,840,['掩码、片段ID、跨帧观察历史','时间采样写入corrections.yaml','每个输入进入几何，语义异步处理'],18,g1,w=385)
p.cube(60,110,g2);p.lines(240,120,['活动窗口14米','TSDF体素0.2米','截断距离0.6米'],20,g2,w=315)
p.image('map.png',35,330,510,285,g2);p.text(40,625,'实际累计网格；不是逐时刻动态网格',17,parent=g2,w=500)
p.graph(105,710,g2,scale=1.05);p.lines(35,935,['逐帧融合；图输出约5Hz','对象 / 可通行地点 / 网格 / 边','原生后端运行，但无已验证回环真值'],18,g2,w=520)
# Frame selection is an editable vector schematic; not a fabricated evidence image.
for j in range(3):
 p.rect(35+j*165,95+j*12,145,110,'#FFFFFF','#9475B1',parent=g3);p.rect(49+j*165,115+j*12,50,55,['#C69ADB','#86C4AE','#E2C15C'][j],'#8F73A9',parent=g3,opacity=.7);p.text(44+j*165,173+j*12,'候选帧 '+str(j+1),15,parent=g3,w=135)
p.text(35,250,'选帧示意：优先观察充分、面积/位置较优的片段',17,parent=g3,w=530)
p.lines(35,310,['min_frames_max_size；至少8次观察','query_interval=30；每批目标16掩码','slack=1；面积/位置评分各0.5'],18,g3,w=520)
p.line([(290,430),(290,470)],g3,True);p.chip(210,490,'DAM-3B',g3);p.lines(35,640,['2个语义工作线程，批量图像/掩码','最多128 token；返回现有片段ID','英文详细描述异步回填，不等每帧完成'],18,g3,w=520)
p.rect(35,790,510,130,'#FFFFFF','#A38BBD',parent=g3);p.lines(50,812,['“A tall, rectangular glass door ...”','原始描述节选，来自O(995)','时间/坐标由程序读，不由模型猜'],18,g3,w=480)
p.lines(35,956,['关闭：逐帧/选帧视觉CLIP与句向量','后处理另算CLIP描述文本特征（替代）'],17,g3,w=520,color='#9A6A20')
p.graph(145,80,g4,scale=1.1,temporal=True);p.text(30,330,'层次示意：对象/地点 → 区域 → 建筑容器',18,parent=g4,w=600)
p.lines(35,405,['1. 按片段ID匹配并回填描述','2. 保存first/last区间与真实跟踪时间','3. 后处理区域聚类、摘要、合并图','4. 缺失保留为空，不伪造已完成'],21,g4,w=590,step=39)
p.timeline(120,640,g4);p.rect(35,810,590,170,'#FFF4DD','#B88429',parent=g4);p.lines(55,835,['三期常规对象无描述：58 / 65 / 226','未匹配请求：70 / 101 / 325（不同总体）','动态图trajectory字段非空节点：0 / 0 / 0'],20,g4,w=550,step=37)
p.line([(470,530),(510,530),(510,420),(540,420)],arrow=True,width=3,color='#498963',source=g1,target=g2,anchors='exitX=1;exitY=0.3271028;entryX=0;entryY=0.224299;');p.line([(470,530),(500,530),(500,140),(1150,140),(1150,420),(1190,420)],arrow=True,width=3,color='#8A64AC',source=g1,target=g3,anchors='exitX=1;exitY=0.3271028;entryX=0;entryY=0.224299;');p.text(580,110,'共享观察 → 异步语义工作线程',18,color='#8A64AC',w=650)
p.line([(1120,500),(1150,500),(1150,1290),(1810,1290),(1810,460),(1840,460)],arrow=True,width=3,source=g2,target=g4,anchors='exitX=1;exitY=0.2990654;entryX=0;entryY=0.2616822;');p.line([(1770,750),(1840,750)],arrow=True,width=3,source=g3,target=g4,anchors='exitX=1;exitY=0.5327103;entryX=0;entryY=0.5327103;')
p.text(40,1340,'上图采用分支流程：共享前端观察 → 几何快速路 / DAM慢速路 → 按ID回填。侧路不表示执行先后；粗箭头是数据依赖。',20,w=2450)
p.text(40,1400,'真实缩略图、示意掩码与层次结构不可混为验收证据。节点有文字不保证语义正确；轨迹矩阵合法不保证测量精度。',19,w=2450)
info.append(p.finish())

# Gap page explicitly distinguishes time-indexed memory from demonstrated dynamic consistency.
p=Diagram('08-4d-gap','08｜当前4D与论文参照：已完成、替代与缺失',2550,1530)
p.text(40,20,'现在有哪些4D信息？与论文差在哪？',32,True,w=2450)
p.text(40,80,'不能给可靠“完成百分比”：尚未按相同数据、模型、硬件与评测协议测量。以下是可验证的模块差别。',21,w=2450)
rows=[('时空记忆','已有三维位置 + 观测时间','期次独立，真实采样可追溯','没有跨期物理身份验证；动态图字段0','论文强调片段协调后的几何/语义历史'),('检索表征','当前：CLIP描述文本向量','512维文本特征；不是局部图像特征','局部图像CLIP + 句向量组合未复现','论文组合视觉与描述特征辅助检索'),('区域与问答','已有区域聚类、摘要和基础where/when','8/9/7自动区域，本地Qwen3筛证据','完整工具代理、多步轨迹/区域推理未接通','论文工具代理访问对象、区域及代理轨迹'),('性能与验收','三期全段主循环约9.5～10.1FPS','每次3张4090，另有离线准备/后处理','同条件单卡实时与质量基准均未复现','论文实验数据、硬件和真值位姿条件不同')]
for j,(title,yes,yes2,gap,paper) in enumerate(rows):
 y=170+j*300;g=p.card(40,y,2470,265,title,'gray')
 if j==0:p.graph(30,75,g,scale=.65,temporal=True);p.clock(265,95,g)
 elif j==1:p.chip(60,98,'CLIP',g);p.rect(240,105,120,80,'#E0ECFB','#7197BE',parent=g);p.lines(250,115,['文本','向量'],20,g,w=100)
 elif j==2:p.graph(25,80,g,scale=.67);p.magnifier(265,100,g)
 else:p.chip(55,95,'GPU',g);p.clock(240,95,g)
 p.lines(420,86,[yes,yes2],22,g,w=870,step=42);p.rect(1370,68,1060,92,'#FFF4DD','#B88429',parent=g);p.text(1390,95,gap,22,True,parent=g,w=1010);p.text(1390,185,paper,19,parent=g,w=1010)
p.text(40,1405,'4D不要求每帧都重建完整网格。当前具有真实时间维度；动态轨迹为空只限制动态能力，不否定已有观测时间记忆。',21,True,w=2450)
p.text(40,1460,'图形排版可以接近论文，算法能力不能靠加图标补齐。原生单期后端已经调用；跨期合并仍保留独立身份，未验证全局身份协调。',19,w=2450)
info.append(p.finish())
if hasattr(E,'indent'):E.indent(tree)
tree.write(path,encoding='utf-8',xml_declaration=True)
# Structural validation includes native grouping parents and image data URI embedding.
for d in doc.findall('diagram'):
 cells=d.findall('./mxGraphModel/root/mxCell');ids={c.get('id') for c in cells};assert len(ids)==len(cells)
 for c in cells:
  if c.get('parent'):assert c.get('parent') in ids
manifest=json.loads((R/'diagram-manifest.json').read_text());entries={p['page']:p for p in manifest['pages']}
for p in info:entries[p['page']]=p
manifest.update(pages=[entries[d.get('id')] for d in doc.findall('diagram')],revised='2026-11-02',diagram_style='native pictograms, data thumbnails, parallel lanes, explicit gap annotations',embedded_images_note='Real RGB/depth/mesh thumbnails are replaceable images; icons/text/arrows remain native editable vectors');(R/'diagram-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
links=''.join('<section><h2>'+html.escape(e['title'])+'</h2><p><a href="'+e['page']+'.svg">打开SVG</a> · <a href="'+e['page']+'.png">打开PNG</a></p><img src="'+e['page']+'.svg"></section>' for e in manifest['pages'])
(R/'流程图预览.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>DAAAM图解流程</title><style>body{font:16px system-ui;margin:24px;background:#f4f7fb}section{background:white;padding:20px;margin:24px 0}img{width:100%;height:auto}a{color:#165ca4}</style><h1>DAAAM图解流程（8页，可编辑矢量图标与真实数据缩略图）</h1><p><a href="DAAAM当前技术流程.drawio" download>下载draw.io文件</a> · <a href="技术流程与逐项验证指南.md">详细图解</a> · <a href="4D时间切片演示.html">实际观测时间切片</a> · <a href="4D与论文差异说明.md">4D与论文差异</a></p>'+links+'</html>')
print(json.dumps(dict(pages=len(doc.findall('diagram')),new_pictorial_pages=info),ensure_ascii=False,indent=2))

# Use the system GI/Rsvg renderer even when the generator runs in the DAAAM venv.
import subprocess
subprocess.run(['/usr/bin/python3',str(Path(__file__).with_name('update_implementation_diagrams.py'))],check=True)
subprocess.run(['/usr/bin/python3',str(Path(__file__).with_name('render_diagram_previews.py'))],check=True)

# Keep independently editable pages and the directory in sync after regeneration.
subprocess.run(['/usr/bin/python3',str(Path(__file__).with_name('export_drawio_pages.py'))],check=True)
