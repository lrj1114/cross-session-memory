"""Replace only page 1 with a left-to-right main spine and three separate detail panels.
Other draw.io pages are retained, including any manual edits to them.
"""
from pathlib import Path
import xml.etree.ElementTree as E
import json,html
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/technical-guide');path=R/'DAAAM当前技术流程.drawio';tree=E.parse(path);doc=tree.getroot();first=doc.findall('diagram')[0];first.clear();first.set('id','01-overview');first.set('name','01｜七步主线总览：先离线建图，再在线查询')
W,H=2220,1460;model=E.SubElement(first,'mxGraphModel',dx=str(W),dy=str(H),grid='1',gridSize='10',guides='1',tooltips='1',connect='1',arrows='1',fold='1',page='1',pageScale='1',pageWidth=str(W),pageHeight=str(H),math='0',shadow='0');root=E.SubElement(model,'root');E.SubElement(root,'mxCell',id='0');E.SubElement(root,'mxCell',id='1',parent='0');nodes={};edges=[]
colors={'data':('#EDF4FF','#4179B6'),'prep':('#F2EDFF','#8464B5'),'core':('#EAF7ED','#3B8554'),'post':('#E5F5F3','#31867E'),'file':('#F5F8FC','#8797AB')}
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto"><path d="M0,0 L9,5 L0,10 Z" fill="#344C64"/></marker></defs>',f'<rect width="{W}" height="{H}" fill="white"/>']
def text(x,y,s,size=16,bold=False,color='#23364B'):return f'<text x="{x}" y="{y}" font-family="Noto Sans CJK SC, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{html.escape(s)}</text>'
def cell(id,value,x,y,w,h,style):
 c=E.SubElement(root,'mxCell',id=id,value=value,style=style,vertex='1',parent='1');E.SubElement(c,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),**{'as':'geometry'});return c
def label(id,s,x,y,w,h,size=18,bold=False):
 cell(id,s,x,y,w,h,f'text;html=0;align=left;verticalAlign=middle;fontSize={size};fontStyle={1 if bold else 0};fontFamily=Noto Sans CJK SC;strokeColor=none;fillColor=none;');svg.append(text(x,y+h*.73,s,size,bold))
def panel(id,x,y,w,h,title,color):
 cell(id,'',x,y,w,h,f'rounded=1;arcSize=4;html=0;fillColor={color};strokeColor=#D7E0EA;strokeWidth=1;connectable=0;');svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{color}" stroke="#D7E0EA"/>');label(id+'_title',title,x+18,y+10,w-36,45,21,True)
def node(id,title,lines,x,y,w,h,kind='file'):
 fill,stroke=colors[kind];nodes[id]=dict(x=x,y=y,w=w,h=h,title=title,lines=lines)
 value='<b>'+html.escape(title)+'</b><br><br>'+'<br>'.join(html.escape(s) for s in lines)
 cell(id,value,x,y,w,h,f'rounded=1;arcSize=8;html=1;whiteSpace=wrap;align=left;verticalAlign=middle;spacingLeft=14;spacingRight=10;fontSize=15;fontFamily=Noto Sans CJK SC;fillColor={fill};strokeColor={stroke};strokeWidth=1.5;')
def edge(s,t,points,dashed=False,width=2,label_text=''):
 edges.append(dict(s=s,t=t,points=points,dashed=dashed,width=width,label=label_text))
label('title','系统总览｜先把三期记录变成地图记忆，再用问题查询这些已有结果',40,20,2140,48,29,True)
label('subtitle','阅读方法：先沿最上面①→⑦读完整主线；下面三个浅色区域只展开②、④、⑦，不是另外三条主流程。',40,78,2140,38,18)
panel('offline',30,133,1840,288,'离线处理｜先建立地图与时空记忆（①～⑥；三次录制各自建图后再合并）','#F1F5FB')
panel('online',1885,133,300,288,'在线使用｜读取已有结果','#ECF7F3')
stages=[('s1','① 三期原始记录',['相机：RGB、深度、内参、时间','本体轨迹CSV + 雷达点云','8月27日 / 9月11日 / 9月14日'],'data'),('s2','② 离线数据准备',['图像路：对齐、去畸变、抽帧','位姿路：外参、时间、高度校正','跨期配准到同一参考坐标系'],'prep'),('s3','③ 统一逐帧输入',['datasets/<日期>/','RGB + 深度 + K + 时间','每帧相机4×4位姿'],'file'),('s4','④ 每期分别跑DAAAM',['分割 → 跟踪 → 两路并行','几何融合 + DAM语义描述','输出各期 maps/'],'core'),('s5','⑤ 每期语义后处理',['描述文本CLIP特征','地点/区域聚类、区域摘要','输出各期 semantics/'],'post'),('s6','⑥ 多期合并与时间索引',['已对齐图的节点/边/网格合并','保留每期身份、来源与观测时间','merged/ + temporal-index/'],'post'),('s7','⑦ 查询、查看与回看',['中文问题 → 选期 → 检索证据','程序读取位置/时间；模型翻译','地图、候选、视频、JSON/PLY'],'post')]
for i,(id,title,lines,kind) in enumerate(stages):node(id,title,lines,40+i*310,205,270,175,kind)
for i in range(6):edge('s'+str(i+1),'s'+str(i+2),[(310+i*310,292),(350+i*310,292)],width=3.5)
label('main_note','关键区别：①～⑥完成后，查询不再重跑整段建图；当前常驻的是CLIP检索与Qwen3服务。',40,431,2140,32,18,True)
panel('prepare',30,505,690,820,'展开②｜两路准备，按同一时间戳汇合','#F8F5FF')
panel('mapping',765,505,690,820,'展开④｜共享观察，几何与语义并行后回填','#F2FAF4')
panel('query',1500,505,690,820,'展开⑦｜问题和已保存索引汇入检索服务','#F0FAF8')
node('p_image','相机图像路',['输入：RealSense bag','对齐深度和彩色、去畸变','约30Hz → 抽帧到约10Hz','输出：RGB、深度（米）、K、时间'],50,610,310,200,'prep')
node('p_pose','相机位姿路',['输入：本体轨迹、雷达、局部VO','估计外参/时间，雷达地面校正','静态结构跨期刚性配准','输出：每时刻相机世界位姿'],390,610,310,200,'prep')
node('p_join','两路配对后 → 统一数据集',['按真实时间同步图像与位姿','不外推，剔除无本体时间支持帧','每组：RGB、D、K、t、T_ref_cam','三期共18141组，进入主线③'],180,935,390,180,'file')
edge('p_image','p_join',[(205,810),(205,875),(290,875),(290,935)])
edge('p_pose','p_join',[(545,810),(545,875),(465,875),(465,935)])
label('prep_note','外参/地面/配准是本次增加的准备，不是DAAAM替代相机SLAM。',50,1180,650,60,16)
node('m_input','共享前端观察',['主线③提供RGB-D、K、相机位姿','FastSAM分割 → BoT-SORT跟踪'],950,585,320,140,'core')
node('m_geometry','几何分支',['掩码 + 深度 + 相机位姿','Khronos / Hydra：TSDF融合','三维对象、地点、网格与图'],785,815,310,175,'core')
node('m_semantic','语义分支（异步）',['跟踪片段 → 选帧/选掩码','DAM-3B批量描述（两工作线程）','按片段ID匹配并回填描述'],1125,815,310,175,'core')
node('m_output','汇合保存 → 每期地图 maps/',['网格mesh.ply + 原生dsg.json','对象描述、观察时间、跟踪记录','之后进入主线⑤做语义后处理'],950,1115,320,155,'file')
edge('m_input','m_geometry',[(1030,725),(1030,770),(940,770),(940,815)])
edge('m_input','m_semantic',[(1190,725),(1190,770),(1280,770),(1280,815)])
edge('m_geometry','m_output',[(940,990),(940,1050),(1030,1050),(1030,1115)])
edge('m_semantic','m_output',[(1280,990),(1280,1050),(1190,1050),(1190,1115)])
node('q_index','输入A：已保存的地图记忆',['主线⑥生成时间检索索引','描述/向量、日期/ID、位置/质量','实际观测区间及源图像索引'],1520,610,310,200,'file')
node('q_question','输入B：用户的问题',['例如：9月11日何时看到棕榈树？','解析录制日期和对象关键词','最新仅指9月14日录制'],1860,610,310,200,'data')
node('q_engine','选期检索 → 筛证据 → 组织回答',['CLIP+词项检索，本地Qwen3筛选','程序读取日期/位置/观测时间','模型只翻译外观，保留原文'],1670,935,350,180,'post')
node('q_output','用户看到的结果',['地图日期过滤、候选与位置标记','观测时间、附近视频/静态图','完整PLY/JSON导出与实验报告'],1670,1170,350,140,'file')
edge('q_index','q_engine',[(1675,810),(1675,870),(1760,870),(1760,935)])
edge('q_question','q_engine',[(2015,810),(2015,870),(1930,870),(1930,935)])
edge('q_engine','q_output',[(1845,1115),(1845,1170)])
# Dashed connectors point to expanded explanations, not extra execution dependencies.
edge('s2','p_image',[(485,380),(485,475),(375,475),(375,505)],True,1.4)
edge('s4','m_input',[(1105,380),(1105,505)],True,1.4)
edge('s7','q_engine',[(2035,380),(2035,475),(1845,475),(1845,505)],True,1.4)
# Render edges before node bodies, retaining explicit waypoints in native editable cells.
for i,e in enumerate(edges):
 points=e['points'];c=E.SubElement(root,'mxCell',id='connection'+str(i),value='',edge='1',parent='1',source=e['s'],target=e['t'],style=f'edgeStyle=orthogonalEdgeStyle;rounded=0;html=0;endArrow=block;endFill=1;strokeColor=#344C64;strokeWidth={e["width"]};'+('dashed=1;' if e['dashed'] else ''));g=E.SubElement(c,'mxGeometry',relative='1',**{'as':'geometry'});E.SubElement(g,'mxPoint',x=str(points[0][0]),y=str(points[0][1]),**{'as':'sourcePoint'});E.SubElement(g,'mxPoint',x=str(points[-1][0]),y=str(points[-1][1]),**{'as':'targetPoint'});arr=E.SubElement(g,'Array',**{'as':'points'})
 for x,y in points[1:-1]:E.SubElement(arr,'mxPoint',x=str(x),y=str(y))
 # Store exact sides on the nodes so draw.io preserves the main arrow directions.
 s,t=nodes[e['s']],nodes[e['t']]
 def side(n,p):return ((p[0]-n['x'])/n['w'],(p[1]-n['y'])/n['h'])
 if not e['dashed']:
  sx,sy=side(s,points[0]);tx,ty=side(t,points[-1]);c.set('style',c.get('style')+f'exitX={sx};exitY={sy};entryX={tx};entryY={ty};')
 else:
  # Expansion links end at panel titles, with no false connection into a data box.
  target={'s2':'prepare','s4':'mapping','s7':'query'}[e['s']];c.set('target',target);c.set('style',c.get('style')+'exitX=0.5;exitY=1;entryX=0.5;entryY=0;')
 svg.append('<polyline points="'+' '.join(f'{x},{y}' for x,y in points)+'" fill="none" stroke="#344C64" stroke-width="'+str(e['width'])+'" marker-end="url(#arrow)"'+(' stroke-dasharray="7,5"' if e['dashed'] else '')+'/>')
for n in nodes.values():
 # Find original kind by native cell color, so SVG and editable document agree.
 c=next(x for x in root.findall('mxCell') if x.get('id') in nodes and nodes[x.get('id')] is n);style=c.get('style');fill=style.split('fillColor=')[1].split(';')[0];stroke=style.split('strokeColor=')[1].split(';')[0]
 svg.append(f'<rect x="{n["x"]}" y="{n["y"]}" width="{n["w"]}" height="{n["h"]}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>');svg.append(text(n['x']+13,n['y']+30,n['title'],17,True))
 for i,line in enumerate(n['lines']):svg.append(text(n['x']+13,n['y']+63+i*25,line,14))
label('readrule','实线箭头＝实际数据流；虚线＝上方模块的展开说明。先看上方七步，再看三个展开区，最后用第2～6页查实现细节。',40,1350,2140,35,18,True)
label('limits','当前限制：语义有缺口、几何有残差；跨期独立对象保留，没有已验证动态轨迹；查询不等于重跑建图。更新：2026-11-02。',40,1395,2140,35,16)
svg.append('</svg>');(R/'01-overview.svg').write_text('\n'.join(svg));doc.set('modified','2026-11-02');
if hasattr(E,'indent'):E.indent(tree)
tree.write(path,encoding='utf-8',xml_declaration=True)
manifest=json.loads((R/'diagram-manifest.json').read_text());manifest['pages'][0].update(title=first.get('name'),nodes=len(nodes),edges=len(edges),layout='7-step left-to-right spine; offline/online separation; 3 expansion panels');manifest['revised']='2026-11-02';(R/'diagram-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2));
# Update the existing preview title without rewriting the other five page descriptions.
p=R/'流程图预览.html'
if p.exists():p.write_text(p.read_text().replace('01｜系统总览：输入、处理、输出',first.get('name')))
ids={c.get('id') for c in root.findall('mxCell')};assert len(ids)==len(root.findall('mxCell'));assert all(c.get('source') in ids and c.get('target') in ids for c in root.findall('mxCell') if c.get('edge')=='1')
print(json.dumps(dict(page=first.get('name'),nodes=len(nodes),edges=len(edges),other_pages_preserved=len(doc.findall('diagram'))-1),ensure_ascii=False))

# Keep the final native-pictogram edition when regenerating the earlier main-spine page.
import subprocess,sys
assets=R/'diagram-assets/rgb.png'
if assets.exists():subprocess.run([sys.executable,str(Path(__file__).with_name('build_pictorial_workflow.py'))],check=True)
