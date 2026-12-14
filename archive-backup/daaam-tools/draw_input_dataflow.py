"""Editable native draw.io and matching vector preview of the actual private-data input chain."""
from pathlib import Path
import html,json,xml.etree.ElementTree as E
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/technical-guide');R.mkdir(exist_ok=True)
W,H=1800,1680
nodes=[
('rgb',40,150,480,150,'#eaf3ff','① RealSense原始录制',['realsense.bag：彩色图、深度图、相机参数','原始约30组/秒；包含图像时间记录','相机数据 ≠ 已有正确的相机位姿']),
('body',660,150,480,150,'#eaf3ff','② 已保存的本体轨迹',['lidar/trajectory.csv：时间、位置、四元数','来自上游FastLIO2；本轮不重新运行它','这是身体位姿，还不是相机位姿']),
('lidar',1280,150,480,150,'#eaf3ff','③ 已保存的雷达点云',['lidar/frames/*.npz：大量三维空间点','记录来源FastLio2.lidar，已在odom/world坐标','不是彩色图片，也不是相机位姿']),
('export',40,395,480,185,'#e8f7f2','④ RGB-D整理与几何对齐',['RealSense SDK把深度对齐到彩色图','去畸变/校正，深度单位转换为米','抽样约10Hz；按期分辨率与缩放更新内参','输出RGB、D、K、图像时间t']),
('cal',660,395,480,185,'#fff4df','⑤ 估计外参和时间偏移',['8月27日：图像＋深度估计局部相机运动','与本体局部运动拟合固定安装关系X','扫描−0.30～＋0.30秒，选δ约＋0.10秒','X和δ均为估计，三期复用依赖安装未改变']),
('ground',1280,395,480,185,'#e8f7f2','⑥ 用雷达测局部地面',['结合本体位置选取附近、下方候选点','鲁棒平面拟合 → 过滤 → 平滑/插值','输出随时间变化的整体校正C(t)','依赖近似平地；不把所有点高度清零']),
('payload',40,690,480,155,'#e8f7f2','⑦ 保持帧与时间对应',['RGB与D成对，携带K和t','排除没有本体时间覆盖的图像帧','运行时若再缩小图像，同步缩放D和K','图像内容不由雷达替换']),
('interp',660,690,480,155,'#e8f7f2','⑧ 取得拍摄时刻的本体位姿',['查询本体轨迹时刻 t＋δ','位置线性插值，朝向采用Slerp','得到B(t＋δ)，携带安装变换X','时间戳存在 ≠ 已验证硬件同步']),
('register',1280,690,480,155,'#e8f7f2','⑨ 用雷达环境对齐三个日期',['将地面校正后的雷达几何汇总','重叠环境ICP：水平旋转＋XY平移','输出每一期固定变换R','不缩放；不自动建立同一件实物ID']),
('compose',660,950,480,150,'#e8f7f2','⑩ 生成最终每帧相机位姿',['T参考地图_相机(t) = R × C(t＋δ) × B(t＋δ) × X','X：相机—本体外参；B：本体位姿','C：地面校正；R：跨期刚性对齐','结果是位置＋朝向；不是本体直接等于相机']),
('check',1280,950,480,150,'#fff4df','一致性检查／当前边界',['留出局部运动；相机深度与雷达表面对照','支持估计合理性，不是独立测绘真值','＋0.10秒不等于已精确确认100毫秒','外参、同步、位姿精度尚待独立验收']),
('bundle',430,1200,940,150,'#eaf3ff','⑪ 每一帧送给DAAAM的数据',['彩色图RGB ＋ 对应深度D ＋ 相机内参K ＋ 相机位姿T ＋ 正确时间对应','文件：rgb/*.png、depth/*.npy、camera_info.json、pose/poses.txt、timestamps.json','RGB-D三维建图入口需要这些输入；不强制要求雷达或本体轨迹','此处不直接输入雷达点云；雷达通过上游轨迹、校正和对齐影响T']),
('daaam',430,1440,940,125,'#eeeaff','⑫ DAAAM建图处理与输出',['分割/跟踪 → 几何融合与异步语义描述 → 场景图/地图','本图解释三期私有数据输入准备；不代表官方CODa或LT-Mem完整复现'])]
# Edges routed explicitly so the three input lanes remain legible.
edges=[('rgb','export',[(280,300),(280,395)],'图像、内参、时间',False),('body','cal',[(900,300),(900,395)],'局部本体运动',True),('lidar','ground',[(1520,300),(1520,395)],'环境几何',False),('body','ground',[(1140,245),(1205,245),(1205,435),(1280,435)],'本体位置',False),('export','cal',[(520,480),(660,480)],'8月局部RGB-D',True),('export','payload',[(280,580),(280,690)],'整理后的RGB-D',False),('cal','interp',[(900,580),(900,690)],'估计X、δ',True),('body','interp',[(660,235),(605,235),(605,735),(660,735)],'原本体轨迹',False),('ground','register',[(1520,580),(1520,690)],'校正后的雷达几何',False),('ground','compose',[(1280,525),(1230,525),(1230,995),(1140,995)],'C(t)',False),('register','compose',[(1280,775),(1190,775),(1190,1055),(1140,1055)],'R',False),('interp','compose',[(900,845),(900,950)],'B(t＋δ)、X',False),('payload','bundle',[(280,845),(280,1275),(430,1275)],'RGB、D、K、t',False),('compose','bundle',[(900,1100),(900,1200)],'每帧相机位姿T',False),('bundle','daaam',[(900,1350),(900,1440)],'逐帧输入',False),('payload','interp',[(520,805),(660,805)],'图像时间t',False)]
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#49647b"/></marker></defs><rect width="100%" height="100%" fill="white"/>']
def label(x,y,t,size=19,weight='normal',fill='#20384e'):svg.append(f'<text x="{x}" y="{y}" font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif" font-size="{size}" font-weight="{weight}" fill="{fill}">{html.escape(t)}</text>')
label(40,48,'当前三期私有数据：从原始记录到DAAAM输入',32,'bold');label(40,86,'蓝：原始记录/DAAAM接口   绿：本地处理   黄：估计及未完成精度验收   虚线：标定/检查支路',19)
root=E.Element('mxfile',host='app.diagrams.net',type='device',version='24.7.17');diagram=E.SubElement(root,'diagram',id='input-dataflow',name='当前输入处理与雷达作用');model=E.SubElement(diagram,'mxGraphModel',dx='1800',dy='1680',grid='1',page='1',pageWidth=str(W),pageHeight=str(H));cells=E.SubElement(model,'root');E.SubElement(cells,'mxCell',id='0');E.SubElement(cells,'mxCell',id='1',parent='0')
def mxnode(id,x,y,w,h,value,style):
 cell=E.SubElement(cells,'mxCell',id=id,parent='1',vertex='1',value=value,style=style);E.SubElement(cell,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),attrib={'as':'geometry'})
mxnode('title',40,12,1720,85,'<b style="font-size:30px">当前三期私有数据：从原始记录到DAAAM输入</b><br>蓝：原始记录/DAAAM接口　绿：本地处理　黄：估计与未完成精度验收　虚线：标定/检查支路','text;html=1;align=left;verticalAlign=middle;fontSize=19;')
for idx,(src,dst,points,text,dashed) in enumerate(edges):
 svg.append(f'<polyline points="'+ ' '.join(f'{x},{y}' for x,y in points)+f'" fill="none" stroke="#49647b" stroke-width="2.4"'+(' stroke-dasharray="7 5"' if dashed else '')+' marker-end="url(#arrow)"/>')
 x,y=points[len(points)//2];lx=x+8;ly=y-10
 if len(points)==2:lx=(points[0][0]+points[1][0])/2+8;ly=(points[0][1]+points[1][1])/2-10
 if text=='原本体轨迹':lx=553;ly=645
 if text=='8月局部RGB-D':lx=530;ly=468;text='8月RGB-D'
 if text=='图像时间t':lx=535;ly=795
 label(lx,ly,text,15,fill='#415c70')
 bounds={n[0]:n[1:5] for n in nodes};sx,sy,sw,sh=bounds[src];tx,ty,tw,th=bounds[dst];portstyle=f'exitX={(points[0][0]-sx)/sw};exitY={(points[0][1]-sy)/sh};entryX={(points[-1][0]-tx)/tw};entryY={(points[-1][1]-ty)/th};exitPerimeter=0;entryPerimeter=0;'
 cell=E.SubElement(cells,'mxCell',id=f'edge{idx}',parent='1',edge='1',source=src,target=dst,value=text,style=portstyle+'edgeStyle=none;html=1;endArrow=block;strokeColor=#49647b;strokeWidth=2;fontSize=15;labelBackgroundColor=#ffffff;'+('dashed=1;' if dashed else ''));geo=E.SubElement(cell,'mxGeometry',relative='1',attrib={'as':'geometry'});E.SubElement(geo,'mxPoint',x=str(points[0][0]),y=str(points[0][1]),attrib={'as':'sourcePoint'});E.SubElement(geo,'mxPoint',x=str(points[-1][0]),y=str(points[-1][1]),attrib={'as':'targetPoint'});arr=E.SubElement(geo,'Array',attrib={'as':'points'})
 for x,y in points[1:-1]:E.SubElement(arr,'mxPoint',x=str(x),y=str(y))
for id,x,y,w,h,color,title,lines in nodes:
 svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{color}" stroke="#6d8ca8" stroke-width="1.7"/>');label(x+18,y+32,title,21,'bold')
 for i,line in enumerate(lines):label(x+18,y+65+i*26,line,17)
 value='<b style="font-size:21px">'+html.escape(title)+'</b><br><br>'+'<br>'.join(html.escape(t) for t in lines);mxnode(id,x,y,w,h,value,'rounded=1;whiteSpace=wrap;html=1;align=left;verticalAlign=top;spacing=18;fontSize=17;fillColor='+color+';strokeColor=#6d8ca8;arcSize=8;')
label(40,1620,'雷达是传感器；点云是它输出的三维采样数据。点云也可来自深度相机，但本图特指激光雷达记录。',20,'bold');label(40,1650,'当前无新增回环约束；标定与时间偏移为估计；地图能运行不等于精度已经通过验收。',18)
mxnode('note',40,1590,1720,75,'<b>雷达是传感器；点云是三维采样数据。</b><br>当前无新增回环约束；标定与时间偏移为估计；地图能运行不等于精度已验收。','text;html=1;align=left;fontSize=19;')
svg.append('</svg>');(R/'当前输入数据处理流程.svg').write_text(''.join(svg));E.ElementTree(root).write(R/'当前输入数据处理流程.drawio',encoding='utf-8',xml_declaration=True)
(R/'input-dataflow-manifest.json').write_text(json.dumps({'nodes':len(nodes),'edges':len(edges),'diagram_pages':1,'formula':'T_reference_camera = R @ C(t + delta) @ B(t + delta) @ X','drawio_native_shapes':True,'scope':'Current three private recordings; existing saved odometry, not re-running FastLIO'},ensure_ascii=False,indent=2))
print('Wrote native editable diagram and SVG')
