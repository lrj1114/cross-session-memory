"""Keep eight-page diagram truthful after the first implementation iteration."""
from pathlib import Path
import xml.etree.ElementTree as E,json
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/technical-guide');p=R/'DAAAM当前技术流程.drawio';tree=E.parse(p);root=tree.getroot()
replacements={
 '没有接通的代理工具链':'此前缺失：现已补部分工具',
 '任意半径场景查询':'已补：半径/区域/相机轨迹读取',
 '区域出入时间、停留时长':'仍缺：已验收区域停留时长',
 '机器人轨迹推理、顺序任务定位':'仍缺：顺序任务定位评测',
 '目前是固定检索流程 + 本地模型证据筛选/翻译；不是完整的论文工具调用代理':'本页上方保留固定检索对照支路；下方新增多步只读工具主入口（2026-11-02实现）',
 'R1｜CLIP文本检索\n用相同ViT-B-16编码查询\n只在选中日期内检索\ncosine + 英文词项覆盖\n每个日期取前3个候选':'R1｜组合检索（保留固定对照）\n查询CLIP + Sentence-T5\n只在选中日期内检索\n图像特征缺失时明确回退文本\n保留逐条模态与来源',
 '当前：CLIP描述文本向量':'新：图像CLIP + Sentence-T5',
 '512维文本特征；不是局部图像特征':'1280维组合；5552记录，缺图像有明确回退',
 '局部图像CLIP + 句向量组合未复现':'组合方法已运行；模型/恢复裁剪仍不同于论文',
 '期次独立，真实采样可追溯':'三期独立观测 + 23组待核验实体关联',
 '已有区域聚类、摘要和基础where/when':'已有区域、摘要和多步只读工具代理',
 '8/9/7自动区域，本地Qwen3筛证据':'本地Qwen3保留工具调用、参数和源证据',
 '完整工具代理、多步轨迹/区域推理未接通':'代理功能测试通过；推理质量尚未基准验收',
 '三期全段主循环约9.5～10.1FPS':'新全段约9.34FPS；严格单卡600帧7.80',
 '每次3张4090，另有离线准备/后处理':'含几何收尾；全段语义P95仍明显超过10秒'}
for diagram in root.findall('diagram'):
 model=diagram.find('mxGraphModel');cells=model.find('root')
 for c in cells.findall('mxCell'):
  text=c.get('value')
  if text in replacements:c.set('value',replacements[text])
 if diagram.get('id')!='05-query':continue
 model.set('pageHeight','1560');model.set('dy','1560')
 for c in list(cells):
  if c.get('id','').startswith('implementation_'):cells.remove(c)
 def cell(id,text,x,y,w,h,fill='#E5EFFC'):
  c=E.SubElement(cells,'mxCell',id='implementation_'+id,value=text,vertex='1',parent='1',style='rounded=1;whiteSpace=wrap;html=0;fontSize=21;fillColor='+fill+';strokeColor=#587CA3;');E.SubElement(c,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),attrib={'as':'geometry'})
 cell('title','新增主入口：本地模型自动选择只读工具 → 结构化证据 → 程序输出事实',40,1170,1760,65)
 blocks=[('scope','日期约束\n参数schema\n时间/坐标适配'),('search','组合检索\n中文词组转英文\n检查主体/属性支持'),('read','读取对象/区域\n相机轨迹/实体历史\n实际多步调用'),('finish','已有证据ID校验\n位置/时间读源记录\n不足时拒答')]
 for i,(id,text) in enumerate(blocks):
  x=40+i*450;cell(id,text,x,1260,410,155)
  if i:
   c=E.SubElement(cells,'mxCell',id='implementation_edge_'+str(i),edge='1',parent='1',source='implementation_'+blocks[i-1][0],target='implementation_'+id,style='edgeStyle=orthogonalEdgeStyle;endArrow=block;strokeWidth=3;strokeColor=#315E8C;');E.SubElement(c,'mxGeometry',relative='1',attrib={'as':'geometry'})
 cell('limits','功能已上线，跨期身份仍待核验；有描述≠语义正确。轨迹工具当前读取相机轨迹，不冒充动态物体轨迹。',40,1440,1760,80,'#FFF2D8')
tree.write(p,encoding='utf-8',xml_declaration=True)
manifest=json.loads((R/'diagram-manifest.json').read_text());manifest['implementation_update']='2026-11-02: multimodal index and read-only tool agent, provisional identity links; quality/runtime gaps retained'
for d in root.findall('diagram'):
 for m in manifest['pages']:
  if m['page']==d.get('id'):m['actual_cell_count']=len(d.findall('./mxGraphModel/root/mxCell'))
(R/'diagram-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2));print('Updated current eight-page implementation status')
# Update SVG previews as well: the Rsvg helper rasterizes SVG, not draw.io XML.
NS='http://www.w3.org/2000/svg';E.register_namespace('',NS)
line_replacements={}
for old,new in replacements.items():
 oldlines=old.split('\n');newlines=new.split('\n')
 if len(oldlines)==len(newlines):line_replacements.update(zip(oldlines,newlines))
for key in ['05-query','08-4d-gap']:
 file=R/(key+'.svg');svg=E.parse(file);sr=svg.getroot()
 for element in sr.iter():
  if element.text in line_replacements:element.text=line_replacements[element.text]
 if key=='05-query':
  sr.set('height','1560');sr.set('viewBox','0 0 1840 1560')
  for child in list(sr):
   if child.get('id')=='implementation_render':sr.remove(child)
  group=E.SubElement(sr,'{'+NS+'}g',id='implementation_render')
  E.SubElement(group,'{'+NS+'}rect',x='0',y='1160',width='1840',height='400',fill='white')
  d=root.find("diagram[@id='05-query']");newcells=[c for c in d.findall('./mxGraphModel/root/mxCell') if c.get('id','').startswith('implementation_') and c.get('vertex')=='1']
  for c in newcells:
   g=c.find('mxGeometry');x,y,w,h=[float(g.get(k)) for k in ['x','y','width','height']];fill='#FFF2D8' if c.get('id')=='implementation_limits' else '#E5EFFC';E.SubElement(group,'{'+NS+'}rect',x=str(x),y=str(y),width=str(w),height=str(h),rx='10',fill=fill,stroke='#587CA3')
   for j,line in enumerate(c.get('value','').split('\n')):
    text=E.SubElement(group,'{'+NS+'}text',x=str(x+18),y=str(y+35+j*31),fill='#253A50',attrib={'font-family':'Noto Sans CJK SC,sans-serif','font-size':'21'});text.text=line
  for x in [450,900,1350]:
   E.SubElement(group,'{'+NS+'}line',x1=str(x),y1='1337',x2=str(x+40),y2='1337',stroke='#315E8C',attrib={'stroke-width':'3'});E.SubElement(group,'{'+NS+'}polygon',points=f'{x+40},1337 {x+30},1332 {x+30},1342',fill='#315E8C')
  for entry in manifest['pages']:
   if entry['page']==key:entry['height']=1560
 svg.write(file,encoding='utf-8',xml_declaration=True)
(R/'diagram-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
