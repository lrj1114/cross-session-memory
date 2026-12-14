"""Evidence-grounded editable group meeting deck. All diagrams/charts native PPT shapes."""
from pathlib import Path
import json,shutil,math
from PIL import Image
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE,MSO_CONNECTOR
from pptx.oxml.xmlchemy import OxmlElement
BASE=Path('/home/jialianzheng');R=BASE/'daaam-runtime';G=R/'multi-session-20261031/technical-guide';E=R/'geometry-improvement-20261105';O=R/'group-meeting-20261106';A=O/'assets';A.mkdir(parents=True,exist_ok=True)
prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
C={'ink':'20354A','muted':'60778D','blue':'2F68A0','teal':'147D77','orange':'BD7820','pale':'EAF2FA','mint':'E7F4F0','sand':'FFF3DE','bg':'F6F8FB','line':'D9E3EC','white':'FFFFFF','red':'A94444'}
FONT='Noto Sans CJK SC';manifest=[];speaker=[]
def rgb(c):return RGBColor.from_string(C.get(c,c))
def rect(s,x,y,w,h,fill='white',line=None,round=True):
 q=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if round else MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h));q.fill.solid();q.fill.fore_color.rgb=rgb(fill);q.line.fill.background() if line is None else None
 if line:q.line.color.rgb=rgb(line)
 if round:
  try:q.adjustments[0]=.12
  except Exception:pass
 return q

def text(s,x,y,w,h,content,size=20,color='ink',bold=False,align=None):
 box=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=box.text_frame;tf.clear();tf.word_wrap=True;tf.margin_left=Pt(0);tf.margin_right=Pt(0);tf.margin_top=Pt(0);tf.margin_bottom=Pt(0)
 for i,line in enumerate(content.split('\n')):
  p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.font.name=FONT;p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=rgb(color);p.space_after=Pt(7)
  if align is not None:p.alignment=align
  for run in p.runs:
   props=run._r.get_or_add_rPr();ea=OxmlElement('a:ea');ea.set('typeface',FONT);props.append(ea)
 return box

def arrow(s,x1,y1,x2,y2,color='muted'):
 q=s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x1),Inches(y1),Inches(x2),Inches(y2));q.line.color.rgb=rgb(color);q.line.width=Pt(2);end=OxmlElement('a:tailEnd');end.set('type','triangle');q.line._get_or_add_ln().append(end);return q

def photo(s,path,x,y,w,h):
 path=Path(path);im=Image.open(path);iw,ih=im.size;factor=min(w/iw,h/ih);ww=iw*factor;hh=ih*factor;s.shapes.add_picture(str(path),Inches(x+(w-ww)/2),Inches(y+(h-hh)/2),width=Inches(ww),height=Inches(hh));return path

def note(s,message,x=.6,y=6.62,w=12.1):rect(s,x,y,w,.39,'sand');text(s,x+.12,y+.055,w-.24,.30,message,11.5,'orange')
def slide(title,kicker='阶段汇报',subtitle='',notes='',sources=()):
 s=prs.slides.add_slide(prs.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=rgb('bg');rect(s,0,0,.13,7.5,'teal',round=False);text(s,.55,.22,11.6,.28,kicker,11,'teal',True);text(s,.55,.72,12.1,.6,title,29,'ink',True)
 if subtitle:text(s,.57,1.4,12,.5,subtitle,14,'muted')
 n=len(prs.slides);text(s,.55,7.12,10.5,.2,'DAAAM 私有数据适配与验证  |  截至 2026-11-06',9,'muted');text(s,12.1,7.08,.6,.25,f'{n:02d}',11,'muted',align=PP_ALIGN.RIGHT)
 s.notes_slide.notes_text_frame.text=notes+'\n\n证据来源：\n'+'\n'.join(str(p) for p in sources)
 manifest.append({'slide':n,'title':title,'sources':[str(p) for p in sources]});speaker.append(f'## 第{n}页｜{title}\n\n'+notes+'\n');return s

def card(s,x,y,w,h,label,body,fill='white',accent='teal'):
 rect(s,x,y,w,h,fill);rect(s,x,y,.055,h,accent,round=False)
 if h<1.5:
  text(s,x+.18,y+.12,w-.35,.32,label,16,accent,True);text(s,x+.18,y+.56,w-.35,h-.60,body,13)
 else:
  text(s,x+.18,y+.18,w-.35,.55,label,20,accent,True);text(s,x+.18,y+.92,w-.35,h-1.02,body,17)

def table(s,headers,rows,x=.6,y=2,w=12.1,rowh=.64,widths=None,size=16):
 widths=widths or [1/len(headers)]*len(headers);xx=x
 for label,f in zip(headers,widths):rect(s,xx,y,w*f,rowh,'blue',round=False);text(s,xx+.12,y+.13,w*f-.23,rowh-.12,label,size,'white',True);xx+=w*f
 for j,row in enumerate(rows):
  xx=x;yy=y+(j+1)*rowh
  for label,f in zip(row,widths):rect(s,xx,yy,w*f,rowh,'white' if j%2==0 else 'pale',round=False);text(s,xx+.12,yy+.12,w*f-.24,rowh-.12,str(label),size);xx+=w*f

# 01
s=slide('DAAAM复现与私有数据建图：阶段进展',subtitle='从录制适配，到三期地图、可追溯检索与重建质量验证',notes='开场先讲结论：已经把三期私有录制跑通并形成可查看、可检索的原型，最近完成了局部诊断和几何候选重建。没有完成论文同条件完整复现，也没有解决可靠跨期变化。本次主要汇报自己的数据，不把公开序列实验混在主线。',sources=[R/'multi-session-20261031/README.md',E/'README.md'])
for x,n,label in [(.6,'3期','完整私有录制已生成地图'),(4.75,'18,141帧','三期输入／融合计数一致'),(8.9,'可追溯','对象、日期、位置与原始画面')]:
 rect(s,x,2.3,3.82,2.1,'white');text(s,x+.22,2.62,3.35,.65,n,35,'teal',True);text(s,x+.22,3.5,3.35,.5,label,17)
text(s,.7,5.1,11.8,.7,'当前定位：已有工程原型和可复查实验，地图整体质量仍待验收。',23,'ink',True)
note(s,'仍为3个录制日期；9月11日新增完整重跑版本，不是第四期数据。')
# 02
s=slide('先说清楚：DAAAM到底需要什么？',subtitle='它既要知道“看到了什么”，也要知道“从哪里看”。',notes='这里用相机照片解释。彩色图告诉程序物体外观，深度图告诉它离镜头多远；内参把像素和空间方向联系起来。相机位姿是拍这张照片时的位置和朝向。四项必须按时间配对。DAAAM当前RGB-D路径不会自动从视频生成经过验证的位姿。',sources=[G/'当前输入数据处理流程说明.md'])
for x,title,body in [(.6,'彩色图 RGB','画面里长什么样'),(3.73,'深度图 D','画面里的点离镜头多远'),(6.86,'相机内参','把像素换算为空间方向'),(9.99,'每帧相机位姿','拍摄时在哪里、朝哪里')]:card(s,x,2.2,2.75,2.4,title,body,'white')
rect(s,2.8,5.15,7.75,.85,'mint');text(s,3,5.36,7.35,.45,'按正确时间对应，才能把多张图拼成同一张地图',21,'teal',True,PP_ALIGN.CENTER)
#03
s=slide('DAAAM需要什么？我们还缺什么？',subtitle='先区分：DAAAM的直接输入，与我们准备输入时用到的辅助信息。',notes='当前RGB-D入口直接需要彩色、对应深度、内参、每帧相机位姿和正确时间对应。相机—机器人安装关系不是独立的强制输入：我们只有保存机器人轨迹，所以在换算相机位姿时才需要估计它。如果已有正确相机位姿，就不需要这一步。雷达同样是本地位姿准备和校正的辅助信息。上版表格把安装关系列在DAAAM需要下面，表述有误，本页已纠正。',sources=[G/'当前输入数据处理流程说明.md'])
table(s,['DAAAM直接需要','我们的原始记录','当前处理／缺口'],[['彩色图＋对应深度','有','已对齐、校正、整理'],['相机内参','有','读取并随图像缩放更新'],['每帧相机位置和朝向','未发现直接可用的记录','由保存机器人轨迹换算，精度待验收'],['图像与位姿的时间对应','有时间记录','用估计时间差匹配，同步精度未确认']],y=2,rowh=.64,widths=[.27,.27,.46],size=16)
rect(s,.6,5.5,12.1,.73,'mint');text(s,.8,5.65,11.7,.43,'本地补位姿才用：保存轨迹＋估计安装关系；雷达点云辅助纠偏。',18,'teal',True)
note(s,'如果已经有正确的相机位姿，就不必另外提供机器人轨迹、相机—机器人安装关系或雷达。')
#04
s=slide('我们怎样得到每张照片的相机位姿？',subtitle='查出机器人当时的位姿，再结合相机安装关系换算；不是DAAAM要求额外输入外参。',notes='左上用照片时间和估计时间偏移，到保存轨迹中查询当时机器人的位置与朝向。右侧相机位姿由两项共同决定：该时刻的机器人位姿，以及固定相机安装关系。安装关系不是机器人位姿变来的，也不是DAAAM的额外强制输入；它只是我们当前输入适配需要的信息。随后还用雷达辅助做地面校正和跨日期坐标对齐。图中的相机位姿指位置和朝向；所有估计精度仍待独立验收。',sources=[G/'当前输入数据处理流程说明.md',E/'coordinate-frame-audit.json'])
card(s,.6,2.18,2.65,1.75,'照片拍摄时间','结合估计的时间偏移','pale','blue')
card(s,3.85,2.18,3.35,1.75,'查保存的机器人轨迹','得到对应时刻的\n机器人位置＋朝向','pale','blue')
card(s,3.85,4.35,3.35,1.75,'相机安装关系（估计）','相机相对机器人\n装在哪里、朝哪边','mint')
card(s,9.2,2.18,3.5,1.75,'换算相机位姿','这张照片对应的\n相机位置＋朝向','pale','blue')
arrow(s,3.27,3.05,3.82,3.05)
arrow(s,7.22,3.05,8.1,3.05)
arrow(s,7.22,5.2,8.1,3.05,'teal')
rect(s,7.9,2.85,.4,.4,'white');text(s,7.92,2.86,.36,.35,'＋',20,'teal',True,PP_ALIGN.CENTER)
arrow(s,8.3,3.05,9.17,3.05)
rect(s,9.2,4.35,3.5,1.75,'white');text(s,9.4,4.55,3.1,.4,'另做雷达辅助校正',18,'teal',True);text(s,9.4,5.12,3.1,.8,'修正高度／倾斜\n对齐不同日期的坐标',16)
note(s,'两项一起换算：当时的机器人位姿＋固定安装关系。最后的位姿仍是估计值。')
# Additional plain-language source explanations.
s=slide('按照片时间查轨迹：就像按时间查一张记录表',subtitle='轨迹早已保存；时间只是查询条件，不会凭空计算出位置。',notes='先强调下表是解释用的假设数据，不是我们的实测数值。轨迹CSV每行带时间、位置和朝向。照片时间结合估计偏移后，查对应时刻的记录；若位于两条记录之间，则用前后状态估计中间值。当前基线偏移+0.10秒来自运动一致性扫描，不是硬件同步确认。相机时间和轨迹host记录可能含记录延迟，所以精度仍要验证。',sources=[G/'当前输入数据处理流程说明.md'])
table(s,['轨迹记录时间（假设）','机器人位置','机器人朝向'],[['10:00:01','A点','朝东'],['10:00:02','B点','朝东'],['10:00:03','C点','朝北']],y=2,rowh=.67,widths=[.38,.31,.31])
rect(s,.65,5.1,12,.82,'mint');text(s,.86,5.29,11.6,.45,'照片对应10:00:02 → 查到B点、朝东；时间落在两行之间，就插值得到中间状态。',18,'teal',True)
note(s,'示例表仅用于解释。实际查询会先加估计时间偏移，再读取／插值保存轨迹。')

s=slide('相机安装关系怎么来？比较两套运动来估计',subtitle='同一次录制：图像估计相机运动，保存轨迹给出机器人运动。',notes='没有可靠相机—机器人安装标定，所以使用8月27日同次录制。第一路由连续RGB-D局部VO估计相机转动与平移，第二路由保存轨迹计算机器人局部运动。相机固定安装，程序找一套固定旋转和平移，使两路相对运动能换算对应，同时扫描时间偏移。先拟合安装旋转再估计平移。基线原点间距离约13.6厘米，并非相机离地高度。两路都是估计，不是一方为真值，运动吻合不证明绝对准确；同安装也不能保证各期时间偏移相同。',sources=[R/'multi-session-20261031/calibration/handeye-report.json',E/'input-audit.json'])
card(s,.65,2.1,4.3,1.55,'连续彩色图＋深度','视觉里程计：估计相机怎么动','pale','blue')
card(s,.65,4.1,4.3,1.55,'保存的机器人轨迹','计算机器人同期怎么动','pale','blue')
card(s,7.25,2.85,5.4,2.35,'寻找一个固定安装关系','让两套运动经换算后尽量吻合\n输出：相对安装位置＋朝向','mint')
arrow(s,4.98,2.85,7.2,3.55);arrow(s,4.98,4.85,7.2,4.15)
note(s,'估计外参不是从单张照片直接看出来，也不是测量标定；准确性仍需独立验证。')

s=slide('雷达有四个作用：上游生成轨迹，后续辅助纠偏',subtitle='机器人轨迹确实来自上游雷达里程计相关系统；我们本轮没有重新运行FastLIO。',notes='按FastLio2.lidar来源标记及点云odom/body字段，我们读取的是上游处理并保存的轨迹与环境点云；具体上游算法配置未核验。FastLIO这类方法通常结合雷达和IMU估计运动，但本地没有重新跑这一过程。后面分别用保存点云做地面校正、跨期对齐和相机深度一致性检查。四个作用有先后和分工，不是雷达被重复当成相机。共享上游误差意味着这些检查并非独立测绘真值。',sources=[R/'multi-session-20261031/inventory/20260827_151638/lidar/metadata.json',E/'coordinate-frame-audit.json',E/'README.md'])
table(s,['作用','谁做的','产生／使用什么'],[['① 估计机器人轨迹','上游录制系统','保存带时间的位置＋朝向'],['② 修正高度与倾斜','本地后处理','用附近地面生成校正'],['③ 对齐不同日期','本地后处理','用重叠环境旋转、平移地图'],['④ 检查相机几何','本地诊断实验','对比深度点与雷达表面']],y=2,rowh=.72,widths=[.3,.25,.45])
note(s,'轨迹和点云是两份记录：一份描述机器人怎么走，一份描述环境表面在哪里。')

s=slide('雷达辅助校正：改漂移，不是把环境“压平”',subtitle='雷达点云是环境里的三维采样点，不是彩色照片。',notes='地面校正读取已经在odom坐标的点云，在机器人水平5米内、轨迹位置下方0.55到2.2米范围取候选点，鲁棒拟合地面并排除离群，平滑随时间变化的高度和倾斜，再一致调整对应轨迹和几何。依赖现场近似平地，不适用于直接消除真实坡道或楼梯，也不能仅靠它修复水平漂移。跨期配准则以8月为参考，基线只求水平旋转和XY平移，不缩放地图、不识别实物身份。新精配准在新帧退化的候选已拒绝。',sources=[BASE/'daaam-tools/build_lidar_ground_reference.py',BASE/'daaam-tools/register_lidar_sessions.py',E/'alignment-adoption-decision.json'])
card(s,.65,2.15,5.85,3.5,'单次录制：地面校正','找机器人附近的地面点\n估计地面高度、倾斜\n修正对应时刻轨迹和几何','mint')
card(s,6.85,2.15,5.85,3.5,'多个日期：环境对齐','找两期重叠的环境结构\n旋转、平移整期地图\n放到共同坐标系再比较','pale','blue')
note(s,'地面校正依赖近似平地；不同日期对齐不等于确认同一物体，也不会自动修好每期局部漂移。')
#05
s=slide('这段时间主要做了四类工作',subtitle='先跑通，再补功能，最近转向可用质量和对照验证。',notes='第一阶段部署依赖与权重、用RealSense跑通输入和最早的VO。第二阶段审计26期，改用有利用价值的保存轨迹，处理外参、时间与高度；三期建图。第三阶段补描述、部署本地检索问答，做跨期候选和独立巡检记忆。第四阶段核对帧完整性、跑公开单序列小模型对照，最近重点做私有数据几何诊断和重建对照。先做VO前没有充分检查已有轨迹，是处理顺序上的不足，后续已纠正。',sources=[R/'multi-session-20261031/README.md',E/'README.md'])
items=[('01','环境与单次跑通','环境、模型权重\n图像导出、早期VO'),('02','三期数据适配','26期数据审计\n轨迹与相机位姿'),('03','检索与记忆原型','对象描述与检索\n跨期候选与账本'),('04','质量与基线验证','完整性与几何对照\n全段候选与复核')]
for i,(num,title,body) in enumerate(items):
 x=.6+i*3.14;rect(s,x,2.15,2.77,3.75,'white');text(s,x+.2,2.4,2.3,.65,num,34,'teal',True);text(s,x+.2,3.3,2.35,.7,title,21,'ink',True);text(s,x+.2,4.2,2.35,1.35,body,17)
note(s,'当前工作主要是工程适配、功能接通和验证；论文级新算法改进尚未证明。')
#06
s=slide('数据范围：检查了26期，完整处理的是3期',subtitle='目录存在，不等于整期视频已经下载；本轮只对三期主数据建图。',notes='远端历史清单26期，时间从8月13日至9月14日。拿到了全部轨迹、元数据和点云样本，只有3期完整录制在本地并完成建图。11期保存轨迹严重发散，不能直接融合；其余15期只是没发现灾难性发散，不是全部合格。三bag合计195.76GB，不含雷达和派生结果。',sources=[R/'multi-session-20261031/session-audit.csv',R/'multi-session-20261031/remote-inventory.json'])
table(s,['本次选用录制','建图帧数','处理状态'],[['2026-08-27 下午','5,989','全段地图已生成'],['2026-09-11','6,223','原地图＋11月6日重跑版本'],['2026-09-14','5,929','全段地图已生成']],y=2,rowh=.73,widths=[.4,.23,.37])
card(s,.6,5.25,5.85,1.05,'26期初筛：11期轨迹明显发散','不能据此说雷达硬件坏了','sand',accent='orange');card(s,6.72,5.25,5.98,1.05,'3个完整bag合计约195.76 GB','不等于全部26期数据已下载','mint')
# 26-session audit summary; no remote rescan or hardware-failure attribution.
import csv
AUDIT=list(csv.DictReader((R/'multi-session-20261031/session-audit.csv').open()))
BAD=[r for r in AUDIT if float(r['max_speed_mps'])>5]
HEIGHT=[r for r in AUDIT if float(r['max_speed_mps'])<=5 and float(r['z_range_m'])>3]
CAND=[r for r in AUDIT if float(r['max_speed_mps'])<=5 and float(r['z_range_m'])<=3]
assert (len(BAD),len(HEIGHT),len(CAND))==(11,8,7)
s=slide('26期检查结论：11期明显异常，15期仍是候选',subtitle='检查保存轨迹、元数据及少量点云样本；不是26期完整重建验收。',notes='原审计日期2026-10-31，共26期。从完整轨迹CSV检查高度跨度、按时间计算的最大速度、首尾距离，配合每期最多12个点云样本。按原报告速度异常标记分出11期；剩余15期中，8期高度跨度超过3米需检查地形和漂移，7期未触发这两类严重提示。这个分类是本地初筛阈值，不是行业标准；首尾距离仅描述，不单凭它认定错误，因为路线不一定真正闭合。只有3期完整下载并建图。各期全部数值在附录。',sources=[R/'multi-session-20261031/session-audit.csv',R/'multi-session-20261031/session-audit.json'])
for x,n,label,body,fill,col in [(.65,'11期','保存轨迹明显异常','离谱速度、巨大坐标漂移\n不能直接融合','sand','orange'),(4.8,'8期','高度跨度超过3米','无明显速度异常\n区分真实地形与高度漂移','white','blue'),(8.95,'7期','未触发上述严重提示','可作后续候选\n未等于精度已合格','mint','teal')]:
 rect(s,x,2.15,3.75,3.55,fill);text(s,x+.2,2.37,3.35,.65,n,34,col,True);text(s,x+.2,3.3,3.35,.55,label,19,col,True);text(s,x+.2,4.1,3.35,1.25,body,17)
note(s,'没有任何一期被独立测绘验收为“完全准确”。问题指保存记录，不能直接归因雷达硬件损坏。')
#07
s=slide('系统主流程：复用DAAAM，再加本地适配',subtitle='蓝色：DAAAM及其依赖；绿色：本地适配与应用。模块可在PPT中编辑。',notes='DAAAM主链是分割跟踪，几何与语义并行，最后写入层次场景图。我们新增了输入适配、部署本地模型、日期/原帧查询与候选记忆；巡检事件库是另一个应用模块，共享RGB-D、位姿及模型，不是已统一进原生4D对象历史。层次节点不等于真实人工标注房间。',sources=[R/'multi-session-20261031/README.md',G/'差距解决路线与论文式图说明.md'])
card(s,.6,2.55,2.2,2,'本地输入适配','RGB-D、内参\n估计相机位姿','mint');card(s,3.28,2.55,2.12,2,'分割／跟踪','FastSAM\nBoT-SORT','pale','blue');arrow(s,2.82,3.55,3.25,3.55)
card(s,5.93,2.05,2.5,1.55,'几何支路','Hydra／Khronos融合','pale','blue');card(s,5.93,4.05,2.5,1.55,'异步语义支路','选帧、批量DAM描述','pale','blue');arrow(s,5.42,3.2,5.9,2.82);arrow(s,5.42,3.8,5.9,4.82)
card(s,8.96,2.55,3.7,2,'层次场景图','对象、地点、区域\n描述、位置、观测时间','pale','blue');arrow(s,8.45,2.82,8.93,3.15);arrow(s,8.45,4.82,8.93,3.95)
rect(s,8.96,5.05,3.7,.85,'mint');text(s,9.12,5.24,3.35,.4,'多期检索＋本地问答＋原帧证据',16,'teal',True);arrow(s,10.8,4.57,10.8,5.02)
note(s,'跨期叠加 ≠ 跨期同物确认；巡检事件库也尚未与原生对象历史完全统一。')
#08
s=slide('已有成果：三期地图与带时间的对象记录',subtitle='已经能查看和检索；下面是真实结果，保留缺失，不做生成补全。',notes='这一页展示真实RGB几何。地图覆盖沿途有效深度表面，不能当作完整校园建筑模型。已有三期描述和时间记录共5552条片段，可按日期检索并回到原图。5552不是实物数量。已有三维位置加时间的基础4D观测，但可靠动态轨迹和跨期统一身份仍未完成。',sources=[G/'单期RGB几何预览.png',R/'multi-session-20261031/temporal-index/report.json'])
photo(s,G/'单期RGB几何预览.png',.6,1.95,8.1,4.6);card(s,9,2.02,3.65,1.8,'几何地图','按日期查看、叠加\nPLY和场景图已保存','white');card(s,9,4.1,3.65,1.9,'5,552条观测片段','带日期、位置、描述\n可追溯到原始画面','mint');note(s,'该图为实际几何CPU预览。地图已生成，整体质量尚未验收合格。')
#09
s=slide('地图为什么破碎？先检查测量，再检查位姿',subtitle='第100帧：彩色图很清楚，不代表每个像素都有可用于融合的深度。',notes='左边是真实RGB，中间是当前范围的深度，右边白色表示0.25到8米内有效深度。三期抽样可用像素比例约52到55%。第100帧约44.7%记录深度超过8米、约6.1%为零。远处、玻璃、反光等可能缺少稳定测量；也要排查位姿、时间、融合设置。大于8米不等于全错，雷达对照也会受稀疏和遮挡影响，因此没有直接提高上限填洞。',sources=[E/'input-audit.json',E/'depth-range-check.json',E/'projection-audit.json'])
photo(s,E/'入口原始RGB与深度.png',.55,2,12.25,3.4);text(s,.7,5.5,11.8,.7,'三期抽样中，0.25～8米范围内的像素比例中位数约52%～55%。',23,'ink',True);note(s,'原始深度覆盖、位姿精度、融合参数都要检查；不能只美化网页或直接填洞。')
#10
s=slide('最近的实际改进：在留出数据上比较重建',subtitle='候选方案＝外参微调＋8厘米体素；每段240帧，180帧融合、60帧整块留出。',notes='图表取各帧表面距离中位数的中位数，不是独立测绘误差。四组数据中三期入口均有不同程度改善，8月改善很小；9月14日中段没有参与参数选择。只细化体素，9月14日入口反而从6.4变到8.2厘米，所以不是面数越多越好。候选还有较大尾部残差，入口P90中位约59厘米，缺面没有全部解决。',sources=[E/'fusion-ablation.json',E/'fusion-ablation-aug.json',E/'fusion-ablation-sep11.json',E/'fusion-ablation-independent-mid.json'])
values=[('8月27日入口',3.40,3.34),('9月11日入口',5.86,3.53),('9月14日入口',6.44,4.45),('9月14日中段',3.78,2.66)]
for i,(label,a,b) in enumerate(values):
 x=.8+i*3.1;text(s,x,2.08,2.75,.4,label,18,'ink',True)
 for j,(v,col) in enumerate([(a,'muted'),(b,'teal')]):
  bh=v/7*2.8;xx=x+.38+j*.95;rect(s,xx,5.75-bh,.65,bh,col,round=False);text(s,xx-.12,5.32-bh,.9,.38,f'{v:.2f}',17,col,True,PP_ALIGN.CENTER);text(s,xx-.15,5.9,.95,.35,'原参数' if j==0 else '候选',12,'muted',align=PP_ALIGN.CENTER)
text(s,.8,1.78,10,.24,'留出深度点到网格表面的距离中位数（厘米，越小越一致）',12,'muted');note(s,'传感数据一致性改善 ≠ 绝对定位精度通过；入口候选尾部仍有明显残差。')
# Actual reconstruction side-by-side, same crop and camera.
im=Image.open(E/'入口短段融合对照.png')
im.crop((0,245,1050,870)).save(A/'局部原参数.png');im.crop((2100,245,3150,870)).save(A/'局部候选.png')
s=slide('局部看得更细了，但还没有重建完整',subtitle='相同短段、相同视角：原生几何网格对照，不是网页换皮或AI补图。',notes='左图是20厘米体素原参数，右图是8厘米体素和外参微调候选。能看到柱面等局部更细，但顶部和远处仍有缺面。此图来自真实原生网格的CPU渲染，裁掉相同的空白边以便投影展示；没有重绘或补全。不能把它说成原始相机照片级纹理，也不能把显示细节提升等同几何精度验收。',sources=[E/'入口短段融合对照.png',E/'fusion-ablation.json'])
text(s,.7,1.97,5.7,.4,'原参数：20厘米体素',20,'muted',True);text(s,6.85,1.97,5.7,.4,'候选：8厘米体素＋外参微调',20,'teal',True)
photo(s,A/'局部原参数.png',.6,2.5,5.95,3.5);photo(s,A/'局部候选.png',6.75,2.5,5.95,3.5)
note(s,'只说明这一短段的实际对照；缺面和尾部误差仍存在，未替换生产语义地图。')
#11
s=slide('对象证据修复：让图片、掩码和描述对上',subtitle='一个可核对的入口石柱示例；不把局部碎片冒充完整物体。',notes='这是同一张第100帧原图和真实FastSAM掩码。原来页面按3D框和深度挖空，玻璃等容易碎；现保留原始画面，同时保存确切掩码。本轮重新生成该掩码的DAM描述，不是沿用另一张图的旧描述。这里的目标是人工选定石柱，随后运行模型；仅一个请求帧通过，不是自动多帧物体识别准确率。深度框是可见范围，未确认跨期同一身份。',sources=[E/'local-semantic-evidence/records.json'])
photo(s,E/'local-semantic-evidence/100-rgb.png',.6,2.05,5.85,3.25);photo(s,E/'local-semantic-evidence/100-overlay.png',6.75,2.05,5.85,3.25);text(s,.7,5.52,11.8,.8,'入口右侧灰色石柱 → 保存原图、分割掩码、描述、观测时间和位置证据。',21,'ink',True);note(s,'这是人工选定目标的真实模型示例，非全场自动识别验收；可见深度范围也不是完整实物尺寸。')
#12
s=slide('跨期更新：有候选记忆，但还不能可靠判变化',subtitle='要先确认“是不是同一件”，再判断“有没有移动或消失”。',notes='23组是跨日期匹配假设，每组两条观测，共46条，没有已核验身份。不是23组全错，但不能当真实实物历史。新增配准有严格反例：旧验证集32.5到22.4厘米改善，新帧却43.9到51.6厘米退化，因此拒绝采用。说明近邻重叠不能替代可靠固定地标。8月局部回环优化仅最大1.64厘米改动，没有足够多处支持；没有强行首尾闭合。未再看到也不等于消失，必须检查后期覆盖和遮挡。',sources=[E/'fresh-alignment-test.json',E/'alignment-adoption-decision.json',E/'loop-validation-report.json',G/'私有地图质量验收与身份确认.md'])
card(s,.6,2.15,3.65,2.35,'23组候选／0组确认','待核验跨期身份\n不能直接判移动、消失','sand','orange');card(s,4.65,2.15,3.65,2.35,'新配准：没有采用','新帧残差43.9 → 51.6厘米\n验证退化，撤销候选变换','white','orange');card(s,8.7,2.15,3.95,2.35,'缺失必须有充分观测','没经过／被遮挡／漏检\n统一保留“不确定”','mint')
rect(s,.65,5.12,12,.95,'white');text(s,.85,5.37,11.6,.45,'62组图像／双深度几何对应 ≠ 62件确认实物；重复地砖、标线仍可能干扰。',18,'ink',True)
# Main presentation: show implemented modules and their measured boundaries.
s=slide('当前跑通到哪里？按功能区分，不用一个“完成”概括',subtitle='三期私有数据的主链已运行并保存输出；完整论文能力和质量验收仍有缺口。',notes='先回答是否跑通：三期私有RGB-D、位姿适配、建图、语义描述、层次图和日期检索已形成可操作链路。不能因此说完整复现论文；私有动态轨迹、可靠变化协调、跨期身份和同条件实时性尚未验收。网页时间滑块仅筛选观测记录，背景仍是整期累积网格，不是动态四维重建。',sources=[G/'4D时间切片演示.html',R/'multi-session-20261031/README.md'])
table(s,['能力','当前证据','还不能声称'],[['几何＋对象描述＋层次图','三期地图、描述、关联已保存','地图质量完全合格'],['按时间查询＋回到原帧','可按观测时间筛选并核对画面','每个时刻的动态网格'],['动态轨迹／存在缺失','公开短段接通与后端运行记录','私有数据动态变化准确'],['跨日期同一实物更新','23组匹配候选，0组人工确认','可靠移动／消失历史'],['实时性','全段重跑9.79 FPS，共享单卡','论文同条件11.6 FPS复现']],y=2,rowh=.7,widths=[.28,.38,.34],size=15)
note(s,'运行完成、功能接通、质量合格、论文同条件复现，是四种不同结论。')

s=slide('区域聚合：三期都已有，网页现在可切换',subtitle='8月27日8区、9月11日9区、9月14日7区；以下为三期实际保存关系的CPU绘图。',notes='原网页只导出9月14日，是展示脚本固定单日期，不代表另两期没有层次图。现在同一页可切换三个日期、选择区域并看相机靠近区域地点的原始画面。图中的连线来自保存的地点到区域到建筑关系；层次节点人为抬高只是便于展示，不是实际建筑高度。只有9月14日七区已有候选名称核对，另外两期保留未命名，不复制地名。这里仍是三期基线层次结果；9月11日新重跑对象未完成区域后处理，所以不冒称这张图已更新为重跑版本。R编号各期独立，不能当跨期同一区域ID。',sources=[G/'三期层次图来源核对.json',A/'三期实际层次图概览.png'])
photo(s,A/'三期实际层次图概览.png',.6,1.98,12.1,3.8)
text(s,.8,5.85,11.7,.45,'网页：选日期 → 选区域 → 查看保存关系和对应原帧。',20,'teal',True)
note(s,'三期区域数8／9／7；本轮重跑的层次后处理未生成，未替换原基线。')

s=slide('LT-Mem结合：真实接入了组件，尚未形成可靠更新',subtitle='已接入记忆和匹配策略；感知输入仍使用本地DAAAM结果。',notes='实际导入LT-Mem的MemorySystem、ReIDScorer、ReIDArbiter、ChangeDetector、UpdatePolicy和VolatilityPriorEstimator；使用DAAAM几何、描述和CLIP/Sentence-T5代替其原生感知链，本地Qwen代替默认模型，完整性检查也作了本地替换。5552条片段筛出443条可用静态候选，形成23组跨期匹配，人工确认0组。原生输出416个APPEAR是首次插入，不是现实新出现；23个NONE也不证明同一实物不变。不是只画了页面，也不是完整复现LT-Mem。',sources=[R/'ltmem-integration-20261105/current/manifest.json',G/'跨期实体记忆.html'])
card(s,.65,2.15,3.75,3.55,'复用的组件','跨期匹配评分／仲裁\n变化检测与更新策略\nLive／Delta／Meta记忆','pale','blue')
card(s,4.8,2.15,3.75,3.55,'本地适配','DAAAM对象与图像证据\nCLIP＋文本特征\nQwen与可见性检查','mint')
card(s,8.95,2.15,3.75,3.55,'当前结果与问题','23组候选，0组确认\n识别、裁剪、关联有误\n未确认真实移动／消失','sand','orange')
note(s,'界面能查看候选历史，不等于系统已可靠识别同一实物；这部分应汇报为探索结果。')

# Current adopted trajectory is the main result; early VO is historical context.
import numpy as np
trajectory_rows=[];trajectory_evidence=[]
for sid,label in [('20260827_151638','8月27日'),('20260911_151539','9月11日'),('20260914_111154','9月14日')]:
 pose_path=R/'multi-session-20261031/datasets'/sid/'pose/poses.txt'
 poses=np.loadtxt(pose_path).reshape(-1,4,4)
 gap=float(np.linalg.norm(poses[-1,:3,3]-poses[0,:3,3]))
 trajectory_rows.append([label,f'{gap:.2f}米'])
 trajectory_evidence.append({'session_id':sid,'pose_file':str(pose_path),'frames':len(poses),'first_last_camera_position_distance_m':gap})
(O/'当前轨迹首尾距离核对.json').write_text(json.dumps({'meaning':'第一帧与最后一帧相机位置距离，不是定位误差','sessions':trajectory_evidence},ensure_ascii=False,indent=2))
s=slide('当前采用保存轨迹：三期首尾已接近',subtitle='早期VO是历史方案，后来已替换；两套方法没有叠加。',notes='先讲当前采用什么：读取上游保存的机器人轨迹，按照片时间和估计偏移取对应位姿，结合相机安装关系换算相机轨迹，再用雷达地面校正高度和倾斜，并做跨日期坐标对齐。当前主地图不使用早期累积VO轨迹。右表重新读取实际生产datasets的pose/poses.txt计算第一帧和最后一帧相机位置距离，分别0.9975、0.8133、2.7149米。当前首尾已比较接近，与地图看上去闭合较好一致；但拍摄开始与结束可能并非同一真实位置，因此这三个距离不是定位误差，也不说明全程精度。下方只回顾历史：早期从RGB-D算VO，漂移大，加入56个视觉重访约束后首尾26.67米到1.70米；后来换了保存轨迹，因此不能把旧优化成绩当作当前三期闭合来源。当前本地未新增回环不代表上游没有处理，也不表示当前闭合差。“需另验”原本仅指还要检查重访地点墙柱是否对齐，这里改为具体说明，避免误解。',sources=[*(Path(t['pose_file']) for t in trajectory_evidence),R/'trajectory-fix-20261030/poses-1/trajectory_metadata.json'])
card(s,.65,2.05,5.6,.83,'① 读取保存的机器人轨迹','按照片时间，查询当时的位置和朝向','pale','blue')
arrow(s,3.45,2.92,3.45,3.12)
card(s,.65,3.17,5.6,.83,'② 换算成相机轨迹','结合估计的安装关系和时间偏移','mint')
arrow(s,3.45,4.04,3.45,4.24)
card(s,.65,4.29,5.6,.83,'③ 校正后用于当前建图','雷达辅助校正高度／倾斜，并对齐不同日期','mint')
table(s,['当前生产地图','第一帧到最后一帧距离'],trajectory_rows,x=6.8,y=2.05,w=5.9,rowh=.65,widths=[.38,.62],size=15)
text(s,6.92,4.93,5.65,.42,'首尾已接近；重访位置的墙、柱是否对齐仍需检查。',14,'muted')
card(s,.65,5.6,12.05,.8,'历史工作｜早期VO＋视觉回环优化：26.67米 → 1.70米','后来已换为上面的保存轨迹；该数字不是当前三期的优化前后对照。','white','blue')
note(s,'起止拍摄位置可能不同：表中距离不等于定位误差；首尾接近也不等于全程几何都准确。')

s=slide('高度漂移：改善很明显，但不是绝对精度证明',subtitle='保存轨迹换算相机位姿，再用雷达地面方向和高度修正整体漂移。',notes='8月旧VO地图地面P5到P95高度范围16.53米，后来改用保存轨迹、外参时间换算和地面校正后为0.305米。9月两期分别0.160、0.290米。这是多环节一起改变的前后对照，不能把全部效果归因单独雷达算法。校正整帧位置和朝向，保留车辆建筑等物体高度；近似平地先验不能用来抹掉真实坡道。仍无独立测绘真值，存在残差和水平漂移。',sources=[R/'multi-session-20261031/mesh-height-validation.json',R/'multi-session-20261031/height-drift-comparison.png'])
photo(s,R/'multi-session-20261031/height-drift-comparison.png',.6,1.98,7.8,4.5)
table(s,['网格地面范围','P5～P95'],[['8月早期VO','16.53米'],['8月当前基线','0.305米'],['9月11日','0.160米'],['9月14日','0.290米']],x=8.7,y=2.12,w=4,rowh=.69,widths=[.64,.36],size=14)
note(s,'指标为抽样局部地面高度分布；不是绝对测绘误差，也不是只变动一个因素的消融。')

s=slide('26期结论不是“只有雷达有问题，其他都好”',subtitle='异常主要来自保存轨迹；RGB-D等其余记录未全部通过检查。',notes='审计全部26期轨迹CSV、元数据及每期最多12个点云样本。11期有巨大速度或坐标漂移，15期只是没有灾难性速度提示，其中8期高度待查、7期相对更适合进一步评估。不能判断是雷达硬件坏了，可能来自上游里程计、时间或坐标记录。world点云可能受上游错误位姿污染。只有3期完整bag做了深度和建图检查，另外23期没有完整RGB-D质量结论。即使选定3期也有深度覆盖不足、标定同步估计和几何残差。',sources=[R/'multi-session-20261031/session-audit.csv',E/'input-audit.json'])
table(s,['检查对象','已检查到什么程度','结论'],[['26期保存轨迹','完整CSV差分／高度／首尾等初筛','11期明显异常；其余15期仍候选'],['26期雷达点云','少量样本及坐标／元数据核对','不是整期原始量测验收'],['彩色、深度、内参','三期完整导出和部分质量诊断','其他23期不能说都没问题'],['三期最终相机位姿','估计外参／时间、校正后生成','可运行；精度仍待独立验收']],y=2,rowh=.8,widths=[.24,.41,.35],size=15)
note(s,'记录异常 ≠ 雷达硬件故障；没有发现问题 ≠ 已证明质量合格。')

#17 patrol
s=slide('巡检扩展：真实计数与合成规则分开验收',kicker='应用探索，与主建图链区分',notes='这一页回应老师原PPT的巡检需求。器材检测、跟踪、背景对齐、计数、独立事件库和规则回放已实现。真实停车场有一组多帧一致计数2，但不是经过人工真值验证的全场计数。合成3到2验证告警规则，不能声称真实视频已发现器材丢失。当前不能可靠自动学常态，也没有实际通知物业或控制机器人回访。',sources=[R/'fire-vision-20261103/README.md',G/'真实视频停车场自动计数.png'])
photo(s,G/'真实视频停车场自动计数.png',.6,1.98,7.2,4.5);card(s,8.15,2.12,4.5,1.75,'真实数据','一组停车场多帧计数2\n计数和类别仍待人工验收','mint');card(s,8.15,4.12,4.5,1.9,'规则原型','合成3→2告警逻辑通过\n真实跨期缺失仍不确定','sand','orange');note(s,'巡检事件库为独立应用模块，尚未统一到可靠跨期物理实体记忆；通知／回访仅本地模拟。')
#13
RECHECK=R/'private-recheck-20261106/sep11-140232'
s=slide('最新整期重跑：9.79 FPS，建图进程13分32秒',subtitle='9月11日6,223帧已完整融合；这是同一期重跑，日期仍是三个。',notes='这次不是新下载第四日期，而是选轨迹初筛正常的9月11日完整录制重跑。输入、前端、几何调用和原生融合全部6223帧。主链9.7925FPS，建图进程墙钟812.216秒包含模型初始化、语义等待和保存；runner.run计时798.960秒。最终1935个活动请求语义ID都有非占位描述返回，不能当全部历史请求都正确应用或识别准确率。详细描述请求到返回均值32.28秒、P95 56.58秒；首次观测到返回均值38.61秒。采样确认本作业只用物理GPU4，但有其他用户上下文，非独占卡。论文表6为11.6FPS，正文10Hz是传感器输入，分别对应约15.6%和2.1%的数值吞吐差；硬件5090对4090、数据和配置不同，不能称同条件复现。历史600帧7.80保留，不能把本轮速度差当算法提升。CLIP/Sentence-T5特征重算、区域后处理与跨期匹配不在本次计时内。',sources=[RECHECK/'result.json',RECHECK/'delivery-validation.json',R/'4d-runtime-audit-20261104/README.md'])
table(s,['测量项目','实际结果','解释'],[['本轮完整6,223帧主链','9.79 FPS','一张4090，共享资源'],['本轮初始化→建图保存','13分32秒','含语义收尾；不含区域／特征后处理'],['本轮描述请求→返回','均值32.28秒／P95 56.58秒','非论文整批计时口径'],['历史隔离单卡600帧','7.80 FPS','数据片段不同，不归因为算法提速'],['论文单5090／CODa','11.6 FPS；输入10Hz','尚非同硬件同数据比较']],y=2,rowh=.67,widths=[.32,.31,.37],size=15)
note(s,'接近10Hz输入目标；论文表6更快。返回请求已清空不等于识别与地图质量验收通过。')
#14
s=slide('下一步：先把质量做实，再扩大功能',subtitle='当前可以汇报“原型与可复查改进”，不能汇报“已完整复现并实现可靠巡检”。',notes='建议组会结尾给出清晰下一步：第一固定一段三期都清楚观察的入口，核实body机械定义、安装关系和时间；建立独立测量参考。第二标注一批物体身份和变化，加入相似不同物体、遮挡和不变负例。第三在固定数据协议下验收地图、对象、查询与误报；再考虑统一跨期身份和巡检记忆。需要老师明确优先任务是地图质量、跨期变化，还是论文公开评测，避免范围再发散。',sources=[G/'私有地图质量验收与身份确认.md',E/'README.md'])
for x,title,body in [(.6,'先修输入和几何','核实安装与时间\n独立地标／尺寸检查\n固定入口小范围验收'),(4.75,'再验对象与跨期变化','原图身份标注、反例\n检查覆盖与遮挡\n统计误配、漏配和误报'),(8.9,'最后扩展应用','对照DAAAM基线\n统一记忆与巡检接口\n固定口径测质量和性能')]:card(s,x,2.2,3.8,3.6,title,body,'white')
note(s,'希望组会明确：下一阶段的首要验收目标、允许误差，以及可获取的标定／现场参考。')
MAIN_SLIDES=len(prs.slides)
# Full per-session audit. Values are original pre-correction records.
def audit_number(v):
 v=float(v);return f'{v:,.2f}'
def sid_label(sid):return sid[:4]+'-'+sid[4:6]+'-'+sid[6:8]+' '+sid[9:11]+':'+sid[11:13]+':'+sid[13:15]
def audit_rows(items,kind):
 out=[]
 for r in items:
  selected=r['session'] in ['20260827_151638','20260911_151539','20260914_111154']
  if kind=='bad':issue='轨迹速度／高度数值异常'
  elif kind=='height':issue='高度漂移或真实地形待区分'
  else:issue='未见上述严重异常；待进一步检查'
  if selected:issue='已选用：进一步校正＋三期建图'
  if r['valid_pose_rows']!=r['lidar_frames']:issue='数值异常；1条无有效位姿'
  out.append([sid_label(r['session']),audit_number(r['z_range_m']),audit_number(r['max_speed_mps']),audit_number(r['endpoint_m']),issue])
 return out
for n,chunk in enumerate([BAD[:6],BAD[6:]],1):
 s=slide(f'附录｜11期异常轨迹明细（{n}/2）',kicker='26期数据逐期核对',subtitle='数值来自原始保存轨迹，尚未做本地地面校正。时间为录制目录时间。',notes='这些记录出现与机器人步行不相符的巨大速度或高度跨度，例如8月17日下午最大估计速度约61401米每秒。它们指向保存轨迹或上游估计/时间记录存在严重问题，不能直接融合。不是已经定位到硬件故障。已在世界坐标的点云也可能被错误轨迹污染；原始量测能否重新解算，需要检查更底层数据和记录过程。这里的速度是轨迹差分计算值，不是机器人真实速度。首尾距离大不是本表唯一判定依据。',sources=[R/'multi-session-20261031/session-audit.csv'])
 table(s,['录制','高度跨度/米','最大估计速度/米秒','首尾距离/米','检查结论'],audit_rows(chunk,'bad'),y=2,rowh=.55,widths=[.225,.14,.19,.145,.30],size=13)
 note(s,'异常的是保存轨迹／世界坐标记录；不能直接说雷达坏了，也未对这些期次完成原始点云重算。')
s=slide('附录｜8期高度变化需检查',kicker='26期数据逐期核对',subtitle='高度跨度＞3米是初筛提示；真实坡道、楼梯与漂移必须分开判断。',notes='8期无明显速度异常，但高度跨度超过3米。包括2026-09-14：该期已完整下载、做雷达地面校正并建图，并不因超过3米就被判为坏数据。另7期未完整建图，不能确认原因。如果实际存在坡道楼梯不能强行校平。原始高度跨度不等于地面误差或绝对精度。',sources=[R/'multi-session-20261031/session-audit.csv'])
table(s,['录制','高度跨度/米','最大估计速度/米秒','首尾距离/米','检查结论'],audit_rows(HEIGHT,'height'),y=2,rowh=.445,widths=[.225,.14,.19,.145,.30],size=12.5)
note(s,'9月14日属于“需校正且已进一步处理”；其余仅初筛，未验证相机深度、外参和完整建图质量。')
s=slide('附录｜7期未见上述严重异常的候选',kicker='26期数据逐期核对',subtitle='相对较好的候选记录；不等于无漂移，也不等于RGB-D和地图全部合格。',notes='7期没有触发速度大于5米每秒及高度跨度大于3米的本地严重提示。8月27日下午与9月11日已经完整处理，其他期次只做了轨迹和点云样本检查。三期主数据的选择还包含9月14日，后者需要高度校正。当前没有独立真值，不能把这7期叫完全好的数据。全部26期的完整轨迹/元数据已检查，只有3期完整bag在本地并建图。',sources=[R/'multi-session-20261031/session-audit.csv'])
table(s,['录制','高度跨度/米','最大估计速度/米秒','首尾距离/米','检查结论'],audit_rows(CAND,'candidate'),y=2,rowh=.49,widths=[.225,.14,.19,.145,.30],size=12.5)
note(s,'三期深入处理：8月27日15:16:38、9月11日15:15:39、9月14日11:11:54；全表均非测绘验收成绩。')
#15 appendix ownership
s=slide('附录｜哪些是DAAAM，哪些是本地工作？',kicker='方法来源与贡献边界',notes='蓝色底座保留原作者和第三方归属。部署、输入换算、bug修复、可追溯展示和记忆应用是本地工程工作。没有对照和相关工作评估之前，不应把这些都叫原创算法。LT-Mem只部分接入记忆组件与策略，未部署其完整原生感知和重建链。',sources=[R/'multi-session-20261031/README.md',R/'ltmem-integration-20261105/current/manifest.json'])
table(s,['来源','本次使用或实现'],[['DAAAM及其依赖','分割跟踪、选帧、批量DAM、Hydra/Khronos场景图'],['本地输入与工程适配','RealSense整理、估计相机位姿、时间对应、语义回填／OOM拆批'],['本地检索和应用','日期索引、中文页面、原帧证据、巡检事件账本和规则'],['LT-Mem部分组件','记忆状态／变化策略试接；未完整复现原生感知与跨期身份'],['待证明的研究贡献','跨期身份可靠性、变化判定、记忆更新质量与性能提升']],y=2,rowh=.73,widths=[.3,.7],size=16)
#16 public
s=slide('附录｜公开序列的小模型对照：单列，不混报',kicker='补充实验',subtitle='CODa seq0是一段公开录制；NaVQA是配套问题与评分任务。',notes='公开实验是额外对照，不是用户三期建图的前提。完整8213帧通过8阶段完整性，30题经两题格式重试均可解析，不是全对。是非2/4、位置12题与重建观察者参考平均差29.42米，时间9题平均误差2.59分钟，5题文字未评分。Qwen替代GPT、参考口径和硬件均不同，不是论文表1同协议成绩。',sources=[R/'local-baseline-20261105/RESULTS.md'])
table(s,['已跑内容','实际结果'],[['seq0完整输入','8,213帧，8阶段完整性通过'],['本地Qwen3-4B问答','30题可解析；其中2题格式失败后限定重试'],['答案质量','是非2/4；时间误差约2.59分钟（9题）'],['位置口径','约29.42米（12题，对观察者参考，非物体定位精度）'],['范围限制','单序列、小模型、文字5题待评；不替代论文成绩']],y=2,rowh=.72,widths=[.31,.69],size=16)
#18 demo
s=slide('附录｜所有功能从一个页面进入',kicker='演示入口与备份',notes='PPT可离线展示，不依赖隧道。现场若有网络，先在个人电脑开SSH隧道，保持终端运行，再开改进页面。先演示入口RGB深度、局部对照和证据查询，再看全段；跨期页面只展示候选与不确定，避免随机提问造成误导。若浏览器加载慢，用附带PDF和原图备份。',sources=[G/'重建改进与验证.html',G/'重建改进实测报告.md'])
text(s,.7,2.05,11.9,.6,'① 先讲输入缺口  →  ② 看局部对照  →  ③ 查原帧证据  →  ④ 说明剩余问题',21,'ink',True)
card(s,.65,3.1,12,1.2,'本地电脑建立SSH隧道','ssh -p 2222 -N -L 8766:127.0.0.1:8766 jialianzheng@10.29.0.54','white')
text(s,.8,4.65,11.9,.9,'浏览器： http://127.0.0.1:8766/guide/组会功能演示总览.html',20,'blue',True)
text(s,.8,5.65,11.9,.5,'离线备份：本PPT、同名PDF、逐页讲稿和实测报告。',20,'muted')

file=O/'DAAAM复现与私有数据建图-组会汇报.pptx';prs.save(file)
(O/'逐页讲稿与老师可能追问.md').write_text('# 组会汇报建议\n\n主讲前面的阶段进展、功能和验证，建议选讲15～20分钟；标有附录的页面按提问选用。不要逐字读表格，先讲结论，再指实际证据。\n\n'+ '\n'.join(speaker)+'''\n## 一分钟开场稿\n\n我们围绕自己的三期RealSense录制，完成了DAAAM运行环境和输入适配，补出了相机位姿，生成了三期地图，接上对象描述、日期查询和原始画面证据。过程中发现地图破碎和跨期身份不可靠，所以最近重点做了深度、位姿、融合和配准的对照验证。局部几何一致性有改善，三期精细几何候选也已生成，但整体地图质量和可靠变化判断还没有通过验收。本次重点汇报这些实际工作和验证结果，不宣称已完整复现论文。\n\n## 老师可能追问\n\n- **这么久为什么地图还不好？** 输入没有直接可用相机位姿，前期适配和功能扩展投入较多；早期未优先检查保存轨迹，走了VO弯路。现在已转向固定范围的质量验证。不能将所有缺面归给传感器，也不能把界面改版当重建提升。\n- **到底有多少是你做的？** 复用DAAAM及第三方模型；本地做数据适配、输入换算、工程修复、证据查询、部分记忆/巡检扩展及可复查对照。没有证明新的基础模型或论文级算法创新。\n- **4D做好了吗？** 有三维位置和观测时间的基础表示；跨期同物、可靠动态轨迹和状态变化仍未完成。\n- **可实时吗？** 最新完整重跑9.79FPS、建图进程13分32秒，接近10Hz输入；单卡但共享资源，不能当论文同条件。旧600帧7.80FPS为历史测试，几何-only耗时另计。\n- **外参对吗？** 已估计并做留出一致性检查，但无独立标定真值，不能保证绝对正确；时间差同理。\n- **巡检发现器材丢失了吗？** 没有已确认真实丢失。真实计数和合成规则测试分开汇报。\n- **还要多久？** 不给没有依据的完成日期。下一阶段先固定验收样本、参考和目标，再据测量结果拆分任务。\n''')
(O/'slides-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2));print(file);print('slides',len(prs.slides),'main',MAIN_SLIDES)
