"""Expose every native draw.io page independently and add an explicit page directory."""
from pathlib import Path
import xml.etree.ElementTree as E,copy,json,html
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/technical-guide');source=E.parse(R/'DAAAM当前技术流程.drawio').getroot();rows=[]
for i,d in enumerate(source.findall('diagram'),1):
 key=d.get('id');name=key+'.drawio';root=E.Element('mxfile',host='app.diagrams.net',type='device',version='24.7.17');root.append(copy.deepcopy(d));E.ElementTree(root).write(R/name,encoding='utf-8',xml_declaration=True);rows.append(dict(number=i,id=key,title=d.get('name'),file=name));assert len(E.parse(R/name).getroot().findall('diagram'))==1
(R/'independent-pages.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
p=R/'流程图预览.html';s=p.read_text();start='<!-- PAGE_DIRECTORY_BEGIN -->';end='<!-- PAGE_DIRECTORY_END -->'
if start in s:s=s.split(start)[0]+s.split(end,1)[1]
block=start+'<section><h2>本轮新增：真实结果的论文式展示</h2><p><a href="论文式展示图.png">查看高清图</a> · <a href="论文式展示图.drawio" download>编辑展示图</a> · <a href="论文式层次地图.html">旋转三维层次地图</a> · <a href="差距解决路线与论文式图说明.md">五类差距解决路线及图解</a></p><a href="论文式展示图.png"><img src="论文式展示图.png" alt="真实数据论文式展示"></a></section><section><h2>文件内确有8页：直接选一张查看或编辑</h2><p>总draw.io文件一次只显示一个页面。可用画布底部页签切换；看不到页签时，直接下载下表的单页文件。</p><table style="width:100%;border-collapse:collapse">'+''.join('<tr><td style="padding:12px;border-bottom:1px solid #dde3ec">'+str(r['number'])+' · '+html.escape(r['title'])+'</td><td><a href="'+r['id']+'.png">看图</a> · <a href="'+r['file']+'" download>下载此页draw.io</a></td></tr>' for r in rows)+'</table></section>'+end
idx=s.index('<section>');s=s[:idx]+block+s[idx:];p.write_text(s);print('8 independent editable files and page directory exported')
