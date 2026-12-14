"""Explicit one-way README snapshot sync; no model/data modification or auto watcher."""
import hashlib,posixpath,re
from pathlib import Path
R=Path('/home/jialianzheng/daaam-runtime');source=R/'multi-session-20261031/README.md';guide=R/'DAAAM完整流程与地图查看指南.md';s=source.read_text();g=guide.read_text()
def relative_copy(text,base,demote=2):
 def replace(m):
  target=m.group(2)
  if target.startswith(('/', '#')) or re.match(r'^[A-Za-z][A-Za-z0-9+.-]*:',target):return m.group(0)
  return '['+m.group(1)+']('+posixpath.normpath(base+'/'+target)+')'
 text=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',replace,text)
 return re.sub(r'^(#{1,4}) ',lambda m:'#'*min(6,len(m.group(1))+demote)+' ',text,flags=re.M)
begin='<!-- MULTI_SESSION_README_SNAPSHOT_BEGIN -->';end='<!-- MULTI_SESSION_README_SNAPSHOT_END -->';copy=relative_copy(s,'multi-session-20261031');assert g.count(begin)==g.count(end)==1
before,rest=g.split(begin,1);_,after=rest.split(end,1);digest=hashlib.sha256(s.encode()).hexdigest();before=re.sub(r'源文件SHA256：`[a-f0-9]+`','源文件SHA256：`'+digest+'`',before);g=before+begin+'\n'+copy+'\n'+end+after
tech=R/'multi-session-20261031/technical-guide/技术流程与逐项验证指南.md';tb='<!-- TECHNICAL_GUIDE_BEGIN -->';te='<!-- TECHNICAL_GUIDE_END -->'
if tech.exists() and tb in g:
 assert g.count(tb)==g.count(te)==1;a,rest=g.split(tb,1);_,b=rest.split(te,1);g=a+tb+'\n'+relative_copy(tech.read_text(),'multi-session-20261031/technical-guide')+'\n'+te+b
gap=R/'multi-session-20261031/technical-guide/4D与论文差异说明.md';gb='<!-- FOUR_D_GAP_BEGIN -->';ge='<!-- FOUR_D_GAP_END -->'
if gap.exists() and gb in g:
 assert g.count(gb)==g.count(ge)==1;a,rest=g.split(gb,1);_,b=rest.split(ge,1);g=a+gb+'\n'+relative_copy(gap.read_text(),'multi-session-20261031/technical-guide')+'\n'+ge+b
road=R/'multi-session-20261031/technical-guide/差距解决路线与论文式图说明.md';rb='<!-- REPRODUCTION_ROADMAP_BEGIN -->';re_='<!-- REPRODUCTION_ROADMAP_END -->'
if road.exists():
 if rb not in g:g+='\n\n## 17. 五类差距解决路线、八页流程图与论文式结果图（2026-11-02）\n\n'+rb+'\n'+re_+'\n'
 assert g.count(rb)==g.count(re_)==1;a,rest=g.split(rb,1);_,b=rest.split(re_,1);g=a+rb+'\n'+relative_copy(road.read_text(),'multi-session-20261031/technical-guide')+'\n'+re_+b
impl=R/'improvements-20261102/README.md';ib='<!-- IMPROVEMENTS_IMPLEMENTATION_BEGIN -->';ie='<!-- IMPROVEMENTS_IMPLEMENTATION_END -->'
if impl.exists():
 if ib not in g:g+='\n\n## 18. 五类差距的实际实现、测试与资源记录（2026-11-02）\n\n'+ib+'\n'+ie+'\n'
 assert g.count(ib)==g.count(ie)==1;a,rest=g.split(ib,1);_,b=rest.split(ie,1);g=a+ib+'\n'+relative_copy(impl.read_text(),'improvements-20261102')+'\n'+ie+b
patrol=R/'patrol-memory-20261102/README.md';pb='<!-- PATROL_MEMORY_IMPLEMENTATION_BEGIN -->';pe='<!-- PATROL_MEMORY_IMPLEMENTATION_END -->'
if patrol.exists():
 if pb not in g:g+='\n\n## 19. 巡检记忆、数量异常与回放实施记录（2026-11-02）\n\n'+pb+'\n'+pe+'\n'
 assert g.count(pb)==g.count(pe)==1;a,rest=g.split(pb,1);_,b=rest.split(pe,1);g=a+pb+'\n'+relative_copy(patrol.read_text(),'patrol-memory-20261102')+'\n'+pe+b

fire=R/'fire-vision-20261103/README.md';fb='<!-- REAL_FIRE_VISION_BEGIN -->';fe='<!-- REAL_FIRE_VISION_END -->'
if fire.exists():
 if fb not in g:g+='\n\n## 20. 真实视频器材检测、跟踪与跨期计数（2026-11-03）\n\n'+fb+'\n'+fe+'\n'
 assert g.count(fb)==g.count(fe)==1;a,rest=g.split(fb,1);_,b=rest.split(fe,1);g=a+fb+'\n'+relative_copy(fire.read_text(),'fire-vision-20261103')+'\n'+fe+b

attribution=R/'DAAAM来源与功能差异.md';ab='<!-- DAAAM_ATTRIBUTION_BEGIN -->';ae='<!-- DAAAM_ATTRIBUTION_END -->'
if attribution.exists():
 if ab not in g:g+='\n\n## 21. DAAAM记忆差异、功能与来源归属（2026-11-03）\n\n'+ab+'\n'+ae+'\n'
 assert g.count(ab)==g.count(ae)==1;a,rest=g.split(ab,1);_,b=rest.split(ae,1);g=a+ab+'\n'+relative_copy(attribution.read_text(),'.')+'\n'+ae+b

benchmark=R/'navqa-table1-20261103/README.md';nb='<!-- ORIGINAL_NAVQA_BEGIN -->';ne='<!-- ORIGINAL_NAVQA_END -->'
if benchmark.exists():
 if nb not in g:g+='\n\n## 22. 原始NaVQA表1实验准备与实跑（2026-11-03）\n\n'+nb+'\n'+ne+'\n'
 assert g.count(nb)==g.count(ne)==1;a,rest=g.split(nb,1);_,b=rest.split(ne,1);g=a+nb+'\n'+relative_copy(benchmark.read_text(),'navqa-table1-20261103')+'\n'+ne+b

teacher=R/'给老师的阶段汇报-20261103.md';vb='<!-- TEACHER_REPORT_BEGIN -->';ve='<!-- TEACHER_REPORT_END -->'
if teacher.exists():
 if vb not in g:g+='\n\n## 23. 给老师的阶段汇报与DAAAM基础扩展流程图（2026-11-03）\n\n'+vb+'\n'+ve+'\n'
 assert g.count(vb)==g.count(ve)==1;a,rest=g.split(vb,1);_,b=rest.split(ve,1);g=a+vb+'\n'+relative_copy(teacher.read_text(),'.')+'\n'+ve+b

runtime_audit=R/'4d-runtime-audit-20261104/README.md';xb='<!-- FOUR_D_RUNTIME_AUDIT_BEGIN -->';xe='<!-- FOUR_D_RUNTIME_AUDIT_END -->'
if runtime_audit.exists():
 if xb not in g:g+='\n\n## 24. 4D能力、静态跟踪路径与实时性诊断（2026-11-04）\n\n'+xb+'\n'+xe+'\n'
 assert g.count(xb)==g.count(xe)==1;a,rest=g.split(xb,1);_,b=rest.split(xe,1);g=a+xb+'\n'+relative_copy(runtime_audit.read_text(),'4d-runtime-audit-20261104')+'\n'+xe+b

flow=R/'multi-session-20261031/technical-guide/当前输入数据处理流程说明.md';qb='<!-- INPUT_DATAFLOW_BEGIN -->';qe='<!-- INPUT_DATAFLOW_END -->'
if flow.exists():
 if qb not in g:g+='\n\n## 27. 当前私有数据输入处理流程、雷达与相机位姿（2026-11-05）\n\n'+qb+'\n'+qe+'\n'
 assert g.count(qb)==g.count(qe)==1;a,rest=g.split(qb,1);_,b=rest.split(qe,1);g=a+qb+'\n'+relative_copy(flow.read_text(),'multi-session-20261031/technical-guide')+'\n'+qe+b

intro=R/'multi-session-20261031/technical-guide/从一张照片看懂输入与跨期记忆.md';zb='<!-- SIMPLE_INPUT_GUIDE_BEGIN -->';ze='<!-- SIMPLE_INPUT_GUIDE_END -->'
if intro.exists():
 if zb not in g:g+='\n\n## 28. 不用公式理解输入、序列与跨期记忆（2026-11-05）\n\n'+zb+'\n'+ze+'\n'
 assert g.count(zb)==g.count(ze)==1;a,rest=g.split(zb,1);_,b=rest.split(ze,1);g=a+zb+'\n'+relative_copy(intro.read_text(),'multi-session-20261031/technical-guide')+'\n'+ze+b

# Correct earlier copied section-13 relative links only when unambiguous files exist in this experiment.
def fix_earlier(m):
 target=m.group(2)
 if target.startswith(('/', '#','multi-session-')) or re.match(r'^[A-Za-z][A-Za-z0-9+.-]*:',target):return m.group(0)
 if not (R/target.split('#')[0]).exists() and (R/'multi-session-20261031'/target.split('#')[0]).exists():return '['+m.group(1)+'](multi-session-20261031/'+target+')'
 return m.group(0)
head,tail=g.split('## 14.',1);g=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',fix_earlier,head)+'## 14.'+tail
guide.write_text(g);assert g.split(begin+'\n',1)[1].split('\n'+end,1)[0]==copy;print('README full snapshot synchronized; SHA256',digest)
