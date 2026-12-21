"""Serve the v4 viewer and optional legacy scene queries on loopback."""
import argparse
import json
import mimetypes
import os
import re
import sqlite3
import subprocess
import threading
import time
from pathlib import Path
from http.server import ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse
from online_proxy import ForwardedRequestHandler, relay as online_relay
from v4_review import DEFAULT_DB as V4_REVIEW_DB, ReviewStore, same_local_origin
from qa_service import QAService, PUBLISHED_DB as QA_DB, LOG as QA_LOG
from web_paths import PROJECT, RUNTIME_ROOT, SCENE_ROOT as ROOT

RECORDING_VIDEO_ROOT = PROJECT / 'new-system/261202-gaijin/261208-cross-session-memory/video-comparison'
LEGACY_VIDEO_ROOT = PROJECT / 'new-system/261201-episode/videos'
PROXY_VIDEO_ROOT = RUNTIME_ROOT / 'video-comparison/proxy-480p'
_PROXY_LOCKS = {}
_PROXY_LOCKS_GUARD = threading.Lock()


def ensure_proxy_video(src: Path, name: str) -> Path:
 """Build or reuse a lightweight 480p 1s-GOP proxy MP4 for smooth web scrubbing."""
 if not src.is_file():
  return src
 PROXY_VIDEO_ROOT.mkdir(parents=True, exist_ok=True)
 dst = PROXY_VIDEO_ROOT / name
 if dst.is_file() and dst.stat().st_size > 10240 and dst.stat().st_mtime >= src.stat().st_mtime:
  return dst
 with _PROXY_LOCKS_GUARD:
  lock = _PROXY_LOCKS.setdefault(name, threading.Lock())
 with lock:
  if dst.is_file() and dst.stat().st_size > 10240 and dst.stat().st_mtime >= src.stat().st_mtime:
   return dst
  tmp = PROXY_VIDEO_ROOT / f'.{name}.{os.getpid()}.{threading.get_ident()}.tmp.mp4'
  base_cmd = ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-i', str(src), '-vf', 'scale=-2:480', '-g', '30', '-keyint_min', '30', '-an', '-movflags', '+faststart']
  attempts = [
   base_cmd + ['-c:v', 'h264_nvenc', '-preset', 'p4', '-cq', '28', '-maxrate', '1800k', '-bufsize', '3600k', '-pix_fmt', 'yuv420p', str(tmp)],
   base_cmd + ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '28', '-maxrate', '1800k', '-bufsize', '3600k', '-pix_fmt', 'yuv420p', str(tmp)],
  ]
  for cmd in attempts:
   try:
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    if res.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 10240:
     os.replace(tmp, dst)
     return dst
   except Exception:
    pass
   try:
    if tmp.exists(): tmp.unlink()
   except OSError:
    pass
  return src
GUIDE_EXTENSIONS = {
 '.html', '.svg', '.png', '.md', '.drawio', '.json', '.csv', '.pdf',
 '.css', '.js', '.jpg', '.jpeg', '.webp',
}
SESSION_ID = re.compile(r'[0-9]{8}_[0-9]{6}')
# Published crops carry a content hash. The HTML and unfingerprinted frames can change.
HASHED_CROP = re.compile(r'(?:track-v4-[0-9]+|group-v4|group-extra|history-v41)-[0-9a-f]{20}\.jpg')


class ViewerServer(ThreadingHTTPServer):
    # Several cards, the selected preview and an original can arrive together.
    # Let the OS queue short bursts while the server accepts the next socket.
    request_queue_size = 64


LEGACY_RECORDING_VIDEOS = {
 '20260813_152548-legacy.mp4': 'phase1_20260813_152548.mp4',
 '20260814_094002-legacy.mp4': 'phase2_20260814_094002.mp4',
}
PAGE=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>DAAAM 历史与最新录制</title>
<style>body{font:16px system-ui,sans-serif;margin:24px;color:#19232f;background:#fafbfc}h1{margin-bottom:8px}.note{color:#536273;line-height:1.7}form{display:flex;gap:8px;flex-wrap:wrap;margin:20px 0}input,select,button{padding:10px;border:1px solid #bdc7d4;border-radius:5px;font:inherit}#question{flex:2;min-width:260px}#keywords{flex:1;min-width:150px}button{cursor:pointer;background:#eef5ff}pre{white-space:pre-wrap;font:inherit;line-height:1.7;background:white;padding:18px;border:1px solid #dde3eb}.item{padding:14px;background:white;border-bottom:1px solid #dbe3ec;line-height:1.7}.date{font-weight:bold;color:#1854a4}iframe{width:100%;height:700px;border:1px solid #dbe3ec}img{max-width:640px;width:100%}video{width:min(100%,760px)}a{color:#1854a4}</style>
<h1>DAAAM 历史与最新录制</h1><p class="note"><b>2026-11-06更新：仍为3个录制日期。</b>9月11日新增完整重跑版本：9.79 FPS、约13分32秒；本页多期检索仍使用原基线5,552条记录，尚未并入重跑对象ID。<a href="/guide/正常录制重跑.html">看重跑结果</a> · <a href="/guide/成果与版本说明.html">日期与版本说明</a> · <a href="/guide/论文式层次地图.html">三期层次图</a></p><p><a href="/guide/跨期实体记忆.html">跨期实体记忆：当前记录、历史与变化证据</a></p><p><a href="/guide/巡检记忆与异常回放.html">巡检记忆、状态历史、异常回放与模拟回访</a> · <a href="/guide/真实视频自动器材计数.html">真实视频自动器材计数</a></p><p class="note" id="periods">正在读取录制日期…</p>
<p class="note">各次地图已对齐到同一参考坐标系，保留原始日期。物体、位置与自动区域均为估计值；不同日期的相似候选尚未确认是同一物体。</p>
<form id="query"><select id="query-mode"><option value="agent">多步工具查询</option><option value="fixed">固定检索查询（对照）</option></select><select id="scope"><option value="auto">按问题识别时期</option><option value="latest">最新已录制</option><option value="history">全部历史录制</option><option value="all">全部时期对比</option></select><input id="question" value="最新录制中玻璃门在哪里？"><input id="keywords" placeholder="可选：英文对象关键词"><button>查询</button></form>
<p class="note">可试：“8月27日的玻璃门在哪里？”、“对比历史和最新录制中的花盆”、“9月11日什么时候看到棕榈树？”</p><p id="status"></p><pre id="answer">选择时期后查询，或在下方地图中切换日期。</pre>
<p class="note"><a href="/guide/流程图预览.html" target="_blank">技术流程图与逐项验证（可编辑draw.io）</a> · <a href="/guide/4D时间切片演示.html" target="_blank">实际观测时间切片演示（静态背景，非动态重建）</a></p><details><summary>本次实际工具调用记录</summary><pre id="tool-trace">选择多步工具查询后显示。</pre></details><p class="note">当前可选组合检索索引包含模型重试描述，未全部人工确认。跨期关联仍是待核验候选。<a href="/guide/跨期身份候选核对.html" target="_blank">核对跨期候选</a> · <a href="/guide/本轮实现与验证记录.md" target="_blank">本轮实现与验证记录</a></p><h2>对齐后的多时段地图</h2><iframe id="map" src="/map.html"></iframe>
<h2>检索候选与原始记录（可能无关，需核对）</h2><div id="results"></div>
<p><a href="/guide/区域命名与画面核对.html" target="_blank">9月14日七区候选名称与原始画面核对</a></p><details><summary>各期自动语义区域摘要</summary><div id="regions"></div></details><h2>对应录制画面</h2><p id="video-label" class="note">点击候选的“查看附近时刻视频”，可核对该日期的彩色录制。视频为RGB-D中导出的彩色画面。</p><video id="video" controls preload="none"></video>
<p><a href="/report" target="_blank">处理说明、雷达筛查与质量限制</a> · <a href="/height.png" target="_blank">高度漂移修正对比</a></p>
<script>
const $=id=>document.getElementById(id);let sessions=[],selected=[],pending=null;const post=d=>$('map').contentWindow.postMessage(d,location.origin);
$('map').onload=()=>{if(selected.length)post({type:'select_sessions',sessions:selected});if(pending)post(pending)};
fetch('/api/sessions').then(r=>r.json()).then(rows=>{sessions=rows;$('periods').textContent='已加载 '+rows.map(s=>s.capture_date+(s.is_latest_recording?'（最新）':'（历史）')).join('、')+'。最新仅指这些录制中的最新日期，不代表今天现场实时画面。';for(const s of rows){const o=document.createElement('option');o.value=s.session_id;o.textContent=s.capture_date;$('scope').appendChild(o);const box=document.createElement('div');box.className='item';const title=document.createElement('b');title.textContent=s.capture_date+'：'+s.regions.length+' 个自动语义区域（不等同真实房间）';box.appendChild(title);for(const r of s.regions){const p=document.createElement('p');p.textContent=r.region_id+'：'+(r.candidate_name ? r.candidate_name+'【候选，待核对】；' : '')+(r.llm_overview_zh||r.region_description);box.appendChild(p)}$('regions').appendChild(box)}});
$('scope').onchange=()=>{const v=$('scope').value;if(v==='auto')return;selected=sessions.filter(s=>v==='all'||(v==='history'&&!s.is_latest_recording)||(v==='latest'&&s.is_latest_recording)||v===s.session_id).map(s=>s.session_id);post({type:'select_sessions',sessions:selected})};
$('query').onsubmit=async e=>{e.preventDefault();$('status').textContent='正在读取所选时期的地图证据…';$('answer').textContent='正在查询…';$('results').replaceChildren();try{const response=await fetch('/api/query',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:$('question').value,search_text:$('keywords').value,scope:$('scope').value,mode:$('query-mode').value})});const a=await response.json();if(!response.ok)throw Error(a.error);$('answer').textContent=a.answer;$('tool-trace').textContent=a.tool_trace?JSON.stringify(a.tool_trace,null,2):'本次使用固定检索管线。';$('status').textContent='所选日期：'+a.date_scope.join('、')+'；服务端问答耗时 '+a.answer_elapsed_s.toFixed(2)+' 秒';selected=a.selected_sessions;post({type:'select_sessions',sessions:selected});$('results').replaceChildren();for(const o of a.candidates){const item=document.createElement('div');item.className='item';const tag=document.createElement('p');tag.className='date';tag.textContent=o.capture_date+(o.is_latest_recording?'（最新录制）':'（历史）')+' | '+o.id;item.appendChild(tag);const text=document.createElement('p');text.textContent=(o.position_supported?'估计坐标（米）：'+o.position_m.map(v=>v.toFixed(2)).join(', '):'深度超出建图范围或缺失，不能可靠定位')+'；区域：'+(o.nearest_semantic_region||'未关联')+'\n'+o.description;item.appendChild(text);for(const span of o.observation_intervals){const p=document.createElement('p');p.textContent='图中观测区间：'+span.start_local+' → '+span.end_local;item.appendChild(p)}const mark=document.createElement('button');mark.textContent='在地图标记';mark.disabled=!o.position_supported;mark.onclick=()=>{pending={type:'highlight',position:o.position_m,id:o.id};post(pending)};item.appendChild(mark);const play=document.createElement('button');play.textContent=o.nearby_frame_index===null?'回看该次录制':'查看附近时刻视频';play.onclick=()=>{const s=sessions.find(s=>s.session_id===o.session_id),v=$('video');$('video-label').textContent=o.capture_date+(o.nearby_frame_index===null?'，对象没有有效观测时间，从录制开头播放。':'，靠近该候选观测时刻；不是精确分割掩码证据。');v.src='/video/'+o.session_id+'.mp4';v.onloadedmetadata=()=>{v.currentTime=o.nearby_frame_timestamp_s===null?0:Math.max(0,o.nearby_frame_timestamp_s-s.start_unix_s);v.play().catch(()=>{})};v.load()};item.appendChild(play);const detail=document.createElement('details'),summary=document.createElement('summary');summary.textContent='查看附近时刻静态画面（需人工核对）';detail.appendChild(summary);detail.ontoggle=()=>{if(detail.open&&!detail.querySelector('img')){const img=document.createElement('img');img.loading='lazy';img.src='/frame?session='+encodeURIComponent(o.session_id)+'&index='+o.nearby_frame_index;detail.appendChild(img)}};if(o.nearby_frame_index!==null)item.appendChild(detail);$('results').appendChild(item)}}catch(err){$('status').textContent=err.message;$('answer').textContent='未生成该问题的答案：'+err.message;$('results').replaceChildren()}};
</script></html>'''
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--port', type=int, default=8768)
 p.add_argument('--index-root', type=Path, help='Legacy search index')
 p.add_argument('--static', action='store_true', help='Serve published files and v4 annotations without legacy services')
 p.add_argument('--guide-root', type=Path, default=ROOT/'technical-guide', help='Directory of published guide assets')
 p.add_argument('--v4-review-db', type=Path, default=V4_REVIEW_DB, help='Local SQLite database for v4 annotations')
 p.add_argument('--qa-db', type=Path, default=QA_DB)
 p.add_argument('--qa-log', type=Path, default=QA_LOG)
 args=p.parse_args()
 qa=QAService(args.qa_db, args.qa_log)
 guide_root=args.guide_root.expanduser().resolve()
 v4_reviews=ReviewStore(args.v4_review_db)
 if not args.static:
  import requests
  from lifelong_memory_api import MEMORY as LIFELONG_MEMORY, lifelong_get
  from local_scene_reasoner import ENDPOINT, LocalSceneReasoner
  from patrol_memory_http import patrol_get
  from patrol_memory_review import review as patrol_review
  from temporal_scene_query import TemporalSceneQuery, select_sessions
  from temporal_tool_agent import TemporalToolAgent

  engine=TemporalSceneQuery(args.index_root)
  agent=TemporalToolAgent(engine)
  reasoner=LocalSceneReasoner()
  known={session['session_id']: session for session in engine.sessions}
  lock=threading.Lock()
  review_lock=threading.Lock()
 REVIEW_261202_PATH=PROJECT/'new-system/261202-gaijin/verification/human-review.json'
 def load_review_261202():
  if REVIEW_261202_PATH.is_file():
   try:return json.loads(REVIEW_261202_PATH.read_text(encoding='utf-8'))
   except Exception:pass
  return {'updated_at':None,'path':str(REVIEW_261202_PATH),'items':{}}
 def save_review_261202(payload):
  with review_lock:
   data=load_review_261202();items=data.setdefault('items',{})
   now=time.strftime('%Y-%m-%d %H:%M:%S',time.localtime())
   if isinstance(payload.get('items'),dict):
    for k,v in payload['items'].items():
     if isinstance(v,dict) and (v.get('mark') or str(v.get('note','')).strip()):items[str(k)]={**v,'updated_at':now}
     else:items.pop(str(k),None)
   elif payload.get('id') is not None:
    oid=str(payload['id']);mark=str(payload.get('mark') or '').strip();note=str(payload.get('note') or '').strip()
    if not mark and not note:items.pop(oid,None)
    else:items[oid]={'id':oid,'mark':mark,'note':note,'name_zh':payload.get('name_zh',''),'class_name':payload.get('class_name',''),'frame':payload.get('frame'),'position':payload.get('position'),'updated_at':now}
   else:raise ValueError('review payload requires id or items')
   data['updated_at']=now;data['path']=str(REVIEW_261202_PATH);data['saved_count']=len(items)
   REVIEW_261202_PATH.parent.mkdir(parents=True,exist_ok=True)
   tmp=REVIEW_261202_PATH.with_suffix('.json.tmp')
   tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(REVIEW_261202_PATH)
   return {'ok':True,'saved_count':len(items),'updated_at':now,'path':str(REVIEW_261202_PATH)}
 class Handler(ForwardedRequestHandler):
  def send(self,data,kind='application/json',status=200,*,no_store=False):
   raw=data.encode() if isinstance(data,str) else json.dumps(data,ensure_ascii=False).encode()
   self.send_response(status)
   self.send_header('Content-Type',kind+'; charset=utf-8')
   self.send_header('Content-Length',str(len(raw)))
   if no_store:self.send_header('Cache-Control','no-store')
   self.end_headers()
   self.wfile.write(raw)
  def v4_review_request(self,*,write=False):
   if not same_local_origin(self.headers.get('Host'),self.headers.get('Origin'),self.headers.get('Sec-Fetch-Site')):
    return self.send({'error':'请通过本机页面访问标注'},status=403,no_store=True)
   try:
    if not write:
     return self.send({'reviews':v4_reviews.list()},no_store=True)
    if self.headers.get_content_type()!='application/json':
     return self.send({'error':'标注请求需要 JSON'},status=415,no_store=True)
    lengths=self.headers.get_all('Content-Length',[])
    if self.headers.get('Transfer-Encoding') or len(lengths)!=1 or not re.fullmatch(r'[0-9]{1,6}',lengths[0]):
     raise ValueError('标注请求正文大小无效')
    length=int(lengths[0])
    if not 0<length<=64000:
     raise ValueError('标注请求正文大小无效')
    body=self.rfile.read(length)
    if len(body)!=length:
     raise ValueError('标注请求正文不完整')
    annotation=v4_reviews.save(json.loads(body.decode('utf-8')))
    return self.send({'review':annotation},no_store=True)
   except (TypeError,ValueError) as exc:
    return self.send({'error':str(exc)},status=400,no_store=True)
   except TimeoutError:
    return self.send({'error':'标注请求正文未完整送达，请重试'},status=408,no_store=True)
   except (OSError,sqlite3.Error) as exc:
    self.log_error('v4 review storage: %s',exc)
    return self.send({'error':'无法访问标注存储，请检查本机服务'},status=500,no_store=True)
  def file(self,path,kind,*,frame=False):
   if not path.is_file():return self.send({'error':'not found'},status=404)
   info=path.stat()
   size=info.st_size;start,end=0,size-1;header=self.headers.get('Range');partial=False
   cache = 'private, max-age=31536000, immutable' if HASHED_CROP.fullmatch(path.name) else ('public, max-age=86400' if kind == 'video/mp4' else 'no-cache')
   tag = f'"{info.st_ino:x}-{info.st_ctime_ns:x}-{size:x}"'
   if frame or kind == 'video/mp4':
    if frame:
     cache = 'private, no-cache'
    validators = self.headers.get('If-None-Match', '').split(',')
    if not header and any(value.strip().removeprefix('W/') in ('*', tag) for value in validators):
     self.send_response(304)
     self.send_header('ETag','W/'+tag)
     self.send_header('Cache-Control',cache)
     self.end_headers()
     return
   if header:
    match=re.fullmatch(r'bytes=(\d*)-(\d*)',header)
    if not match:return self.send({'error':'invalid range'},status=416)
    a,b=match.groups()
    if a:
     start=int(a)
     if b:end=min(end,int(b))
     elif kind=='video/mp4':end=min(end,start+2*1024*1024-1)
    elif b:start=max(0,size-int(b))
    if start>end or start>=size:return self.send({'error':'range outside file'},status=416)
    partial=True
   self.send_response(206 if partial else 200);self.send_header('Content-Type',kind);self.send_header('Cache-Control',cache);self.send_header('Accept-Ranges','bytes');self.send_header('Content-Length',str(end-start+1))
   if frame or kind == 'video/mp4':self.send_header('ETag','W/'+tag)
   if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
   self.end_headers()
   try:
    chunk_size = 512*1024 if kind == 'video/mp4' else 128*1024
    with path.open('rb') as f:
     f.seek(start);remaining=end-start+1
     while remaining:
      block=f.read(min(chunk_size,remaining))
      if not block:break
      self.wfile.write(block);remaining-=len(block)
   except (BrokenPipeError,ConnectionResetError):pass
  def do_GET(self):
   parsed = urlparse(self.path)
   path = parsed.path
   if path.startswith('/api/qa/'):return qa.handle(self)
   if path=='/api/v4/reviews':return self.v4_review_request()
   if args.static and (path=='/online' or path.startswith(('/api/', '/online/'))):
    return self.send({'error':'legacy services are disabled in static mode'},status=503)
   if self.path.startswith('/online/') or self.path=='/online':return online_relay(self)
   if path=='/api/lifelong/evidence':
    try:
     query=parse_qs(parsed.query)
     return self.file(LIFELONG_MEMORY.evidence(query.get('observation_id',[''])[0],query.get('kind',['context'])[0]),'image/jpeg')
    except ValueError as e:return self.send({'error':str(e)},status=400)
   if path=='/api/lifelong/crop':
    try:return self.file(LIFELONG_MEMORY.crop(parse_qs(parsed.query).get('observation_id',[''])[0]),'image/jpeg')
    except (ValueError,KeyError) as exc:return self.send({'error':str(exc)},status=400)
   if path.startswith('/api/lifelong/'):
    try:return self.send(lifelong_get(path,parse_qs(parsed.query)))
    except (ValueError,KeyError) as exc:return self.send({'error':str(exc)},status=400)
   if path.startswith('/api/patrol/'):
    try:return self.send(patrol_get(path,parse_qs(parsed.query)))
    except (ValueError,KeyError) as exc:return self.send({'error':str(exc)},status=400)
   if path.startswith('/guide/'):
    name = unquote(path[len('/guide/'):])
    asset = Path(name)
    if asset.name != name or asset.suffix.lower() not in GUIDE_EXTENSIONS:
     return self.send({'error':'not found'},status=404)
    kind='text/plain' if name.endswith('.md') else 'application/xml' if name.endswith('.drawio') else mimetypes.guess_type(name)[0] or 'application/octet-stream'
    # Older guide directories only link qa.html. Keep the QA bundle usable
    # there and in a clean checkout without republishing the main map.
    if name in {'qa.html','qa.css','qa.js','qa_map.js'} and not (guide_root/name).is_file():
     return self.file(Path(__file__).with_name(name),kind)
    return self.file(guide_root/name,kind)
   if path in ('/', '/index.html'):
    entry='latest.html' if args.static and (guide_root/'latest.html').is_file() else 'index.html'
    return self.file(guide_root/entry,'text/html; charset=utf-8')
   if path=='/map.html':return self.file(ROOT/'temporal-map.html','text/html; charset=utf-8')
   if path=='/height.png':return self.file(ROOT/'height-drift-comparison.png','image/png')
   if path=='/report':return self.file(ROOT/'README.md','text/plain; charset=utf-8')
   if path=='/api/review-261202':return self.send(load_review_261202())
   if path=='/api/sessions':return self.send(engine.sessions)
   if path=='/api/implementation-status':return self.file(RUNTIME_ROOT/'improvements-20261102/status.json','application/json; charset=utf-8')
   if path=='/api/status':
    try:ready=requests.get(ENDPOINT+'/health',timeout=1).status_code==200
    except requests.RequestException:ready=False
    return self.send(dict(retrieval='ready',local_llm_ready=ready,local_llm_model='Qwen3-4B-Q4_K_M',mode='temporal_with_read_only_tools',agent_available=True,index_root=str(engine.index_root),retrieval_features=engine.feature_report,records=len(engine.rows),sessions=list(known),latest_recorded_date=engine.sessions[-1]['capture_date']))
   if path.startswith('/recording-video/'):
    name=path[len('/recording-video/'):]
    mounted_root=RUNTIME_ROOT/'video-comparison'
    if name=='recordings.json':
     manifest=mounted_root/name
     return self.file(manifest if manifest.is_file() else RECORDING_VIDEO_ROOT/name,'application/json')
    use_proxy=name.startswith('proxy/')
    if use_proxy:
     name=name[len('proxy/'):]
    if name in LEGACY_RECORDING_VIDEOS:
     filename=LEGACY_RECORDING_VIDEOS[name]
     video=mounted_root/'legacy'/filename
     src=video if video.is_file() else LEGACY_VIDEO_ROOT/filename
     return self.file(ensure_proxy_video(src,name) if use_proxy else src,'video/mp4')
    if name.endswith('.mp4') and SESSION_ID.fullmatch(name[:-4]):
     video=mounted_root/'media'/name
     src=video if video.is_file() else RECORDING_VIDEO_ROOT/'media'/name
     return self.file(ensure_proxy_video(src,name) if use_proxy else src,'video/mp4')
    return self.send({'error':'not found'},status=404)
   if path.startswith('/video/'):
    name = path[len('/video/'):]
    if name.endswith('.mp4'):
     name = name[:-4]
    valid_session = SESSION_ID.fullmatch(name) if args.static else name in known
    if valid_session:
     return self.file(ROOT/'videos'/(name+'.mp4'),'video/mp4')
   if path=='/frame':
    query = parse_qs(parsed.query)
    name = query.get('session',[''])[0]
    idx = query.get('index',[''])[0]
    valid_session = SESSION_ID.fullmatch(name) if args.static else name in known
    if valid_session and re.fullmatch(r'[0-9]{1,8}', idx) and (args.static or int(idx) < known[name]['frames']):
     return self.file(ROOT/'datasets'/name/'rgb'/f'{int(idx):06d}.png','image/png',frame=True)
   return self.send({'error':'not found'},status=404)
  def do_POST(self):
   if self.path.startswith('/api/qa/'):return qa.handle(self,write=True)
   if self.path=='/api/v4/reviews':return self.v4_review_request(write=True)
   if args.static:return self.send({'error':'legacy services are disabled in static mode'},status=503)
   if self.path.startswith('/online/') or self.path=='/online':return online_relay(self)
   if self.path=='/api/review-261202':
    try:
     length=int(self.headers.get('Content-Length','0'))
     if not 0<length<=500000:raise ValueError('invalid review payload size')
     return self.send(save_review_261202(json.loads(self.rfile.read(length))))
    except Exception as exc:return self.send({'error':str(exc)},status=400)
   if self.path=='/api/patrol/review':
    try:
     if self.headers.get('X-Patrol-Review')!='explicit-local-review' or self.headers.get('Content-Type','').split(';')[0]!='application/json':raise ValueError('explicit local JSON review required')
     length=int(self.headers.get('Content-Length','0'))
     if not 0<length<=8000:raise ValueError('invalid review request size')
     return self.send(patrol_review(json.loads(self.rfile.read(length))))
    except (ValueError,KeyError,TypeError) as exc:return self.send({'error':str(exc)},status=400)
   if self.path!='/api/query':return self.send({'error':'not found'},status=404)
   try:
    length=int(self.headers.get('Content-Length','0'))
    if not 0<length<=16000:raise ValueError('invalid request size')
    payload=json.loads(self.rfile.read(length));question=str(payload.get('question','')).strip();search=str(payload.get('search_text') or '').strip();scope=str(payload.get('scope','auto'))
    if not question or len(question)>2000:raise ValueError('请输入问题，最多2000字')
    query_mode=payload.get('mode','fixed')
    if query_mode not in ['fixed','agent']:raise ValueError('Unknown query mode')
    if query_mode=='agent':
     with lock:result=agent.answer(question,scope)
     return self.send(result)
    with lock:
     started=time.monotonic();selected=select_sessions(question,engine.sessions,scope);dates=[s['capture_date'] for s in engine.sessions if s['session_id'] in selected]
     result=dict(selected_sessions=selected,date_scope=dates,candidates=[],latest_recorded_date=engine.sessions[-1]['capture_date'])
     if any(w in question for w in ['几楼','第几层','经纬度','经度','纬度']):answer='地图没有经验证的楼层编号或地理经纬度信息，无法回答。'
     elif any(w in question for w in ['有哪些时期','哪些日期','几次录制']):answer='已加载日期：'+', '.join(s['capture_date'] for s in engine.sessions)+'。最新录制不是今天现场的实时画面。'
     elif any(w in question for w in ['有哪些区域','区域总结','区域摘要','几个房间']):answer='自动语义区域不等于真实房间。\n'+'\n'.join(s['capture_date']+'：'+str(len(s['regions']))+'个区域。\n'+'\n'.join(r['region_id']+'：'+(r.get('candidate_name','')+'【候选，待核对】；' if r.get('candidate_name') else '')+(r.get('llm_overview_zh') or r['region_description']) for r in s['regions']) for s in engine.sessions if s['session_id'] in selected)
     elif any(w in question for w in ['停留多久','待了多久','待多久']):answer='尚未验证机器人进入/离开区域的时间，不能把物体观测区间当作停留时长。'
     else:
      if not search:search=reasoner.generate('Extract only the requested object/entity search phrase in English. Omit all dates, current/history words and question words. Return only the phrase. Example: 玻璃门在哪里 -> glass door.',{'question':question},60).split('\n')[0].strip()
      result=engine.answer(question,search,scope);chosen=[]
      for name in selected:
       pool=[o for o in result['candidates'] if o['session_id']==name];ids,_=reasoner.select_evidence('Find records actually depicting '+search,pool,2);chosen.extend(o for o in pool if o['id'] in ids)
      result['selected_evidence_ids']=[o['id'] for o in chosen]
      answer='所选录制日期：'+', '.join(dates)+'。最新日期仅指已录制数据，非今天实时画面。\n'
      if not chosen:answer+='这些候选没有提供可验证的匹配描述，不据此断言物体存在。'
      else:
       answer+='以下日期、对象编号、位置和时间直接读取记录；中文外观为本地模型翻译：\n'
       for o in chosen:
        translated=reasoner.generate('仅把description忠实翻译为中文，不添加日期、历史、现在、位置、变化或相同身份的判断。只输出外观翻译。',{'description':o['description']},150)
        answer+=o['capture_date']+('（最新录制）' if o['is_latest_recording'] else '（历史录制）')+' 外观：'+translated+'\n'
        answer+=o['capture_date']+' | '+o['id']+' | '+('估计坐标（米）'+str([round(x,2) for x in o['position_m']]) if o.get('position_supported') else '深度超出范围或缺失，不能可靠定位')+' | '+o['description']+'\n'
        if o['observation_intervals']:answer+='观测区间（图记录或逐帧跟踪记录）：'+'；'.join(x['start_local']+' 至 '+x['end_local'] for x in o['observation_intervals'])+'\n'
        else:answer+='仅能确定录制日期，原生图缺少有效对象观测区间。\n'
       if len(selected)>1:answer+='\n跨日期候选尚未确认是同一物体，不能据此断定新增、消失或移动。'
      result['local_llm_metrics']=reasoner.last_metrics
     result['answer']=answer;result['answer_elapsed_s']=time.monotonic()-started
    self.send(result)
   except Exception as exc:self.send({'error':str(exc)},status=400)
 with ViewerServer(('127.0.0.1', args.port), Handler) as server:
  mode='Static' if args.static else 'Temporal'
  print(f'{mode} scene service: http://127.0.0.1:{server.server_port}', flush=True)
  server.serve_forever()
if __name__=='__main__':main()
