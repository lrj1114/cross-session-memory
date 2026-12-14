"""Loopback-only scene explorer with semantic retrieval and optional local RAG."""
import argparse
import json
import threading
import time
import requests
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from query_scene import SceneQuery, ROOT
from local_scene_reasoner import MODEL_PATH, ENDPOINT

def local_model_ready():
    if not (MODEL_PATH/'download-verification.json').exists():return False
    try:return requests.get(ENDPOINT+'/health',timeout=1).status_code==200
    except requests.RequestException:return False

PAGE='''<!doctype html><meta charset="utf-8"><title>DAAAM 语义地图</title>
<style>body{font:16px sans-serif;margin:24px;color:#222}input{padding:10px;width:38%}button{padding:10px}pre{white-space:pre-wrap}iframe{width:100%;height:650px;border:1px solid #ddd}.item{padding:12px;border-bottom:1px solid #ddd}</style>
<h1>DAAAM 语义地图与检索</h1><p>对象、区域及位置均为算法估计，尚未经过人工精度验收。自动区域不等同于真实房间；建筑节点是场景容器。</p>
<form id="q"><input id="question" placeholder="问题，例如：玻璃门在哪里？" value="玻璃门在哪里？"><input id="keywords" placeholder="可选：英文检索关键词，例如 glass door"><button>查询地图</button></form>
<p id="status"></p><pre id="answer"></pre><h2>检索候选（可能无关，需核对）</h2><div id="results"></div><iframe src="/map.html"></iframe>
<h2>区域摘要</h2><div id="regions"></div>
<script>
const show=(id,t)=>document.getElementById(id).textContent=t;
fetch('/api/regions').then(r=>r.json()).then(rows=>{for(const r of rows){const e=document.createElement('p');e.textContent=r.region_id+'：'+(r.llm_overview_zh || r.region_description);document.getElementById('regions').appendChild(e)}});
document.getElementById('q').onsubmit=async(e)=>{e.preventDefault();show('status','正在检索已有地图…');try{const r=await fetch('/api/query',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:document.getElementById('question').value,search_text:document.getElementById('keywords').value})});const a=await r.json();if(!r.ok)throw Error(a.error);show('answer',a.answer);show('status',a.answer_mode+'；检索耗时 '+(a.answer_elapsed_s ?? a.elapsed_s).toFixed(2)+' 秒');const box=document.getElementById('results');box.replaceChildren();for(const o of a.candidates){let d=document.createElement('div');d.className='item';d.textContent=o.id+' | 坐标（米） '+o.position_m.map(x=>x.toFixed(2)).join(', ')+' | '+o.description;box.appendChild(d)}}catch(e){show('status',e.message)}};
</script>'''

def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8766)
    args=p.parse_args()
    graph=ROOT/'semantics/clustered_dsg_with_summaries.json'
    engine=SceneQuery(graph_path=graph)
    lock=threading.Lock();reasoner=None
    class Handler(BaseHTTPRequestHandler):
        def send(self,data,kind='application/json',status=200):
            content=data.encode() if isinstance(data,str) else json.dumps(data,ensure_ascii=False).encode()
            self.send_response(status);self.send_header('Content-Type',kind+'; charset=utf-8');self.send_header('Content-Length',str(len(content)));self.end_headers();self.wfile.write(content)
        def do_GET(self):
            path=urlparse(self.path).path
            if path=='/':return self.send(PAGE,'text/html')
            if path=='/map.html':return self.send((ROOT/'semantics/map-viewer.html').read_text(),'text/html')
            if path=='/api/regions':return self.send(json.loads((ROOT/'semantics/region_summaries.json').read_text()))
            if path=='/api/status':return self.send({'retrieval':'ready','local_llm_ready':local_model_ready(),'local_llm_model':'Qwen3-4B-Q4_K_M','endpoint':ENDPOINT})
            return self.send({'error':'not found'},status=404)
        def do_POST(self):
            nonlocal reasoner
            if self.path!='/api/query':return self.send({'error':'not found'},status=404)
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=16000:raise ValueError('invalid request size')
                payload=json.loads(self.rfile.read(length));question=str(payload.get('question','')).strip()
                search=str(payload.get('search_text') or '').strip()
                if not question or len(question)>2000:raise ValueError('question required, max 2000 characters')
                if any(word in question.lower() for word in ['几楼','楼层编号','第几层','经度','纬度','latitude','longitude','floor number']):
                    return self.send(dict(answer='当前地图没有经过验证的楼层编号或地理经纬度信息，无法回答这个问题。',
                        answer_mode='地图缺少该字段',candidates=[],elapsed_s=0,answer_elapsed_s=0))
                if any(word in question for word in ['有哪些区域','几个区域','几个房间','区域摘要','区域总结']):
                    regions=json.loads((ROOT/'semantics/region_summaries.json').read_text())
                    text=f'当前有 {len(regions)} 个自动聚类语义区域，不能据此认定真实房间数量。\n'+'\n'.join(
                        r['region_id']+'：'+(r.get('llm_overview_zh') or r['region_description']) for r in regions)
                    return self.send(dict(answer=text,answer_mode='读取区域及已有摘要',candidates=[],elapsed_s=0,answer_elapsed_s=0))
                with lock:
                    started=time.monotonic()
                    ready=local_model_ready()
                    if ready:
                        if reasoner is None:
                            from local_scene_reasoner import LocalSceneReasoner
                            reasoner=LocalSceneReasoner()
                        if not search and not question.isascii():
                            search=reasoner.generate('Translate this question into a short English object-search phrase. Return only English words, no explanation.',{'question':question},48).strip().split('\n')[0]
                    answer=engine.answer(question,search or question)
                    if ready:
                        ids,raw=reasoner.select_evidence(question+'\nEnglish search: '+(search or question),answer['candidates'])
                        answer['model_selection_raw']=raw
                        selected=[o for o in answer['candidates'] if o['id'] in ids]
                        if selected:
                            explanation=reasoner.explain_evidence(question,selected)
                            answer['answer']=explanation+'\n\n以下事实直接读取地图（未经人工确认）：\n'+'\n'.join(f"{o['id']}，坐标（米）{[round(x,2) for x in o['position_m']]}；关联语义区域 {o.get('nearest_semantic_region') or '暂无'}；{o['description']}" for o in selected)
                            answer['selected_evidence_ids']=[o['id'] for o in selected]
                        else:
                            answer['answer']='语言模型未选出可验证的候选。下方保留语义检索结果供检查，不据此断言物体存在。'
                        answer['answer_mode']='本地 Qwen3-4B 依据检索证据回答，位置与区域从地图读取'
                        answer['local_llm_metrics']=reasoner.last_metrics
                    answer['answer_elapsed_s']=time.monotonic()-started
                self.send(answer)
            except Exception as e:self.send({'error':str(e)},status=400)
    print(f'Scene query service: http://127.0.0.1:{args.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()

if __name__=='__main__':main()
