"""Start local inference and map querying; both children survive shell closure."""
import json
import subprocess
import sys
import time
from pathlib import Path
import requests
ROOT=Path('/home/jialianzheng/daaam-runtime/performance-completion-20261030')
def healthy(url):
    try:return requests.get(url,timeout=2).status_code==200
    except requests.RequestException:return False
if not healthy('http://127.0.0.1:8767/health'):
    subprocess.run([sys.executable,str(Path(__file__).with_name('start_local_scene_llm.py'))],check=True)
    for _ in range(60):
        if healthy('http://127.0.0.1:8767/health'):break
        time.sleep(1)
    else:raise RuntimeError('Local inference failed to start; check logs/local-llm-server.log')
if not healthy('http://127.0.0.1:8766/api/status'):
    temporal=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/temporal-service.json').exists()
    script='serve_temporal_scene.py' if temporal else 'serve_scene_queries.py'
    command=[sys.executable,'-u',str(Path(__file__).with_name(script))]+(['--port','8766'] if temporal else [])
    combined=Path('/home/jialianzheng/daaam-runtime/improvements-20261102/multimodal-index')
    if temporal and (combined/'report.json').exists():command+=['--index-root',str(combined)]
    with (ROOT/'logs/query-service.log').open('ab') as stream:
        process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=stream,
            stderr=subprocess.STDOUT,start_new_session=True)
    (ROOT/'query-service.json').write_text(json.dumps(dict(pid=process.pid,command=command,
        bind='127.0.0.1',port=8766),indent=2))
    for _ in range(60):
        if healthy('http://127.0.0.1:8766/api/status'):break
        time.sleep(1)
    else:raise RuntimeError('Scene service failed to start; check logs/query-service.log')
print(requests.get('http://127.0.0.1:8766/api/status',timeout=3).json())
