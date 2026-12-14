"""Launch the verified local model as a detached loopback CUDA service."""
import hashlib
import json
import os
import subprocess
from pathlib import Path
ROOT=Path('/home/jialianzheng/daaam-runtime')
OUT=ROOT/'performance-completion-20261030'
model=ROOT/'models/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf'
manifest=json.loads((model.parent/'download-verification.json').read_text())
item=next(f for f in manifest['files'] if f['path']==model.name)
h=hashlib.sha256()
with model.open('rb') as stream:
    while block:=stream.read(8*1024*1024):h.update(block)
assert model.stat().st_size==item['size'] and h.hexdigest()==item['expected_sha256']
command=[str(ROOT/'llama.cpp/build-cuda/bin/llama-server'),'-m',str(model),
         '--host','127.0.0.1','--port','8767','--alias','Qwen3-4B-Q4_K_M',
         '-ngl','99','-c','8192','--parallel','1','--jinja',
         '--chat-template-kwargs','{"enable_thinking":false}',
         '--flash-attn','on','-t','8','-b','512','-ub','256']
physical_gpu = 2
env = os.environ.copy()
env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
env['CUDA_VISIBLE_DEVICES'] = str(physical_gpu)
env['LD_LIBRARY_PATH']=str(ROOT/'llama.cpp/build-cuda/bin')+':/usr/local/cuda/lib64:'+env.get('LD_LIBRARY_PATH','')
log=OUT/'logs/local-llm-server.log'
with log.open('ab') as stream:
    process=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=stream,
                             stderr=subprocess.STDOUT,start_new_session=True)
record=dict(pid=process.pid,command=command,physical_gpu=physical_gpu,bind='127.0.0.1',port=8767,
            model_sha256=h.hexdigest(),log=str(log))
(OUT/'local-llm-service.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
