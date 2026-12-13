"""Fetch pinned public models for local scene retrieval and grounded reasoning."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path('/home/jialianzheng/daaam-runtime/models')
models = [
    ('sentence-transformers/sentence-t5-xl', '92e07434e0b0e93b36dd780c47c9b48d32fbcdaa', 'sentence-t5-xl'),
    ('Qwen/Qwen3-4B', '1cfa9a7208912126459214e8b04321603b3df60c', 'Qwen3-4B'),
]
def fetch(item):
    repo, revision, name = item
    path = snapshot_download(repo, revision=revision, local_dir=root/name,
        allow_patterns=['*.json','*.safetensors','*.model','*.txt','README.md'], max_workers=3)
    (Path(path)/'download-source.json').write_text(json.dumps(dict(repo=repo, revision=revision),indent=2))
    print('Downloaded',repo,path,flush=True)
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(fetch,models))
