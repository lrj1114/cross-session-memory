"""Resume parallel HTTP range downloads of public DAM weights, then verify SHA256."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import subprocess
from pathlib import Path
import time
import requests
import argparse

parser=argparse.ArgumentParser()
parser.add_argument('--repo',required=True)
parser.add_argument('--revision',required=True)
parser.add_argument('--name',required=True)
parser.add_argument('--mirror',default='huggingface.co')
parser.add_argument('--workers',type=int,default=16)
parser.add_argument('--include-file',help='Download only this exact repository path')
args=parser.parse_args()
args.clip=False
REPO=args.repo
REV=args.revision
ROOT=Path('/home/jialianzheng/daaam-runtime/models')/args.name
PARTS=Path('/home/jialianzheng/daaam-runtime/download-parts')/(args.name+'-4MiB-mirror')
BLOCK=4*1024*1024

def fetch_json(url):
    for attempt in range(8):
        try:
            r=requests.get(url,timeout=30);r.raise_for_status();return r.json()
        except requests.RequestException:
            if attempt==7:raise
            time.sleep(2)

if args.clip:
    entries=[dict(type='file',path='ViT-B-16.pt',size=350837078,
                  lfs={'oid':'5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'},
                  url='https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt')]
else:
    entries = fetch_json(f'https://huggingface.co/api/models/{REPO}/tree/{REV}?recursive=true')
files = [f for f in entries if f['type']=='file' and
         ((f['path']==args.include_file) if args.include_file else
          (f['path'].endswith(('.safetensors','.json','.txt','.model')) and not f['path'].startswith(('onnx/','openvino/'))))]
if not files:raise RuntimeError('No selected files found')
PARTS.mkdir(parents=True,exist_ok=True)
(PARTS/'manifest.json').write_text(json.dumps(files,indent=2))
if args.clip:
    seed=Path('/home/jialianzheng/daaam-runtime/models/ViT-B-16.pt')
    if seed.exists():
        with seed.open('rb') as src:
            for start in range(0,seed.stat().st_size,BLOCK):
                target=PARTS/'ViT-B-16.pt'/f'{start:012d}.part'
                target.parent.mkdir(parents=True,exist_ok=True)
                data=src.read(BLOCK)
                if not target.exists():target.write_bytes(data)

def download_part(entry, start, end):
    name=entry['path']; path=PARTS/name/f'{start:012d}.part'
    path.parent.mkdir(parents=True,exist_ok=True)
    expected=end-start+1
    if path.exists() and path.stat().st_size==expected:return path
    for attempt in range(12):
        incoming=path.with_suffix('.requesting')
        received=incoming.stat().st_size if incoming.exists() else 0
        if received==expected:
            os.replace(incoming,path);return path
        if received>expected:raise RuntimeError('Oversized partial response')
        offset=start+received
        host=['modelscope.cn','hf-mirror.com','huggingface.co'][attempt%3]
        if host=='modelscope.cn':
            url=f'https://modelscope.cn/models/{REPO}/resolve/master/{name}?chunk={offset}'
        else:
            url=f'https://{host}/{REPO}/resolve/{REV}/{name}?chunk={offset}'
        try:
            # ModelScope is directly reachable here; proxying its CDN can be
            # orders of magnitude slower. Other hosts retain configured proxy.
            session=requests.Session()
            session.trust_env=(host!='modelscope.cn')
            response=session.get(url,headers={'Range':f'bytes={offset}-{end}'},stream=True,timeout=(10,60))
            response.raise_for_status()
            if response.headers.get('Content-Range') != f'bytes {offset}-{end}/{entry["size"]}':
                response.close();raise RuntimeError('Wrong Content-Range')
            with incoming.open('ab') as out:
                for chunk in response.iter_content(256*1024):out.write(chunk)
            response.close()
            if incoming.stat().st_size!=expected:raise RuntimeError('Short response')
            os.replace(incoming,path)
            return path
        except (requests.RequestException,RuntimeError) as e:
            if attempt==11:raise
            print(f'Retry {start} via {host}: {type(e).__name__}',flush=True)
            time.sleep(1)

tasks=[]
large=[]
for entry in files:
    dest=ROOT/entry['path']
    dest.parent.mkdir(parents=True,exist_ok=True)
    if entry['size']<1024*1024:
        if not dest.exists() or dest.stat().st_size!=entry['size']:
            for attempt in range(8):
                try:
                    r=requests.get(f'https://{args.mirror}/{REPO}/resolve/{REV}/{entry["path"]}',timeout=30)
                    r.raise_for_status();assert len(r.content)==entry['size'];dest.write_bytes(r.content);break
                except (requests.RequestException,AssertionError):
                    if attempt==7:raise
                    time.sleep(2)
        continue
    large.append(entry)
    if dest.exists() and dest.stat().st_size==entry['size']:
        continue
    for start in range(0,entry['size'],BLOCK):
        tasks.append((entry,start,min(start+BLOCK,entry['size'])-1))
print(f'Downloading {len(tasks)} parts with 16 curl workers',flush=True)
with ThreadPoolExecutor(max_workers=args.workers) as pool:
    futures=[pool.submit(download_part,*task) for task in tasks]
    for i, future in enumerate(as_completed(futures),1):
        future.result()
        if i%5==0 or i==len(futures):print(f'Completed parts: {i}/{len(futures)}',flush=True)

verified=[]
for entry in large:
    dest=ROOT/entry['path']
    if not dest.exists() or dest.stat().st_size!=entry['size']:
        temp=dest.with_suffix(dest.suffix+'.assembling')
        with temp.open('wb') as out:
            for start in range(0,entry['size'],BLOCK):
                with (PARTS/entry['path']/f'{start:012d}.part').open('rb') as src:
                    while chunk:=src.read(8*1024*1024):out.write(chunk)
        assert temp.stat().st_size==entry['size']
        os.replace(temp,dest)
    digest=hashlib.sha256()
    with dest.open('rb') as f:
        while chunk:=f.read(8*1024*1024):digest.update(chunk)
    actual=digest.hexdigest()
    expected=entry.get('lfs',{}).get('oid')
    if expected and actual!=expected:raise RuntimeError(f'SHA256 mismatch: {entry["path"]}')
    verified.append(dict(path=entry['path'],size=entry['size'],sha256=actual,expected_sha256=expected))
    print('Verified',entry['path'],flush=True)
(ROOT/'download-verification.json').write_text(json.dumps(dict(revision=REV,files=verified),indent=2))
print('All selected weights assembled and SHA256 verified',flush=True)
