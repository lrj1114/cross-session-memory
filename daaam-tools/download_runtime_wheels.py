"""Fetch the remaining large public wheels through HTTP/2, with PyPI SHA256 checks."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time
import requests
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
import argparse

ROOT=Path('/home/jialianzheng/daaam-runtime/wheelhouse')
ROOT.mkdir(exist_ok=True)
tag_order={tag:i for i,tag in enumerate(sys_tags())}
packages={'gradio':'5.50.0','llvmlite':'0.50.0','opencv-python':'4.11.0.86','rerun-sdk':'0.23.1'}
parser=argparse.ArgumentParser()
parser.add_argument('--manifest',type=Path)
args=parser.parse_args()
if args.manifest:
    packages=json.loads(args.manifest.read_text())

def download(item):
    name,version=item
    for attempt in range(6):
        try:
            response=requests.get(f'https://pypi.org/pypi/{name}/{version}/json',timeout=30)
            response.raise_for_status();data=response.json();break
        except requests.RequestException:
            if attempt==5:raise
            time.sleep(2)
    candidates=[]
    for info in data['urls']:
        if info['packagetype']!='bdist_wheel':continue
        _,_,_,tags=parse_wheel_filename(info['filename'])
        ranks=[tag_order[tag] for tag in tags if tag in tag_order]
        if ranks:candidates.append((min(ranks),info))
    _,info=min(candidates,key=lambda x:x[0])
    dest=ROOT/info['filename']
    if not dest.exists() or dest.stat().st_size!=info['size']:
        print('Fetching',info['filename'],flush=True)
        with (ROOT/f'{name}.download.log').open('w') as log:
            subprocess.run(['curl','-sSL','--fail','--retry','8','--retry-all-errors',
                            '--connect-timeout','15','--max-time','600','-C','-',
                            '-o',str(dest),info['url']],stderr=log,check=True)
    digest=hashlib.sha256(dest.read_bytes()).hexdigest()
    assert digest==info['digests']['sha256'],f'SHA mismatch: {name}'
    print('Verified',name,flush=True)
    return dict(name=name,version=version,wheel=dest.name,sha256=digest)

with ThreadPoolExecutor(max_workers=8) as pool:
    manifest=list(pool.map(download,packages.items()))
(ROOT/'verification.json').write_text(json.dumps(manifest,indent=2))
