"""Parallel, resumable download of the author's public ViT-small checkpoint."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
import requests
from bs4 import BeautifulSoup

ROOT=Path('/home/jialianzheng/daaam-runtime/navqa-table1-20261103/models/FoundationStereo/11-33-40')
ROOT.mkdir(parents=True,exist_ok=True)
URL='https://drive.usercontent.google.com/download'
PARAMS={'id':'1Ei-EBaF3EQA977zdjbXdmoXE7WuyJ1ib','export':'download'}
SIZE=787711942
BLOCK=4*1024*1024
PARTS=ROOT/'parts';PARTS.mkdir(exist_ok=True)
dest=ROOT/'model_best_bp2.pth'

def main():
    if dest.exists() and dest.stat().st_size==SIZE:
        print('Checkpoint already complete',flush=True)
        return
    s=requests.Session();r=s.get(URL,params=PARAMS,timeout=45);r.raise_for_status()
    form=BeautifulSoup(r.text,'html.parser').find('form')
    params={x['name']:x.get('value','') for x in form.find_all('input') if x.get('name')}
    for partial in ROOT.glob('model_best_bp2.pth*.part'):
        with partial.open('rb') as f:
            for start in range(0,partial.stat().st_size//BLOCK*BLOCK,BLOCK):
                path=PARTS/f'{start:012d}'
                if not path.exists():path.write_bytes(f.read(BLOCK))
                else:f.seek(BLOCK,1)
    def get(start):
        end=min(SIZE,start+BLOCK)-1;path=PARTS/f'{start:012d}'
        if path.exists() and path.stat().st_size==end-start+1:return
        for attempt in range(6):
            try:
                query=dict(params);query['chunk']=str(start)
                response=requests.get(form['action'],params=query,headers={'Range':f'bytes={start}-{end}'},timeout=(15,90))
                response.raise_for_status()
                assert response.headers.get('Content-Range')==f'bytes {start}-{end}/{SIZE}'
                assert len(response.content)==end-start+1
                path.write_bytes(response.content)
                return
            except (requests.RequestException,AssertionError):
                if attempt==5:raise
                time.sleep(2)
    starts=list(range(0,SIZE,BLOCK))
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures=[pool.submit(get,start) for start in starts]
        for i,f in enumerate(as_completed(futures),1):
            f.result()
            if i%10==0:print(f'parts {i}/{len(starts)}',flush=True)
    assembling=dest.with_suffix('.assembling');h=hashlib.sha256()
    with assembling.open('wb') as out:
        for start in starts:
            data=(PARTS/f'{start:012d}').read_bytes();out.write(data);h.update(data)
    assert assembling.stat().st_size==SIZE
    assembling.replace(dest)
    (ROOT/'download-record.json').write_text(json.dumps({'source':'Author-linked Google Drive folder (FoundationStereo readme.md)','file_id':PARAMS['id'],'bytes':SIZE,'sha256':h.hexdigest(),'hash_note':'Recorded local hash; publisher did not provide a checksum'},indent=2))
    print('Checkpoint ready',h.hexdigest(),flush=True)

if __name__=='__main__':main()
