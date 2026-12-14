"""Pinned PE weight transfer; direct-only, bounded retries, resumable, SHA256 verified."""
import os,json,time,hashlib,threading,requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
R=Path('/home/jialianzheng/daaam-runtime/reproduction-20261104');meta=json.loads((R/'pe-download-preflight.json').read_text());repo=meta['repo'];rev=meta['revision'];size=meta['bytes'];sha=meta['sha256'];name='PE-Core-L14-336.pt'
d=R/'models/PE-Core-L14-336';d.mkdir(parents=True,exist_ok=True);dest=d/name;partial=d/(name+'.partial');bitmap=d/'chunks.json';block=8*1024*1024
if dest.exists():
 h=hashlib.sha256()
 with dest.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 if h.hexdigest()==sha:print('Already verified',flush=True);raise SystemExit(0)
fd=os.open(partial,os.O_RDWR|os.O_CREAT,0o600);os.ftruncate(fd,size);done=json.loads(bitmap.read_text()) if bitmap.exists() else {};lock=threading.Lock();start=time.time();last=[0]
def save():
 t=bitmap.with_suffix('.tmp');t.write_text(json.dumps(done));t.replace(bitmap)
def download(offset):
 n=min(block,size-offset);key=str(offset)
 if key in done and hashlib.sha256(os.pread(fd,n,offset)).hexdigest()==done[key]:return
 for attempt in range(3):
  try:
   s=requests.Session();s.trust_env=False
   url=f'https://hf-mirror.com/{repo}/resolve/{rev}/{name}?download=true&chunk={offset}'
   with s.get(url,headers={'Range':f'bytes={offset}-{offset+n-1}'},timeout=(15,60)) as q:
    q.raise_for_status();assert q.status_code==206 and q.headers.get('Content-Range')==f'bytes {offset}-{offset+n-1}/{size}'
    b=q.content;assert len(b)==n
   os.pwrite(fd,b,offset)
   with lock:
    done[key]=hashlib.sha256(b).hexdigest();save()
    if time.time()-last[0]>10:
     last[0]=time.time();print('completed chunks',len(done),'/',(size+block-1)//block,flush=True)
   return
  except Exception:
   if attempt==2:raise
   time.sleep(1)
try:
 with ThreadPoolExecutor(max_workers=8) as pool:
  for f in as_completed([pool.submit(download,i) for i in range(0,size,block)]):f.result()
 os.close(fd);fd=None;h=hashlib.sha256()
 with partial.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 assert h.hexdigest()==sha,'PE checkpoint SHA256 mismatch';partial.replace(dest)
 cache=Path('/home/jialianzheng/.cache/huggingface/hub')/('models--'+repo.replace('/','--'));snap=cache/'snapshots'/rev;snap.mkdir(parents=True,exist_ok=True);ref=cache/'refs';ref.mkdir(exist_ok=True);(ref/'main').write_text(rev)
 link=snap/name
 if not link.exists():link.symlink_to(dest)
 (d/'verification.json').write_text(json.dumps(dict(**meta,completed=True,elapsed_s=time.time()-start,path=str(dest),sha256_verified=True),indent=2));print('PE weights SHA256 verified',size,flush=True)
finally:
 if fd is not None:os.close(fd)
