"""Download checksum-verified Ubuntu base directly; no proxy or host OS changes."""
from pathlib import Path
import urllib.request,hashlib,json,tarfile,time
ROOT=Path('/home/jialianzheng/daaam-runtime/reproduction-20261104')
BASE='https://cdimage.ubuntu.com/ubuntu-base/releases/24.04/release/'
NAME='ubuntu-base-24.04.3-base-amd64.tar.gz'
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
start=time.time()
with opener.open(BASE+'SHA256SUMS',timeout=30) as r:checks=r.read().decode()
expected=next(line.split()[0] for line in checks.splitlines() if line.split()[-1].lstrip('*')==NAME)
archive=ROOT/NAME
if not archive.exists():
 with opener.open(BASE+NAME,timeout=60) as response,archive.with_suffix('.partial').open('wb') as f:
  while True:
   b=response.read(1024*1024)
   if not b:break
   f.write(b)
 archive.with_suffix('.partial').rename(archive)
actual=hashlib.sha256(archive.read_bytes()).hexdigest()
assert actual==expected,'Ubuntu base archive checksum mismatch'
rootfs=ROOT/'ros-rootfs';rootfs.mkdir(exist_ok=True)
if not (rootfs/'etc/os-release').exists():
 with tarfile.open(archive) as t:t.extractall(rootfs,numeric_owner=False)
(ROOT/'ros-rootfs-preparation.json').write_text(json.dumps(dict(url=BASE+NAME,bytes=archive.stat().st_size,sha256=actual,checksum_source=BASE+'SHA256SUMS',proxy_used=False,elapsed_seconds=time.time()-start,rootfs=str(rootfs)),indent=2))
print('Verified and extracted Ubuntu base',archive.stat().st_size,flush=True)
