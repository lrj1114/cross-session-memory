from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import urllib.request
import zipfile

url = 'https://pypi.nvidia.com/tensorrt-cu12-libs/tensorrt_cu12_libs-10.13.3.9-py2.py3-none-manylinux_2_28_x86_64.whl'
size = 3115257094
linux_prefix = 1816640344
linux_tail = 3088170059
target = Path('/tmp/park-v2-trt-lite')
prefix = next(Path('/tmp/park-v2-trt-cache/builds-v0').glob('*/tensorrt_cu12_libs-10.13.3.9-*.whl'))
tail = Path('/tmp/park-v2-trt-wheel-tail.bin').read_bytes()
archive = Path('/tmp/park-v2-trt-linux-sparse.whl')
prefix_size = min(prefix.stat().st_size, linux_prefix)
print('reusing', prefix_size, 'bytes from verified HTTPS wheel transfer', flush=True)

with archive.open('w+b') as spot, prefix.open('rb') as source:
    remaining = prefix_size
    while remaining:
        data = source.read(min(2**20, remaining))
        if not data:
            raise OSError('downloaded prefix unexpectedly shortened')
        spot.write(data)
        remaining -= len(data)
    spot.seek(size - len(tail))
    spot.write(tail)
    spot.flush()

def retrieve(bounds):
    start, stop = bounds
    for attempt in range(3):
        position = start
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{stop - 1}'})
            with urllib.request.urlopen(req, timeout=30) as response, archive.open('r+b', buffering=0) as output:
                assert response.status == 206 and response.headers['Content-Range'] == f'bytes {start}-{stop - 1}/{size}'
                for data in iter(lambda: response.read(2**20), b''):
                    assert position + len(data) <= stop
                    assert os.pwrite(output.fileno(), data, position) == len(data)
                    position += len(data)
            if position != stop:
                raise OSError('truncated range response')
            print('received', start, stop, flush=True)
            return
        except (OSError, AssertionError) as exc:
            print('retry', attempt + 1, bounds, str(exc), flush=True)
            if attempt == 2:
                raise

block = max(1, (linux_prefix - prefix_size + 3) // 4)
ranges = [(offset, min(offset + block, linux_prefix)) for offset in range(prefix_size, linux_prefix, block)]
ranges.append((linux_tail, size - len(tail)))
print('requesting Linux entries in', len(ranges), 'ranges', flush=True)
with ThreadPoolExecutor(max_workers=5) as executor:
    list(executor.map(retrieve, ranges))
target.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as wheel:
    for member in wheel.infolist():
        if '_resource_win' in member.filename:
            continue
        output = target / member.filename
        output.parent.mkdir(parents=True, exist_ok=True)
        with wheel.open(member) as stream, output.open('wb') as handle:
            shutil.copyfileobj(stream, handle, 2**20)
        print('CRC-checked', member.filename, member.file_size, flush=True)
