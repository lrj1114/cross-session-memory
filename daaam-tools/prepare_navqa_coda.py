"""Fetch only mapping inputs from official CODa ZIPs, validating ranges and CRCs.

Uses ZIP central directories over HTTP Range; never downloads LiDAR or extracts
untrusted paths. Restarting validates existing files before skipping them.
"""
import argparse
import concurrent.futures
import io
import json
import os
from pathlib import Path, PurePosixPath
import struct
import threading
import time
import zipfile
import zlib
import requests

LOCAL = threading.local()

def session():
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
        LOCAL.session.trust_env = False  # Official TACC server is directly reachable here.
    return LOCAL.session

class RemoteFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        r = session().head(url, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers['Content-Length'])
        self.pos = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if self.pos < 0:
            raise ValueError('Negative seek')
        return self.pos

    def read(self, n=-1):
        n = min(self.size - self.pos, n if n >= 0 else self.size)
        if n <= 0:
            return b''
        result = fetch(self.url, self.pos, self.pos + n - 1, self.size)
        self.pos += n
        return result

def fetch(url, start, end, size):
    for attempt in range(6):
        try:
            r = session().get(url, headers={'Range': f'bytes={start}-{end}'}, timeout=(20, 120))
            r.raise_for_status()
            expected = f'bytes {start}-{end}/{size}'
            if r.status_code != 206 or r.headers.get('Content-Range') != expected or len(r.content) != end-start+1:
                raise ValueError(f'Invalid HTTP range: {r.status_code}, {r.headers.get("Content-Range")} expected {expected}')
            return r.content
        except (requests.RequestException, ValueError):
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 15))

def atomic_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    temp.replace(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sequence', type=int, default=0)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--list-only', action='store_true')
    p.add_argument('--max-pairs', type=int, help='Fetch first N stereo pairs plus all metadata for a smoke run')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    url = f'https://web.corral.tacc.utexas.edu/texasrobotics/web_CODa/sequences/{args.sequence}.zip'
    tag = f'{args.sequence}' + (f'-smoke{args.max_pairs}' if args.max_pairs is not None else '')
    state_path = args.output / f'download-{tag}.json'
    started = time.time()
    state = dict(sequence=args.sequence, url=url, stage='index', started_unix=started)
    atomic_json(state_path, state)
    try:
        remote = RemoteFile(url)
        with zipfile.ZipFile(remote) as archive:
            infos = archive.infolist()
        def selected(info):
            name = info.filename
            parts = PurePosixPath(name).parts
            if name.startswith('/') or '..' in parts or '\\' in name:
                raise ValueError(f'Unsafe ZIP path {name}')
            if info.is_dir():
                return False
            return name.startswith(('2d_rect/cam0/', '2d_rect/cam1/', 'calibrations/', 'poses/', 'timestamps/'))
        needed = [i for i in infos if selected(i)]
        if args.max_pairs is not None:
            if args.max_pairs < 1:
                raise ValueError('max-pairs must be positive')
            needed = [i for i in needed if not i.filename.startswith('2d_rect/') or int(Path(i.filename).stem.split('_')[-1]) < args.max_pairs]
        needed.sort(key=lambda i: (i.filename.startswith('2d_rect/'), int(Path(i.filename).stem.split('_')[-1]) if i.filename.startswith('2d_rect/') else -1, i.filename))
        manifest = [dict(name=i.filename, size=i.file_size, compressed=i.compress_size, crc=i.CRC) for i in needed]
        atomic_json(args.output / f'manifest-{tag}.json', dict(archive_size=remote.size, entries_total=len(infos), selected=manifest))
        state.update(stage='download', archive_bytes=remote.size, files_total=len(needed), selected_bytes=sum(i.file_size for i in needed), compressed_bytes=sum(i.compress_size for i in needed), completed=0, bytes_validated=0)
        atomic_json(state_path, state)
        print(json.dumps(state), flush=True)
        if not needed:
            raise RuntimeError(f'No inputs selected; first ZIP names: {[i.filename for i in infos[:20]]}')
        if args.list_only:
            state['stage'] = 'indexed'
            atomic_json(state_path, state)
            return
        def download(info):
            target = args.output / info.filename
            if target.is_file() and target.stat().st_size == info.file_size:
                if zlib.crc32(target.read_bytes()) & 0xffffffff == info.CRC:
                    return info.file_size
            if info.flag_bits & 1 or info.compress_type not in (0, 8):
                raise ValueError(f'Unsupported ZIP encoding {info.filename}')
            header = fetch(url, info.header_offset, info.header_offset + 29, remote.size)
            if header[:4] != b'PK\x03\x04':
                raise ValueError('Bad local ZIP header')
            name_len, extra_len = struct.unpack_from('<HH', header, 26)
            begin = info.header_offset + 30 + name_len + extra_len
            raw = fetch(url, begin, begin + info.compress_size - 1, remote.size) if info.compress_size else b''
            data = zlib.decompress(raw, -15) if info.compress_type == 8 else raw
            if len(data) != info.file_size or zlib.crc32(data) & 0xffffffff != info.CRC:
                raise ValueError(f'CRC mismatch: {info.filename}')
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(target.name + '.partial')
            temp.write_bytes(data)
            temp.replace(target)
            return len(data)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(download, i) for i in needed]
            last = 0
            for future in concurrent.futures.as_completed(futures):
                state['bytes_validated'] += future.result()
                state['completed'] += 1
                if time.time() - last > 10:
                    state['elapsed_seconds'] = time.time()-started
                    atomic_json(state_path, state)
                    print(json.dumps({k: state[k] for k in ('completed', 'files_total', 'bytes_validated', 'elapsed_seconds')}), flush=True)
                    last = time.time()
        state.update(stage='complete', elapsed_seconds=time.time()-started)
    except Exception as exc:
        state.update(stage='failed', error=repr(exc), elapsed_seconds=time.time()-started)
        raise
    finally:
        atomic_json(state_path, state)

if __name__ == '__main__':
    main()
