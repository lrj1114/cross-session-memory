"""Copy an initial RealSense sample without indexing the full 61 GiB bag."""
import io
import struct
import argparse
from pathlib import Path
from rosbags.rosbag1 import Writer

SOURCE = Path('/home/jialianzheng/20260827_151638/realsense.bag')
parser = argparse.ArgumentParser()
parser.add_argument('--source', type=Path, default=SOURCE)
parser.add_argument('--color-frames', type=int, default=30)
parser.add_argument('--output', type=Path, default=Path('/home/jialianzheng/daaam-probe/realsense-prefix.bag'))
args = parser.parse_args()
DEST = args.output

def fields(raw):
    out = {}
    pos = 0
    while pos < len(raw):
        n = struct.unpack_from('<I', raw, pos)[0]
        pos += 4
        k, v = raw[pos:pos+n].split(b'=', 1)
        pos += n
        out[k.decode()] = v
    return out

def header(f):
    raw = f.read(4)
    if not raw:
        return None, 0
    n = struct.unpack('<I', raw)[0]
    return fields(f.read(n)), struct.unpack('<I', f.read(4))[0]

connections = {}
color_frames = 0
with args.source.open('rb') as src, Writer(DEST) as writer:
    assert src.readline() == b'#ROSBAG V2.0\n'
    while color_frames < args.color_frames:
        h, n = header(src)
        if h is None:
            break
        if h['op'] != b'\x05':
            src.seek(n, 1)
            continue
        assert h['compression'] == b'none'
        chunk = io.BytesIO(src.read(n))
        while True:
            h, n = header(chunk)
            if h is None:
                break
            raw = chunk.read(n)
            if h['op'] == b'\x07':
                conn_id = struct.unpack('<I', h['conn'])[0]
                if conn_id in connections:
                    continue
                info = fields(raw)
                package, name = info['type'].decode().split('/')
                connections[conn_id] = writer.add_connection(
                    h['topic'].decode(), f'{package}/msg/{name}',
                    msgdef=info['message_definition'].decode(),
                    md5sum=info['md5sum'].decode(),
                    latching=int(info.get('latching', b'0')))
            elif h['op'] == b'\x02':
                conn_id = struct.unpack('<I', h['conn'])[0]
                sec, ns = struct.unpack('<II', h['time'])
                conn = connections[conn_id]
                writer.write(conn, sec * 10**9 + ns, raw)
                if conn.topic.endswith('/Color_0/image/data'):
                    color_frames += 1
print(f'Wrote {DEST}, {DEST.stat().st_size} bytes, {color_frames} color frames')
