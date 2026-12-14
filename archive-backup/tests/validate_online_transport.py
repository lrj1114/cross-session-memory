"""Exercise the deployed portal's tunnel-prefix and concurrent-video regression.

This intentionally changes only the replay cursor (to one second). Run before
the browser regression, which resets the demonstration branch.
"""
import http.client
import json
from pathlib import Path
import socket
import time
from urllib.request import urlopen


def raw_request(prefix, path='/online/api/manifest', payload=None):
    body = b'' if payload is None else json.dumps(payload).encode()
    method = 'GET' if payload is None else 'POST'
    headers = (f'{method} {path} HTTP/1.1\r\nHost: localhost:8766\r\n'
               'Connection: close\r\n')
    if payload is not None:
        headers += f'Content-Type: application/json\r\nContent-Length: {len(body)}\r\n'
    with socket.create_connection(('127.0.0.1', 8766), timeout=30) as connection:
        # Separate writes model a heartbeat already buffered on an idle socket.
        if prefix:
            connection.sendall(prefix[:5])
            time.sleep(.02)
            connection.sendall(prefix[5:])
            time.sleep(.02)
        connection.sendall(headers.encode() + b'\r\n' + body)
        response = http.client.HTTPResponse(connection)
        response.begin()
        return response.status, json.loads(response.read())


def main():
    heartbeat = b'\x09' + b'\0' * 12
    checks = []
    for count in (0, 1, 3):
        status, data = raw_request(heartbeat * count)
        assert status == 200 and data['last_session']
        checks.append(f'manifest accepts {count} exact idle heartbeats')
    status, update = raw_request(heartbeat, '/online/api/replay/advance', {'time': 1})
    assert status == 200 and update['replay']['time'] == 1
    checks.append('fragmented heartbeat + POST actually advances the memory cursor')
    # Leave a large video body unread, as a slow client does. Other connections
    # must continue serving state instead of waiting for this transfer to end.
    with urlopen('http://127.0.0.1:8766/online/video', timeout=20) as video:
        assert int(video.headers['Content-Length']) > 80_000_000
        assert len(video.read(32)) == 32
        start = time.monotonic()
        status, state = raw_request(heartbeat, '/online/api/state')
        elapsed = time.monotonic() - start
        assert status == 200 and state['replay']['time'] == 1 and elapsed < 15
        checks.append('state responds while a slow video connection remains open')
    report = {'passed': checks, 'count': len(checks),
              'concurrent_state_seconds': round(elapsed, 3),
              'replay_processed_frames': update['replay']['processed_frames'],
              'scope': '8766 loopback portal; exact captured tunnel prefix simulated, remote tunnel not exercised'}
    output = Path('artifacts/online/browser/transport-validation.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
