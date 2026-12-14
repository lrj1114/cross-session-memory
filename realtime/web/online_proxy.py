"""Small same-origin proxy for the existing local park-memory portal."""
import json
import os
import socket
import time
from http.server import BaseHTTPRequestHandler
from ipaddress import ip_address
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

if os.environ.get('PARK_MEMORY_TRACE_HTTP') == '1':
    import faulthandler
    import signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)


class ForwardedRequestHandler(BaseHTTPRequestHandler):
    """Accept the exact idle heartbeat seen on the local development tunnel.

    VS Code's 13-byte empty KeepAlive frame has reached this loopback service
    before an HTTP request (captured in portal-service.log). Only that exact
    prefix, at a request-line boundary and from loopback, is ignored. HTTP
    headers and bodies are never rewritten; other binary prefixes remain
    invalid. This is compatibility for the observed tunnel, not a parser for
    the VS Code transport protocol.
    """

    _idle_heartbeat = b'\x09' + b'\x00' * 12
    # Reuse the established forwarding connection for successive small updates.
    protocol_version = 'HTTP/1.1'
    # Incomplete tunnel connections must not occupy a request thread forever.
    timeout = 30

    def setup(self):
        super().setup()
        self.trace_http('accepted')

    def trace_http(self, stage, **fields):
        if os.environ.get('PARK_MEMORY_TRACE_HTTP') == '1':
            self.log_message('HTTP stage %s %s', stage, json.dumps({
                'client_port': self.client_address[1], **fields}, ensure_ascii=False))

    def send_response(self, code, message=None):
        super().send_response(code, message)
        if code >= 400:
            # An early rejection may leave an unread POST body. Never parse
            # that body as the next request on a persistent connection.
            self.close_connection = True
            self.send_header('Connection', 'close')

    def parse_request(self):
        if ip_address(self.client_address[0]).is_loopback:
            count = 0
            while self.raw_requestline.startswith(self._idle_heartbeat):
                self.raw_requestline = self.raw_requestline[len(self._idle_heartbeat):]
                count += 1
            if count:
                self.log_message('Ignored %d exact local tunnel idle heartbeat(s)', count)
        valid = super().parse_request()
        if valid:
            self.trace_http('headers', method=self.command, path=urlparse(self.path).path,
                            content_length=self.headers.get('Content-Length'),
                            transfer_encoding=self.headers.get('Transfer-Encoding'),
                            byte_range=self.headers.get('Range'),
                            expect=self.headers.get('Expect'), host=self.headers.get('Host'),
                            origin=self.headers.get('Origin'))
        return valid


def relay(handler, upstream='http://127.0.0.1:8768', prefix='/online'):
    path = handler.path[len(prefix):] or '/'
    if not path.startswith('/'):
        path = '/' + path
    body = None
    headers = {}
    if handler.command == 'POST':
        origin = handler.headers.get('Origin')
        if origin and urlparse(origin).netloc != handler.headers.get('Host'):
            return _error(handler, 403, 'same-origin request required')
        length = int(handler.headers.get('Content-Length', '0'))
        if not 0 < length <= 8*1024*1024:
            return _error(handler, 400, 'invalid request size')
        handler.trace_http('body_start', expected_bytes=length)
        try:
            body = handler.rfile.read(length)
        except socket.timeout:
            return _error(handler, 408, '更新请求正文未完整送达服务器，请重试连接。')
        handler.trace_http('body_complete', received_bytes=len(body))
        if len(body) != length:
            return _error(handler, 400, '更新请求正文不完整。')
        headers['Content-Type'] = handler.headers.get('Content-Type', 'application/json')
    if handler.headers.get('Range'):
        headers['Range'] = handler.headers['Range']
    if handler.headers.get('Accept-Encoding'):
        headers['Accept-Encoding'] = handler.headers['Accept-Encoding']
    request = Request(upstream+path, data=body, headers=headers, method=handler.command)
    started = time.monotonic()
    handler.trace_http('upstream_start', method=handler.command, path=urlparse(path).path)
    try:
        response = urlopen(request, timeout=120)
    except HTTPError as exc:
        response = exc
    except URLError:
        return _error(handler, 503, '在线记忆服务尚未启动，请运行 park-memory online-serve。')
    with response:
        handler.trace_http('upstream_headers', status=response.status,
                           elapsed_ms=round((time.monotonic()-started)*1000))
        handler.send_response(response.status)
        if not response.headers.get('Content-Length'):
            handler.close_connection = True
            handler.send_header('Connection', 'close')
        for key in ('Content-Type', 'Content-Length', 'Content-Range', 'Accept-Ranges', 'Cache-Control',
                    'Content-Encoding', 'Vary'):
            if response.headers.get(key):
                handler.send_header(key, response.headers[key])
        handler.end_headers()
        try:
            while True:
                chunk = response.read(262144)
                if not chunk:
                    break
                handler.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            handler.close_connection = True


def _error(handler, status, message):
    body = json.dumps({'error': message}, ensure_ascii=False).encode()
    handler.send_response(status)
    handler.send_header('Content-Type', 'application/json; charset=utf-8')
    handler.send_header('Content-Length', str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)
