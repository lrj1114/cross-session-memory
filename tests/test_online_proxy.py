import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

from park_memory.online_proxy import ForwardedRequestHandler


class FakeSocket:
    def __init__(self, request):
        self.input = io.BytesIO(request)
        self.output = bytearray()

    def makefile(self, mode, buffering):
        return self.input

    def settimeout(self, timeout):
        self.timeout = timeout

    def sendall(self, data):
        self.output.extend(data)


class EchoHandler(ForwardedRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Length', str(len(self.path.encode())))
        self.end_headers()
        self.wfile.write(self.path.encode())

    def do_POST(self):
        body = self.rfile.read(int(self.headers['Content-Length']))
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class ForwardedRequestTests(unittest.TestCase):
    def response(self, request, host='127.0.0.1'):
        connection = FakeSocket(request)
        EchoHandler(connection, (host, 1234), None)
        return bytes(connection.output)

    def test_normal_request_is_unchanged(self):
        response = self.response(b'GET /online/api/state HTTP/1.1\r\nHost: localhost\r\n\r\n')
        self.assertIn(b'200 OK', response)
        self.assertTrue(response.endswith(b'/online/api/state'))

    def test_multiple_updates_reuse_one_connection(self):
        first = b'POST /advance HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}'
        second = b'GET /state HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n'
        response = self.response(first + ForwardedRequestHandler._idle_heartbeat + second)
        self.assertEqual(response.count(b'HTTP/1.1 200 OK'), 2)
        self.assertTrue(response.endswith(b'/state'))

    def test_rejected_request_cannot_reinterpret_unread_body(self):
        response = self.response(b'PUT /bad HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4\r\n\r\n'
                                 b'dataGET /state HTTP/1.1\r\nHost: localhost\r\n\r\n')
        self.assertIn(b'Connection: close', response)
        self.assertNotIn(b'200 OK', response)

    def test_observed_tunnel_prefix_allows_updates(self):
        body = json.dumps({'time': 75}).encode()
        request = (b'POST /online/api/replay/advance HTTP/1.1\r\nHost: localhost\r\n'
                   b'Content-Length: ' + str(len(body)).encode() + b'\r\n\r\n' + body)
        for count in (1, 3):
            with self.subTest(heartbeats=count):
                response = self.response(ForwardedRequestHandler._idle_heartbeat * count + request)
                self.assertIn(b'200 OK', response)
                self.assertTrue(response.endswith(body))

    def test_binary_request_body_is_not_rewritten(self):
        body = ForwardedRequestHandler._idle_heartbeat + b'data\x00'
        response = self.response(b'POST /api/ingest HTTP/1.1\r\nHost: localhost\r\nContent-Length: '
                                 + str(len(body)).encode() + b'\r\n\r\n' + body)
        self.assertIn(b'200 OK', response)
        self.assertTrue(response.endswith(body))

    def test_unknown_binary_prefix_is_rejected(self):
        for prefix in (b'\0', b'\x09' + b'\0'*11, b'\x09' + b'\0'*11 + b'\x01'):
            with self.subTest(prefix=prefix):
                response = self.response(prefix + b'GET / HTTP/1.1\r\nHost: localhost\r\n\r\n')
                self.assertNotIn(b'200 OK', response)

    def test_compatibility_is_limited_to_loopback_clients(self):
        response = self.response(ForwardedRequestHandler._idle_heartbeat
                                 + b'GET / HTTP/1.1\r\nHost: localhost\r\n\r\n', '192.0.2.1')
        self.assertNotIn(b'200 OK', response)

    def test_installer_upgrades_existing_proxy_and_is_idempotent(self):
        spec = importlib.util.spec_from_file_location('install_online_portal',
            Path(__file__).parents[1]/'integrations/install_online_portal.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            server = root/'server.py'
            old = ('from pathlib import Path\n'
                   'from park_memory.online_proxy import relay as online_relay\n'
                   'from http.server import BaseHTTPRequestHandler\n'
                   'class Handler(BaseHTTPRequestHandler):\n pass\n')
            server.write_text(old)
            guide = root/'guide'
            guide.mkdir()
            (guide/'index.html').write_text('original page')
            module.install(server, guide, root/'backup')
            changed = server.read_text()
            self.assertIn('class Handler(ForwardedRequestHandler):', changed)
            module.install(server, guide, root/'backup')
            self.assertEqual(server.read_text(), changed)
            self.assertEqual((root/'backup/server.py').read_text(), old)
            self.assertEqual((root/'backup/index.html').read_text(), 'original page')


if __name__ == '__main__':
    unittest.main()
