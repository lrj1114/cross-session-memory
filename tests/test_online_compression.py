"""HTTP representation checks for large state transfer through the portal."""
import gzip
import io
import json
import unittest
from unittest.mock import patch

from park_memory.online_proxy import relay
from park_memory.online_server import _send_json


class ResponseHandler:
    def __init__(self, accept_encoding=None, command='GET'):
        self.command = command
        self.path = '/online/api/state'
        self.headers = {} if accept_encoding is None else {'Accept-Encoding': accept_encoding}
        self.response_headers = {}
        self.wfile = io.BytesIO()

    def send_response(self, status):
        self.status = status

    def send_header(self, name, value):
        self.response_headers[name] = value

    def end_headers(self):
        pass

    def trace_http(self, *args, **kwargs):
        pass


class UpstreamResponse(io.BytesIO):
    def __init__(self, body, headers, status=200):
        super().__init__(body)
        self.headers = headers
        self.status = status


class OnlineCompressionTests(unittest.TestCase):
    def setUp(self):
        self.state = {
            'coordinate_frame': '历史地图',
            'entities': [{'entity_id': str(i), 'description': '绿色植物 / 原始观测',
                          'position': [i * .01, 1.25, -3.4], 'uncertainty': None,
                          'history': ['2026-09-14', '2026-09-15']} for i in range(300)],
        }

    def test_compressed_state_roundtrip_preserves_all_fields(self):
        handler = ResponseHandler('gzip, deflate, br')
        _send_json(handler, self.state)
        body = handler.wfile.getvalue()
        self.assertEqual(handler.status, 200)
        self.assertEqual(handler.response_headers['Content-Encoding'], 'gzip')
        self.assertEqual(int(handler.response_headers['Content-Length']), len(body))
        self.assertEqual(handler.response_headers['Vary'], 'Accept-Encoding')
        self.assertEqual(json.loads(gzip.decompress(body)), self.state)
        self.assertLess(len(body), len(gzip.decompress(body)) // 2)

    def test_explicit_exclusion_wildcard_and_invalid_quality(self):
        for header, compressed in (
            ('gzip;q=0, *;q=1', False), ('GZIP; Q=0.5', True),
            ('br, *;q=0.2', True), ('*;q=0', False), ('gzip;q=oops', False),
            ('gzip;q=nan', False), ('gzip;q=1.1', False), ('gzip;q=-1', False),
            ('gzip;q=0, gzip;q=1', False), ('br, deflate', False),
        ):
            with self.subTest(header=header):
                handler = ResponseHandler(header)
                _send_json(handler, self.state)
                self.assertEqual(handler.response_headers.get('Content-Encoding') == 'gzip', compressed)
                body = handler.wfile.getvalue()
                self.assertEqual(json.loads(gzip.decompress(body) if compressed else body), self.state)

    def test_client_without_encoding_receives_plain_json(self):
        handler = ResponseHandler()
        _send_json(handler, self.state)
        self.assertNotIn('Content-Encoding', handler.response_headers)
        self.assertEqual(json.loads(handler.wfile.getvalue()), self.state)
        self.assertEqual(int(handler.response_headers['Content-Length']), len(handler.wfile.getvalue()))

    def test_small_json_stays_plain_with_status_preserved(self):
        handler = ResponseHandler('gzip')
        _send_json(handler, {'error': '请重试'}, 503)
        self.assertEqual(handler.status, 503)
        self.assertNotIn('Content-Encoding', handler.response_headers)
        self.assertEqual(json.loads(handler.wfile.getvalue()), {'error': '请重试'})

    def test_head_has_same_representation_headers_but_no_body(self):
        get = ResponseHandler('gzip')
        head = ResponseHandler('gzip', command='HEAD')
        _send_json(get, self.state)
        _send_json(head, self.state)
        self.assertEqual(head.response_headers, get.response_headers)
        self.assertEqual(head.wfile.getvalue(), b'')

    def test_proxy_forwards_negotiation_and_compressed_representation_unchanged(self):
        origin = ResponseHandler('gzip')
        _send_json(origin, self.state)
        body = origin.wfile.getvalue()
        client = ResponseHandler('gzip, deflate;q=0.5')
        upstream = UpstreamResponse(body, origin.response_headers)
        with patch('park_memory.online_proxy.urlopen', return_value=upstream) as opened:
            relay(client)
        self.assertEqual(opened.call_args.args[0].get_header('Accept-encoding'), 'gzip, deflate;q=0.5')
        self.assertEqual(client.wfile.getvalue(), body)
        self.assertEqual(client.response_headers, origin.response_headers)
        self.assertEqual(json.loads(gzip.decompress(client.wfile.getvalue())), self.state)

    def test_proxy_forwards_explicit_gzip_exclusion_unchanged(self):
        client = ResponseHandler('gzip;q=0, *;q=1')
        upstream = UpstreamResponse(b'{}', {'Content-Length': '2'})
        with patch('park_memory.online_proxy.urlopen', return_value=upstream) as opened:
            relay(client)
        self.assertEqual(opened.call_args.args[0].get_header('Accept-encoding'), 'gzip;q=0, *;q=1')
        self.assertEqual(client.wfile.getvalue(), b'{}')


if __name__ == '__main__':
    unittest.main()
