"""Exercise the public frame route on an isolated loopback server."""

import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from select import select
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit


class FrameDeliveryTests(unittest.TestCase):
    def test_revalidate_replace_and_recover_on_same_connection(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "multi-session-20261031/datasets/20260101_000000/rgb/000003.png"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"first")
            command = [
                sys.executable,
                str(Path(__file__).parent / "web/serve_temporal_scene.py"),
                "--static",
                "--port",
                "0",
                "--guide-root",
                tmp,
                "--qa-log",
                str(Path(tmp) / "qa.sqlite3"),
                "--v4-review-db",
                str(Path(tmp) / "reviews.sqlite3"),
            ]
            with subprocess.Popen(
                command,
                env=dict(os.environ, DAAAM_RUNTIME_ROOT=tmp),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            ) as server:
                try:
                    self.assertTrue(select([server.stdout], [], [], 10)[0])
                    root = urlsplit(server.stdout.readline().strip().split()[-1])
                    url = "/frame?session=20260101_000000&index=3"
                    conn = HTTPConnection(root.netloc, timeout=5)
                    self.addCleanup(conn.close)

                    def request(**headers):
                        conn.request("GET", url, headers=headers)
                        res = conn.getresponse()
                        self.assertEqual(res.getheader("Cache-Control"), "private, no-cache")
                        return res.status, res.read(), res.getheader("ETag")

                    status, data, tag = request()
                    self.assertEqual((status, data), (200, b"first"))
                    self.assertTrue(tag)
                    self.assertEqual(request(**{"If-None-Match": tag}), (304, b"", tag))
                    self.assertEqual(request(Range="bytes=1-3"), (206, b"irs", tag))
                    other = path.with_suffix(".tmp")
                    other.write_bytes(b"other")
                    other.replace(path)
                    status, data, changed = request(**{"If-None-Match": tag})
                    self.assertEqual((status, data), (200, b"other"))
                    self.assertNotEqual(changed, tag)

                    def fetch(i):
                        client = HTTPConnection(root.netloc, timeout=5)
                        try:
                            client.request("GET", url, headers={"If-None-Match": tag if i % 2 else changed})
                            response = client.getresponse()
                            return response.status, response.read()
                        finally:
                            client.close()

                    with ThreadPoolExecutor(12) as pool:
                        self.assertEqual(list(pool.map(fetch, range(36))), [(304, b""), (200, b"other")] * 18)
                    for name, expected in [
                        ("history-v41-0123456789abcdefabcd.jpg", "private, max-age=31536000, immutable"),
                        ("history-v41-0123.jpg", "no-cache"),
                        ("history-frame-20260101_000000-000003.png", "no-cache"),
                    ]:
                        (Path(tmp) / name).write_bytes(b"image")
                        conn.request("GET", "/guide/" + name)
                        response = conn.getresponse()
                        self.assertEqual(response.read(), b"image")
                        self.assertEqual(response.getheader("Cache-Control"), expected)
                finally:
                    server.terminate()
