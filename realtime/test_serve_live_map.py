"""Exercise the read-only patrol viewer with a transient loopback server."""

import json
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from web.serve_live_map import make_handler


class LiveMapServer(unittest.TestCase):
    def setUp(self):
        self.run = Path(self.enterContext(TemporaryDirectory()))
        self.rgb = self.run / "dataset/rgb"
        self.rgb.mkdir(parents=True)
        self.snapshot = self.run / "live_map.json"

    def start(self, dataset=None):
        with patch("web.serve_live_map.reference_map", return_value=None):
            handler = make_handler(self.run, dataset)
        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), handler))
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.port = server.server_port

    def get(self, path, headers=None):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=3)
        try:
            conn.request("GET", path, headers=headers or {})
            with conn.getresponse() as response:
                return response.status, response.read(), response.getheader("ETag")
        finally:
            conn.close()

    def test_wait_empty_patrol_and_atomic_refresh(self):
        self.start()
        self.assertEqual(self.get("/api/live")[0], 204)
        self.assertIn("园区实时巡检".encode(), self.get("/")[1])
        sample = {"stage": "running", "frame": 0, "events": [], "tracks": []}
        self.snapshot.write_text(json.dumps(sample))
        status, body, tag = self.get("/api/live")
        self.assertEqual((status, json.loads(body)), (200, sample))
        self.assertTrue(tag)
        cached = {"If-None-Match": tag}
        self.assertEqual(self.get("/api/live", cached)[0], 304)
        sample["frame"] = 1
        tmp = self.snapshot.with_suffix(".tmp")
        tmp.write_text(json.dumps(sample))
        tmp.replace(self.snapshot)
        status, body, new_tag = self.get("/api/live", cached)
        self.assertEqual((status, json.loads(body)), (200, sample))
        self.assertNotEqual(tag, new_tag)

    def test_only_named_rgb_under_the_configured_dataset(self):
        self.start(self.rgb.parent)
        (self.rgb / "000000.png").write_bytes(b"frame 0")
        self.assertEqual(self.get("/rgb/000000.png")[:2], (200, b"frame 0"))
        other = self.run / "000001.png"
        other.write_bytes(b"private")
        (self.rgb / other.name).symlink_to(other)
        self.snapshot.symlink_to(other)
        self.assertEqual(self.get("/api/live")[0], 204)
        for path in ("/rgb/000001.png", "/rgb/../../000001.png", "/rgb/0.png", "/memory.sqlite3"):
            self.assertEqual(self.get(path)[0], 404)
        self.assertEqual(self.get("/", {"Host": "example.invalid"})[0], 403)

    def test_dataset_is_opt_in(self):
        self.start()
        (self.rgb / "000000.png").write_bytes(b"private")
        self.assertEqual(self.get("/rgb/000000.png")[0], 404)

    def test_comparison_must_match_the_live_change_and_filename(self):
        self.start()
        images = self.run / "alert_images"
        images.mkdir()
        image = images / "002_departed_traffic_cone_f520.jpg"
        image.write_bytes(b"comparison")
        route = "/alert_images/" + image.name
        change = {"seq": 2, "change_type": "departed", "class_name": "traffic_cone", "detected_frame": 520}
        for ref in (str(image), "alert_images/" + image.name):
            self.snapshot.write_text(json.dumps({"changes": [dict(change, comparison_image=ref)]}))
            self.assertEqual(self.get(route)[:2], (200, b"comparison"))
        for overrides in ({"seq": 3}, {"change_type": "appeared"}, {"detected_frame": 521},
                          {"class_name": "car"}, {"comparison_image": str(self.run / image.name)}):
            row = {**change, "comparison_image": str(image), **overrides}
            self.snapshot.write_text(json.dumps({"changes": [row]}))
            self.assertEqual(self.get(route)[0], 404)
        self.snapshot.write_text(json.dumps({"changes": []}))
        self.assertEqual(self.get(route)[0], 404)

    def test_comparison_cannot_escape_alert_directory(self):
        self.start()
        images = self.run / "alert_images"
        images.mkdir()
        image = images / "010_replaced_car_f742.jpg"
        private = self.run / image.name
        private.write_bytes(b"private")
        image.symlink_to(private)
        change = {"seq": 10, "change_type": "replaced", "class_name": "car", "detected_frame": 742,
                  "comparison_image": str(image)}
        self.snapshot.write_text(json.dumps({"changes": [change]}))
        for path in (image.name, "../" + image.name, "other.jpg", "%2e%2e/" + image.name):
            self.assertEqual(self.get("/alert_images/" + path)[0], 404)
        image.unlink()
        images.rmdir()
        images.symlink_to(self.run)
        self.assertEqual(self.get("/alert_images/" + image.name)[0], 404)


if __name__ == "__main__":
    unittest.main()
