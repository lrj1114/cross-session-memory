"""Read-only loopback viewer for one patrol's atomic live_map.json snapshots."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
COMPARISON = re.compile(r"/alert_images/([0-9]{3,}_(?:appeared|replaced|departed|occluded)_[a-z0-9_]+_f[0-9]+\.jpg)")


def registered_comparison(snapshot: Path, name: str) -> Path | None:
    """Serve only a local image referenced by the current change, never the path supplied by the model."""
    path = snapshot.parent / "alert_images" / name
    if (snapshot.is_symlink() or not snapshot.is_file() or path.parent.is_symlink()
            or path.is_symlink() or not path.is_file()):
        return None
    references = (str(path), str(path.relative_to(snapshot.parent)))
    for row in json.loads(snapshot.read_bytes()).get("changes", []):
        if row.get("comparison_image") not in references or not isinstance(row.get("seq"), int):
            continue
        expected = f"{row['seq']:03d}_{row.get('change_type')}_{row.get('class_name')}_f{row.get('detected_frame')}.jpg"
        if name == expected:
            return path
    return None


def reference_map():
    """Project the fixed map_v1 XYZ points once, in the guide's 30° orientation."""
    cloud = HERE.parent / "map_index/map_v1.pcd"
    if not cloud.is_file():
        return None
    try:
        import numpy as np

        with cloud.open("rb") as stream:
            header = [stream.readline().strip() for _ in range(11)]
            if b"FIELDS x y z" not in header or header[-1] != b"DATA binary":
                return None
            xyz = np.fromfile(stream, dtype="<f4").reshape(-1, 3)
        xy = xyz[:, :2]
        xy = xy[np.isfinite(xy).all(axis=1)]
        # Browser coordinates grow downwards.
        c = 3**0.5 / 2
        grid = np.rint(xy @ np.array([[c, -0.5], [-0.5, -c]]) * 8).astype(int)
        x, y = grid.min(axis=0)
        w, h = grid.max(axis=0) - [x, y] + 1
        if w * h > 8_000_000:
            return None
        density = np.zeros((h, w), dtype=np.int32)
        np.add.at(density, (grid[:, 1] - y, grid[:, 0] - x), 1)
        alpha = np.minimum(180, np.sqrt(density) * 62).astype("u1")
        return {"x": x / 8, "y": y / 8, "w": int(w), "h": int(h), "pixels": base64.b64encode(alpha).decode("ascii")}
    except (ImportError, OSError, ValueError):
        return None


def make_handler(run_dir: Path, dataset: Path | None):
    snapshot = run_dir.resolve() / "live_map.json"
    rgb = (dataset / "rgb").resolve() if dataset else None
    frame_roots = {rgb}
    # The bundled multi-session dataset links each numbered RGB file to the
    # original recording. Only allow that recording's RGB directory as an alias.
    runtime = HERE.parents[1] / "daaam-runtime"
    if rgb and rgb.is_relative_to(runtime / "multi-session-20261031/datasets"):
        source = (rgb / "000000.png").resolve().parent
        if source.name == "rgb" and source.is_relative_to(runtime):
            frame_roots.add(source)
    page = (HERE / "live_map.html").read_text(encoding="utf-8")
    page = page.replace("/*REFERENCE*/null", json.dumps(reference_map()))
    page = page.replace("/*HAS_RGB*/false", json.dumps(rgb is not None)).encode()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data=b"", content_type="text/plain", tag=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
            if tag:
                self.send_header("ETag", tag)
            if status != 304:
                self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if data:
                self.wfile.write(data)

        def do_GET(self):
            if self.headers.get("Host", "").split(":")[0] not in {"localhost", "127.0.0.1"}:
                return self.reply(403)
            path = urlsplit(self.path).path
            try:
                if path in {"/", "/live_map.html"}:
                    return self.reply(200, page, "text/html; charset=utf-8")
                if path in {"/api/live", "/live_map.json"}:
                    if snapshot.is_symlink() or not snapshot.is_file():
                        return self.reply(204)
                    # Open once so a concurrent rename cannot mix generations.
                    with snapshot.open("rb") as stream:
                        stat = os.fstat(stream.fileno())
                        tag = f'"{stat.st_ino}-{stat.st_size}-{stat.st_mtime_ns}"'
                        if self.headers.get("If-None-Match") == tag:
                            return self.reply(304, tag=tag)
                        return self.reply(200, stream.read(), "application/json; charset=utf-8", tag)
                match = re.fullmatch(r"/rgb/([0-9]{6}\.png)", path)
                if rgb and match:
                    name = match[1]
                    image = (rgb / name).resolve()
                    if image.name == name and image.parent in frame_roots and image.is_file():
                        return self.reply(200, image.read_bytes(), "image/png")
                if match := COMPARISON.fullmatch(path):
                    image = registered_comparison(snapshot, match[1])
                    if image:
                        return self.reply(200, image.read_bytes(), "image/jpeg")
            except (BrokenPipeError, ConnectionResetError):
                return
            except (OSError, json.JSONDecodeError):
                return self.reply(503)
            return self.reply(404)

        def log_request(self, code="-", size="-"):
            if int(code) >= 400:
                super().log_request(code, size)

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="Optional source dataset containing rgb/000000.png")
    parser.add_argument("--port", type=int, default=8769)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.run_dir, args.dataset)) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
