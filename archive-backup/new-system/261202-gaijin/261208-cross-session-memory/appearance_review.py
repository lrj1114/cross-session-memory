"""Local evidence review and append-only publication for appearance candidates."""
from argparse import ArgumentParser
from functools import partial
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import subprocess
import sys
from urllib.parse import parse_qs, quote, urlsplit

from memory_inputs import HERE, project_path, read_json
from reconcile_session import connect, insert_event

DIR = HERE / "appearance-review"
REPORT = DIR / "review.json"
LEDGER = HERE / "master_memory-reviewed.sqlite3"
TITLE = "跨期新增审核"
REFRESH = HERE / "legacy-layout-viewer"


def key(row):
    return row["entity_id"]


def event_id(row, sid):
    return f"change:{sid}:appeared:{key(row)}"


def append_event(row, sid, db, *, review_label, summary=None):
    views = row["review"]["views"]
    current = next(v for v in views if v["session_id"] == sid)
    if not any(v["session_id"] != sid for v in views):
        raise ValueError("Historical evidence required")
    con = connect(db)
    try:
        with con:
            con.execute("BEGIN IMMEDIATE")
            eid = event_id(row, sid)
            if con.execute("SELECT 1 FROM events WHERE event_id=?", (eid,)).fetchone():
                return False
            meta_row = con.execute("SELECT metadata_json FROM sessions WHERE session_id=?", (sid,)).fetchone()
            meta = json.loads(meta_row[0])
            timestamp = read_json(project_path(meta["timestamps_path"]))[current["frame"]]
            note = summary or row["review"].get("summary_zh") or row["review"].get("vlm", {}).get("summary_zh")
            return insert_event(con, sid, eid, "object_change", change="appeared",
                                p=row["position_m"], summary=note or "经原图审核确认本期新增。",
                                paths=[v["path"] for v in views], entity=key(row), timestamp=timestamp,
                                human_review=review_label, details={**row["review"], "review_status": review_label})
    finally:
        con.close()


def refresh_page():
    for name in ("build_map_data.py", "build_page.py", "publish.py"):
        subprocess.run([sys.executable, "-B", str(REFRESH / name)], check=True)


def evidence_figure(view):
    url = "/image?path=" + quote(view["path"])
    marker = ""
    if view.get("box"):
        x0, y0, x1, y1 = view["box"]
        marker = f'<i class=box style="left:{100*x0/1280}%;top:{100*y0/720}%;width:{100*(x1-x0)/1280}%;height:{100*(y1-y0)/720}%"></i>'
    elif view.get("anchor_uv"):
        x, y = view["anchor_uv"]
        marker = f'<i class=anchor style="left:{100*x/1280}%;top:{100*y/720}%"></i>'
    return (f'<figure><a href="{url}"><img loading=lazy src="{url}">{marker}</a>'
            f'<figcaption>{view["session_id"][:8]} · {view["frame"]} 帧</figcaption></figure>')


class ReviewServer(BaseHTTPRequestHandler):
    def __init__(self, *args, report, db, token, **kwargs):
        self.rows = {}
        for row in report["decisions"]:
            status = row.get("candidate_status")
            if not status and row.get("decision") == "review_appeared":
                status = "waiting"
            if status in {"waiting", "published"}:
                self.rows[key(row)] = {**row, "candidate_status": status}
        self.sid, self.db, self.token = report["session_id"], db, token
        self.assets = {v["path"] for r in self.rows.values() for v in r.get("review", {}).get("views", [])}
        super().__init__(*args, **kwargs)

    def reply(self, value, kind="text/html; charset=utf-8", status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(value)))
        self.end_headers()
        self.wfile.write(value)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/image":
            requested = parse_qs(url.query).get("path", [""])[0]
            if requested in self.assets:
                path = project_path(requested)
                if path.is_file():
                    return self.reply(path.read_bytes(), "image/png")
            return self.send_error(404)
        if url.path != "/":
            return self.send_error(404)
        con = connect(self.db)
        try:
            published = {r[0] for r in con.execute("SELECT event_id FROM events WHERE session_id=?", (self.sid,))}
        finally:
            con.close()
        cards = []
        for row in self.rows.values():
            status = event_id(row, self.sid) in published
            view = sorted(row["review"]["views"], key=lambda v: v["session_id"])
            images = "".join(evidence_figure(v) for v in view)
            desc = row["review"].get("summary_zh") or row["review"].get("vlm", {}).get("summary_zh") or row["class_name"]
            action = "已入账" if status else f'<form method=post action=/approve><input type=hidden name=token value="{self.token}"><input type=hidden name=id value="{html.escape(key(row),quote=True)}"><button>确认新增并发布</button></form>'
            cards.append(f'<article><h2>{html.escape(desc)}</h2><p>{html.escape(key(row))}</p><div class=images>{images}</div>{action}</article>')
        markup = f"""<!doctype html><meta charset=utf-8><title>{TITLE}</title>
<style>body{{max-width:1260px;margin:auto;padding:24px;font:16px system-ui;background:#edf3f3;color:#1b3b40}}article{{padding:18px;border:1px solid #b9cbcd;background:white;margin:16px 0}}.images{{display:flex;flex-wrap:wrap}}figure{{flex:1;min-width:250px;margin:8px}}figure a{{position:relative;display:block}}img{{width:100%;display:block}}i{{position:absolute;box-sizing:border-box;pointer-events:none}}.box{{border:2px solid #ff741f}}.anchor{{border:2px solid #00e7da;border-radius:50%;width:15px;height:15px;transform:translate(-50%,-50%)}}button{{padding:9px 14px}}h2{{font-size:19px}}</style>
<h1>{TITLE}</h1><p>核对两期的同一位置后，可将候选追加到正式账本。</p>{''.join(cards)}"""
        self.reply(markup.encode())

    def do_POST(self):
        if self.path != "/approve" or int(self.headers.get("Content-Length", 0)) not in range(1, 4097):
            return self.send_error(400)
        form = parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode())
        if form.get("token") != [self.token]:
            return self.send_error(403)
        row = self.rows.get(form.get("id", [""])[0])
        if not row or row.get("candidate_status") != "waiting":
            return self.send_error(404)
        try:
            append_event(row, self.sid, self.db, review_label="operator_confirmed")
            if self.db == LEDGER:
                refresh_page()
        except (ValueError, subprocess.CalledProcessError) as error:
            return self.send_error(500, explain=html.escape(str(error)))
        self.send_response(303)
        self.send_header("Location", "/")
        self.end_headers()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8773)
    parser.add_argument("--db", type=Path, default=LEDGER)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    handler = partial(ReviewServer, report=read_json(args.report), db=args.db.resolve(), token=secrets.token_urlsafe(24))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Review http://localhost:{args.port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
