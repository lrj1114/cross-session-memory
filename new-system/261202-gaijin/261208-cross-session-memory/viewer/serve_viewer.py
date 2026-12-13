#!/usr/bin/env python3
"""Serve the local 4D viewer with read-only access to the SQLite master ledger."""
from __future__ import annotations

import argparse
from contextlib import closing
from functools import lru_cache, partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import shutil
import sqlite3
from urllib.parse import parse_qs, unquote, urlencode, urlsplit

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
BACKUP_ASSETS = HERE.parent / "viewer-backup/web-gdino-sam2"
STATIC_FILES = {"index.html", "map_v1.json", "viewer.css", "map.js", "viewer.js"}
MEDIA_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
EVENT_FIELDS = """
    event_id, session_id, event_type, change_type, position_m, summary_zh, evidence_paths,
    confidence, human_review, entity_id, related_entity_id, event_time_s, details_json
"""


def open_ledger(database: Path):
    conn = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=5)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    conn.execute("BEGIN")
    return conn


def json_value(value, fallback=None):
    return json.loads(value) if value is not None else fallback


def resolve_input(raw_path: str, workspace: Path, database: Path) -> Path | None:
    if not raw_path:
        return None
    path = Path(raw_path)
    if ".." in path.parts:
        return None
    roots = (workspace, database.parent) if database.parent != workspace else (workspace,)
    candidates = (path,) if path.is_absolute() else tuple(root / path for root in roots)
    for candidate in candidates:
        if any(root in candidate.parents for root in roots) and candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=32)
def read_route(path: Path, mtime_ns: int, transform_json: str) -> list[list[float]]:
    transform = json.loads(transform_json)
    route = []
    with path.open() as poses:
        for frame, line in enumerate(poses):
            if frame % 10 != 0:
                continue
            values = line.split()
            if len(values) != 16:
                raise ValueError(f"expected 16 matrix values per pose in {path}")
            translation = [float(values[index]) for index in (3, 7, 11)] + [1.0]
            route.append([
                round(sum(value * position for value, position in zip(row, translation)), 3)
                for row in transform[:3]
            ])
    return route


def list_sessions(conn: sqlite3.Connection) -> list[dict]:
    return [dict(row) for row in conn.execute(
        """
        SELECT session_id, seq_no, captured_at, map_version, icp_median_err
        FROM sessions ORDER BY seq_no
        """
    )]


def event_payload(row: sqlite3.Row) -> dict:
    result = dict(row)
    paths = json_value(result.pop("evidence_paths"), [])
    details = json_value(result.pop("details_json"), {})
    views = {
        view["path"]: view for view in details.get("views", []) or []
        if isinstance(view, dict) and isinstance(view.get("path"), str)
    }
    result["evidence"] = [
        {
            "url": "/api/evidence?" + urlencode({"event_id": row["event_id"], "index": index}),
            "filename": Path(path).name,
            "session_id": views.get(path, {}).get("session_id"),
            "frame": views.get(path, {}).get("frame"),
            "bbox": views.get(path, {}).get("box"),
            "anchor": views.get(path, {}).get("anchor_uv"),
        }
        for index, path in enumerate(paths)
        if isinstance(path, str) and path
    ]
    result["position_m"] = json_value(result["position_m"])
    result["position_end"] = details.get("position_end")
    result["duration_s"] = details.get("duration_s")
    verdict = details.get("vlm")
    result["review_confidence"] = verdict.get("confidence") if isinstance(verdict, dict) else None
    return result


def get_snapshot(conn: sqlite3.Connection, session_id: str, workspace: Path, database: Path):
    row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
    if row is None:
        return None
    entities = []
    for entity in conn.execute(
        """
        WITH observed AS (
            SELECT o.entity_id, o.position_m, s.seq_no, o.observation_kind, o.status_after,
                ROW_NUMBER() OVER (PARTITION BY o.entity_id
                    ORDER BY s.seq_no DESC, (o.observation_kind = 'state') DESC, o.obs_id DESC
                ) AS state_rank,
                MAX(CASE WHEN o.observation_kind = 'seen' THEN s.seq_no END) OVER (
                    PARTITION BY o.entity_id
                ) AS last_observed
            FROM entity_observations o
            JOIN sessions s ON s.session_id = o.session_id
            WHERE s.seq_no <= ? AND o.observation_kind IN ('seen', 'state')
        ),
        positions AS (
            SELECT o.entity_id, o.position_m,
                ROW_NUMBER() OVER (
                    PARTITION BY o.entity_id ORDER BY s.seq_no DESC, o.obs_id DESC
                ) AS position_rank
            FROM entity_observations o
            JOIN sessions s ON s.session_id = o.session_id
            WHERE s.seq_no <= ? AND o.observation_kind = 'seen' AND o.position_m IS NOT NULL
        )
        SELECT e.entity_id, e.class_name, e.mobility, e.desc_zh, e.entity_kind, e.first_seen_seq,
            a.last_observed AS last_seen_seq, COALESCE(a.status_after, 'live') AS status,
            COALESCE(p.position_m, a.position_m) AS position_m
        FROM entities e
        JOIN observed a ON a.entity_id = e.entity_id AND a.state_rank = 1
        LEFT JOIN positions p ON p.entity_id = e.entity_id AND p.position_rank = 1
        WHERE NOT EXISTS (
            SELECT 1 FROM sessions rejected_session,
                json_each(rejected_session.metadata_json, '$.rejected_background_entities') rejected
            WHERE rejected.key = e.entity_id
        )
        ORDER BY e.class_name, e.first_seen_seq, e.entity_id
        """,
        (row["seq_no"], row["seq_no"]),
    ):
        payload = dict(entity)
        payload["position_m"] = json_value(payload["position_m"])
        entities.append(payload)
    metadata = json_value(row["metadata_json"], {})
    poses = resolve_input(metadata.get("poses_path", ""), workspace, database)
    route = (
        read_route(poses, poses.stat().st_mtime_ns, row["T_master_from_session"])
        if poses else []
    )
    events = [
        event_payload(event) for event in conn.execute(
            f"""
            SELECT {EVENT_FIELDS} FROM events WHERE session_id = ?
            ORDER BY (event_type = 'object_change') DESC, event_time_s, event_id
            """,
            (session_id,),
        )
    ]
    return {"entities": entities, "events": events, "route": route}


def get_entity_history(conn: sqlite3.Connection, entity_id: str):
    entity = conn.execute(
        """
        SELECT entity_id, class_name, mobility, entity_kind, desc_zh, first_seen_seq
        FROM entities WHERE entity_id = ?
        """,
        (entity_id,),
    ).fetchone()
    if entity is None:
        return None
    observations = []
    for observation in conn.execute(
        """
        SELECT o.obs_id, o.session_id, o.valid_interval, o.source_frame_path, o.bbox_2d,
            o.native_dsg_id, o.vlm_verdict, o.position_m, o.observation_kind, o.status_after,
            o.evidence_json, s.seq_no
        FROM entity_observations o JOIN sessions s ON s.session_id = o.session_id
        WHERE o.entity_id = ? ORDER BY s.seq_no, (o.observation_kind = 'state'), o.obs_id
        """,
        (entity_id,),
    ):
        item = dict(observation)
        for field in ("valid_interval", "bbox_2d", "position_m", "vlm_verdict"):
            item[field] = json_value(item[field])
        evidence_metadata = json_value(item.pop("evidence_json"), {})
        item["decision"] = evidence_metadata.get("decision")
        frame_path = item.pop("source_frame_path")
        view = next((v for v in evidence_metadata.get("review_views", []) if v.get("path") == frame_path), {})
        item["evidence"] = (
            {"url": "/api/evidence?" + urlencode({"obs_id": item["obs_id"]}),
             "filename": Path(frame_path).name, "bbox": view.get("box"), "anchor": view.get("anchor_uv")}
            if frame_path else None
        )
        observations.append(item)
    edges = [dict(edge) for edge in conn.execute(
        """
        SELECT g.src_id, g.dst_id, g.edge_type, g.session_id, s.seq_no,
            src.class_name AS src_class, dst.class_name AS dst_class
        FROM graph_edges g JOIN sessions s ON s.session_id = g.session_id
        LEFT JOIN entities src ON src.entity_id = g.src_id
        LEFT JOIN entities dst ON dst.entity_id = g.dst_id
        WHERE (g.src_id = ? OR g.dst_id = ?) AND g.edge_type IN ('REPLACED_BY', 'IN_GROUP')
        ORDER BY s.seq_no, g.edge_type, g.src_id, g.dst_id
        """,
        (entity_id, entity_id),
    )]
    return {"entity": dict(entity), "observations": observations, "edges": edges}


def get_evidence_path(conn: sqlite3.Connection, params: dict) -> str:
    obs_id = params.get("obs_id")
    if obs_id:
        row = conn.execute(
            "SELECT source_frame_path FROM entity_observations WHERE obs_id = ?", (obs_id,)
        ).fetchone()
        return row["source_frame_path"] if row and row["source_frame_path"] else ""
    event_id = params.get("event_id")
    try:
        index = int(params.get("index", ""))
    except ValueError:
        return ""
    row = conn.execute(
        "SELECT evidence_paths FROM events WHERE event_id = ?", (event_id,)
    ).fetchone()
    paths = json_value(row["evidence_paths"], []) if row else []
    value = paths[index] if 0 <= index < len(paths) else ""
    return value if isinstance(value, str) else ""


class ViewerHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, database: Path, workspace: Path, **kwargs):
        self.database = database
        self.workspace = workspace
        super().__init__(*args, **kwargs)

    def send_file(self, path: Path, *, private: bool = False) -> None:
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        with path.open("rb") as content:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(path.stat().st_size))
            self.send_header("Cache-Control", "private, no-store" if private else "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            shutil.copyfileobj(content, self.wfile)

    def send_json(self, data, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        path = unquote(url.path)
        filename = path.lstrip("/") or "index.html"
        if filename in STATIC_FILES:
            self.send_file(HERE / filename)
        elif path.startswith("/backup/") and Path(filename).parent == Path("backup"):
            self.send_file(BACKUP_ASSETS / Path(filename).name)
        elif path.startswith("/api/"):
            params = {key: items[0] for key, items in parse_qs(url.query).items()}
            self.serve_api(path, params)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def serve_api(self, path: str, params: dict) -> None:
        try:
            with closing(open_ledger(self.database)) as conn:
                if path == "/api/sessions":
                    result = list_sessions(conn)
                elif path == "/api/session":
                    result = get_snapshot(conn, params.get("session_id", ""), self.workspace, self.database)
                elif path == "/api/entity":
                    result = get_entity_history(conn, params.get("entity_id", ""))
                elif path == "/api/evidence":
                    raw_path = get_evidence_path(conn, params)
                    asset = resolve_input(raw_path, self.workspace, self.database)
                    if asset and asset.suffix.lower() in MEDIA_SUFFIXES:
                        self.send_file(asset, private=True)
                    else:
                        self.send_error(HTTPStatus.NOT_FOUND, "Evidence file is unavailable")
                    return
                else:
                    result = None
        except (OSError, sqlite3.Error, ValueError) as error:
            self.log_error("%s", error)
            self.send_json({"error": "读取主账本或数据文件失败，请检查服务日志。"}, HTTPStatus.SERVICE_UNAVAILABLE)
            return
        if result is None:
            self.send_json({"error": "没有这条记录。"}, HTTPStatus.NOT_FOUND)
        else:
            self.send_json(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    reviewed = HERE.parent / "master_memory-reviewed.sqlite3"
    parser.add_argument("--db", type=Path, default=reviewed if reviewed.exists() else HERE.parent / "master_memory.sqlite3")
    parser.add_argument("--workspace", type=Path, default=PROJECT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8772)
    args = parser.parse_args()
    database = args.db.resolve()
    with closing(open_ledger(database)) as connection:
        list_sessions(connection)
    handler = partial(ViewerHandler, database=database, workspace=args.workspace.resolve())
    with ThreadingHTTPServer((args.host, args.port), handler) as server:
        print(f"4D 园区记忆 http://{args.host}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
