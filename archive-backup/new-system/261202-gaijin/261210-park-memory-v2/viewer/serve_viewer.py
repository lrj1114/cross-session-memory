#!/usr/bin/env python3
"""Serve the local 4D viewer with read-only access to the SQLite master ledger."""
from __future__ import annotations

import argparse
from contextlib import closing
from functools import lru_cache, partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
from pathlib import Path
import shutil
import sqlite3
import sys
from urllib.parse import parse_qs, unquote, urlencode, urlsplit

from legacy_page import PAGE as LEGACY_PAGE, legacy_assets
from recording_audit import audit_snapshot

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1] / "261208-cross-session-memory"))
from object_evidence import box_reviews, reviewed_observation

STATIC_FILES = {"map_v1.json", "viewer.css", "map.js", "viewer.js", "legacy_extensions.css", "legacy_extensions.js"}
FAST_REMAP_RENDER = HERE.parent / "fast-remap" / "render"
FAST_REMAP_PERIODS = ("20260813_152548", "20260827_151638")
FAST_REMAP_FILES = {"index.html", "manifest.json", "remap.js", "remap.css", "weighted-manifest.json"} | {
    f"{prefix}{period}.json" for period in FAST_REMAP_PERIODS for prefix in ("", "weighted-")
}
WEIGHTED_MESHES = {f"/fast-remap/weighted-{period}.ply":
                   FAST_REMAP_RENDER.parent / "quality-restored" / period / "weighted" / "mesh.ply"
                   for period in FAST_REMAP_PERIODS}
MEDIA_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
LOCAL_HOSTS = {"127.0.0.1", "localhost"}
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
        resolved = candidate.resolve()
        if any(root in resolved.parents for root in roots) and resolved.is_file():
            return resolved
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


def event_payload(row: sqlite3.Row, private_ids: set[str] | None = None) -> dict:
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
            "session_id": views.get(path, {}).get("session_id") or row["session_id"],
            "frame": views.get(path, {}).get("frame", image_frame(path)),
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
    if private_ids and private_ids.intersection((row["entity_id"], row["related_entity_id"])):
        result["evidence"] = []
        for key in ("entity_id", "related_entity_id"):
            if result[key] in private_ids:
                result[key] = None
    return result


def image_frame(path: str):
    stem = Path(path).stem
    return int(stem) if stem.isascii() and stem.isdecimal() else None


def person_ids(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT entity_id FROM entities WHERE entity_kind = 'person'")}


def get_snapshot(conn: sqlite3.Connection, session_id: str, workspace: Path, database: Path, *, allow_person_search=False):
    row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
    if row is None:
        return None
    reviewed = box_reviews(conn)
    visible = """
        SELECT o.* FROM entity_observations o LEFT JOIN observation_box_reviews b USING(obs_id)
        WHERE b.obs_id IS NULL OR b.bbox_2d IS NOT NULL
    """ if reviewed else "SELECT * FROM entity_observations"
    entities = []
    for entity in conn.execute(
        f"""
        WITH visible_observations AS ({visible}), observed AS (
            SELECT o.entity_id, o.position_m, s.seq_no, o.observation_kind, o.status_after,
                ROW_NUMBER() OVER (PARTITION BY o.entity_id
                    ORDER BY s.seq_no DESC, (o.observation_kind = 'state') DESC, o.obs_id DESC
                ) AS state_rank,
                MAX(CASE WHEN o.observation_kind = 'seen' THEN s.seq_no END) OVER (
                    PARTITION BY o.entity_id
                ) AS last_observed
            FROM visible_observations o
            JOIN sessions s ON s.session_id = o.session_id
            WHERE s.seq_no <= ? AND o.observation_kind IN ('seen', 'state')
        ),
        positions AS (
            SELECT o.entity_id, o.position_m,
                ROW_NUMBER() OVER (
                    PARTITION BY o.entity_id ORDER BY s.seq_no DESC, o.obs_id DESC
                ) AS position_rank
            FROM visible_observations o
            JOIN sessions s ON s.session_id = o.session_id
            WHERE s.seq_no <= ? AND o.observation_kind = 'seen' AND o.position_m IS NOT NULL
        )
        SELECT e.entity_id, e.class_name, e.mobility, e.desc_zh, e.entity_kind, e.first_seen_seq,
            a.last_observed AS last_seen_seq, COALESCE(a.status_after, 'live') AS status,
            COALESCE(p.position_m, a.position_m) AS position_m
        FROM entities e
        JOIN observed a ON a.entity_id = e.entity_id AND a.state_rank = 1
        LEFT JOIN positions p ON p.entity_id = e.entity_id AND p.position_rank = 1
        WHERE a.last_observed IS NOT NULL AND (? OR e.entity_kind <> 'person') AND NOT EXISTS (
            SELECT 1 FROM sessions rejected_session,
                json_each(rejected_session.metadata_json, '$.rejected_background_entities') rejected
            WHERE rejected.key = e.entity_id
        )
        ORDER BY e.class_name, e.first_seen_seq, e.entity_id
        """,
        (row["seq_no"], row["seq_no"], allow_person_search),
    ):
        payload = dict(entity)
        payload["position_m"] = json_value(payload["position_m"])
        entities.append(payload)
    metadata = json_value(row["metadata_json"], {})
    poses = resolve_input(metadata.get("poses_path") or "", workspace, database)
    route = (
        read_route(poses, poses.stat().st_mtime_ns, row["T_master_from_session"])
        if poses else []
    )
    private_ids = person_ids(conn)
    events = [
        event_payload(event, private_ids) for event in conn.execute(
            f"""
            SELECT {EVENT_FIELDS} FROM events WHERE session_id = ?
            ORDER BY (event_type = 'object_change') DESC, event_time_s, event_id
            """,
            (session_id,),
        )
    ]
    return {"entities": entities, "events": events, "route": route}


def observation_evidence(observation):
    path = observation["source_frame_path"]
    review = observation.get("box_review") or {}
    if not path or review.get("status", "verified") != "verified":
        return None
    metadata = json_value(observation["evidence_json"], {})
    view = next((item for item in metadata.get("review_views", []) if item.get("path") == path), {})
    result = {
        "url": "/api/evidence?" + urlencode({"obs_id": observation["obs_id"]}),
        "session_id": observation["session_id"], "frame": image_frame(path), "filename": Path(path).name,
        "bbox": json_value(observation["bbox_2d"]) or view.get("box"), "anchor": view.get("anchor_uv")
    }
    sign = metadata.get("sign_review") or {}
    if sign.get("role") == "group":
        marks = sign.get("reference_boxes") or []
        if isinstance(marks, dict):
            marks = marks.values()
        result["boxes"] = [mark.get("box", mark.get("bbox")) if isinstance(mark, dict) else mark for mark in marks]
    if review.get("kind") == "group_representative" or metadata.get("representative_member_track_id"):
        result["representative_member"] = True
    return result


def get_entity_history(conn: sqlite3.Connection, entity_id: str, *, allow_person_search=False):
    entity = conn.execute(
        """
        SELECT entity_id, class_name, mobility, entity_kind, desc_zh, first_seen_seq
        FROM entities WHERE entity_id = ? AND (? OR entity_kind <> 'person')
        """,
        (entity_id, allow_person_search),
    ).fetchone()
    if entity is None:
        return None
    observations = []
    reviewed = box_reviews(conn)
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
        observation = reviewed_observation(observation, reviewed)
        if observation.get("box_review", {}).get("status", "verified") != "verified":
            continue
        item = dict(observation)
        item.pop("box_review", None)
        for field in ("valid_interval", "bbox_2d", "position_m", "vlm_verdict"):
            item[field] = json_value(item[field])
        evidence_metadata = json_value(item.pop("evidence_json"), {})
        item["decision"] = evidence_metadata.get("decision")
        item.pop("source_frame_path")
        if entity["entity_kind"] == "person":
            item.update(bbox_2d=None, vlm_verdict=None, evidence=None)
        else:
            item["evidence"] = observation_evidence(observation)
        observations.append(item)
    edges = [dict(edge) for edge in conn.execute(
        """
        SELECT g.src_id, g.dst_id, g.edge_type, g.session_id, s.seq_no,
            src.class_name AS src_class, dst.class_name AS dst_class,
            CASE WHEN g.src_id = ? THEN ge_dst.event_id ELSE ge_src.event_id END AS related_event
        FROM graph_edges g JOIN sessions s ON s.session_id = g.session_id
        LEFT JOIN entities src ON src.entity_id = g.src_id
        LEFT JOIN entities dst ON dst.entity_id = g.dst_id
        LEFT JOIN events ge_src ON ge_src.event_id = g.src_id
        LEFT JOIN events ge_dst ON ge_dst.event_id = g.dst_id
        WHERE (g.src_id = ? OR g.dst_id = ?)
            AND g.edge_type IN ('REPLACED_BY', 'IN_GROUP', 'PARTICIPATED_IN', 'INTERACTED_WITH')
            AND (? OR (COALESCE(src.entity_kind, '') <> 'person' AND COALESCE(dst.entity_kind, '') <> 'person'))
        ORDER BY s.seq_no, g.edge_type, g.src_id, g.dst_id
        """,
        (entity_id, entity_id, entity_id, allow_person_search),
    )]
    return {"entity": dict(entity), "observations": observations, "edges": edges}


def get_evidence_path(conn: sqlite3.Connection, params: dict) -> str:
    obs_id = params.get("obs_id")
    if obs_id:
        row = conn.execute(
            """SELECT o.* FROM entity_observations o JOIN entities e USING (entity_id)
               WHERE o.obs_id = ? AND e.entity_kind <> 'person'""", (obs_id,)
        ).fetchone()
        if row:
            row = reviewed_observation(row, box_reviews(conn))
            if row.get("box_review", {}).get("status", "verified") == "verified":
                return row["source_frame_path"] or ""
        return ""
    event_id = params.get("event_id")
    try:
        index = int(params.get("index", ""))
    except ValueError:
        return ""
    row = public_event_evidence(conn, event_id)
    paths = json_value(row["evidence_paths"], []) if row else []
    value = paths[index] if 0 <= index < len(paths) else ""
    return value if isinstance(value, str) else ""


def public_event_evidence(conn, event_id):
    return conn.execute(
        f"""SELECT {EVENT_FIELDS} FROM events WHERE event_id = ? AND NOT EXISTS (
            SELECT 1 FROM entities e WHERE e.entity_kind = 'person'
                AND e.entity_id IN (events.entity_id, events.related_entity_id))""", (event_id,)
    ).fetchone()


def answer_evidence(conn, reference):
    obs_id = reference.get("obs_id")
    if isinstance(obs_id, str):
        observation = conn.execute(
            """SELECT o.* FROM entity_observations o JOIN entities e USING (entity_id)
               WHERE o.obs_id = ? AND e.entity_kind <> 'person'""", (obs_id,)
        ).fetchone()
        return observation_evidence(reviewed_observation(observation, box_reviews(conn))) if observation else None
    event_id = reference.get("event_id")
    if not isinstance(event_id, str):
        return None
    event = public_event_evidence(conn, event_id)
    if event is None:
        return None
    cards = event_payload(event)["evidence"]
    index = reference.get("index")
    if type(index) is int:
        url = "/api/evidence?" + urlencode({"event_id": event_id, "index": index})
        return next((card for card in cards if card["url"] == url), None)
    path = reference.get("path")
    if isinstance(path, str):
        paths = json_value(event["evidence_paths"], [])
        if path in paths:
            url = "/api/evidence?" + urlencode({"event_id": event_id, "index": paths.index(path)})
            return next((card for card in cards if card["url"] == url), None)
    return None


def answer_payload(conn, result, allow_person_search):
    private_ids = set() if allow_person_search else person_ids(conn)
    points = []
    for point in result.get("map_points", [])[:40]:
        if not isinstance(point, dict):
            continue
        position = point.get("position_m")
        if not isinstance(position, (list, tuple)) or len(position) != 3 or not all(
            type(value) in (int, float) and math.isfinite(value) for value in position
        ):
            continue
        if point.get("entity_id") in private_ids:
            continue
        points.append({"position_m": position, **{
            key: point[key] for key in ("entity_id", "event_id", "session_id", "label")
            if isinstance(point.get(key), str)
        }})
    evidence = {}
    refs = [] if result.get("skill") == "retrieve-person-trace" else result.get("evidence_refs", [])
    for reference in refs:
        if not isinstance(reference, dict):
            continue
        card = answer_evidence(conn, reference)
        if card:
            evidence[card["url"]] = card
        if len(evidence) == 12:
            break
    payload = {
        "answer": result.get("answer") or "主账本未提供可用答案。",
        "status": result.get("status", "ok"),
        "matched_count": result.get("matched_count"),
        "map_points": points, "evidence": list(evidence.values())
    }
    inspection = result.get("evidence_inspection")
    if isinstance(inspection, dict) and result.get("skill") != "retrieve-person-trace":
        payload["evidence_inspection"] = {
            key: inspection[key] for key in ("status", "answer", "message")
            if isinstance(inspection.get(key), str)
        }
    return payload


class ViewerHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, database: Path, workspace: Path, memory_skills, allow_person_search: bool,
                 guide_assets: dict[str, Path], **kwargs):
        self.database = database
        self.workspace = workspace
        self.memory_skills = memory_skills
        self.allow_person_search = allow_person_search
        self.guide_assets = guide_assets
        super().__init__(*args, **kwargs)

    def local_origin(self):
        host = self.headers.get("Host", "")
        return host.partition(":")[0] in LOCAL_HOSTS and self.headers.get("Origin", f"http://{host}") == f"http://{host}"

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
            try:
                shutil.copyfileobj(content, self.wfile)
            except (BrokenPipeError, ConnectionResetError):
                return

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
        if not self.local_origin():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        url = urlsplit(self.path)
        path = unquote(url.path)
        filename = path.lstrip("/")
        if path in {"/", "/index.html"}:
            self.send_file(LEGACY_PAGE)
        elif path in {"/workspace", "/workspace/"}:
            self.send_file(HERE / "index.html")
        elif path in {"/fast-remap", "/fast-remap/"}:
            self.send_file(FAST_REMAP_RENDER / "index.html")
        elif path.startswith("/fast-remap/") and path.removeprefix("/fast-remap/") in FAST_REMAP_FILES:
            self.send_file(FAST_REMAP_RENDER / path.removeprefix("/fast-remap/"))
        elif path in WEIGHTED_MESHES:
            self.send_file(WEIGHTED_MESHES[path])
        elif filename in STATIC_FILES:
            self.send_file(HERE / filename)
        elif path.startswith("/guide/") or filename in self.guide_assets:
            guide_name = path.removeprefix("/guide/") if path.startswith("/guide/") else filename
            source = self.guide_assets.get(guide_name)
            asset = (PROJECT / source).resolve() if source else None
            if asset and PROJECT in asset.parents and asset.is_file():
                self.send_file(asset, private=True)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        elif path == "/api/config":
            self.send_json({"allow_person_search": self.allow_person_search})
        elif path.startswith("/api/"):
            params = {key: items[0] for key, items in parse_qs(url.query).items()}
            self.serve_api(path, params)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if not self.local_origin():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        if self.path != "/api/ask":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json({"error": "请求应使用 JSON。"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size not in range(1, 8193):
                raise ValueError("invalid request length")
            request = json.loads(self.rfile.read(size))
        except (ValueError, UnicodeError):
            self.send_json({"error": "无法读取问答请求。"}, HTTPStatus.BAD_REQUEST)
            return
        question = request.get("question") if isinstance(request, dict) else None
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 500:
            self.send_json({"error": "请输入 1 至 500 字的问题。"}, HTTPStatus.BAD_REQUEST)
            return
        try:
            with closing(open_ledger(self.database)) as conn:
                context = {"allow_person_search": self.allow_person_search}
                session = request.get("session_id")
                if isinstance(session, str) and conn.execute(
                    "SELECT 1 FROM sessions WHERE session_id = ?", (session,)
                ).fetchone():
                    context["session_id"] = session
                entity = request.get("entity_id")
                if isinstance(entity, str) and conn.execute(
                    "SELECT 1 FROM entities WHERE entity_id = ? AND (? OR entity_kind <> 'person')",
                    (entity, self.allow_person_search)
                ).fetchone():
                    context["entity_id"] = entity
                result = self.memory_skills.answer(question.strip(), context)
                payload = answer_payload(conn, result, self.allow_person_search)
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
            self.log_error("%s", error)
            self.send_json({"error": "问答服务暂时不可用，请检查服务日志。"}, HTTPStatus.SERVICE_UNAVAILABLE)
            return
        self.send_json(payload)

    def serve_api(self, path: str, params: dict) -> None:
        try:
            with closing(open_ledger(self.database)) as conn:
                if path == "/api/sessions":
                    result = list_sessions(conn)
                elif path == "/api/recording-audit":
                    admitted = {row["session_id"] for row in list_sessions(conn)}
                    result = audit_snapshot(HERE.parent / "audit", admitted)
                elif path == "/api/session":
                    result = get_snapshot(conn, params.get("session_id", ""), self.workspace, self.database,
                                          allow_person_search=self.allow_person_search)
                elif path == "/api/entity":
                    result = get_entity_history(conn, params.get("entity_id", ""),
                                                allow_person_search=self.allow_person_search)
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


def serve(database, workspace, cold_root, host, port, allow_person_search):
    sys.path.insert(0, str(HERE.parent))
    from retrieval import Retrieval
    from skills import MemorySkills

    with closing(open_ledger(database)) as connection:
        list_sessions(connection)
    retrieval = Retrieval(database, cold_root, workspace, allow_person_search=allow_person_search)
    handler = partial(ViewerHandler, database=database, workspace=workspace,
                      memory_skills=MemorySkills(retrieval), allow_person_search=allow_person_search,
                      guide_assets=legacy_assets())
    with ThreadingHTTPServer((host, port), handler) as server:
        print(f"4D 园区记忆 v2 http://{host}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=HERE.parent / "master_memory.sqlite3")
    parser.add_argument("--workspace", type=Path, default=PROJECT)
    parser.add_argument("--cold-root", type=Path, default=HERE.parent / "sessions")
    parser.add_argument("--host", choices=sorted(LOCAL_HOSTS), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8783)
    parser.add_argument("--allow-person-search", action="store_true", help="显示匿名人物实体和关联元数据。")
    args = parser.parse_args()
    serve(args.db.resolve(), args.workspace.resolve(), args.cold_root.resolve(), args.host, args.port, args.allow_person_search)
