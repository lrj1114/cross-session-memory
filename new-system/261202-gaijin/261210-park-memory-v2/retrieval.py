"""Read-only atomic retrieval over the v2 ledger and its cold session store."""

from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from itertools import pairwise
import json
import math
from pathlib import Path
import re
import sqlite3
from threading import RLock
import time
from typing import NotRequired, TypedDict
from uuid import uuid4

TOOLS = dict(zip(
    (f"P{i:02d}" for i in range(1, 14)),
    ("read_records", "search_field", "search_radius", "search_geometry", "search_pose",
     "search_time", "search_text", "search_semantic", "search_object_image", "search_scene_image",
     "search_relation", "aggregate_records", "inspect_evidence_vlm"),
))
NAMES = {name: key for key, name in TOOLS.items()}
TABLES = {
    "entities": "entity_id", "events": "event_id", "entity_observations": "obs_id",
    "sessions": "session_id",
}
FIELDS = {
    "entities": {"entity_id", "entity_type", "class_name", "mobility", "status", "first_seen_seq", "last_seen_seq"},
    "events": {"event_id", "session_id", "entity_id", "related_entity_id", "event_type", "change_subtype", "human_review"},
    "entity_observations": {"obs_id", "session_id", "entity_id", "observation_kind", "status_after", "native_dsg_id"},
    "sessions": {"session_id", "seq_no", "map_version", "captured_at"},
    "frames": {"session_id", "frame", "captured_at", "distance_m", "angle_deg", "score"},
    "graph_edges": {"src_id", "dst_id", "edge_type", "session_id", "weight"},
    "evidence": {"session_id", "event_id", "obs_id", "frame"},
}
SEARCHABLE = {"entities": ("desc_zh",), "events": ("summary_zh", "human_review")}
JSON_FIELDS = {
    "position_m", "T_master_from_session", "metadata_json", "valid_interval", "bbox_2d",
    "vlm_verdict", "evidence_json", "evidence_paths", "details_json",
}


class RetrievalUnavailable(RuntimeError):
    pass


class RetrievalResult(TypedDict):
    tool: str
    status: str
    output_format: str
    record_type: str
    matched_count: int
    items: list[dict]
    evidence_refs: list[dict]
    result_set_id: NotRequired[str]
    message: NotRequired[str]
    aggregation: NotRequired[dict]
    answer: NotRequired[str]


@dataclass(frozen=True)
class ResultSet:
    table: str
    rows: tuple[dict, ...]
    expires_at: float


class ResultSetStore:
    """Bounded, process-local funnel handles with an inactivity deadline."""

    def __init__(self, capacity=128, ttl_seconds=900):
        if capacity < 1 or ttl_seconds <= 0:
            raise ValueError("capacity and ttl_seconds must be positive")
        self.capacity = capacity
        self.ttl_seconds = ttl_seconds
        self.entries: OrderedDict[str, ResultSet] = OrderedDict()
        self.lock = RLock()

    def put(self, table, rows):
        key = uuid4().hex
        with self.lock:
            self.entries[key] = ResultSet(table, tuple(rows), time.monotonic() + self.ttl_seconds)
            while len(self.entries) > self.capacity:
                self.entries.popitem(last=False)
        return key

    def get(self, key):
        with self.lock:
            entry = self.entries.pop(key, None)
            if entry is None or entry.expires_at <= time.monotonic():
                raise ValueError("result_set_id 不存在或已过期")
            self.entries[key] = ResultSet(entry.table, entry.rows, time.monotonic() + self.ttl_seconds)
            return entry


def decode(row):
    return {key: json.loads(row[key]) if key in JSON_FIELDS and row[key] is not None else row[key]
            for key in row.keys()}


def key_for(table, row):
    if table == "frames":
        return row["session_id"], row["frame"]
    if table == "graph_edges":
        return tuple(row[key] for key in ("src_id", "dst_id", "edge_type", "session_id"))
    return row[TABLES[table]]


def coordinate(value, lengths=(2, 3)):
    if not isinstance(value, (list, tuple)) or len(value) not in lengths:
        raise ValueError("坐标维度不匹配")
    result = tuple(float(axis) for axis in value)
    if not all(math.isfinite(axis) for axis in result):
        raise ValueError("坐标必须为有限数")
    return result


def nonnegative(value):
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("阈值须为非负有限数")
    return result


def interval(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("区间需提供两个端点")
    if value[0] > value[1]:
        raise ValueError("区间开始必须早于或等于结束")
    return value


def overlaps(a, b):
    return a[0] <= b[1] and b[0] <= a[1]


def timestamp(value):
    if isinstance(value, (int, float)):
        return float(value)
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("captured_at 需要显式时区")
    return parsed.timestamp()


def segment_distance(point, a, b):
    delta = tuple(right - left for left, right in zip(a, b))
    length_sq = math.fsum(axis * axis for axis in delta)
    if length_sq == 0:
        return math.dist(point, a)
    fraction = math.fsum((p - left) * axis for p, left, axis in zip(point, a, delta)) / length_sq
    fraction = min(1.0, max(0.0, fraction))
    return math.dist(point, (left + fraction * axis for left, axis in zip(a, delta)))


def inside_polygon(point, vertices):
    x, y = point
    inside = False
    for a, b in pairwise([*vertices, vertices[0]]):
        if segment_distance(point, a, b) <= 1e-9:
            return True
        if (a[1] > y) != (b[1] > y):
            boundary_x = (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]
            if x < boundary_x:
                inside = not inside
    return inside


@lru_cache(maxsize=32)
def pose_rows(pose_file, timestamps_file, transform, pose_mtime, timestamp_mtime):
    frame_times = json.loads(timestamps_file.read_text())
    poses = []
    for raw in pose_file.read_text().splitlines():
        if not raw.strip():
            continue
        values = tuple(map(float, raw.split()))
        if len(values) != 16 or not all(math.isfinite(value) for value in values):
            raise ValueError(f"无效位姿行 {pose_file.name}")
        product = [[math.fsum(t * values[4 * k + j] for k, t in enumerate(row)) for j in range(4)]
                   for row in transform]
        poses.append(product)
    if len(poses) != len(frame_times):
        raise ValueError("位姿与时间戳行数不一致")
    return tuple(zip(poses, frame_times))


def utf8_fts_tokens(value):
    """Keep Han characters individually searchable while preserving Latin terms."""
    segmented = re.sub(r"([㐀-鿿])", r" \1 ", value).lower()
    return " ".join(re.findall(r"[^\W_]+", segmented))


class Retrieval:
    def __init__(self, db_path, cold_root, project_root, providers=None, result_sets=None, allow_person_search=False):
        self.db_path = Path(db_path).resolve()
        self.cold_root = Path(cold_root).resolve()
        self.project_root = Path(project_root).resolve()
        self.result_sets = result_sets or ResultSetStore()
        if providers is None:
            from retrieval_models import ModelProviders
            providers = ModelProviders(self.project_root)
        self.providers = providers
        self.allow_person_search = allow_person_search

    def call(self, tool, query, scope=None, output_format="focused") -> RetrievalResult:
        number = NAMES.get(tool, tool)
        if number not in TOOLS:
            raise ValueError(f"未知原子工具 {tool}")
        if output_format not in {"focused", "collection"}:
            raise ValueError("output_format 必须为 focused 或 collection")
        if not isinstance(query, dict) or (scope is not None and not isinstance(scope, dict)):
            raise ValueError("query 和 scope 须为对象")
        scope = scope or {}
        unknown = scope.keys() - {"record_type", "session_ids", "ids", "result_set_id"}
        if unknown:
            raise ValueError(f"未知 scope 字段 {sorted(unknown)}")
        for key in ("ids", "session_ids"):
            if key in scope and (not isinstance(scope[key], list) or not all(isinstance(item, str) for item in scope[key])):
                raise ValueError(f"scope.{key} 须为字符串列表")
        source = self.result_sets.get(scope["result_set_id"]) if "result_set_id" in scope else None
        table = self._table(number, query, scope, source)
        result = RetrievalResult(tool=number, status="ok", output_format=output_format, record_type=table,
                                 matched_count=0, items=[], evidence_refs=[])
        limit = int(query.get("top_k", 20))
        if not 1 <= limit <= 200:
            raise ValueError("top_k 必须为 1 至 200")
        try:
            with closing(sqlite3.connect(self.db_path.as_uri() + "?mode=ro", uri=True)) as con:
                con.row_factory = sqlite3.Row
                con.execute("BEGIN")
                rows = self._run(con, number, table, query, scope, source, result)
                result["matched_count"] = len(rows)
                if output_format == "collection":
                    result["result_set_id"] = self.result_sets.put(table, rows)
                else:
                    result["items"] = rows[:limit]
                    result["evidence_refs"] = self._evidence(con, table, result["items"], scope)
        except RetrievalUnavailable as exc:
            result["status"] = "unavailable"
            result["message"] = str(exc)
        return result

    def _table(self, number, query, scope, source):
        forced = {"P05": "frames", "P09": "entities", "P10": "frames", "P11": "graph_edges", "P13": "evidence"}
        table = forced.get(number) or query.get("record_type") or scope.get("record_type")
        if table is None:
            table = source.table if source else "entities"
        if table not in FIELDS and table != "evidence":
            raise ValueError(f"未知 record_type {table}")
        if number not in {"P11", "P13"} and source is not None and source.table != table:
            raise ValueError("结果集与目标 record_type 不一致")
        if number not in forced and scope.get("record_type", table) != table:
            raise ValueError("scope 与目标 record_type 不一致")
        return table

    def _run(self, con, number, table, query, scope, source, result):
        if number == "P13":
            refs = query.get("evidence_refs") or (self._evidence(con, source.table, source.rows[:4], scope)[:4] if source else [])
            refs = self._resolve_refs(con, refs, scope)
            if not refs:
                raise ValueError("没有可用的原图证据")
            question = query.get("question", "").strip()
            if not question:
                raise ValueError("请填写原图细查问题")
            result["answer"] = self.providers.inspect(question, refs)
            cited = []
            for index, (reference, _) in enumerate(refs, 1):
                details = [f"图 {index}", reference.get("session_id")]
                if type(reference.get("frame")) is int:
                    details.append(f"帧 {reference['frame']}")
                cited.append(" · ".join(detail for detail in details if detail))
            result["message"] = "模型已查看 " + "；".join(cited) + "。"
            return [ref for ref, _ in refs]

        if number == "P11":
            return self._relations(con, query, scope, source)
        if number in {"P05", "P10"}:
            from retrieval_vectors import scene_hits
            rows = self._search_pose(con, query, scope) if number == "P05" else scene_hits(self, con, query, scope)
            return self._scope_rows(con, table, rows, scope, source)

        if number == "P01":
            ids = query.get("ids")
            if ids is None and not source and "ids" not in scope:
                raise ValueError("read_records 需要 ids 或 scope.result_set_id")
            if ids is not None and (not isinstance(ids, list) or not all(isinstance(item, str) for item in ids)):
                raise ValueError("read_records.ids 须为字符串列表")
            rows = self._rows(con, table, {TABLES[table]: ids} if ids is not None else {})
            if ids is not None:
                index = {key_for(table, row): row for row in rows}
                rows = [index[key] for key in dict.fromkeys(ids) if key in index]
        elif number == "P02":
            fields = query.get("fields")
            if not isinstance(fields, dict) or not fields:
                raise ValueError("search_field 需要非空 fields")
            rows = self._rows(con, table, fields)
        elif source and (table in {"frames", "graph_edges"} or number == "P12"):
            rows = list(source.rows)
        else:
            rows = self._rows(con, table, {})
        rows = self._scope_rows(con, table, rows, scope, source)

        if number == "P03":
            return self._radius(rows, query)
        if number == "P04":
            return self._geometry(con, rows, query)
        if number == "P06":
            return self._when(con, table, rows, query)
        if number == "P07":
            return self._text(con, table, rows, query)
        if number in {"P08", "P09"}:
            from retrieval_vectors import vector_hits
            return vector_hits(self, con, number, rows, query, scope)
        if number == "P12":
            result["aggregation"], rows = self._aggregate(table, rows, query)
        return rows

    def _rows(self, con, table, fields):
        if table not in TABLES and table != "graph_edges":
            raise ValueError(f"{table} 需要已有结果集")
        clauses, parameters = [], []
        for key, value in fields.items():
            if key not in FIELDS[table]:
                raise ValueError(f"{table} 不支持字段 {key}")
            if isinstance(value, list):
                nonnull = [item for item in value if item is not None]
                if any(isinstance(item, (list, dict)) for item in nonnull):
                    raise ValueError("过滤条件必须为标量")
                alternatives = []
                if nonnull:
                    alternatives.append(f"{key} IN ({','.join('?' for _ in nonnull)})")
                if len(nonnull) != len(value):
                    alternatives.append(f"{key} IS NULL")
                clauses.append("(" + (" OR ".join(alternatives) or "0") + ")")
                parameters.extend(nonnull)
            elif value is None:
                clauses.append(f"{key} IS NULL")
            else:
                clauses.append(f"{key} = ?")
                parameters.append(value)
        if not self.allow_person_search:
            if table == "entities":
                clauses.append("entity_type <> 'person'")
            elif table == "entity_observations":
                clauses.append("entity_id NOT IN (SELECT entity_id FROM entities WHERE entity_type = 'person')")
            elif table == "graph_edges":
                person_ids = "SELECT entity_id FROM entities WHERE entity_type = 'person'"
                clauses.extend((f"src_id NOT IN ({person_ids})", f"dst_id NOT IN ({person_ids})"))
            elif table == "events":
                person_ids = "SELECT entity_id FROM entities WHERE entity_type = 'person'"
                clauses.extend((f"(entity_id IS NULL OR entity_id NOT IN ({person_ids}))",
                                f"(related_entity_id IS NULL OR related_entity_id NOT IN ({person_ids}))"))
        condition = " WHERE " + " AND ".join(clauses) if clauses else ""
        order = TABLES.get(table, "src_id,dst_id,edge_type,session_id")
        return [decode(row) for row in con.execute(f"SELECT * FROM {table}{condition} ORDER BY {order}", parameters)]

    def _scope_rows(self, con, table, rows, scope, source):
        if source is not None:
            keys = {key_for(table, row) for row in source.rows}
            rows = [row for row in rows if key_for(table, row) in keys]
        if "ids" in scope:
            keys = set(scope["ids"])
            if table not in TABLES:
                raise ValueError("scope.ids 仅适用于账本记录")
            rows = [row for row in rows if key_for(table, row) in keys]
        if "session_ids" in scope:
            sessions = set(scope["session_ids"])
            if table == "entities":
                entity_ids = {row["entity_id"] for row in self._rows(
                    con, "entity_observations", {"session_id": list(sessions)})}
                rows = [row for row in rows if row["entity_id"] in entity_ids]
            else:
                rows = [row for row in rows if row.get("session_id") in sessions]
        return rows

    @staticmethod
    def _radius(rows, query):
        center = coordinate(query["center_m"])
        radius = nonnegative(query["radius_m"])
        hits = []
        for row in rows:
            if row.get("position_m") is None:
                continue
            distance = math.dist(center, row["position_m"][:len(center)])
            if distance <= radius:
                hits.append({**row, "distance_m": distance})
        return sorted(hits, key=lambda row: row["distance_m"])

    def _geometry(self, con, rows, query):
        if "polygon_m" in query:
            vertices = [coordinate(point, (2,)) for point in query["polygon_m"]]
            if len(vertices) < 3:
                raise ValueError("多边形至少需要三个顶点")
            return [row for row in rows if row.get("position_m") is not None
                    and inside_polygon(row["position_m"][:2], vertices)]
        session_id = query["trajectory_session_id"]
        sessions = self._rows(con, "sessions", {"session_id": session_id})
        if not sessions:
            raise ValueError("轨迹期次不存在")
        points = [(matrix[0][3], matrix[1][3]) for matrix, _ in self._poses(sessions[0])]
        segments = list(pairwise(points)) if len(points) > 1 else [(p, p) for p in points]
        buffer_m = nonnegative(query["buffer_m"])
        hits = []
        for row in rows:
            if row.get("position_m") is None:
                continue
            point = row["position_m"][:2]
            distance = min((segment_distance(point, a, b) for a, b in segments), default=math.inf)
            if distance <= buffer_m:
                hits.append({**row, "distance_m": distance})
        return sorted(hits, key=lambda row: row["distance_m"])

    def _poses(self, session):
        sid = session["session_id"]
        pose_path = self.cold_root / sid / "pose" / "poses.txt"
        times_path = self.cold_root / sid / "timestamps.json"
        if not pose_path.is_file() or not times_path.is_file():
            raise RetrievalUnavailable(f"{sid} 缺少轨迹位姿或时间戳")
        transform = tuple(tuple(row) for row in session["T_master_from_session"])
        return pose_rows(pose_path, times_path, transform, pose_path.stat().st_mtime_ns, times_path.stat().st_mtime_ns)

    def _frame(self, sid, index, matrix, captured):
        path = self.cold_root / sid / "rgb" / f"{index:06d}.png"
        reference = None
        if path.is_file() and path.resolve().is_relative_to(self.project_root):
            reference = str(path.resolve().relative_to(self.project_root))
        return {"session_id": sid, "frame": index, "captured_at": captured,
                "position_m": [row[3] for row in matrix[:3]], "T_master_from_camera": matrix,
                "source_frame_path": reference}

    def _search_pose(self, con, query, scope):
        reference = query.get("reference")
        if reference is not None:
            sessions = self._rows(con, "sessions", {"session_id": reference["session_id"]})
            if not sessions:
                raise ValueError("参考位姿期次不存在")
            poses = self._poses(sessions[0])
            frame = int(reference["frame"])
            if not 0 <= frame < len(poses):
                raise ValueError("参考位姿帧号不存在")
            pose = poses[frame][0]
            center = tuple(row[3] for row in pose[:3])
            forward = tuple(row[2] for row in pose[:3])
        else:
            center = coordinate(query["center_m"], (3,))
            forward = coordinate(query["forward"], (3,)) if "forward" in query else None
        radius = nonnegative(query.get("radius_m", 5))
        max_angle = nonnegative(query.get("max_angle_deg", 25))
        if forward is not None and math.hypot(*forward) == 0:
            raise ValueError("forward 向量必须非零")
        filters = {"session_id": query["session_id"]} if "session_id" in query else {}
        hits = []
        count = 0
        for session in self._rows(con, "sessions", filters):
            sid = session["session_id"]
            if "session_ids" in scope and sid not in scope["session_ids"]:
                continue
            count += 1
            for index, (matrix, captured) in enumerate(self._poses(session)):
                if reference and query.get("exclude_reference", True) and sid == reference["session_id"] and index == frame:
                    continue
                distance = math.dist(center, (row[3] for row in matrix[:3]))
                if distance > radius:
                    continue
                angle = 0.0
                if forward is not None:
                    camera_forward = [row[2] for row in matrix[:3]]
                    cosine = math.fsum(a * b for a, b in zip(forward, camera_forward))
                    cosine /= math.hypot(*forward) * math.hypot(*camera_forward)
                    angle = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
                    if angle > max_angle:
                        continue
                frame = self._frame(sid, index, matrix, captured)
                hits.append({**frame, "distance_m": distance, "angle_deg": angle})
        if count == 0:
            return []
        return sorted(hits, key=lambda row: (row["distance_m"], row["angle_deg"], row["session_id"], row["frame"]))

    def _when(self, con, table, rows, query):
        if not query.keys() & {"session_id", "seq_no", "valid_interval", "captured_at"}:
            raise ValueError("search_time 需要期次、序号、帧区间或时间点")
        sessions = {session["session_id"]: session for session in self._rows(con, "sessions", {})}
        filter_ids = query.get("session_id")
        if isinstance(filter_ids, str):
            filter_ids = [filter_ids]
        seq = query.get("seq_no")
        seq_range = interval(seq if isinstance(seq, list) else [seq, seq]) if seq is not None else None
        valid = query.get("valid_interval")
        frame_range = interval(valid if isinstance(valid, list) else [valid, valid]) if valid is not None else None
        captured = query.get("captured_at")
        time_range = interval([timestamp(v) for v in (captured if isinstance(captured, list) else [captured, captured])]) if captured is not None else None
        if table == "entities":
            candidates = {session_id for session_id, row in sessions.items()
                          if (filter_ids is None or session_id in filter_ids)
                          and (seq_range is None or overlaps((row["seq_no"],) * 2, seq_range))}
            if not candidates:
                return []
            if filter_ids is None and frame_range is None and time_range is None:
                return [row for row in rows if overlaps((row["first_seen_seq"], row["last_seen_seq"]), seq_range)]
            obs = self._rows(con, "entity_observations", {"session_id": list(candidates)})
            seen = {row["entity_id"] for row in self._when(con, "entity_observations", obs, query)}
            return [row for row in rows if row["entity_id"] in seen]
        hits = []
        for row in rows:
            sid = row["session_id"]
            session = sessions[sid]
            if filter_ids is not None and sid not in filter_ids:
                continue
            if seq_range is not None and not overlaps((session["seq_no"],) * 2, seq_range):
                continue
            frames, times = self._validity(table, row, session, time_range is not None)
            if frame_range is not None and (frames is None or not overlaps(frames, frame_range)):
                continue
            if time_range is not None and (times is None or not overlaps(times, time_range)):
                continue
            hits.append(row)
        return hits

    def _validity(self, table, row, session, need_times):
        if table == "sessions":
            return None, (timestamp(row["captured_at"]),) * 2
        if table == "events":
            details = row["details_json"]
            start = details.get("frame_start", details.get("frame"))
            end = details.get("frame_end", start)
            event_time = row.get("event_time_s")
            if event_time is None:
                return ((start, end) if start is not None and end is not None else None), None
            return ((start, end) if start is not None and end is not None else None), (
                event_time, details.get("timestamp_end") or event_time)
        if table == "frames":
            return (row["frame"],) * 2, (row["captured_at"],) * 2
        frames = row.get("valid_interval")
        if not frames or not need_times:
            return frames, None
        poses = self._poses(session)
        if any(not isinstance(frame, int) or not 0 <= frame < len(poses) for frame in frames):
            return frames, None
        return frames, tuple(poses[frame][1] for frame in frames)

    def _text(self, con, table, rows, query):
        if table not in SEARCHABLE:
            raise ValueError("仅实体和事件支持全文检索")
        fields = query.get("fields", SEARCHABLE[table])
        if not fields or set(fields) - set(SEARCHABLE[table]):
            raise ValueError("该记录类型不支持指定全文字段")
        normalized = utf8_fts_tokens(query["text"])
        if not normalized or not rows:
            return []
        match = f'"{normalized}"' if query.get("phrase", True) else " AND ".join(f'"{v}"' for v in normalized.split())
        try:
            con.execute("CREATE VIRTUAL TABLE temp.search_documents USING fts5(record_id UNINDEXED, words)")
        except sqlite3.OperationalError as exc:
            raise RetrievalUnavailable("当前 SQLite 缺少 FTS5") from exc
        con.executemany("INSERT INTO search_documents VALUES (?, ?)", [
            (key_for(table, row), " zzfieldboundaryzz ".join(utf8_fts_tokens(row[field]) for field in fields))
            for row in rows
        ])
        ranked = con.execute(
            "SELECT record_id, bm25(search_documents) AS rank FROM search_documents "
            "WHERE search_documents MATCH ? ORDER BY rank, record_id", (match,),
        )
        mapping = {key_for(table, row): row for row in rows}
        return [{**mapping[row["record_id"]], "text_rank": row["rank"]} for row in ranked]

    def _relations(self, con, query, scope, source):
        anchors = set(query.get("ids", scope.get("ids", [])))
        if source and source.table in TABLES:
            scoped = self._scope_rows(con, source.table, source.rows, scope, None)
            candidates = {key_for(source.table, row) for row in scoped}
            anchors = anchors & candidates if "ids" in query or "ids" in scope else candidates
        elif "ids" in query and "ids" in scope:
            anchors &= set(scope["ids"])
        if not anchors:
            if "ids" in query or "ids" in scope or source is not None:
                return []
            raise ValueError("search_relation 需要起点 ids 或已有记录集")
        filters = {}
        if "edge_type" in query:
            filters["edge_type"] = query["edge_type"]
        if "session_ids" in scope:
            filters["session_id"] = scope["session_ids"]
        direction = query.get("direction", "both")
        if direction not in {"out", "in", "both"}:
            raise ValueError("direction 必须为 out、in 或 both")
        rows = [row for row in self._rows(con, "graph_edges", filters)
                if (direction != "in" and row["src_id"] in anchors)
                or (direction != "out" and row["dst_id"] in anchors)]
        if source and source.table == "graph_edges":
            rows = self._scope_rows(con, "graph_edges", rows, {}, source)
        return rows

    @staticmethod
    def _aggregate(table, rows, query):
        group_by = query.get("group_by")
        order_by = query.get("order_by")
        if group_by is not None and group_by not in FIELDS[table]:
            raise ValueError("group_by 不是可聚合字段")
        sortable = FIELDS[table] | {"score", "distance_m", "angle_deg", "text_rank", "event_time_s"}
        if order_by is not None and order_by not in sortable:
            raise ValueError("order_by 不是可排序字段")
        result = {"count": len(rows)}
        if group_by:
            buckets = Counter(row.get(group_by) for row in rows)
            result["group_by"] = group_by
            result["groups"] = [{"value": value, "count": count}
                                for value, count in sorted(buckets.items(), key=lambda item: (-item[1], str(item[0])))]
        if order_by:
            available = [row for row in rows if row.get(order_by) is not None]
            unavailable = [row for row in rows if row.get(order_by) is None]
            rows = sorted(available, key=lambda row: row[order_by], reverse=query.get("descending", True)) + unavailable
        return result, rows

    def _evidence(self, con, table, rows, scope=None):
        refs = []
        scope = scope or {}
        if table == "entities" and rows:
            filters = {"entity_id": [row["entity_id"] for row in rows]}
            if "session_ids" in scope:
                filters["session_id"] = scope["session_ids"]
            observations = self._rows(con, "entity_observations", filters)
            by_entity = {}
            for row in observations:
                if row["source_frame_path"]:
                    by_entity.setdefault(row["entity_id"], []).append(row)
            return self._evidence(con, "entity_observations", [
                observation for row in rows for observation in by_entity.get(row["entity_id"], [])[-2:]
            ])
        rgb_roots = {}
        if table == "events" and rows:
            rgb_roots = {(self.cold_root / row["session_id"] / "rgb").resolve(): row["session_id"]
                         for row in self._rows(con, "sessions", {})}
        for row in rows:
            if table == "events":
                for index, path in enumerate(row["evidence_paths"]):
                    if not path:
                        continue
                    actual_sid = rgb_roots.get((self.project_root / path).resolve().parent, row["session_id"])
                    refs.append(self._ref(actual_sid, path, event_id=row["event_id"], index=index,
                                          event_session_id=row["session_id"]))
            elif table == "entity_observations" and row.get("source_frame_path"):
                refs.append(self._ref(row["session_id"], row["source_frame_path"], obs_id=row["obs_id"],
                                      entity_id=row["entity_id"]))
            elif table == "frames" and row.get("source_frame_path"):
                refs.append(self._ref(row["session_id"], row["source_frame_path"], frame=row["frame"]))
            elif table == "evidence":
                refs.append(row)
        return refs

    @staticmethod
    def _ref(session_id, path, **fields):
        ref = {"session_id": session_id, "path": path, **fields}
        stem = Path(path).stem
        if "frame" not in ref and stem.isdecimal():
            ref["frame"] = int(stem)
        return ref

    def _resolve_refs(self, con, refs, scope):
        if not isinstance(refs, list) or len(refs) > 4:
            raise ValueError("原图细查每次最多接受 4 张证据")
        selected = []
        for item in refs:
            if not isinstance(item, dict):
                raise ValueError("原图引用须为对象")
            if "obs_id" in item:
                rows = self._rows(con, "entity_observations", {"obs_id": item["obs_id"]})
                requested = self._evidence(con, "entity_observations", rows)
            elif "event_id" in item:
                rows = self._rows(con, "events", {"event_id": item["event_id"]})
                requested = [r for r in self._evidence(con, "events", rows) if r["index"] == item.get("index", 0)]
            elif "session_id" in item and "frame" in item:
                rows = self._rows(con, "sessions", {"session_id": item["session_id"]})
                frame = int(item["frame"])
                if not rows:
                    raise ValueError("原图所属期次不存在")
                pose_data = self._poses(rows[0])
                if not 0 <= frame < len(pose_data):
                    raise ValueError("原图帧号不存在")
                row = self._frame(item["session_id"], frame, *pose_data[frame])
                requested = self._evidence(con, "frames", [row])
            else:
                raise ValueError("原图引用需要 obs_id、event_id 或 session_id 与 frame")
            if not requested:
                continue
            record = requested[0]
            if "session_ids" in scope and record["session_id"] not in scope["session_ids"]:
                continue
            path = (self.project_root / record["path"]).resolve()
            if path.is_relative_to(self.project_root) and path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                selected.append((record, path))
        return selected


def main():
    import sys

    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=[*TOOLS, *NAMES])
    parser.add_argument("query", help="JSON object or - for stdin")
    parser.add_argument("--scope", default="{}")
    parser.add_argument("--allow-person-search", action="store_true")
    parser.add_argument("--image", type=Path, help="查询图像，仅适用于 P09/P10")
    parser.add_argument("--format", choices=("focused", "collection"), default="focused")
    parser.add_argument("--db", type=Path, default=here / "master_memory.sqlite3")
    parser.add_argument("--cold-root", type=Path, default=here / "sessions")
    parser.add_argument("--project-root", type=Path, default=here.parents[2])
    args = parser.parse_args()
    try:
        engine = Retrieval(args.db, args.cold_root, args.project_root, allow_person_search=args.allow_person_search)
        query = json.loads(sys.stdin.read() if args.query == "-" else args.query)
        if args.image:
            import base64
            from retrieval_models import MAX_IMAGE_BYTES
            if NAMES.get(args.tool, args.tool) not in {"P09", "P10"}:
                raise ValueError("--image 仅适用于 P09/P10")
            if args.image.stat().st_size > MAX_IMAGE_BYTES:
                raise ValueError("图像不能超过 8 MiB")
            query["image"] = base64.b64encode(args.image.read_bytes()).decode("ascii")
        result = engine.call(args.tool, query, json.loads(args.scope), args.format)
    except (ValueError, KeyError, TypeError, sqlite3.Error, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 3 if result["status"] == "unavailable" else 0


if __name__ == "__main__":
    raise SystemExit(main())
