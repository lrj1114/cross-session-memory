"""Index human-approved object additions and replacements in session cold storage."""

from __future__ import annotations

import argparse
import base64
from contextlib import closing
import fcntl
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from uuid import uuid4

import numpy as np
from PIL import Image

from retrieval import RetrievalUnavailable
from retrieval_models import ENCODERS, ModelProviders

FILENAME = {"clip": "clip.npy", "t5": "t5.npy"}


def approved_observations(db_path, session_id):
    sql = """
        SELECT o.obs_id, o.entity_id, o.source_frame_path, o.bbox_2d,
               a.desc_zh, a.class_name, e.summary_zh, r.decision_json
        FROM events e
        JOIN review_queue r ON r.review_id = json_extract(e.details_json, '$.review_id')
        JOIN entities a ON a.entity_id = coalesce(e.related_entity_id, e.entity_id)
        JOIN entity_observations o ON o.entity_id = a.entity_id
             AND o.session_id = e.session_id AND o.observation_kind = 'seen'
             AND json_extract(o.evidence_json, '$.review_id') = r.review_id
        WHERE e.session_id = ? AND e.change_subtype IN ('appeared', 'replaced')
              AND r.state = 'accepted' AND json_extract(r.decision_json, '$.verdict') = 'accept'
              AND a.entity_type = 'object'
        ORDER BY o.rowid DESC
    """
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        if not db.execute("SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)).fetchone():
            raise ValueError("该会话尚未写入热账本")
        rows = {}
        for row in db.execute(sql, (session_id,)):
            rows.setdefault(row["entity_id"], dict(row))
    return list(rows.values())


def encode_record(row, model, project_root):
    path_ref = row["source_frame_path"]
    if not path_ref or not row["bbox_2d"]:
        raise ValueError("缺少原图或物体框")
    path = (project_root / path_ref).resolve()
    if not path.is_relative_to(project_root):
        raise ValueError("原图不在项目冷库")
    bounds = json.loads(row["bbox_2d"])
    if len(bounds) != 4 or not all(np.isfinite(value) for value in bounds):
        raise ValueError("无效物体框")
    with Image.open(path) as source:
        left, top, right, bottom = bounds
        box = (max(0, left), max(0, top), min(source.width, right), min(source.height, bottom))
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("物体框在原图范围之外")
        image = source.crop(box).convert("RGB")
        image.thumbnail((640, 640))
        payload = io.BytesIO()
        image.save(payload, format="JPEG", quality=92)
    decision = json.loads(row["decision_json"])
    model_summary = ((decision.get("model_review") or {}).get("result") or {}).get("summary_zh", "")
    description = next((text.strip() for text in (model_summary, row["desc_zh"], row["summary_zh"], row["class_name"])
                        if isinstance(text, str) and text.strip()), None)
    if not description:
        raise ValueError("缺少可索引的物体描述")
    vectors = {
        "clip": model.encode("clip", image=base64.b64encode(payload.getvalue()).decode("ascii")),
        "t5": model.encode("t5", text=description),
    }
    normalized = {}
    for mode, feature in vectors.items():
        vector = np.asarray(feature, dtype=np.float32)
        length = np.linalg.norm(vector)
        if vector.shape != (768,) or not np.isfinite(length) or length == 0:
            raise ValueError(f"{mode} 编码器未产生有限 768 维向量")
        normalized[mode] = vector / length
    return normalized


def merge_vectors(directory, manifest, encoded):
    generation = uuid4().hex
    mapping = dict(manifest.get("vector_rows", {}))
    created = []
    try:
        for mode, name in FILENAME.items():
            existing = mapping.get(name)
            keys = []
            values = []
            if existing:
                filename = existing.get("file", name)
                if Path(filename).name != filename or existing.get("encoder", ENCODERS[mode]) != ENCODERS[mode]:
                    raise ValueError(f"无效或不兼容的 {mode} 清单")
                keys = list(existing["rows"])
                old = np.load(directory / filename, allow_pickle=False, mmap_mode="r")
                if old.shape != (len(keys), 768):
                    raise ValueError(f"{mode} 旧向量行数或维度不匹配")
                values = list(old)
            for entity_id, vectors in encoded.items():
                if entity_id in keys:
                    values[keys.index(entity_id)] = vectors[mode]
                else:
                    keys.append(entity_id)
                    values.append(vectors[mode])
            matrix = np.asarray(values, dtype=np.float32)
            path = directory / f"{mode}.{generation}.npy"
            with path.open("xb") as stream:
                created.append(path)
                np.save(stream, matrix, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            mapping[name] = {"file": path.name, "shape": list(matrix.shape), "rows": keys,
                             "encoder": ENCODERS[mode]}
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return mapping, created


def index_session(db_path, session_root, project_root, session_id, model=None):
    if not re.fullmatch(r"\d{8}_\d{6}", session_id):
        raise ValueError("session_id 须为 YYYYMMDD_HHMMSS")
    model = model or ModelProviders(project_root)
    candidates = approved_observations(db_path, session_id)
    result = {"session_id": session_id, "indexed": [], "already_indexed": [], "skipped": []}
    if not candidates:
        return result
    directory = Path(session_root) / session_id
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    with (directory / ".vector-writer.lock").open("a") as mutex:
        fcntl.flock(mutex.fileno(), fcntl.LOCK_EX)
        candidates = approved_observations(db_path, session_id)
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"session_id": session_id}
        if manifest.get("session_id") != session_id:
            raise ValueError("会话与冷库清单不一致")
        indexed = dict(manifest.get("indexed_review_observations", {}))
        encoded = {}
        for row in candidates:
            entity_id, obs_id = row["entity_id"], row["obs_id"]
            if indexed.get(entity_id) == obs_id:
                result["already_indexed"].append(obs_id)
                continue
            try:
                encoded[entity_id] = encode_record(row, model, Path(project_root))
            except RetrievalUnavailable:
                raise
            except (ValueError, OSError, TypeError) as exc:
                result["skipped"].append({"obs_id": obs_id, "reason": str(exc)})
                continue
            indexed[entity_id] = obs_id
            result["indexed"].append(obs_id)
        if not encoded:
            return result
        mapping, created = merge_vectors(directory, manifest, encoded)
        replacement = {**manifest, "vector_rows": mapping, "indexed_review_observations": indexed}
        temporary = None
        published = False
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=directory, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(replacement, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(manifest_path)
            published = True
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            if not published:
                for path in created:
                    path.unlink(missing_ok=True)
    return result


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_id")
    parser.add_argument("--db", type=Path, default=here / "master_memory.sqlite3")
    parser.add_argument("--cold-root", type=Path, default=here / "sessions")
    parser.add_argument("--project-root", type=Path, default=here.parents[2])
    args = parser.parse_args()
    try:
        result = index_session(args.db, args.cold_root, args.project_root, args.session_id)
    except (OSError, ValueError, sqlite3.Error, RetrievalUnavailable) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 3 if result["skipped"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
