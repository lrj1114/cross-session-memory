"""Cosine retrieval over named, aligned cold vector arrays."""

from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path

from retrieval import RetrievalUnavailable
from retrieval_models import ENCODERS


@lru_cache(maxsize=64)
def read_array(path, changed_at):
    import numpy as np
    return np.load(path, mmap_mode="r", allow_pickle=False)


def scores(vectors, value):
    import numpy as np

    matrix = np.asarray(vectors, dtype=np.float32)
    needle = np.asarray(value, dtype=np.float32)
    if matrix.ndim != 2 or needle.ndim != 1 or matrix.shape[1] != len(needle):
        raise ValueError("查询向量与索引的维度不一致")
    length = np.linalg.norm(needle)
    if not np.isfinite(length) or length == 0:
        raise ValueError("查询向量须为有限非零向量")
    magnitudes = np.linalg.norm(matrix, axis=1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        values = matrix @ (needle / length) / magnitudes
    return np.clip(values, -1, 1)


def threshold(query, default=-1):
    value = float(query.get("min_score", default))
    if not math.isfinite(value) or not -1 <= value <= 1:
        raise ValueError("min_score 须在 -1 至 1 之间")
    return value


def encode(providers, query, mode, *, text=None, image=None, encoder=None):
    if "vector" in query:
        return query["vector"]
    if text is None and image is None:
        raise ValueError("需要查询文本、图像或向量")
    return providers.encode(mode, text=text, image=image, encoder=encoder)


def vector_hits(engine, con, number, rows, query, scope):
    try:
        import numpy as np
    except ImportError as exc:
        raise RetrievalUnavailable("向量检索需要 NumPy") from exc

    mode = query.get("modality", "t5") if number == "P08" else query.get("image_kind", "object")
    if mode == "object":
        mode = "clip"
    if mode not in ({"t5", "clip"} if number == "P08" else {"clip", "face"}):
        raise ValueError("不支持该检索模态")
    if mode == "face" and not engine.allow_person_search:
        raise RetrievalUnavailable("人物检索尚未启用")
    min_score = threshold(query, 0.70 if mode == "face" else -1)
    eligible = {row["entity_id"]: row for row in rows
                if (row["entity_type"] == "person") == (mode == "face")}
    if not eligible:
        return []
    if mode == "face":
        return face_hits(engine, con, eligible, query, scope, min_score)
    filename = {"t5": "t5.npy", "clip": "clip.npy"}[mode]
    sessions = engine._rows(con, "sessions", {})
    best = {}
    query_vectors = {}
    indexed = False
    for session in sessions:
        sid = session["session_id"]
        if "session_ids" in scope and sid not in scope["session_ids"]:
            continue
        folder = engine.cold_root / sid
        manifest = folder / "manifest.json"
        if not manifest.is_file():
            if (folder / filename).is_file():
                raise RetrievalUnavailable(f"{sid} 的 {filename} 缺少冷数据清单")
            continue
        info = json.loads(manifest.read_text()).get("vector_rows", {}).get(filename)
        if info is None:
            continue
        actual_name = info.get("file", filename)
        if Path(actual_name).name != actual_name:
            raise RetrievalUnavailable(f"{sid} 的向量清单文件名无效")
        path = folder / actual_name
        if not path.is_file():
            raise RetrievalUnavailable(f"{sid} 的向量分片不存在")
        keys = info["rows"]
        vectors = read_array(path, path.stat().st_mtime_ns)
        if vectors.ndim != 2 or len(vectors) != len(keys):
            raise RetrievalUnavailable(f"{sid} 的 {filename} 与行键索引不匹配")
        indexed = indexed or len(keys) > 0
        key_to_id = {}
        for obs in engine._rows(con, "entity_observations", {"session_id": sid}):
            canonical = obs["entity_id"]
            if canonical not in eligible:
                continue
            key = obs["evidence_json"].get("item_key")
            if key:
                key_to_id[key] = canonical
            if obs["native_dsg_id"]:
                key_to_id[str(obs["native_dsg_id"])] = canonical
        candidates = []
        for index, key in enumerate(keys):
            if isinstance(key, dict):
                key = key.get("entity_id") or key.get("person_id")
            entity_id = key_to_id.get(key, key)
            if entity_id in eligible:
                candidates.append((index, entity_id))
        if not candidates:
            continue
        encoder = info.get("encoder", ENCODERS[mode])
        if encoder not in query_vectors:
            query_vectors[encoder] = encode(
                engine.providers, query, mode, text=query.get("text"), image=query.get("image"), encoder=encoder,
            )
        indexes, entities = zip(*candidates)
        similarities = scores(vectors[list(indexes)], query_vectors[encoder])
        for entity_id, similarity in zip(entities, similarities):
            value = float(similarity)
            if not np.isfinite(value) or value < min_score:
                continue
            previous = best.get(entity_id)
            if previous is None or value > previous["score"]:
                best[entity_id] = {**eligible[entity_id], "score": value, "vector_session_id": sid, "modality": mode}
    if not indexed:
        raise RetrievalUnavailable(f"当前期次没有 {filename} 索引")
    return sorted(best.values(), key=lambda row: (-row["score"], row["entity_id"]))


def face_hits(engine, con, eligible, query, scope, minimum):
    import numpy as np

    if "vector" in query:
        model_id = query.get("model_id")
        if not model_id:
            raise ValueError("人脸向量查询需要提供 model_id")
        vector = query["vector"]
    else:
        encoded = encode(engine.providers, query, "face", image=query.get("image"))
        model_id, vector = encoded["model_id"], encoded["vector"]
    if len(vector) != 512:
        raise ValueError("ArcFace 查询向量需要 512 维")
    samples = con.execute(
        "SELECT entity_id, session_id, vector_row FROM face_samples WHERE model_id=? ORDER BY session_id, vector_row",
        (model_id,),
    )
    by_session = {}
    for sample in samples:
        sid = sample["session_id"]
        if sample["entity_id"] in eligible and ("session_ids" not in scope or sid in scope["session_ids"]):
            by_session.setdefault(sid, []).append(sample)
    best = {}
    for sid, candidates in by_session.items():
        path = engine.cold_root / sid / "face_emb.npy"
        if not path.is_file():
            raise RetrievalUnavailable(f"{sid} 缺少人物冷向量")
        vectors = read_array(path, path.stat().st_mtime_ns)
        indexes = [row["vector_row"] for row in candidates]
        if vectors.ndim != 2 or vectors.shape[1] != 512 or max(indexes) >= len(vectors):
            raise RetrievalUnavailable(f"{sid} 的人物向量与账本行号不一致")
        for row, similarity in zip(candidates, scores(vectors[indexes], vector)):
            entity_id = row["entity_id"]
            current = best.get(entity_id)
            if np.isfinite(similarity) and similarity >= minimum and (current is None or similarity > current["score"]):
                best[entity_id] = {**eligible[entity_id], "score": float(similarity),
                                   "vector_session_id": sid, "modality": "face"}
    return sorted(best.values(), key=lambda row: (-row["score"], row["entity_id"]))


def scene_hits(engine, con, query, scope):
    try:
        import numpy as np
    except ImportError as exc:
        raise RetrievalUnavailable("场景图检索需要 NumPy") from exc

    minimum = threshold(query)
    path = engine.db_path.parent / "map_v1" / "scene_index.npz"
    if not path.is_file():
        raise RetrievalUnavailable("map_v1 场景关键帧向量索引尚未生成")
    with np.load(path, allow_pickle=False) as data:
        sid = str(data["session_id"].item())
        if ("session_ids" in scope and sid not in scope["session_ids"]) or query.get("session_id", sid) != sid:
            return []
        if not engine._rows(con, "sessions", {"session_id": sid}):
            raise RetrievalUnavailable("场景关键帧索引的期次尚未入库")
        matrix, indexes, poses, times = (data[field] for field in ("embeddings", "frames", "poses", "timestamps"))
        if not (len(matrix) == len(indexes) == len(poses) == len(times)):
            raise RetrievalUnavailable("场景关键帧索引行数不一致")
        vector = encode(engine.providers, query, "scene", image=query.get("image"), encoder=str(data["encoder"].item()))
        results = []
        for index, pose, captured, score in zip(indexes, poses, times, scores(matrix, vector)):
            if np.isfinite(score) and score >= minimum:
                row = engine._frame(sid, int(index), pose.tolist(), float(captured))
                results.append({**row, "score": float(score)})
        return sorted(results, key=lambda row: (-row["score"], row["frame"]))
