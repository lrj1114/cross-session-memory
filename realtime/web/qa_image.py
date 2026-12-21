"""In-memory similarity search over only this QA snapshot's cited images."""

from __future__ import annotations

import base64
import binascii
import io
import json
import os
import threading

MAX_ENCODED = 3 * 1024 * 1024 * 4 // 3  # 3 MiB after Base64 decoding.
MAX_PIXELS = 12_000_000
FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}


def decode_upload(data_url):
    from PIL import Image, ImageOps

    header, _, data = data_url.partition(",")
    mime = header.removeprefix("data:").removesuffix(";base64")
    if mime not in FORMATS or header != f"data:{mime};base64":
        raise ValueError("请上传 JPEG、PNG 或 WebP 图片")
    if len(data) > MAX_ENCODED:
        raise ValueError("请将图片压缩至 3 MiB 以内")
    try:
        content = base64.b64decode(data, validate=True)
        with Image.open(io.BytesIO(content), formats=[FORMATS[mime]]) as image:
            if image.width * image.height > MAX_PIXELS or getattr(image, "is_animated", False):
                raise ValueError("请使用 1200 万像素以内的静态图片")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (binascii.Error, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError("无法读取图片，请确认文件格式和大小") from exc


class ImageSearch:
    """Reuse OpenCLIP vectors, encoding missing records without changing the SQLite graph."""

    def __init__(self):
        self.lock = threading.Lock()
        self.clip = None
        self.snapshot = None

    def _index(self, db, snapshot):
        from memory_visual import MODEL
        from workspace_paths import PROJECT

        records = []
        vectors = []
        batch = []

        def flush():
            if batch:
                vectors.extend(self.clip.encode(images=[image for _, image in batch]))
                records.extend(row for row, _ in batch)
                batch.clear()

        # Use the same box and last reference as memory_visual.build_visual.
        # Views and raw footage are not part of the QA evidence collection.
        rows = db.execute(
            """SELECT n.id, n.entity_id, n.place_id, n.session_id, n.kind,
                      n.evidence_refs, json_extract(n.attributes,'$.bbox_2d') AS bbox, v.feature
               FROM nodes n LEFT JOIN visual v ON v.node_id=n.id AND v.model=?
               WHERE n.kind IN ('Observation','Episode') ORDER BY n.id""",
            (MODEL,),
        )
        import numpy as np

        for row in rows:
            if row["feature"] is not None:
                vectors.append(np.frombuffer(row["feature"], dtype="<f2"))
                records.append(row)
                continue
            refs = json.loads(row["evidence_refs"])
            if not refs or (row["kind"] == "Observation" and not row["bbox"]):
                continue
            path = (PROJECT / refs[-1]).resolve()
            if not path.is_relative_to(PROJECT) or path.suffix.lower() not in {
                ".jpg",
                ".jpeg",
                ".png",
                ".webp",
            }:
                continue
            try:
                image = self.clip.image(path, json.loads(row["bbox"]) if row["bbox"] else None)
            except (OSError, ValueError):
                continue
            batch.append((row, image))
            if len(batch) == 16:
                flush()
        flush()
        if not records:
            raise ValueError("当前索引没有可用于图片检索的证据")
        matrix = np.asarray(vectors, dtype=np.float32)
        self.matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        self.records = records
        self.snapshot = snapshot

    def match(self, data_url, db_path, snapshot, scope):
        from memory_visual import MODEL, Clip
        from retrieval import Memory

        with self.lock:
            try:
                image = decode_upload(data_url)
                import numpy as np
                import torch
            except ImportError as exc:
                raise ValueError("本机未安装图片检索依赖，请改用文字或地图线索") from exc

            # Avoid a large OpenMP team per small image on many-core servers.
            threads = torch.get_num_threads()
            try:
                if threads > 4:
                    torch.set_num_threads(4)
                if self.clip is None:
                    device = os.environ.get(
                        "DAAAM_RETRIEVAL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
                    )
                    try:
                        self.clip = Clip(device)
                    except RuntimeError as exc:
                        raise ValueError("无法加载本地 ViT-B-16 模型，请检查权重文件和推理设备") from exc
                if self.snapshot != snapshot:
                    with Memory(db_path) as memory:
                        self._index(memory.db, snapshot)
                vec = self.clip.encode(images=[self.clip.transform(image)])[0]
            except (FileNotFoundError, ImportError) as exc:
                raise ValueError("本机未安装图片检索依赖或 ViT-B-16 模型，请改用文字或地图线索") from exc
            finally:
                if threads > 4:
                    torch.set_num_threads(threads)
            scores = np.einsum("ij,j->i", self.matrix, vec).clip(-1, 1)
            matches = {}
            count = 0
            for index in np.argsort(-scores, kind="stable"):
                row = self.records[index]
                if any(scope.get(k) and scope[k] != row[k] for k in ("place_id", "session_id", "entity_id")):
                    continue
                count += 1
                # An observation may recur across patrols. Keep one candidate per entity.
                ref = row["entity_id"] if row["kind"] == "Observation" else row["id"]
                if ref not in matches and len(matches) < 3:
                    matches[ref] = {
                        "id": row["id"],
                        "kind": row["kind"],
                        "similarity": round(float(scores[index]), 4),
                    }
            # Only graph IDs and scores enter question history. No upload bytes or embeddings.
            return {"model": MODEL, "count": count, "matches": list(matches.values())}
