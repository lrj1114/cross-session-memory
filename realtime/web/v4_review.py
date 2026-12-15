"""Local storage for user annotations on the published v4 results."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

DEFAULT_DB = Path(__file__).resolve().parents[1] / "runs/v4-annotations.sqlite3"
KINDS = {"track", "change", "event", "report"}
STATUSES = {"correct", "error", "uncertain", "unreviewed"}
TABLE = "v4_reviews"


def same_local_origin(host, origin, fetch_site):
    """Limit the annotation API to its loopback name and same-origin clients."""
    if not host or fetch_site not in (None, "none", "same-origin"):
        return False
    try:
        address = urlsplit("//" + host)
        if (
            address.hostname not in {"localhost", "127.0.0.1", "::1"}
            or address.netloc != host
            or address.username is not None
        ):
            return False
        if origin is None:
            return True
        page = urlsplit(origin)
        return page.scheme in ("http", "https") and page.netloc.lower() == host.lower()
    except ValueError:
        return False


def _text(payload, field, limit):
    value = payload.get(field, "")
    if not isinstance(value, str) or len(value) > limit or "\x00" in value:
        raise ValueError(f"{field} 需要是 {limit} 字以内的文本")
    value.encode("utf-8")
    return value.strip()


class ReviewStore:
    def __init__(self, path=DEFAULT_DB):
        self.path = Path(path).expanduser().resolve()

    def list(self):
        if not self.path.exists():
            return []
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
            if not db.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (TABLE,),
            ).fetchone():
                return []
            db.row_factory = sqlite3.Row
            return [
                dict(row)
                for row in db.execute(
                    "SELECT kind, id, status, error_type, correction, note, updated_at "
                    "FROM v4_reviews ORDER BY updated_at DESC, kind, id"
                )
            ]

    def save(self, payload):
        if not isinstance(payload, dict):
            raise TypeError("标注需要是一个 JSON 对象")
        kind = _text(payload, "kind", 32)
        status = _text(payload, "status", 32)
        if kind not in KINDS or status not in STATUSES:
            raise ValueError("未知的标注类型或状态")
        if type(payload.get("id")) is int:
            payload = {**payload, "id": str(payload["id"])}
        item_id = _text(payload, "id", 512)
        if kind == "report" and not item_id and status != "unreviewed":
            item_id = str(uuid4())
        if not item_id:
            raise ValueError("缺少标注条目编号")
        annotation = {
            "kind": kind,
            "id": item_id,
            "status": status,
            "error_type": _text(payload, "error_type", 96),
            "correction": _text(payload, "correction", 1024),
            "note": _text(payload, "note", 4000),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            # The static server can also run on Python 3.8.
            now = datetime.now(timezone.utc)  # noqa: UP017
            annotation["updated_at"] = now.isoformat(timespec="microseconds")
            tables = {
                row[0]
                for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            if tables - {TABLE}:
                raise ValueError("复核数据库路径指向了其他用途的数据库")
            db.execute(
                """CREATE TABLE IF NOT EXISTS v4_reviews (
                    kind TEXT NOT NULL,
                    id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error_type TEXT NOT NULL,
                    correction TEXT NOT NULL,
                    note TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (kind, id)
                ) WITHOUT ROWID"""
            )
            if status == "unreviewed":
                db.execute(
                    "DELETE FROM v4_reviews WHERE kind = ? AND id = ?", (kind, item_id)
                )
                annotation.update(error_type="", correction="", note="")
            else:
                db.execute(
                    """INSERT INTO v4_reviews (kind, id, status, error_type, correction, note, updated_at)
                       VALUES (:kind, :id, :status, :error_type, :correction, :note, :updated_at)
                       ON CONFLICT (kind, id) DO UPDATE SET
                           status = excluded.status,
                           error_type = excluded.error_type,
                           correction = excluded.correction,
                           note = excluded.note,
                           updated_at = excluded.updated_at""",
                    annotation,
                )
        return annotation
