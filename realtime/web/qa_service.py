"""Local, append-only question, answer and correction log for the park viewer."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import sqlite3
import sys
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from v4_review import same_local_origin

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DB = ROOT / "runs/memory-v41.sqlite3"
if not DB.is_file():
    DB = ROOT / "runs/memory-v4.sqlite3"
LOG = ROOT / "runs/qa-history.sqlite3"
CATEGORIES = {
    "place": "地点归属有误",
    "time": "前后顺序或日期有误",
    "relation": "物体与事件关系有误",
    "missing": "漏掉了记录",
    "evidence": "证据不符",
    "intent": "理解错了问题",
    "other": "其他问题",
}
GUIDANCE = {
    "place": "核对观测时的坐标和相邻分区，检查地点别名。",
    "time": "核对录制期次和起止时间，区分先后关系与时间重叠。",
    "relation": "核对实体 ID 和原始关系边，检查是否把附近出现误作直接参与。",
    "missing": "用事件或物体编号回查原始记录，检查日期筛选、同义词与分页。",
    "evidence": "逐张核对原帧、框和复核状态，必要时修订来源记录后重建索引。",
    "intent": "检查问题中的指代、上轮编号和实际执行的检索步骤。",
    "other": "对照原问题、检索步骤和引用，复测后再标记已解决。",
}


def packed(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)


def now():
    return datetime.now(UTC).isoformat()


def string_field(data, key, limit, required=False):
    text = data.get(key, "")
    if not isinstance(text, str) or len(text) > limit or (required and not text.strip()):
        raise ValueError(f"{key} 格式或长度无效")
    return text.strip()


class QAService:
    def __init__(self, db_path=DB, log=LOG):
        self.db_path = Path(db_path).resolve()
        self.log = Path(log).resolve()
        if self.db_path == self.log:
            raise ValueError("问答日志与记忆索引必须分开")
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as con:
            con.executescript("""
            CREATE TABLE IF NOT EXISTS answers(
                id TEXT PRIMARY KEY, asked TEXT NOT NULL, question TEXT NOT NULL,
                parent TEXT REFERENCES answers, input TEXT NOT NULL,
                snapshot TEXT NOT NULL, result TEXT NOT NULL, signature TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS qa_matching ON answers(signature);
            CREATE TABLE IF NOT EXISTS feedback(
                seq INTEGER PRIMARY KEY, answer_id TEXT NOT NULL REFERENCES answers,
                saved TEXT NOT NULL, status TEXT NOT NULL, category TEXT NOT NULL,
                note TEXT NOT NULL, correction TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS qa_revisions ON feedback(answer_id,seq);
            """)
        self.filekey = None

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.log, timeout=10)) as con, con:
            con.row_factory = sqlite3.Row
            con.execute("pragma foreign_keys=on")
            yield con

    def snapshot(self):
        stat = self.db_path.stat()
        key = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if self.filekey != key:
            self.digest = hashlib.sha256(self.db_path.read_bytes()).hexdigest()
            self.filekey = key
        return self.digest

    def fetch(self, ident):
        with self.connect() as con:
            row = con.execute("SELECT * FROM answers WHERE id=?", (ident,)).fetchone()
            if row is None:
                raise ValueError("找不到原问题，请重新提问")
            review = con.execute(
                "SELECT * FROM feedback WHERE answer_id=? ORDER BY seq DESC LIMIT 1", (ident,)
            ).fetchone()
        return {
            **json.loads(row["result"]),
            "id": ident,
            "asked": row["asked"],
            "question": row["question"],
            "input": json.loads(row["input"]),
            "parent": row["parent"],
            "snapshot": row["snapshot"],
            "review": dict(review) if review else None,
        }

    def ask(self, data):
        from park_qa import ask

        snap = self.snapshot()
        parent = string_field(data, "parent", 32)
        replay = string_field(data, "replay", 32)
        if replay:
            old = self.fetch(replay)
            question, context, parent = old["question"], old["input"], old["parent"]
        else:
            question = string_field(data, "question", 512, True)
            if parent:
                prev = self.fetch(parent)
                if prev["snapshot"] != snap:
                    raise ValueError("索引版本已变更，请新建对话")
                context = prev["context"]
            else:
                context = {}
                for key, rx in [("place_id", r"place:map_v1:\d{3}"), ("session_id", r"\d{8}_\d{6}")]:
                    val = string_field(data, key, 50)
                    if val:
                        if not re.fullmatch(rx, val):
                            raise ValueError("无效地图范围")
                        context[key] = val
        signature = hashlib.sha256(packed([snap, question, context]).encode()).hexdigest()
        result = ask(question, context=dict(context), db_path=self.db_path)
        if self.snapshot() != snap:
            raise ValueError("记忆索引正在更新，请重试")
        ident = uuid4().hex
        with self.connect() as con:
            # Never promote a user suggestion to an observed fact.
            note = con.execute(
                """SELECT f.correction FROM answers a JOIN feedback f ON a.id=f.answer_id
                WHERE a.signature=? AND f.seq=(SELECT MAX(seq) FROM feedback WHERE answer_id=a.id)
                ORDER BY f.seq DESC LIMIT 1""",
                (signature,),
            ).fetchone()
            if note and note[0]:
                result["human_suggestion"] = note[0]
            con.execute(
                "INSERT INTO answers VALUES(?,?,?,?,?,?,?,?)",
                (ident, now(), question, parent or None, packed(context), snap, packed(result), signature),
            )
        return self.fetch(ident)

    def review(self, data):
        ident = string_field(data, "id", 32, True)
        status = string_field(data, "status", 16, True)
        category = string_field(data, "category", 20)
        if status not in {"correct", "error", "uncertain", "resolved"} or (
            status == "error" and category not in CATEGORIES
        ):
            raise ValueError("请指定评价和错因")
        old = self.fetch(ident)["review"]
        if status == "resolved" and (not old or old["status"] != "error"):
            raise ValueError("仅能关闭待复查的错答")
        note = string_field(data, "note", 2000)
        fix = string_field(data, "correction", 2000)
        if status == "resolved":
            category = old["category"]
            fix = fix or old["correction"]
            note = note or old["note"]
        with self.connect() as con:
            con.execute(
                "INSERT INTO feedback(answer_id,saved,status,category,note,correction) VALUES(?,?,?,?,?,?)",
                (ident, now(), status, category, note, fix),
            )
        return self.fetch(ident)["review"]

    def errors(self):
        with self.connect() as con:
            rows = con.execute("""SELECT f.*,a.question,a.asked,a.snapshot FROM feedback f
            JOIN answers a ON f.answer_id=a.id WHERE f.seq IN (SELECT MAX(seq) FROM feedback GROUP BY answer_id)
            AND f.status='error' ORDER BY f.seq DESC""").fetchall()
        return [dict(r, guidance=GUIDANCE[r["category"]]) for r in rows]

    def evidence(self, ident, index, frame):
        if min(index, frame) < 0:
            raise ValueError("无此证据")
        ref = self.fetch(ident)["citations"][index]["evidence_refs"][frame]
        path = (ROOT.parent / ref).resolve()
        if (
            not path.is_relative_to(ROOT.parent)
            or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}
            or not path.is_file()
        ):
            raise ValueError("本地证据图暂不可用")
        return path

    def handle(self, handler, write=False):
        def send(value, status=200):
            return handler.send(value, status=status, no_store=True)

        headers = handler.headers
        if not same_local_origin(headers.get("Host"), headers.get("Origin"), headers.get("Sec-Fetch-Site")):
            return send({"error": "请使用本机问答页面"}, 403)
        url = urlsplit(handler.path)
        op = url.path.removeprefix("/api/qa/")
        try:
            if write:
                lengths = headers.get_all("Content-Length", [])
                if (
                    headers.get_content_type() != "application/json"
                    or headers.get("Transfer-Encoding")
                    or len(lengths) != 1
                    or not re.fullmatch(r"[0-9]{1,5}", lengths[0])
                    or not 0 < int(lengths[0]) <= 32000
                ):
                    raise ValueError("请求需要有效的 JSON 长度")
                body = handler.rfile.read(int(lengths[0]))
                data = json.loads(body.decode())
                if len(body) != int(lengths[0]) or not isinstance(data, dict):
                    raise ValueError("请求内容无效")
                if op == "ask":
                    return send(self.ask(data))
                if op == "review":
                    return send(self.review(data))
            else:
                args = parse_qs(url.query)
                ident = args.get("id", [""])[0]
                if op == "catalog":
                    from park_qa import EXAMPLES

                    return send({"examples": EXAMPLES, "categories": CATEGORIES, "snapshot": self.snapshot()})
                if op == "answer":
                    return send(self.fetch(ident))
                if op == "errors":
                    return send({"items": self.errors()})
                if op == "evidence":
                    path = self.evidence(ident, int(args["citation"][0]), int(args["frame"][0]))
                    return handler.file(path, mimetypes.guess_type(path)[0])
            return send({"error": "未知问答请求"}, 404)
        except (IndexError, TypeError, ValueError, KeyError) as exc:
            return send({"error": str(exc)[:240]}, 400)
        except (sqlite3.Error, OSError, RuntimeError, ImportError) as exc:
            handler.log_error("QA: %r", exc)
            return send({"error": "问答服务暂不可用，请检查本机检索库和服务日志"}, 503)
