"""Paths shared by the v4 tools and their workspace inputs."""

import json
import sqlite3
from contextlib import closing
from hashlib import file_digest, sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CROSS_SESSION = PROJECT / "new-system/261202-gaijin/261208-cross-session-memory"
CURRENT_PATROL = HERE / "runs/patrol-current"


def patrol_qa_db(fallback: Path) -> Path:
    """Prefer the published multi-session index. Legacy two-session tools stay isolated."""
    path = CURRENT_PATROL / "memory.sqlite3"
    return path if path.is_file() else fallback


def history_from_qa(index: Path) -> tuple[Path, int]:
    """Continue from the exact cumulative ledger that produced a published QA snapshot."""
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as qa:
        meta = dict(qa.execute("SELECT key,value FROM metadata WHERE key IN ('source_ledger','ledger_sha256')"))
        sessions = list(qa.execute("SELECT seq_no,session_id FROM recordings ORDER BY seq_no"))
    if not sessions or not meta.get("source_ledger"):
        raise ValueError("QA index does not record a cumulative patrol ledger")
    ledger = Path(meta["source_ledger"]).resolve()
    with ledger.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != meta.get("ledger_sha256"):
            raise ValueError(f"QA index and source ledger disagree: {ledger}")
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True)) as db:
        if sessions != list(db.execute("SELECT seq_no,session_id FROM sessions ORDER BY seq_no")):
            raise ValueError("QA recording history differs from the source ledger")
    return ledger, sessions[-1][0]


def history_ledger(*, phase1=False):
    """Use a staged physical ledger only for its own immutable source."""
    source = HERE / "backup/master_memory-reviewed.sqlite3"
    ledger = HERE / "runs/history-physical" / ("phase1.sqlite3" if phase1 else "ledger.sqlite3")
    report = ledger.with_suffix(".json")
    if not ledger.exists() and not report.exists():
        return source
    audit = json.loads(report.read_bytes())
    if (audit["source_sha256"] != sha256(source.read_bytes()).hexdigest()
            or audit["ledger_sha256"] != sha256(ledger.read_bytes()).hexdigest()
            or (phase1 and len(audit["sessions"]) != 1)):
        raise ValueError(f"Stale projection {ledger}. Run history_physical.py again.")
    return ledger
