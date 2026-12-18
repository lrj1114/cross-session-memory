"""Paths shared by the v4 tools and their workspace inputs."""

from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CROSS_SESSION = PROJECT / "new-system/261202-gaijin/261208-cross-session-memory"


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
