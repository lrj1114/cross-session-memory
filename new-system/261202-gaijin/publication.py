"""Publish sealed, cumulative inspection releases from a private staging database."""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
import tempfile

from event_memory import EventMemoryService, file_fingerprint
from recording import hash_file, write_json


SCHEMA = "daaam-event-memory-release-v1"
OUTPUT_FILES = ("memory.sqlite3", "episodes.ndjson", "audit.json")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def _read_db(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


def verify_database(db):
    if db.execute("PRAGMA quick_check").fetchall() != [("ok",)] or db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("SQLite integrity or foreign key check failed")
    expected = {"memory_no_update", "memory_no_delete", "memory_links_no_update", "memory_links_no_delete"}
    triggers = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
    if not expected <= triggers:
        raise ValueError("append-only triggers are missing")


def causal_fingerprint(db, as_of):
    """Hash records and evidence links in a materialized causal prefix."""
    state = hashlib.sha256()
    for row in db.execute(
        "SELECT id, kind, subject, available, committed, payload FROM memory_records "
        "WHERE available <= ? ORDER BY id", (as_of,),
    ):
        state.update((canonical(row) + "\n").encode("utf-8"))
    for row in db.execute(
        "SELECT l.record_id, l.source_id FROM memory_links l "
        "JOIN memory_records r ON r.id=l.record_id WHERE r.available<=? "
        "ORDER BY l.record_id,l.source_id", (as_of,),
    ):
        state.update((canonical(row) + "\n").encode("utf-8"))
    return state.hexdigest()


def verify_revisions(db):
    """Check head continuity and that every declared evidence edge is persisted."""
    heads = {}
    links = {}
    for record_id, source_id in db.execute("SELECT record_id, source_id FROM memory_links"):
        links.setdefault(record_id, set()).add(source_id)
    for record_id, kind, subject, encoded in db.execute(
        "SELECT id,kind,subject,payload FROM memory_records ORDER BY available,rowid"
    ):
        record = json.loads(encoded)
        if set(record.get("source_ids", ())) != links.get(record_id, set()):
            raise ValueError(f"source linkage mismatch: {record_id}")
        if kind not in {"state", "episode", "meta"}:
            continue
        field = record.get("field") if kind == "state" else None
        key = (kind, subject, field)
        previous_key = "previous_episode_id" if kind == "episode" else "previous_id"
        if kind == "episode" and previous_key not in record:
            heads[key] = record_id
            continue
        if record.get(previous_key) != heads.get(key):
            raise ValueError(f"invalid revision chain: {record_id}")
        heads[key] = record_id


def verify_release(directory, *, evidence_root=None):
    path = Path(directory).resolve()
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA or set(manifest.get("files", {})) != set(OUTPUT_FILES):
        raise ValueError("invalid event-memory release manifest")
    expected_id = digest({key: value for key, value in manifest.items() if key != "release_id"})
    if manifest.get("release_id") != expected_id:
        raise ValueError("manifest digest mismatch")
    if not isinstance(manifest.get("as_of"), (float, int)) or not math.isfinite(manifest["as_of"]):
        raise ValueError("invalid publication horizon")
    for name, expected in manifest["files"].items():
        if hash_file(path / name) != expected:
            raise ValueError(f"release checksum mismatch: {name}")
    with closing(_read_db(path / "memory.sqlite3")) as db:
        verify_database(db)
        verify_revisions(db)
        if causal_fingerprint(db, manifest["as_of"]) != manifest["causal_sha256"]:
            raise ValueError("causal fingerprint mismatch")
    if evidence_root is not None:
        with closing(EventMemoryService(path / "memory.sqlite3", evidence_root=evidence_root, read_only=True)) as service:
            verify_sources(service)
            verify_map_artifacts(service)
    return manifest


def verify_sources(service):
    """Resolve every declared retained source through the guarded evidence API."""
    checked = 0
    for source in service.layers.records("source"):
        if source.get("availability_status") != "retained":
            continue
        result = service.read_evidence(source["id"], original=True)
        if result["availability_status"] != "retained":
            raise ValueError(f"retained evidence {source['id']} failed verification: {result['availability_status']}")
        checked += 1
    for revision in service.layers.records("retention"):
        if revision.get("archive") and service.read_evidence(
            revision["source_id"], retention_id=revision["id"],
        )["availability_status"] != "retained":
            raise ValueError(f"retained archive failed verification: {revision['id']}")
    return checked


def verify_map_artifacts(service):
    checked = set()
    for record in service.layers.records("map"):
        for asset in record.get("artifacts", {}).values():
            key = (asset["path"], asset["sha256"], asset["size_bytes"])
            if key not in checked:
                actual = file_fingerprint(service.evidence_path(asset["path"]))
                if (actual["sha256"], actual["size_bytes"]) != key[1:]:
                    raise ValueError(f"frozen map artifact failed verification: {asset['path']}")
                checked.add(key)
    return len(checked)


def publish(output, writer, *, recording_id, evidence_root, rule, input_sha256, parent=None):
    """writer(service, parent_manifest) returns an audit with map, time and stage details."""
    output = Path(output).resolve()
    evidence_root = Path(evidence_root).resolve()
    parent = Path(parent).resolve() if parent else None
    if parent == output:
        raise ValueError("parent and output release must differ")
    parent_manifest = verify_release(parent) if parent else None
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.pending-", dir=output.parent))
    try:
        path = staging / "memory.sqlite3"
        if parent:
            with closing(_read_db(parent / "memory.sqlite3")) as source, closing(sqlite3.connect(path)) as target:
                source.backup(target)

        with closing(EventMemoryService(path, evidence_root=evidence_root)) as service:
            audit = writer(service, parent_manifest)
            db = service.layers.db
            db.commit()
            upper = audit["as_of"]
            if not math.isfinite(upper):
                raise ValueError("finite publication horizon required")
            latest, = db.execute("SELECT max(available) FROM memory_records").fetchone()
            if latest is None or latest > upper:
                raise ValueError("publication horizon excludes written records")
            parent_cutoff = parent_manifest["as_of"] if parent else -1e100
            if parent and (upper <= parent_cutoff or
                           causal_fingerprint(db, parent_cutoff) != parent_manifest["causal_sha256"]):
                raise ValueError("publication changes the parent's as-of view")
            verify_database(db)
            verify_revisions(db)
            audit["verified_retained_sources"] = verify_sources(service)
            audit["verified_map_artifacts"] = verify_map_artifacts(service)
            written = service.layers.records("episode", as_of=upper)
            with (staging / "episodes.ndjson").open("w", encoding="utf-8") as handle:
                for episode in written:
                    if episode["available"] > parent_cutoff:
                        handle.write(canonical(episode) + "\n")
            counts = dict(db.execute("SELECT kind,count(*) FROM memory_records GROUP BY kind"))
            fingerprint = causal_fingerprint(db, upper)
            if db.execute("PRAGMA journal_mode").fetchone()[0] == "wal":
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                db.execute("PRAGMA journal_mode=DELETE")

        write_json(staging / "audit.json", audit)
        manifest = {
            "schema": SCHEMA,
            "recording_id": recording_id,
            "parent_release_id": parent_manifest["release_id"] if parent else None,
            "as_of": upper,
            "map_id": audit["map_id"],
            "coordinate_frame": audit["coordinate_frame"],
            "registration_version": audit.get("registration_version"),
            "rule": rule,
            "input_sha256": input_sha256,
            "causal_sha256": fingerprint,
            "record_counts": counts,
            "files": {name: hash_file(staging / name) for name in OUTPUT_FILES},
        }
        manifest["release_id"] = digest(manifest)
        write_json(staging / "manifest.json", manifest)
        verify_release(staging)
        if not output.exists():
            try:
                staging.rename(output)
            except OSError:
                if not output.exists():
                    raise
        if staging.exists() and verify_release(output) != manifest:
            raise FileExistsError(f"existing release has different input or content: {output}")
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)
