"""Resolve the active source registry, retaining explicit historical snapshots."""
import json
from pathlib import Path


def memory_database(runtime, database=None):
    if database is not None:
        return Path(database).resolve()
    runtime = Path(runtime).resolve()
    pointer = runtime / 'park-memory-current.json'
    if pointer.exists():
        return (runtime / json.loads(pointer.read_text())['database']).resolve()
    return runtime / 'park-memory-20261112/memory.sqlite3'


def activate_database(runtime, database):
    runtime, database = Path(runtime).resolve(), Path(database).resolve()
    if not database.is_file():raise FileNotFoundError(database)
    try:location=str(database.relative_to(runtime))
    except ValueError:location=str(database)
    pointer=runtime/'park-memory-current.json'
    temporary=pointer.with_suffix('.tmp')
    temporary.write_text(json.dumps({'database':location,'import_scope':'all_source_records_v2'},indent=2))
    temporary.replace(pointer)
