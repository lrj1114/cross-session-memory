"""Idempotent persistent registry; observations, events and review decisions retain provenance."""
from pathlib import Path
import sqlite3, json

class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS entities(id TEXT PRIMARY KEY, category TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS observations(id TEXT PRIMARY KEY, entity_id TEXT NOT NULL REFERENCES entities(id), session_id TEXT NOT NULL REFERENCES sessions(id), first REAL, last REAL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS aliases(source_id TEXT PRIMARY KEY, entity_id TEXT NOT NULL REFERENCES entities(id), basis TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS associations(id TEXT PRIMARY KEY, source_id TEXT, target_id TEXT, status TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS changes(id TEXT PRIMARY KEY, entity_id TEXT NOT NULL REFERENCES entities(id), start REAL NOT NULL, end REAL NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id), start REAL NOT NULL, end REAL NOT NULL, type TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS event_entities(event_id TEXT REFERENCES events(id),entity_id TEXT REFERENCES entities(id),role TEXT NOT NULL,PRIMARY KEY(event_id,entity_id,role));
        CREATE TABLE IF NOT EXISTS retention(observation_id TEXT PRIMARY KEY REFERENCES observations(id),tier TEXT NOT NULL,score REAL NOT NULL,payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS registration(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY AUTOINCREMENT, target_id TEXT NOT NULL, verdict TEXT NOT NULL, reviewer TEXT NOT NULL, evidence TEXT NOT NULL, recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE INDEX IF NOT EXISTS obs_entity_time ON observations(entity_id,first);
        CREATE INDEX IF NOT EXISTS event_time ON events(start,end);
        ''')
    def upsert(self, table, columns, values):
        allowed={'sessions','entities','observations','aliases','associations','changes','events','event_entities','retention','registration','metadata'}
        if table not in allowed: raise ValueError('unsupported table')
        names=columns.split(','); update=','.join(f'{n}=excluded.{n}' for n in names[1:])
        self.db.execute(f'INSERT INTO {table} ({columns}) VALUES ({",".join("?" for _ in values)}) ON CONFLICT DO UPDATE SET {update}', values)
    def rows(self, table):
        if table not in {'entities','observations','events','changes','sessions','registration','metadata','associations'}:raise ValueError(table)
        return [json.loads(x[0]) for x in self.db.execute(f'SELECT payload FROM {table}')]
    def close(self):
        self.db.commit(); self.db.close()


def dump(data):
    return json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)
