-- Read model built from the append-only ledger. R-tree/FTS use nodes.rowid.
PRAGMA foreign_keys = ON;
PRAGMA user_version = 1;
CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE recordings(
    session_id TEXT PRIMARY KEY, seq_no INTEGER UNIQUE NOT NULL,
    captured_at TEXT NOT NULL, map_version TEXT NOT NULL
);
CREATE TABLE nodes(
    id TEXT NOT NULL UNIQUE, kind TEXT NOT NULL,
    session_id TEXT REFERENCES recordings, place_id TEXT REFERENCES nodes(id),
    class_name TEXT, status TEXT, entity_id TEXT REFERENCES nodes(id),
    x REAL NOT NULL, y REAL NOT NULL, z REAL NOT NULL, yaw_deg REAL,
    start_s REAL, end_s REAL CHECK(end_s>=start_s),
    text TEXT NOT NULL, evidence_refs TEXT NOT NULL CHECK(json_valid(evidence_refs)),
    attributes TEXT NOT NULL CHECK(json_valid(attributes))
);
CREATE INDEX place_history ON nodes(place_id, kind, session_id, start_s);
CREATE INDEX time_range ON nodes(kind, start_s, end_s);
CREATE INDEX class_history ON nodes(kind, class_name, session_id);
CREATE INDEX entity_history ON nodes(entity_id, session_id, kind);
CREATE INDEX sessions_by_kind ON nodes(kind, session_id, status);
CREATE VIRTUAL TABLE spatial USING rtree(node, min_x, max_x, min_y, max_y);
CREATE VIRTUAL TABLE words USING fts5(text, content='nodes', tokenize='trigram');
CREATE TABLE edges(
    id TEXT PRIMARY KEY, src TEXT NOT NULL REFERENCES nodes(id),
    dst TEXT NOT NULL REFERENCES nodes(id), relation TEXT NOT NULL,
    session_id TEXT REFERENCES recordings, weight REAL CHECK(weight BETWEEN 0 AND 1),
    UNIQUE(src,relation,session_id,dst)
);
CREATE INDEX incoming ON edges(dst,relation,session_id,src);
CREATE TABLE coverage(
    place_id TEXT NOT NULL REFERENCES nodes(id), session_id TEXT NOT NULL REFERENCES recordings,
    frames INTEGER, first_frame INTEGER, last_frame INTEGER, anchor_frames INTEGER,
    source TEXT NOT NULL, PRIMARY KEY(place_id,session_id)
);
CREATE TABLE visual(
    node_id TEXT PRIMARY KEY REFERENCES nodes(id), model TEXT NOT NULL,
    feature BLOB NOT NULL CHECK(length(feature)=1024)
);
