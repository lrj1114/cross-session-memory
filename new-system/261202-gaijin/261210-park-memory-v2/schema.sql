PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    seq_no INTEGER NOT NULL UNIQUE CHECK(seq_no > 0),
    captured_at TEXT NOT NULL,
    map_version TEXT NOT NULL,
    T_master_from_session TEXT NOT NULL CHECK(json_valid(T_master_from_session)),
    icp_median_err REAL NOT NULL CHECK(icp_median_err >= 0),
    metadata_json TEXT NOT NULL CHECK(json_valid(metadata_json))
);

CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY,
    class_name TEXT NOT NULL,
    mobility TEXT NOT NULL CHECK(mobility IN ('immovable', 'movable')),
    status TEXT NOT NULL CHECK(status IN ('live', 'departed', 'replaced', 'archived')),
    position_m TEXT NOT NULL CHECK(json_valid(position_m)),
    first_seen_seq INTEGER NOT NULL REFERENCES sessions(seq_no),
    last_seen_seq INTEGER NOT NULL REFERENCES sessions(seq_no) CHECK(last_seen_seq >= first_seen_seq),
    desc_zh TEXT NOT NULL,
    entity_kind TEXT NOT NULL CHECK(entity_kind IN ('object', 'group', 'person')),
    entity_type TEXT GENERATED ALWAYS AS (entity_kind) VIRTUAL,
    CHECK(entity_kind <> 'person' OR (class_name = 'person' AND mobility = 'movable'))
);

CREATE TABLE IF NOT EXISTS entity_observations (
    obs_id TEXT PRIMARY KEY,
    entity_id TEXT NOT NULL REFERENCES entities(entity_id),
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    valid_interval TEXT CHECK(valid_interval IS NULL OR json_valid(valid_interval)),
    source_frame_path TEXT,
    bbox_2d TEXT CHECK(bbox_2d IS NULL OR json_valid(bbox_2d)),
    native_dsg_id TEXT,
    vlm_verdict TEXT CHECK(vlm_verdict IS NULL OR json_valid(vlm_verdict)),
    position_m TEXT NOT NULL CHECK(json_valid(position_m)),
    observation_kind TEXT NOT NULL CHECK(observation_kind IN ('seen', 'member', 'state')),
    status_after TEXT NOT NULL CHECK(status_after IN ('live', 'departed', 'replaced', 'archived')),
    evidence_json TEXT NOT NULL CHECK(json_valid(evidence_json))
);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    event_type TEXT NOT NULL CHECK(event_type IN ('object_change', 'human_object_interaction', 'human_activity', 'dynamic_object_motion')),
    change_type TEXT CHECK(change_type IN ('appeared', 'replaced', 'departed', 'group_modified')),
    position_m TEXT NOT NULL CHECK(json_valid(position_m)),
    summary_zh TEXT NOT NULL,
    evidence_paths TEXT NOT NULL CHECK(json_valid(evidence_paths)),
    confidence REAL CHECK(confidence BETWEEN 0 AND 1),
    human_review TEXT NOT NULL,
    entity_id TEXT REFERENCES entities(entity_id),
    related_entity_id TEXT REFERENCES entities(entity_id),
    event_time_s REAL,
    details_json TEXT NOT NULL CHECK(json_valid(details_json)),
    change_subtype TEXT GENERATED ALWAYS AS (change_type) VIRTUAL,
    CHECK((event_type = 'object_change') = (change_type IS NOT NULL))
);

CREATE TABLE IF NOT EXISTS graph_edges (
    src_id TEXT NOT NULL,
    dst_id TEXT NOT NULL,
    edge_type TEXT NOT NULL CHECK(edge_type IN ('REPLACED_BY', 'INTERACTED_WITH', 'NEAR', 'IN_GROUP', 'PARTICIPATED_IN', 'LOCATED_AT')),
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    weight REAL NOT NULL CHECK(weight BETWEEN 0 AND 1),
    PRIMARY KEY(src_id, dst_id, edge_type, session_id)
);

CREATE INDEX IF NOT EXISTS sessions_captured ON sessions(captured_at);
CREATE INDEX IF NOT EXISTS entities_candidates ON entities(status, entity_kind, class_name, last_seen_seq);
CREATE INDEX IF NOT EXISTS observations_history ON entity_observations(entity_id, session_id, observation_kind);
CREATE INDEX IF NOT EXISTS observations_session ON entity_observations(session_id, observation_kind);
CREATE INDEX IF NOT EXISTS events_timeline ON events(session_id, event_type, event_time_s);
CREATE INDEX IF NOT EXISTS graph_incoming ON graph_edges(dst_id, edge_type, session_id);

CREATE TRIGGER IF NOT EXISTS observations_no_update BEFORE UPDATE ON entity_observations
BEGIN
    SELECT RAISE(ABORT, 'entity_observations is append only');
END;
CREATE TRIGGER IF NOT EXISTS observations_no_delete BEFORE DELETE ON entity_observations
BEGIN
    SELECT RAISE(ABORT, 'entity_observations is append only');
END;

CREATE INDEX IF NOT EXISTS graph_outgoing ON graph_edges(src_id, edge_type, session_id);

CREATE TABLE IF NOT EXISTS review_queue (
    review_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    change_subtype TEXT NOT NULL CHECK(change_subtype IN
        ('appeared', 'replaced', 'departed', 'group_modified', 'unclassified', 'grate', 'outside_map', 'person_identity')),
    entity_id TEXT REFERENCES entities(entity_id),
    confidence REAL CHECK(confidence BETWEEN 0 AND 1),
    proposal_json TEXT NOT NULL CHECK(json_valid(proposal_json)),
    state TEXT NOT NULL DEFAULT 'pending' CHECK(state IN ('pending', 'accepted', 'rejected')),
    decision_json TEXT CHECK(decision_json IS NULL OR json_valid(decision_json))
);
CREATE INDEX IF NOT EXISTS review_queue_pending ON review_queue(state, session_id);

CREATE TABLE IF NOT EXISTS face_samples (
    sample_id TEXT PRIMARY KEY,
    entity_id TEXT NOT NULL REFERENCES entities(entity_id),
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    track_id TEXT NOT NULL,
    vector_row INTEGER NOT NULL CHECK(vector_row >= 0),
    model_id TEXT NOT NULL,
    quality_json TEXT NOT NULL CHECK(json_valid(quality_json)),
    UNIQUE(session_id, vector_row),
    UNIQUE(session_id, track_id)
);

CREATE TRIGGER IF NOT EXISTS graph_validate_insert BEFORE INSERT ON graph_edges
WHEN NOT (
    (NEW.edge_type = 'PARTICIPATED_IN'
        AND EXISTS(SELECT 1 FROM entities WHERE entity_id = NEW.src_id AND entity_kind = 'person')
        AND EXISTS(SELECT 1 FROM events WHERE event_id = NEW.dst_id AND session_id = NEW.session_id))
    OR (NEW.edge_type <> 'PARTICIPATED_IN'
        AND (EXISTS(SELECT 1 FROM entities WHERE entity_id = NEW.src_id)
             OR EXISTS(SELECT 1 FROM events WHERE event_id = NEW.src_id))
        AND EXISTS(SELECT 1 FROM entities WHERE entity_id = NEW.dst_id))
)
BEGIN
    SELECT RAISE(ABORT, 'invalid graph edge endpoints');
END;

PRAGMA user_version = 2;
