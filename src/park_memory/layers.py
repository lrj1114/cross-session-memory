"""Evidence-linked L0–L3 ledger. No perception or automatic identity confirmation.

The ledger supplements the legacy observation tables; all records are immutable.
An offline replay uses evidence availability time, not just its capture time.
"""
import json
import math
import sqlite3
import time
from .store import dump


class MemoryLayers:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS memory_records(
          id TEXT PRIMARY KEY, kind TEXT NOT NULL, subject TEXT NOT NULL,
          available REAL NOT NULL, committed REAL NOT NULL, payload TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS memory_subject ON memory_records(kind,subject,available);
        CREATE TABLE IF NOT EXISTS memory_links(
          record_id TEXT NOT NULL REFERENCES memory_records(id),
          source_id TEXT NOT NULL REFERENCES memory_records(id),
          PRIMARY KEY(record_id,source_id));
        CREATE TRIGGER IF NOT EXISTS memory_no_update BEFORE UPDATE ON memory_records
          BEGIN SELECT RAISE(ABORT,'memory records are append-only'); END;
        CREATE TRIGGER IF NOT EXISTS memory_no_delete BEFORE DELETE ON memory_records
          BEGIN SELECT RAISE(ABORT,'memory records are append-only'); END;
        CREATE TRIGGER IF NOT EXISTS memory_links_no_update BEFORE UPDATE ON memory_links
          BEGIN SELECT RAISE(ABORT,'memory links are append-only'); END;
        CREATE TRIGGER IF NOT EXISTS memory_links_no_delete BEFORE DELETE ON memory_links
          BEGIN SELECT RAISE(ABORT,'memory links are append-only'); END;
        ''')

    def close(self):
        self.db.close()

    def get(self, record_id):
        row = self.db.execute('SELECT payload FROM memory_records WHERE id=?', (record_id,)).fetchone()
        if row is None:
            raise KeyError(record_id)
        return json.loads(row[0])

    def records(self, kind, subject=None):
        query = 'SELECT payload FROM memory_records WHERE kind=?'
        args = [kind]
        if subject is not None:
            query += ' AND subject=?'
            args.append(subject)
        return [json.loads(r[0]) for r in self.db.execute(query+' ORDER BY available,committed,id', args)]

    def append(self, record):
        """Validate and commit record plus source links atomically; retries are exact."""
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            return self._append(record)

    def _append(self, record):
        r = dict(record)
        for key in ('id', 'kind', 'subject', 'available'):
            if key not in r:
                raise ValueError('missing '+key)
        if r['kind'] not in {'source', 'map', 'state', 'episode', 'working'}:
            raise ValueError('unsupported memory kind')
        if not all(isinstance(r[k], str) and r[k] for k in ('id', 'subject')):
            raise ValueError('nonempty identifiers required')
        if not isinstance(r['available'], (int, float)) or not math.isfinite(r['available']):
            raise ValueError('finite availability time required')
        # Retrying the exact content is idempotent; changed content needs a new ID.
        existing = self.db.execute('SELECT payload FROM memory_records WHERE id=?', (r['id'],)).fetchone()
        if existing:
            old = json.loads(existing[0])
            if {k:v for k,v in old.items() if k!='committed'} != {k:v for k,v in r.items() if k!='committed'}:
                raise ValueError('immutable ID content conflict')
            return old
        sources = [self.get(s) for s in r.get('source_ids', [])]
        if any(s['kind'] != 'source' or s['available'] > r['available'] for s in sources):
            raise ValueError('source unavailable at record time')
        if r['kind'] == 'source':
            if r['capture_start'] > r['capture_end'] or r['capture_end'] > r['available']:
                raise ValueError('invalid source temporal order')
            if not r.get('locator'):
                raise ValueError('source locator required')
        elif r['kind'] == 'map':
            if not r.get('coordinate_frame') or not r.get('version'):
                raise ValueError('coordinate frame and map version required')
        elif r['kind'] == 'working':
            raise ValueError('working memory is a bounded view; register sensor sources then query working_window')
        elif r['kind'] in {'state', 'episode'}:
            if not sources:
                raise ValueError('evidence sources required')
            if r.get('status') not in {'candidate', 'observed', 'inferred', 'conflicting', 'unknown'}:
                raise ValueError('explicit evidence status required')
            start, end = r['valid_interval']
            if start > end or end > r['available']:
                raise ValueError('invalid validity interval')
            if start < min(s['capture_start'] for s in sources) or end > max(s['capture_end'] for s in sources):
                raise ValueError('validity extends beyond source coverage')
            if r.get('identity_confirmed') or r.get('safety_confirmed'):
                raise ValueError('confirmation requires separate reviewed workflow')
            spatial = r.get('spatial')
            if spatial:
                m = self.get(spatial['map_id'])
                if m['kind'] != 'map' or m['coordinate_frame'] != spatial['coordinate_frame']:
                    raise ValueError('map/frame mismatch')
                if m['available'] > r['available']:
                    raise ValueError('map version unavailable')
            if r['kind'] == 'state':
                prior = self.records('state', r['subject'])
                previous = next((x for x in reversed(prior) if x['field']==r['field']), None)
                if r.get('previous_id') != (previous['id'] if previous else None):
                    raise ValueError('state revision conflict')
                if previous and r['available'] < previous['available']:
                    raise ValueError('out-of-order revision')
            else:
                if r.get('episode_kind') not in {'presence', 'action', 'user_report', 'change'}:
                    raise ValueError('episode kind required')
                if r['episode_kind'] == 'change' and not r.get('transition'):
                    raise ValueError('change episode requires a source-linked transition')
                for entity_id in r.get('participants', []):
                    if not any(s['available'] <= r['available'] for s in self.records('state', entity_id)):
                        raise ValueError('unknown participant')
                if r['episode_kind'] == 'presence' and (r.get('actions') or r.get('outcome')):
                    raise ValueError('presence is not action or outcome evidence')
                if r['episode_kind'] == 'action' and not r.get('actions'):
                    raise ValueError('action evidence required')
        r['committed'] = time.time()
        # dump rejects nonfinite values anywhere, including positions.
        payload = dump(r)
        self.db.execute('INSERT INTO memory_records VALUES(?,?,?,?,?,?)',
                        (r['id'],r['kind'],r['subject'],r['available'],r['committed'],payload))
        self.db.executemany('INSERT INTO memory_links VALUES(?,?)',
                            [(r['id'],s['id']) for s in sources])
        return r

    def transition(self, episode, state):
        """One transaction for an evidence-supported candidate action and state revision.

        The caller supplies actual action evidence; this method does not infer it.
        """
        if episode.get('episode_kind') != 'action' or state['subject'] not in episode.get('participants',[]):
            raise ValueError('state subject must participate in an action episode')
        if not set(state.get('source_ids',[])).issubset(episode.get('source_ids',[])):
            raise ValueError('transition state requires episode evidence')
        if state['available'] < episode['available']:
            raise ValueError('state cannot precede its transition')
        state = dict(state, transition_id=episode['id'])
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            event = self._append(episode)
            revision = self._append(state)
        return event, revision

    def working_window(self, session_id, now, seconds=30, limit=64, task_stage='offline_replay', actions=()):
        """Bounded L0 view; offline whole-track captions appear only after track end.

        These are availability-aware offline sources, not simulated live sensors.
        """
        if seconds <= 0 or limit < 1 or not math.isfinite(now):
            raise ValueError('positive budget and finite time required')
        sources = [s for s in self.records('source', session_id)
                   if now-seconds <= s['available'] <= now]
        visible_actions = [a for a in actions if now-seconds <= a['time'] <= now][-limit:]
        return {'kind':'working', 'session_id':session_id, 'now':now,
                'window_seconds':seconds, 'task_stage':task_stage,
                'source_ids':[s['id'] for s in sources[-limit:]],
                'action_history':visible_actions, 'omitted_sources':max(0,len(sources)-limit),
                'mode':'offline_available_evidence; not online robot state'}

    def entity_history(self, entity_id, as_of=None):
        rows = self.records('state',entity_id)
        if as_of is not None:
            rows = [r for r in rows if r['available'] <= as_of]
        return {'entity_id':entity_id, 'revisions':rows, 'identity_confirmed':False,
                'current_state':'unverified; last observation is a search lead',
                'absence':'not observed does not imply disappeared'}
