"""As-of query exposes only available evidence; reconstructed geometry remains offline."""
from pathlib import Path
import sqlite3,json
from .core import asof_history


def history(database,entity_id,cutoff=None):
    c=sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True)
    try:
        tables={x[0] for x in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if 'state_revisions' in tables:
            rows=[json.loads(x[0]) for x in c.execute('SELECT payload FROM observations WHERE entity_id=? OR id IN (SELECT observation_id FROM state_revisions WHERE entity_id=?) ORDER BY first',(entity_id,entity_id))]
        else:
            rows=[json.loads(x[0]) for x in c.execute('SELECT payload FROM observations WHERE entity_id=? ORDER BY first',(entity_id,))]
        rows=asof_history(rows,cutoff);visible={r['id'] for r in rows}
        changes=[json.loads(x[0]) for x in c.execute('SELECT payload FROM changes WHERE entity_id=? ORDER BY end',(entity_id,))]
        changes=[x for x in changes if x['target_observation_id'] in visible and (not x['source_observation_id'] or x['source_observation_id'] in visible) and (cutoff is None or x['end']<=cutoff)]
        events=[json.loads(x[0]) for x in c.execute('SELECT events.payload FROM events JOIN event_entities ON events.id=event_entities.event_id WHERE event_entities.entity_id=? ORDER BY events.start',(entity_id,))]
        events=[x for x in events if (cutoff is None or (x['end']<=cutoff and x.get('available_at',x['end'])<=cutoff))]
        result={'entity_id':entity_id,'as_of_unix_s':cutoff,'observations':rows,'changes':changes,'events':events,
                'status':'not_yet_observed' if not rows else 'candidate','identity_confirmed':False,
                'geometry_scope':'whole-session reconstruction; as-of observation retrieval is not a causal historical mesh',
                'absence_inference':'not_observed_unknown'}
        if 'state_revisions' in tables:
            states=[json.loads(x[0]) for x in c.execute('SELECT payload FROM state_revisions WHERE entity_id=? ORDER BY start,id',(entity_id,))]
            # Whole-recording states are available only after the observation
            # window ends; do not leak a later derived state into earlier queries.
            result['state_revisions']=[s for s in states if cutoff is None or (s['end'] is not None and s['end']<=cutoff and s.get('available_at',s['end'])<=cutoff)]
            transitions=[json.loads(x[0]) for x in c.execute('SELECT payload FROM change_events WHERE entity_id=? ORDER BY end,id',(entity_id,))]
            result['change_events']=[e for e in transitions if cutoff is None or (e['end']<=cutoff and e.get('available_at',e['end'])<=cutoff)]
        return result
    finally:c.close()


def review_event(database,event_id,reviewer,evidence,verdict):
    """Append-only review. Rule-supported is separate from human confirmation."""
    if not reviewer.strip() or not evidence:raise ValueError('reviewer and evidence required')
    if verdict not in {'confirmed','rejected','uncertain'}:raise ValueError('invalid verdict')
    c=sqlite3.connect(database)
    try:
        row=c.execute('SELECT payload FROM events WHERE id=?',(event_id,)).fetchone()
        if row is None:raise KeyError(event_id)
        event=json.loads(row[0]);allowed=set(event['observation_ids'])|{event.get('source','')}
        if not all(x in allowed and x for x in evidence):raise ValueError('evidence must refer to actual event observations or exact imported source')
        with c:c.execute('INSERT INTO reviews(target_id,verdict,reviewer,evidence) VALUES(?,?,?,?)',(event_id,verdict,reviewer,json.dumps(evidence)))
    finally:c.close()
