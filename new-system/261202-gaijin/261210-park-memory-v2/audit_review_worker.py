"""Verify that the Qwen worker can record a blinded review without changing published memory."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ledger import DB, connect, migrate, queue
from review_worker import review_pending


def main():
    with connect(DB) as source:
        event = source.execute('''SELECT e.* FROM events e JOIN entities a ON e.entity_id=a.entity_id
                                 WHERE e.change_type='appeared' AND a.class_name='bus' ''').fetchone()
        all_refs = json.loads(event['evidence_paths'])
        current = [ref for ref in all_refs if ref.startswith('daaam-runtime/')]
        history = [ref for ref in all_refs if ref.startswith('new-system/')]
        assert len(current) == len(history) == 2
    with TemporaryDirectory(prefix='park-v2-queue-') as temporary:
        path = Path(temporary) / 'queue.sqlite3'
        migrate(path)
        with connect(path) as db:
            review_id = queue(db, event['session_id'], 'appeared', {
                'track_id': 'review-worker-smoke', 'evidence_paths': current, 'comparison_evidence_paths': history,
                'position_m': json.loads(event['position_m']), 'class_name': 'bus',
            })
        audit = review_pending(path, 'http://127.0.0.1:8799/v1/chat/completions', 'qwen2.5-vl-7b', 1)
        with connect(path) as db:
            row = db.execute('SELECT state,decision_json FROM review_queue WHERE review_id=?',(review_id,)).fetchone()
        print(json.dumps({'worker':audit, 'state_after':row['state'],
                          'decision':json.loads(row['decision_json']) if row['decision_json'] else None},
                         indent=2, ensure_ascii=False))
        assert row['state'] == 'pending' and row['decision_json'] is not None


if __name__ == '__main__':
    main()
