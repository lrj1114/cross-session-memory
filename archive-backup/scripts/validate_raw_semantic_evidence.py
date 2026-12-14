#!/usr/bin/env python3
"""Audit immutable evidence in a completed native DAM run, without model work.

Only the JSON audit is written. The run database is opened with SQLite mode=ro.
This checks provenance and binding, not object recognition or pose accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def same_time(left, right):
    return finite(left) and finite(right) and abs(left-right) <= 1e-6


def audit(run):
    import cv2

    run = Path(run).resolve()
    status = json.loads((run/'status.json').read_text())
    if status.get('status') != 'completed' or status.get('running'):
        raise ValueError('Run must be completed before a final evidence audit')
    receipt = json.loads((run/'launch-receipt.json').read_text())
    config = receipt['config']
    source = Path(config['query_dataset']).resolve()
    times = json.loads((source/'timestamps.json').read_text())
    expected_session = config['query_session']+'-'+receipt['run_id']
    width, height = receipt['input_resolution']
    failures = []
    checks = Counter()
    unique_sources, jpeg_hashes = {}, {}
    evidence_root = (run.parent/'evidence').resolve()

    def check(name, passed, context=None):
        checks[name] += 1
        if not passed:
            failures.append(dict(check=name, context=context))

    def canonical(entity, aliases):
        visited = set()
        while entity in aliases:
            if entity in visited:
                raise ValueError('Cycle in entity aliases: '+str(entity))
            visited.add(entity)
            entity = aliases[entity]
        return entity

    check('full_input_count', status.get('processed_frames') == len(times), status.get('processed_frames'))
    check('raw_frames_not_skipped', status.get('dropped_frames') == 0, status.get('dropped_frames'))
    check('native_backend', config.get('semantic_model') == 'daaam_native_dam')
    frame_counts = {}
    for name in ('frames.ndjson', 'timeline.ndjson'):
        ids = []
        with (run/name).open() as stream:
            for line in stream:
                row = json.loads(line)
                frame = row.get('frame_id')
                ids.append(frame)
                valid_frame = isinstance(frame, int) and 0 <= frame < len(times)
                check(name+'_source_timestamp', valid_frame and same_time(row.get('timestamp'), times[frame]), frame)
                if name == 'timeline.ndjson':
                    latest = row.get('latest_frame', {})
                    check('timeline_exact_image_frame', latest.get('frame_id') == frame, frame)
                    check('timeline_exact_image_time', same_time(latest.get('observed_at'), row.get('timestamp')), frame)
        check(name+'_all_source_ids_in_order', ids == list(range(len(times))), dict(count=len(ids), first=ids[:1], last=ids[-1:]))
        frame_counts[name] = len(ids)

    revisions = []
    with closing(sqlite3.connect((run/'live.sqlite3').as_uri()+'?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute('BEGIN')
        aliases = dict(db.execute('SELECT alias_id,entity_id FROM online_aliases'))
        for alias in aliases:
            canonical(alias, aliases)
        for row in db.execute('SELECT revision_id,entity_id,observed_at,available_at,data FROM online_semantic_revisions'):
            revision = json.loads(row['data'])
            evidence = revision.get('evidence', {})
            rid = row['revision_id']
            revisions.append(revision)
            check('revision_native_session', revision.get('session_id') == expected_session, rid)
            check('revision_row_identity', revision.get('revision_id') == rid and revision.get('entity_id') == row['entity_id'], rid)
            check('revision_row_timestamps', same_time(revision.get('observed_at'), row['observed_at']) and same_time(revision.get('available_at'), row['available_at']), rid)
            check('availability_follows_capture', finite(row['available_at']) and row['available_at'] >= row['observed_at'], rid)
            check('native_semantic_backend', evidence.get('semantic_backend') == 'daaam_native_dam' and evidence.get('semantic_method') == 'daaam_native_dam', rid)
            check('description_nonempty', isinstance(revision.get('description'), str) and bool(revision['description'].strip()), rid)
            completed = evidence.get('completed_wall_at')
            check('completion_wall_metadata', finite(completed) and completed > 0 and same_time(completed, evidence.get('description_generated_at')) and completed <= status['updated_at']+5, rid)
            source_id = evidence.get('source_observation_id')
            source_row = db.execute('SELECT * FROM online_observations WHERE observation_id=?', (source_id,)).fetchone()
            check('exact_source_observation_exists', source_row is not None, rid)
            if source_row is None:
                continue
            observation = json.loads(source_row['data'])
            original_evidence = observation.get('evidence', {})
            check('source_native_session', source_row['session_id'] == expected_session and observation.get('session_id') == expected_session, rid)
            check('source_track_exact', observation.get('track_id') == revision.get('track_id'), rid)
            # Original observations are immutable. Later semantic identity links
            # may legitimately move the revision to a canonical entity.
            check('source_entity_alias_compatible', canonical(source_row['entity_id'], aliases) == canonical(revision['entity_id'], aliases), rid)
            frame = evidence.get('frame_id')
            valid_frame = isinstance(frame, int) and 0 <= frame < len(times)
            check('source_frame_exact', valid_frame and str(frame) == source_row['frame_id'] == str(observation.get('frame_id')) and frame == evidence.get('source_frame_id') == original_evidence.get('frame_id'), rid)
            if not valid_frame:
                continue
            expected_time = times[frame]
            stamps = [revision.get('observed_at'), evidence.get('observed_at'), evidence.get('source_observed_at'), evidence.get('sensor_timestamp'), source_row['timestamp'], observation.get('timestamp'), original_evidence.get('observed_at')]
            check('source_capture_timestamp_exact', all(same_time(stamp, expected_time) for stamp in stamps), rid)
            box = evidence.get('bbox')
            check('source_bbox_exact', isinstance(box, list) and len(box) == 4 and box == original_evidence.get('bbox') and evidence.get('bbox_format') == original_evidence.get('bbox_format') == 'xyxy', rid)
            check('source_bbox_bounds', isinstance(box, list) and len(box) == 4 and all(finite(v) for v in box) and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height, rid)
            check('source_image_dimensions', [evidence.get('image_width'), evidence.get('image_height')] == [width, height] == [original_evidence.get('image_width'), original_evidence.get('image_height')], rid)
            check('source_digest_exact', evidence.get('sha256') == original_evidence.get('sha256') and evidence.get('rgb_path') == original_evidence.get('rgb_path'), rid)
            jpeg = Path(evidence.get('rgb_path', '')).resolve()
            check('source_jpeg_in_evidence_directory', jpeg.parent == evidence_root and jpeg.name == str(evidence.get('sha256'))+'.jpg', rid)
            if jpeg not in jpeg_hashes:
                jpeg_hashes[jpeg] = hashlib.sha256(jpeg.read_bytes()).hexdigest() if jpeg.is_file() else None
            check('source_jpeg_content_hash', jpeg_hashes[jpeg] == evidence.get('sha256'), rid)
            if frame not in unique_sources:
                png = source/'rgb'/f'{frame:06d}.png'
                bgr = cv2.imread(str(png), cv2.IMREAD_COLOR)
                valid_shape = bgr is not None and bgr.shape[:2] == (height, width)
                check('original_png_dimensions', valid_shape, frame)
                if valid_shape:
                    ok, encoded = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    unique_sources[frame] = hashlib.sha256(encoded.tobytes()).hexdigest() if ok else None
                else:
                    unique_sources[frame] = None
            check('original_png_jpeg82_matches_evidence', unique_sources[frame] == evidence.get('sha256'), rid)
            selected_at = evidence.get('selected_at_frame_id')
            check('selection_uses_received_frame', isinstance(selected_at, int) and frame <= selected_at < len(times), rid)
        db.rollback()
    semantic_status = status.get('semantics', {})
    check('revision_count_matches_applied', len(revisions) == semantic_status.get('applied'), dict(revisions=len(revisions), applied=semantic_status.get('applied')))
    check('semantic_pending_drained', semantic_status.get('pending') == 0, semantic_status)
    return dict(status='passed' if not failures else 'failed', generated_at=datetime.now(timezone.utc).isoformat(),
        run_id=receipt['run_id'], session_id=expected_session, database_access='read_only', source_dataset=str(source),
        input_resolution=[width, height], input_frames=len(times), frame_log_counts=frame_counts,
        semantic_revisions=len(revisions), unique_semantic_source_frames=len(unique_sources),
        unique_semantic_source_jpegs=len(jpeg_hashes), checked_assertions=sum(checks.values()),
        assertions_by_kind=dict(sorted(checks.items())), failed_assertions=len(failures), failures=failures,
        final_semantic_status=semantic_status,
        interpretation='Checks exact evidence binding, immutable source images, timestamps and complete source traversal. Does not validate recognition, physical identity, event correctness or localization accuracy.',
        timestamp_note='Top-level available_at is the semantic logical availability time. Evidence available_at is inherited from the original observation. completed_wall_at is the separate wall-clock description completion time.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = audit(args.run)
    output = args.output or args.run/'semantic-evidence-audit.json'
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(output)
    print(json.dumps({key: result[key] for key in ('status', 'input_frames', 'semantic_revisions', 'unique_semantic_source_frames', 'checked_assertions', 'failed_assertions')}))
    return 0 if result['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
