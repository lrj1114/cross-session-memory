"""Recover omitted native trajectory timestamps, never interpolate observations.

Native graph node identity and exact sensor timestamps are required. A graph's
first/last interval alone is not treated as a list of observed frames.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import numpy as np


def recover_samples(attributes, timestamps, dataset):
    times = np.asarray(timestamps, dtype=float)
    native = attributes.get('trajectory_timestamps', [])
    method = 'exact_native_trajectory_timestamp_and_existing_rgb'
    if not native:
        # Native geometry explicitly records these observed endpoints. Do not
        # fill frames between them or claim continuous visibility.
        first = attributes.get('first_observed_ns', [])
        last = attributes.get('last_observed_ns', [])
        if not isinstance(first, list) or not isinstance(last, list) or not first or len(first) != len(last):
            return [], 'native_graph_has_no_observation_timestamps'
        if any(a > b or a <= 0 for a, b in zip(first, last)):
            return [], 'invalid_native_observation_intervals'
        native = first + last
        method = 'exact_native_observed_endpoints_only_and_existing_rgb'
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        return [], 'invalid_sensor_timestamp_sequence'
    recorded = np.unique(np.asarray(native, dtype=float) / 1e9)
    if not np.isfinite(recorded).all():
        return [], 'invalid_native_timestamp'
    out = []
    for stamp in recorded:
        lo, hi = np.searchsorted(times, [stamp - 1e-6, stamp + 1e-6], side='left')
        indices = [i for i in range(lo, min(hi + 1, len(times))) if abs(times[i] - stamp) <= 1e-6]
        if len(indices) != 1:
            return [], 'native_timestamp_missing_or_ambiguous_in_sensor_sequence'
        i = indices[0]
        if not (Path(dataset) / 'rgb' / f'{i:06d}.png').is_file():
            return [], 'matched_rgb_missing'
        out.append({'frame': int(i), 'time': float(times[i])})
    return out, method


def _repair_session(job):
    session, rows = job
    dataset = Path(session['dataset'])
    timestamps_path = dataset / 'timestamps.json'
    timestamps = json.loads(timestamps_path.read_text())
    timestamp_hash = hashlib.sha256(timestamps_path.read_bytes()).hexdigest()
    result = []
    bygraph = defaultdict(list)
    for row in rows:
        bygraph[row['source_graph']].append(row)
    for path, group in bygraph.items():
        raw = Path(path).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        graph = json.loads(raw)
        del raw
        needed = {str(r['native_object_id']) for r in group}
        nodes = {str(n['id']): n.get('attributes', {}) for n in graph['nodes'] if str(n['id']) in needed}
        del graph
        for original in group:
            row = deepcopy(original)
            attributes = nodes.get(str(row['native_object_id']), {})
            samples, reason = recover_samples(attributes, timestamps, dataset)
            audit = dict(observation_id=row['id'], source_id=row['source_id'], session_id=row['session_id'],
                         status='recovered' if samples else 'unresolved', reason=reason, recovered_samples=len(samples),
                         graph_path=path, graph_sha256=digest, node_id=row['native_object_id'],
                         field=('nodes[id].attributes.first_observed_ns,last_observed_ns' if 'endpoints' in reason else 'nodes[id].attributes.trajectory_timestamps'),
                         timestamp_path=str(timestamps_path), timestamp_sha256=timestamp_hash,
                         original_evidence_status=row.get('evidence_status'), tolerance_s=1e-6,
                         scope='native geometry observation association; endpoints do not imply continuous visibility; identity and image content not independently verified')
            row['provenance_repair'] = audit
            if samples:
                rep = samples[len(samples) // 2]
                row.update(samples=samples, first=samples[0]['time'], last=samples[-1]['time'],
                           representative_frame=rep['frame'], representative_time=rep['time'],
                           rgb_path=str(dataset / 'rgb' / f"{rep['frame']:06d}.png"),
                           crop_path=None, evidence_status='recovered_native_endpoints' if 'endpoints' in reason else 'recovered_native_trajectory')
                audit['representative_rgb_sha256'] = hashlib.sha256(Path(row['rgb_path']).read_bytes()).hexdigest()
                points, stamps = attributes.get('trajectory_positions', []), attributes.get('trajectory_timestamps', [])
                if len(points) == len(stamps) and len(points) >= 2 and np.asarray(points).shape == (len(points), 3) and np.isfinite(points).all():
                    row['native_trajectory'] = [dict(time=float(t) / 1e9, position=p) for p, t in zip(points, stamps)]
            result.append((row, audit))
    return result


def repair_observations(observations, sessions, runtime=None, workers=2):
    bysession = defaultdict(list)
    for row in observations:
        if not row.get('samples'):
            bysession[row['session_id']].append(row)
    jobs = [(s, bysession[s['id']]) for s in sessions if bysession[s['id']]]
    repaired, records = {}, []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(_repair_session, jobs):
            for row, audit in result:
                repaired[row['id']] = row
                records.append(audit)
            print('Source audit:', len(records), '/', sum(map(len, bysession.values())), flush=True)
    rows = [repaired.get(r['id'], dict(r)) for r in observations]
    records.sort(key=lambda r: r['observation_id'])
    counts = Counter(r['status'] for r in records)
    report = dict(schema_version=1, total=len(rows), initially_missing=sum(map(len, bysession.values())),
                  recovered=counts['recovered'], unresolved=sum(not r.get('samples') for r in rows),
                  methods=dict(Counter(r['reason'] for r in records)),
                  method='exact source node trajectory or observed endpoints → sensor timestamp match → existing RGB; no interval interpolation',
                  records=records)
    return rows, report
