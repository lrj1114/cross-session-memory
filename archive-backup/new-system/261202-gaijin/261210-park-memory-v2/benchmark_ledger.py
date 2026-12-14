"""Measure the no-VLM refresh transaction using reviewed positions in a disposable database."""
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from ledger import HERE, PROJECT, apply_session, connect, migrate


def select_tracks(db):
    by_class = defaultdict(list)
    for row in db.execute('''SELECT class_name,entity_id,mobility,position_m FROM entities
                             WHERE entity_kind='object' AND status='live' AND class_name NOT IN
                             ('unclassified','drain_grate','traffic_cone','barrier','bus','car') '''):
        by_class[row['class_name']].append((row,json.loads(row['position_m'])))
    selected = []
    for rows in by_class.values():
        for entity, center in rows:
            if any(other['entity_id'] != entity['entity_id'] and math.dist(center[:2],p[:2]) < .6 for other,p in rows):
                continue
            evidence = db.execute('''SELECT source_frame_path,bbox_2d FROM entity_observations WHERE entity_id=?
                                    AND observation_kind='seen' AND source_frame_path IS NOT NULL
                                    AND bbox_2d IS NOT NULL ORDER BY session_id DESC LIMIT 1''',
                                  (entity['entity_id'],)).fetchone()
            if evidence:
                selected.append({'track_id':entity['entity_id'],'class_name':entity['class_name'],
                                 'mobility':entity['mobility'],'position_m':center,
                                 'verified_unchanged':True,'evidence_paths':[evidence[0]],
                                 'bbox_2d':json.loads(evidence[1])})
    return selected[:50]


def main():
    with TemporaryDirectory(prefix='park-ledger-speed-') as location:
        path = Path(location) / 'memory.sqlite3'
        migrate(path)
        with connect(path) as db:
            tracks = select_tracks(db)
        elapsed = []
        for day in range(1,21):
            payload = {'session_id':f'202610{day:02d}_101010','captured_at':f'2026-10-{day:02d}T10:10:10+00:00',
                       'complete_patrol':False,'tracks':tracks,'localization':{
                           'accepted':True,'map_version':'map_v1','method':'validated_replay','median_residual_m':0,
                           'T_master_from_session':[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
                           'audit_path':(HERE/'audit/intake.json').relative_to(PROJECT).as_posix()}}
            before = perf_counter()
            result = apply_session(payload,path)
            elapsed.append((perf_counter()-before)*1000)
            if result.get('refreshed') != len(tracks):
                raise RuntimeError(f'Test batch left unchanged fast path: {result}')
        print(json.dumps({'simulation':True,'transactions':len(elapsed),'observations_per_transaction':len(tracks),
                          'p50_ms':median(elapsed),'p95_ms':sorted(elapsed)[18],'max_ms':max(elapsed)},indent=2))


if __name__ == '__main__':
    main()
