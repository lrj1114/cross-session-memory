"""Measure replay memory work in isolated database copies; never advance a server."""
import argparse
import cProfile
import json
from pathlib import Path
import tempfile
import time

from park_memory.online import OnlineMemory
from park_memory.online_server import backup_database, read_packets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=Path('artifacts/online'))
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.folder/'manifest.json').read_text())
    start = manifest['start_timestamp']
    packets = [packet for packet in read_packets(args.folder/manifest.get('replay_file', 'replay.ndjson'))
               if packet['timestamp']-start <= args.seconds]
    result = {'seconds': args.seconds, 'frames': len(packets),
              'observations': sum(len(p.get('observations', [])) for p in packets),
              'empty_frames': sum(not p.get('observations') for p in packets),
              'profiling': 'cProfile enabled equally for both missions', 'missions': {}}
    with tempfile.TemporaryDirectory(prefix='park-memory-mission-benchmark-') as temp:
        for mission in ('all', 'safety'):
            branch = Path(temp)/(mission+'.sqlite3')
            backup_database(args.folder/'baseline.sqlite3', branch)
            with OnlineMemory(branch, coordinate_frame=manifest.get('coordinate_frame', 'world')) as memory:
                profiler, rows = cProfile.Profile(), []
                profiler.enable()
                for packet in packets:
                    began = time.perf_counter()
                    delta = memory.ingest(packet, mission=mission)
                    ingested = time.perf_counter()
                    memory.snapshot(entity_ids=[a['entity_id'] for a in delta['associations']], map_limit=0)
                    finished = time.perf_counter()
                    rows.append({'offset_s': packet['timestamp']-start,
                                 'ingest_ms': (ingested-began)*1000,
                                 'snapshot_ms': (finished-ingested)*1000,
                                 'association_ms': delta['association_ms'], 'mission': delta['mission']})
                profiler.disable()
                result['missions'][mission] = {'frames': rows,
                    'totals': {key: sum(row[key] for row in rows) for key in
                               ('ingest_ms', 'snapshot_ms', 'association_ms')},
                    'processed': sum(row['mission']['processed'] for row in rows),
                    'deferred': sum(row['mission']['deferred'] for row in rows)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({name: {k:v for k,v in data.items() if k != 'frames'}
                      for name, data in result['missions'].items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
