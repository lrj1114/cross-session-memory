from pathlib import Path
import argparse,json
from .pipeline import build
from .query import history,review_event


def main():
    parser=argparse.ArgumentParser(prog='park-memory');sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('build');p.add_argument('--source-root',type=Path);p.add_argument('--input',type=Path,help='Canonical JSON adapter input');p.add_argument('--output',type=Path,required=True);p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--activate',action='store_true',help='After a successful build, point source-root/park-memory-current.json at this registry')
    p=sub.add_parser('publish');p.add_argument('--output',type=Path,required=True);p.add_argument('--guide',type=Path)
    p=sub.add_parser('evolve',help='Build audited source, identity and multi-attribute event snapshot');p.add_argument('--runtime',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--db',type=Path,required=True,help='Base observation registry before evolution derivation');p.add_argument('--guide',type=Path);p.add_argument('--evidence',type=Path);p.add_argument('--activate',action='store_true');p.add_argument('--resume-audits',action='store_true')
    p=sub.add_parser('online-prepare',help='Prepare chronological DAAAM evidence replay without modifying historical snapshots');p.add_argument('--runtime',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('online-serve',help='Serve video-driven incremental replay and a separate live ingest API');p.add_argument('--output',type=Path,required=True);p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8768)
    p=sub.add_parser('online-ingest',help='Incrementally commit canonical frame packets from NDJSON or stdin');p.add_argument('--db',type=Path,required=True);p.add_argument('--input',type=Path);p.add_argument('--coordinate-frame',default='world')
    p=sub.add_parser('history');p.add_argument('--db',type=Path,required=True);p.add_argument('entity_id');p.add_argument('--as-of',type=float)
    p=sub.add_parser('layers-import');p.add_argument('--db',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--shared-mesh',type=Path)
    p=sub.add_parser('layers-history');p.add_argument('--db',type=Path,required=True);p.add_argument('entity_id');p.add_argument('--as-of',type=float)
    p=sub.add_parser('working-window');p.add_argument('--db',type=Path,required=True);p.add_argument('--session',required=True);p.add_argument('--at',type=float,required=True);p.add_argument('--seconds',type=float,default=30);p.add_argument('--limit',type=int,default=64)
    p=sub.add_parser('review-event');p.add_argument('--db',type=Path,required=True);p.add_argument('event_id');p.add_argument('--reviewer',required=True);p.add_argument('--verdict',choices=['confirmed','rejected','uncertain'],required=True);p.add_argument('--evidence',nargs='+',required=True)
    args=parser.parse_args()
    if args.command=='build':
        if not args.source_root and not args.input:parser.error('build requires --source-root or --input')
        if args.activate and not args.source_root:parser.error('--activate requires --source-root')
        build(args.source_root,args.output,json.loads(args.policy.read_text()),args.input)
        if args.activate:
            from .registry import activate_database
            activate_database(args.source_root,args.output/'memory.sqlite3')
    elif args.command=='online-prepare':
        from .online_replay import prepare
        print(json.dumps(prepare(args.runtime,args.output),ensure_ascii=False,indent=2))
    elif args.command=='online-serve':
        from .online_server import serve
        serve(args.output,args.host,args.port)
    elif args.command=='online-ingest':
        import sys
        from .online import OnlineMemory
        source=args.input.open() if args.input else sys.stdin
        try:
            with OnlineMemory(args.db,coordinate_frame=args.coordinate_frame) as memory:
                for line in source:
                    if line.strip():print(json.dumps(memory.ingest(json.loads(line)),ensure_ascii=False),flush=True)
        finally:
            if args.input:source.close()
    elif args.command=='evolve':
        from .evolution import build_evolution
        build_evolution(args.runtime,args.output,args.db,args.guide,args.evidence,args.activate,args.resume_audits)
    elif args.command=='publish':
        from .publish import publish
        publish(args.output,args.guide)
    elif args.command=='layers-import':
        from .layer_import import import_layers
        print(json.dumps(import_layers(args.db,args.output,args.shared_mesh),ensure_ascii=False,indent=2))
    elif args.command in {'layers-history','working-window'}:
        from .layers import MemoryLayers
        memory=MemoryLayers(args.db)
        try:
            result=memory.entity_history(args.entity_id,args.as_of) if args.command=='layers-history' else memory.working_window(args.session,args.at,args.seconds,args.limit)
            print(json.dumps(result,ensure_ascii=False,indent=2))
        finally:memory.close()
    elif args.command=='history':print(json.dumps(history(args.db,args.entity_id,args.as_of),ensure_ascii=False,indent=2))
    else:review_event(args.db,args.event_id,args.reviewer,args.evidence,args.verdict);print('Append-only review saved; regenerate display to include review history.')

if __name__=='__main__':main()
