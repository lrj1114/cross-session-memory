"""Assemble all-date retrieved constraints while retaining all baseline evidence."""
import argparse,json,subprocess,sys
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--matches',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--component-support',action='store_true');a=p.parse_args()
 m=json.loads((a.baseline/'input-manifest.json').read_text());a.output.mkdir(parents=True,exist_ok=True);a.baseline=a.baseline.resolve()
 for name in ['input-manifest.json','intra']+[s+'.json' for s in m['sessions'] if s!=m['reference']]:
  dest=a.output/name
  if not dest.exists():dest.symlink_to(a.baseline/name,target_is_directory=(a.baseline/name).is_dir())
 (a.output/'bridges').mkdir(exist_ok=True)
 for src in (a.baseline/'bridges').iterdir():
  dest=a.output/'bridges'/src.name
  if src.is_dir() and not dest.exists():dest.symlink_to(src,target_is_directory=True)
 groups={}
 for sid in m['sessions']:
  path=a.matches/(sid+'.json');d=json.loads(path.read_text());assert d['completed']
  for e in d['anchors']:
   ref=e['reference_session'];assert ref!=sid
   groups.setdefault(ref,{}).setdefault(sid,[]).append(e)
 total=0
 for ref,targets in groups.items():
  folder=a.output/'bridges'/('global-'+ref);folder.mkdir(exist_ok=True)
  (folder/'input-manifest.json').write_text(json.dumps({**m,'reference':ref},indent=2))
  for sid,edges in targets.items():
   (folder/(sid+'.json')).write_text(json.dumps(dict(session_id=sid,reference=ref,anchors=edges,completed=True),indent=2));total+=len(edges)
  subprocess.run([sys.executable,str(Path(__file__).with_name('check_anchor_temporal_support.py')),'--root',str(folder)]+(['--component-support'] if a.component_support else []),check=True)
 (a.output/'global-search-summary.json').write_text(json.dumps(dict(raw_anchors=total,directed_session_pairs=sum(map(len,groups.values())),method='All dates searched by visual similarity; at most two retrieved frames per reference date per target; no pose proximity selection',source=str(a.matches.resolve())),indent=2))

if __name__=='__main__':main()
