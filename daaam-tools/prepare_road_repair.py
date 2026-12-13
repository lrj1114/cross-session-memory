"""Assemble locally reconstructed datasets and boundary support at failing graph edges."""
import argparse,json,hashlib
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--components',type=Path,required=True);p.add_argument('--windows',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.baseline=a.baseline.resolve();a.components=a.components.resolve();a.output.mkdir(parents=True,exist_ok=True)
 m=json.loads((a.baseline/'input-manifest.json').read_text());changes=[]
 for path in sorted(a.windows.glob('*/report.json')):
  r=json.loads(path.read_text());sid=r['session_id']
  if not any(w['adopted'] for w in r['windows']):continue
  old=Path(m['sessions'][sid]['dataset']);new=Path(r['dataset'])
  for name in ['camera_info.json','timestamps.json']:assert (old/name).read_bytes()==(new/name).read_bytes()
  for part in ['rgb','depth']:assert (new/part).resolve()==(old/part).resolve()
  assert hashlib.sha256((new/'pose/poses.txt').read_bytes()).hexdigest()==r['pose_sha256']
  m['sessions'][sid].update(dataset=str(new),pose_sha256=r['pose_sha256'],local_repair_report=str(path.resolve()))
  changes.append(r)
 (a.output/'input-manifest.json').write_text(json.dumps(m,indent=2))
 for name in ['intra']+[s+'.json' for s in m['sessions'] if s!=m['reference']]:
  dst=a.output/name
  if not dst.exists():dst.symlink_to(a.baseline/name,target_is_directory=(a.baseline/name).is_dir())
 flagged={(e['a'],e['b']) for e in json.loads((a.baseline/'joint/fit-residuals.json').read_text()) if e['error_m']>.5 or e['rotation_deg']>5}
 augmented=[];(a.output/'bridges').mkdir(exist_ok=True)
 for folder in (a.baseline/'bridges').iterdir():
  if not folder.is_dir():continue
  ref=json.loads((folder/'input-manifest.json').read_text())['reference'];targets={b for x,b in flagged if x==ref and (a.components/'bridges'/folder.name/(b+'-temporal-support.json')).exists()}
  dest=a.output/'bridges'/folder.name
  if not targets:
   if not dest.exists():dest.symlink_to(folder,target_is_directory=True)
   continue
  dest.mkdir(exist_ok=True)
  for src in folder.iterdir():
   if not src.is_file():continue
   chosen=src
   for sid in targets:
    if src.name==sid+'-temporal-support.json':chosen=a.components/'bridges'/folder.name/src.name;augmented.append(dict(reference=ref,target=sid,before=str(src),after=str(chosen)))
   dst=dest/src.name
   if not dst.exists():dst.symlink_to(chosen)
 report=dict(local_dataset_changes=changes,augmented_boundary_support=augmented,trigger='Training-edge residual >0.5m or >5deg; restore only measured multi-frame chain endpoints for those failing date pairs',limits=['No reserved cross-date points enter graph factors','Development measurements used to select the repair strategy; fresh final holdout required'])
 (a.output/'repair-provenance.json').write_text(json.dumps(report,indent=2));print(len(changes),len(augmented))

if __name__=='__main__':main()
