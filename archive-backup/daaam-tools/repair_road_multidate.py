"""Collect multi-date RGB-D support near named failing road windows.

Existing poses only select a broad search neighbourhood. They never decide
whether a measured correspondence is correct. Reserved +/-17 frames excluded.
"""
import argparse,json,sys,subprocess
from pathlib import Path
import numpy as np
from static_rgbd_matching import StaticRGBDMatcher

def main():
 p=argparse.ArgumentParser();p.add_argument('--single-bidirectional',action='store_true');p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
 m=json.loads((a.root/'input-manifest.json').read_text());data={s:e['dataset'] for s,e in m['sessions'].items()};matcher=StaticRGBDMatcher(data)
 P={s:np.loadtxt(a.root/'joint'/(s+'-poses.txt')).reshape(-1,4,4) for s in data}
 refs=['20260827_151638','20260820_111857','20260824_093516','20260825_093309','20260902_093505']
 for sid,frames in [('20260818_093717',range(1080,1361,40)),('20260819_093909',range(960,1281,40))]:
  for ref in refs:
   folder=a.output/ref;folder.mkdir(exist_ok=True);(folder/'input-manifest.json').write_text(json.dumps({**m,'reference':ref},indent=2));path=folder/(sid+'.json')
   if path.exists() and json.loads(path.read_text()).get('completed'):continue
   edges=[];attempted=0
   for j in frames:
    center=int(np.argmin(np.linalg.norm(P[ref][:,:3,3]-P[sid][j,:3,3],axis=1)))
    for i in range(max(0,center//20*20-100),min(len(P[ref]),center//20*20+101),20):
     e=(matcher.measure_single_bidirectional if a.single_bidirectional else matcher.measure)(ref,i,sid,j);attempted+=1
     if e:edges.append(dict(reference_frame=i,target_frame=j,**e))
   path.write_text(json.dumps(dict(session_id=sid,reference=ref,anchors=edges,completed=True,attempted=attempted,method='Broad current-pose neighbourhood then independent calibrated masked RGB-D match; training grid20, no final holdout17 frames'),indent=2));print(ref,sid,attempted,len(edges),flush=True)
 for ref in refs:
  subprocess.run([sys.executable,str(Path(__file__).with_name('check_anchor_temporal_support.py')),'--root',str(a.output/ref),'--component-support'],check=True)

if __name__=='__main__':main()
