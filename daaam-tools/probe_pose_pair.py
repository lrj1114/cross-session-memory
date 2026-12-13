from pathlib import Path
import ast,json,sys,argparse
import numpy as np,cv2
from scipy.spatial.transform import Rotation
P=Path('/home/jialianzheng/daaam-tools/repair_droid_local_poses.py');data=Path('/home/jialianzheng/daaam-runtime/all-sessions-20261106/20260819_093909/droid-dataset');K=np.array(json.loads((data/'camera_info.json').read_text())['intrinsics']);ts=np.array(json.loads((data/'timestamps.json').read_text()));cache={};learned={};sift=cv2.SIFT_create(nfeatures=4000,contrastThreshold=.01);matcher=cv2.BFMatcher();out=Path('/home/jialianzheng/daaam-runtime/pose-repair-20261111/pair-probe');out.mkdir(exist_ok=True);a=argparse.Namespace(output=out,gate_validation=True)
module=ast.parse(P.read_text())
for fn in module.body:
 if isinstance(fn,ast.FunctionDef) and fn.name in ['frame','verify']:exec(compile(ast.Module(body=[fn],type_ignores=[]),str(P),'exec'))
cv2.setNumThreads(2)
def tracer(fr,event,arg):
 if event=='return' and fr.f_code.co_name=='verify' and arg is None:
  d=fr.f_locals;info={'line':fr.f_lineno,'i':d.get('i'),'j':d.get('j'),'mode':d.get('mode')}
  for k in ['A','good','ids','inliers','validation','test','hold']:
   if k in d:info[k]=int(d[k].sum()) if getattr(d[k],'dtype',None)==bool else len(d[k]) if d[k] is not None else None
  for k in ['heldpix','heldmetric','heldfraction','val_gate','shift','angle']: 
   if k in d:info[k]=d[k]
  print(json.dumps(info),flush=True)
 return tracer
sys.settrace(tracer)
for i,j in [(1594,1595),(1595,1596),(1592,1595),(1595,1598)]:
 for mode in ['sift','lk','lightglue']:
  r=verify(i,j,mode)
  if r:print('result',json.dumps(r),flush=True)
