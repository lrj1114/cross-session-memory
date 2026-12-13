"""Frozen candidate tested on new frame pairs; no fitting on these pairs."""
import os,sys,json
os.environ.setdefault('TORCH_HOME','/home/jialianzheng/daaam-runtime/models/lightglue');sys.path.insert(0,'/home/jialianzheng/daaam-ws/src/LightGlue')
import torch,numpy as np,cv2
from lightglue import SuperPoint,LightGlue
import verify_private_landmarks as v
torch.set_num_threads(4);extractor=SuperPoint(max_num_keypoints=2048).eval().cuda();matcher=LightGlue(features='superpoint',mp=True).eval().cuda();prev=json.loads((v.OUT/'landmark-learned-checks.json').read_text());alignment=json.loads((v.OUT/'visual-alignment-refinement.json').read_text());reports={}
def feat(s,i):
 rgb,_=v.image(v.data[s][0],i);return extractor.extract(torch.from_numpy(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()).float().cuda()/255.,resize=640)
with torch.inference_mode():
 for sid in v.SESSIONS[1:]:
  edges=[e for e in prev['cross_date'] if e['sb']==sid];used=set();rows=[];Ta=np.loadtxt(v.OUT/'candidate-data'/v.SESSIONS[0]/'pose/poses-aligned.txt').reshape(-1,4,4);Tb=np.loadtxt(v.OUT/'candidate-data'/sid/'pose/poses-aligned.txt').reshape(-1,4,4)
  for old in edges:
   cell=tuple(np.floor(np.array(old['position_a'])[:2]/10).astype(int))
   if cell in used:continue
   used.add(cell);ia=old['a']+10;ib=old['b']+10
   if ia>=len(Ta) or ib>=len(Tb):continue
   fa=feat(v.SESSIONS[0],ia);fb=feat(sid,ib);m=matcher({'image0':fa,'image1':fb})['matches'][0].cpu().numpy()
   if len(m)<30:continue
   p=fa['keypoints'][0,m[:,0]].cpu().numpy();q=fb['keypoints'][0,m[:,1]].cpu().numpy();e=v.verify(v.SESSIONS[0],ia,sid,ib,(p,q))
   if e is None:continue
   A=np.array(e['world_points_a']);B=np.array(e['world_points_b']);oa=v.data[v.SESSIONS[0]][4][ia];ob=v.data[sid][4][ib];na=Ta[ia];nb=Tb[ib];AA=((A-oa[:3,3])@oa[:3,:3])@na[:3,:3].T+na[:3,3];BB=((B-ob[:3,3])@ob[:3,:3])@nb[:3,:3].T+nb[:3,3];rows.append(dict(a=ia,b=ib,cell=[int(x) for x in cell],before_m=float(np.median(np.linalg.norm(A-B,axis=1))),after_m=float(np.median(np.linalg.norm(AA-BB,axis=1))),inliers=e['inliers']))
  bm=float(np.median([r['before_m'] for r in rows])) if rows else None;am=float(np.median([r['after_m'] for r in rows])) if rows else None;report=dict(pairs=rows,regions=len(rows),before_median_m=bm,after_median_m=am,frozen_candidate_consistency_pass=bool(len(rows)>=4 and am<bm and np.percentile([r['after_m'] for r in rows],90)<=np.percentile([r['before_m'] for r in rows],90)*1.05));reports[sid]=report;print(sid,len(rows),bm,am,report['frozen_candidate_consistency_pass'],flush=True)
 (v.OUT/'fresh-alignment-test.json').write_text(json.dumps(dict(sessions=reports,limits=['New frames not used in fits or candidate selection','Same recordings and nearby times/structures remain correlated','Does not establish independent surveyed accuracy']),indent=2))
