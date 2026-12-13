"""Cross-date SE2 fit with distributed image/depth landmarks and spatial holdout."""
import json,numpy as np
from scipy.optimize import least_squares
from audit_private_geometry_inputs import ROOT,OUT,SESSIONS
from refine_private_session_alignment import rot

def run():
 checks=json.loads((OUT/'landmark-learned-checks.json').read_text());surface=json.loads((OUT/'alignment-refinement.json').read_text());old=json.loads((ROOT/'session-registration.json').read_text());oldposes={s:np.loadtxt(ROOT/'datasets'/s/'pose/poses.txt').reshape(-1,4,4) for s in SESSIONS};newposes={s:np.loadtxt(OUT/'candidate-data'/s/'pose/poses.txt').reshape(-1,4,4) for s in SESSIONS};reports=[]
 for sid in SESSIONS[1:]:
  edges=[e for e in checks['cross_date'] if e['sb']==sid];groups=sorted({tuple(np.floor(np.array(e['position_a'])[:2]/10).astype(int)) for e in edges});hold={g for i,g in enumerate(groups) if i%3==1};pairs=[]
  for e in edges:
   a=e['a'];b=e['b'];A=np.array(e['world_points_a']);B=np.array(e['world_points_b']);oa=oldposes[e['sa']][a];ob=oldposes[sid][b];na=newposes[e['sa']][a];nb=newposes[sid][b];AA=((A-oa[:3,3])@oa[:3,:3])@na[:3,:3].T+na[:3,3];BB=((B-ob[:3,3])@ob[:3,:3])@nb[:3,:3].T+nb[:3,3];cell=tuple(np.floor(np.array(e['position_a'])[:2]/10).astype(int));pairs.append(dict(edge=e,A=AA,B=BB,oldA=A,oldB=B,partition='holdout' if cell in hold else 'train',cell=cell))
  train=[p for p in pairs if p['partition']=='train'];held=[p for p in pairs if p['partition']=='holdout'];A=np.concatenate([p['A'] for p in train]);B=np.concatenate([p['B'] for p in train]);fit=least_squares(lambda z:(B@rot(z[0]).T+np.r_[z[1:],0]-A).ravel(),np.zeros(3),bounds=([-np.deg2rad(3),-1.,-1.],[np.deg2rad(3),1.,1.]),loss='soft_l1',f_scale=.08,max_nfev=100);T0=np.array(next(s['T_reference_session'] for s in old['sessions'] if s['session']==sid));Tsurf=np.array(next(s['T_candidate'] for s in surface['sessions'] if s['session']==sid));delta_surface=Tsurf@np.linalg.inv(T0);delta_visual=np.eye(4);delta_visual[:3,:3]=rot(fit.x[0]);delta_visual[:2,3]=fit.x[1:]
  def eval(pairs,D=None,original=False):
   rows=[]
   for p in pairs:
    AA=p['oldA'] if original else p['A'];BB=p['oldB'] if original else p['B'];BB=BB if D is None else BB@D[:3,:3].T+D[:3,3];r=np.linalg.norm(AA-BB,axis=1);rows.append(dict(a=p['edge']['a'],b=p['edge']['b'],cell=list(p['cell']),n=len(r),median_m=float(np.median(r)),p90_m=float(np.percentile(r,90))))
   return dict(pairs=len(rows),regions=len({tuple(r['cell']) for r in rows}),median_pair_m=float(np.median([r['median_m'] for r in rows])),p90_pair_m=float(np.percentile([r['median_m'] for r in rows],90)),per_pair=rows)
  metrics={name:eval(held,D,original) for name,D,original in [('original',None,True),('calibration_only',None,False),('planar_lidar',delta_surface,False),('visual_landmarks',delta_visual,False)]};best=min(['calibration_only','planar_lidar','visual_landmarks'],key=lambda k:metrics[k]['median_pair_m']);reference=metrics['original'];m=metrics[best];accept=m['regions']>=4 and m['median_pair_m']<reference['median_pair_m']*.95 and m['p90_pair_m']<=reference['p90_pair_m']*1.05;delta={'calibration_only':np.eye(4),'planar_lidar':delta_surface,'visual_landmarks':delta_visual}[best]
  # These alternatives are selected on the validation set: call it validation,
  # not a final unbiased test score. Final rollout needs a fresh test partition.
  reports.append(dict(session=sid,training_pairs=len(train),spatial_validation=metrics,candidate_selection_partition='spatial_validation (not final test)',selected=best,provisional_gate=bool(accept),T_selected=(delta@T0).tolist(),old_T=T0.tolist(),delta_selected=delta.tolist(),visual_fit_parameters=fit.x.tolist(),applied_to_production=False))
  print(sid,'selected',best,'validation',reference['median_pair_m'],'->',m['median_pair_m'],'gate',accept,flush=True)
 (OUT/'visual-alignment-refinement.json').write_text(json.dumps(dict(sessions=reports,limits=['Landmarks geometrically verified, not independently surveyed','Candidate selection uses validation results; fresh independent test remains necessary','No artificial endpoint identity, no scale, no forced height flattening in registration']),indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()))
if __name__=='__main__':run()
