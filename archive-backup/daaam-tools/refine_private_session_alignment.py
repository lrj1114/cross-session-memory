"""Bounded SE2 point-to-plane refinement using planar vertical structures.
Spatial holdout regions are excluded from fitting. No scale or forced loop.
"""
import json,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
from audit_private_geometry_inputs import ROOT,OUT,SESSIONS

def structure(sid):
 P=np.load(ROOT/'lidar-reference'/sid/'ground-reference.npz')['cloud'];P=P[(P[:,2]>.4)&(P[:,2]<3.2)];_,idx=np.unique(np.floor(P/.18).astype(int),axis=0,return_index=True);P=P[idx];tree=cKDTree(P);_,ix=tree.query(P,k=16,workers=4);neighbors=P[ix];center=neighbors.mean(1);delta=neighbors-center[:,None];cov=np.einsum('nki,nkj->nij',delta,delta)/16;v,V=np.linalg.eigh(cov);norm=V[:,:,0];valid=(v[:,0]/np.maximum(v[:,1],1e-8)<.15)&(v[:,1]/np.maximum(v[:,2],1e-8)>.15)&(v[:,1]>.002)&(abs(norm[:,2])<.4);return P[valid],norm[valid]

def rot(a):return np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
def summary(P,N,target,tn,tree):
 dist,ix=tree.query(P,workers=4);consistent=abs(np.einsum('ij,ij->i',N,tn[ix]))>.8;good=(dist<.6)&consistent;cells=np.floor(P[:,:2]/8).astype(int);rows=[]
 for c in np.unique(cells,axis=0):
  m=np.all(cells==c,axis=1)
  if m.sum()<20:continue
  rows.append(dict(cell=c.tolist(),n=int(m.sum()),median_nn_m=float(np.median(dist[m])),within_20cm=float(np.mean(dist[m]<.2))))
 return dict(n=len(P),median_nn_m=float(np.median(dist)),p90_nn_m=float(np.percentile(dist,90)),within_20cm=float(np.mean(dist<.2)),normal_consistent_fraction=float(np.mean(consistent)),regions=rows)

def run():
 start=time.monotonic();base,normal=structure(SESSIONS[0]);tree=cKDTree(base);old=json.loads((ROOT/'session-registration.json').read_text());reports=[]
 for sid in SESSIONS[1:]:
  P,N=structure(sid);T0=np.array(next(s['T_reference_session'] for s in old['sessions'] if s['session']==sid));P=P@T0[:3,:3].T+T0[:3,3];N=N@T0[:3,:3].T;cell=np.floor(P[:,:2]/8).astype(int);held=(cell[:,0]*31+cell[:,1]*17)%5==0;train=~held;sub=np.flatnonzero(train)[::max(1,int(train.sum()/20000))];A=P[sub];AN=N[sub];params=np.zeros(3)
  for gate in [.5,.3,.2]:
   for it in range(15):
    moved=A@rot(params[0]).T+np.r_[params[1:],0];dn=AN@rot(params[0]).T;dist,ids=tree.query(moved,workers=4);good=(dist<gate)&(abs(np.einsum('ij,ij->i',dn,normal[ids]))>.85)
    if good.sum()<100:break
    src=A[good];dst=base[ids[good]];norm=normal[ids[good]]
    fit=least_squares(lambda z:np.einsum('ij,ij->i',src@rot(z[0]).T+np.r_[z[1:],0]-dst,norm),params,bounds=([-np.deg2rad(3),-.75,-.75],[np.deg2rad(3),.75,.75]),loss='soft_l1',f_scale=.04,max_nfev=30)
    change=np.linalg.norm(fit.x-params);params=fit.x
    if change<1e-5:break
  Tdelta=np.eye(4);Tdelta[:3,:3]=rot(params[0]);Tdelta[:2,3]=params[1:];new=Tdelta@T0;before=summary(P[held],N[held],base,normal,tree);after=summary((P@rot(params[0]).T+np.r_[params[1:],0])[held],(N@rot(params[0]).T)[held],base,normal,tree);oldregions={tuple(r['cell']):r for r in before['regions']};regions=[dict(cell=r['cell'],before_median_m=oldregions[tuple(r['cell'])]['median_nn_m'],after_median_m=r['median_nn_m']) for r in after['regions'] if tuple(r['cell']) in oldregions];improved=sum(r['after_median_m']<r['before_median_m'] for r in regions);gate=after['median_nn_m']<before['median_nn_m']*.98 and after['p90_nn_m']<=before['p90_nn_m']*1.02 and improved>=len(regions)*.6
  report=dict(session=sid,structure_points=len(P),heldout_points=int(held.sum()),heldout_region_count=len(regions),improved_regions=improved,before=before,after=after,delta_yaw_deg=float(np.degrees(params[0])),delta_xy_m=params[1:].tolist(),T_candidate=new.tolist(),T_previous=T0.tolist(),surface_consistency_gate=bool(gate),distributed_visual_landmarks_verified=False,applied=False,method='planar vertical features, robust point-to-plane bounded SE2 ICP; held-out 8m cells');reports.append(report);(OUT/'alignment-refinement.json').write_text(json.dumps(dict(reference=SESSIONS[0],sessions=reports,elapsed_s=time.monotonic()-start,limits=['Planar structures reduce but do not eliminate changed objects','Spatial holdout nearest surfaces is not survey truth','Distributed cross-date image landmarks still required before adoption']),indent=2));print(sid,'held',before['median_nn_m'],'->',after['median_nn_m'],'gate',gate,flush=True)
if __name__=='__main__':run()
