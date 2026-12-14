"""Attempt global map alignment from independent local background registrations.
Reject sparse or spatially concentrated evidence rather than overlaying origins.
"""
from itertools import combinations
from collections import defaultdict
import numpy as np
from .core import uid


def audit_registration(session_ids, pairs, observations, policy):
    groups=defaultdict(list)
    for p in pairs:
        if p.get('geometry_verified'):
            groups[tuple(sorted((p['source_session'],p['target_session'])))].append(p)
    out=[]
    for a,b in combinations(sorted(session_ids),2):
        edges=groups.get((a,b),[]);points=[];targets=[];transforms=[]
        for e in edges:
            src,tgt=observations[e['source_id']],observations[e['target_id']]
            T=np.array(next(a for a in e['anchors'] if a.get('accepted'))['T_target_source_local'])
            if src['session_id']!=a:src,tgt=tgt,src;T=np.linalg.inv(T)
            points.append(src['position_m']);targets.append(tgt['position_m']);transforms.append(T)
        row={'id':uid('map-pair',a+':'+b),'source':a,'target':b,'independent_objects':len(edges),
             'pair_ids':[e['id'] for e in edges],'accepted':False,'T_target_source':None,'status':'insufficient_distributed_constraints'}
        span=0.0
        if points:
            P=np.array(points);Q=np.array(targets);span=float(np.linalg.norm(P[:,None]-P[None,:],axis=-1).max())
        row['spatial_span_m']=span
        if len(edges)>=policy['minimum_independent_objects'] and span>=policy['minimum_spatial_span_m']:
            # Each transform fitted on one local background must predict all OTHER objects.
            errors=[]
            for i,T in enumerate(transforms):
                residual=np.linalg.norm(P@T[:3,:3].T+T[:3,3]-Q,axis=1);errors.append(float(np.max(np.delete(residual,i))))
            row['heldout_max_errors_m']=errors
            row['accepted']=max(errors)<=policy['maximum_heldout_error_m']
            row['status']='distributed_registration_candidate' if row['accepted'] else 'inconsistent_local_transforms'
            if row['accepted']:row['T_target_source']=transforms[int(np.argmin(errors))].tolist()
        out.append(row)
    return out
