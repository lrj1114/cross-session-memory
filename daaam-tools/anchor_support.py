"""Temporal support as measured-motion consistency, including sequence boundaries."""
import numpy as np
from scipy.spatial.transform import Rotation

def supported_indices(edges,reference_poses,target_poses,reference_times,target_times,components=False):
    neighbors=[set() for _ in edges]
    for n,e in enumerate(edges):
        i,j=e['reference_frame'],e['target_frame']
        for v in range(n+1,len(edges)):
            other=edges[v];k,l=other['reference_frame'],other['target_frame']
            if j==l or abs(target_times[j]-target_times[l])>12 or abs(reference_times[i]-reference_times[k])>12:continue
            pred=np.linalg.inv(target_poses[l])@target_poses[j]@np.array(e['T_b_a'])@np.linalg.inv(reference_poses[i])@reference_poses[k]
            actual=np.array(other['T_b_a'])
            if np.linalg.norm(pred[:3,3]-actual[:3,3])<.3 and Rotation.from_matrix(pred[:3,:3].T@actual[:3,:3]).magnitude()<np.deg2rad(3):
                neighbors[n].add(v);neighbors[v].add(n)
    if not components:
        keep=[n for n in range(len(edges)) if len({edges[v]['target_frame'] for v in neighbors[n]})>=2]
    else:
        keep=[];seen=set()
        for n in range(len(edges)):
            if n in seen:continue
            group=set();todo=[n]
            while todo:
                v=todo.pop()
                if v in group:continue
                group.add(v);todo.extend(neighbors[v]-group)
            seen.update(group)
            if len({edges[v]['target_frame'] for v in group})>=3 and len({edges[v]['reference_frame'] for v in group})>=3:
                keep.extend(group)
    return sorted(keep),neighbors
