"""Within-session duplicate proposals: reviewable, never automatic identity truth."""
from collections import defaultdict
import re
import numpy as np
from .core import uid


def duplicate_proposals(observations, max_distance=.25):
    buckets=defaultdict(list);out=[]
    for r in observations:
        if r['category']=='person' or not r['depth_evidence']:continue
        buckets[(r['session_id'],r['category'])].append(r)
    for rows in buckets.values():
        for i,a in enumerate(rows):
            for b in rows[i+1:]:
                if a['entity_id']==b['entity_id']:continue
                distance=float(np.linalg.norm(np.array(a['position'])-b['position']))
                if distance>max_distance:continue
                # Simultaneous tracks may be different adjacent objects.
                if set(x['frame'] for x in a['samples'])&set(x['frame'] for x in b['samples']):continue
                ta=set(re.findall(r'\w+',a['description'].lower()));tb=set(re.findall(r'\w+',b['description'].lower()));similarity=len(ta&tb)/max(1,len(ta|tb))
                if similarity<.8:continue
                out.append({'id':uid('duplicate',a['id']+b['id']),'source_id':a['id'],'target_id':b['id'],'status':'within_session_duplicate_candidate',
                            'session_id':a['session_id'],'distance_m':distance,'lexical_similarity':similarity,'auto_merged':False,
                            'reason':'close centers and matching description, nonoverlapping observations; needs independent visual-instance evidence'})
    return out
