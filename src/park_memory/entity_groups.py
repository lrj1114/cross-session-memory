"""Evidence-backed candidate groups, materialized separately from raw identity.

The count is the maximum distinct, non-overlapping detections in one frame,
not the number of tracks accumulated over time. Cross-session identity is not
inferred. Regeneration never changes the source database.
"""
from collections import defaultdict
from contextlib import closing
import hashlib
import json
import math
import re
import sqlite3

import numpy as np

RADII = {'traffic_cone':3.5, 'fire_extinguisher':1.8}


def _distinct_boxes(a, b):
    intersection = max(0, min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area_a=(a[2]-a[0])*(a[3]-a[1]);area_b=(b[2]-b[0])*(b[3]-b[1])
    return (intersection/max(1e-9,area_a+area_b-intersection)<.15
        and intersection/max(1e-9,min(area_a,area_b))<.35)


def build_groups(observations):
    frames = defaultdict(list)
    for o in observations:
        kind = o.get('inspection_category', o.get('category'))
        p = o.get('group_position', o.get('position'))
        box = (o.get('evidence') or {}).get('bbox')
        subject=re.split(r'\b(?:with|featuring|beside|near)\b',o.get('description',''),maxsplit=1,flags=re.I)[0]
        if o.get('entity_scope')=='equipment_group' or re.search(
                r'\b(?:traffic cones|fire extinguishers|(?:group|row|series|pair) of|(?:cone|extinguisher) (?:base|handle|label|hose|nozzle))\b', subject, re.I):
            continue  # An aggregate or object part is not one individual.
        if kind not in RADII or not p or len(p)!=3 or not all(math.isfinite(v) for v in p) or not box or len(box)!=4:
            continue
        if box[2]<=box[0] or box[3]<=box[1] or not all(math.isfinite(v) for v in box):
            continue
        frames[(o['session_id'], int(o['frame_id']),kind)].append({**o, 'group_position':p, '_box':box})
    groups = []
    for (session, frame, kind), rows in sorted(frames.items()):
        clusters = []
        for row in sorted(rows, key=lambda o:o['entity_id']):
            placed = False
            for cluster in clusters:
                if all(row['entity_id']!=other['entity_id'] and _distinct_boxes(row['_box'],other['_box'])
                       and math.dist(row['group_position'],other['group_position'])<=RADII[kind] for other in cluster):
                    cluster.append(row); placed = True; break
            if not placed:
                clusters.append([row])
        for cluster in clusters:
            if len(cluster)<2:
                continue
            ids = {o['entity_id'] for o in cluster}
            position = np.median([o['group_position'] for o in cluster],axis=0).tolist()
            at = max(o['timestamp'] for o in cluster)
            group = next((g for g in reversed(groups) if g['session_id']==session and g['category']==kind
                and at-g['last_seen']<=2 and ids & set(g['member_entity_ids'])
                and math.dist(position,g['position'])<=RADII[kind]/2), None)
            evidence = dict(frame_id=frame,timestamp=at,member_entity_ids=sorted(ids),
                observation_ids=[o['observation_id'] for o in cluster], boxes=[o['_box'] for o in cluster],
                image_sha256=(cluster[0].get('evidence') or {}).get('sha256'),position=position,
                position_source=cluster[0].get('group_position_source','saved_world_position'))
            if group is None:
                gid='group-'+hashlib.sha256(json.dumps([session,kind,frame,sorted(ids)]).encode()).hexdigest()[:24]
                group=dict(group_id=gid,session_id=session,category=kind,name='路锥组' if kind=='traffic_cone' else '灭火器组',
                    status='candidate',position=position,first_seen=at,last_seen=at,member_entity_ids=[],
                    member_count=0,record_count=0,evidence_frame_count=0,representative_evidence=evidence,
                    count_basis='maximum_same_frame_distinct_boxes',physical_identity_confirmed=False,
                    radius_m=RADII[kind],coordinate_frame=cluster[0].get('coordinate_frame'),
                    evidence_frames=[],
                    analysis_mode='retrospective_final_saved_semantics', future_semantics_may_be_used=True,
                    note='自动候选组；数量为同帧可区分检测目标，待核实。使用整期最终描述事后分组，不代表当时已知。累计轨迹数不当作实物数量，不跨期合并。')
                groups.append(group)
            group['evidence_frames'].append(evidence)
            group['member_entity_ids']=sorted(set(group['member_entity_ids'])|ids)
            group['record_count']=len(group['member_entity_ids'])
            group['last_seen']=at; group['evidence_frame_count']+=1
            if len(cluster)>group['member_count']:
                group['member_count']=len(cluster);group['representative_evidence']=evidence;group['position']=position
    return groups


def project_group(group, cutoff=float('inf')):
    frames=[f for f in group.get('evidence_frames',[]) if f['timestamp']<=cutoff]
    if not frames:return None
    representative=max(frames,key=lambda f:len(f['member_entity_ids']))
    members=sorted({eid for f in frames for eid in f['member_entity_ids']})
    return {**{k:v for k,v in group.items() if k!='evidence_frames'},
        'member_entity_ids':members,'member_count':len(representative['member_entity_ids']),
        'record_count':len(members),'evidence_frame_count':len(frames),
        'representative_evidence':representative,'position':representative['position'],
        'last_seen':frames[-1]['timestamp']}


class GroupIndex:
    def __init__(self, archive):
        self.archive=archive
        self.database=archive.folder/'entity-groups.sqlite3'
        self.signature=None
        self.groups=[]

    def refresh(self):
        a=self.archive
        signature=json.dumps(['coframe_groups_v3',a.run_id,a.observation_frontier,a.semantic_frontier,a.event_frontier,
            getattr(a,'geometry_signature',None)],sort_keys=True)
        if self.signature==signature:
            return self.groups
        if self.database.is_file():
            with closing(sqlite3.connect(self.database)) as db:
                row=db.execute("SELECT value FROM group_meta WHERE key='signature'").fetchone()
                if row and row[0]==signature:
                    self.groups=[json.loads(r[0]) for r in db.execute('SELECT data FROM entity_groups')]
                    self.signature=signature
                    return self.groups
        candidates=[]
        with closing(a._connect()) as db:
            # Include seeded identities only when they have observations in
            # this run's session; other sessions cannot donate members.
            query="""SELECT o.observation_id,o.data FROM online_observations o
                JOIN online_entities e ON e.entity_id=o.entity_id
                WHERE o.session_id=? AND json_extract(e.data,'$.category') IN ('traffic_cone','fire_extinguisher')"""
            for r in db.execute(query,(a.session,)):
                o=json.loads(r['data']);o['observation_id']=r['observation_id'];o=a.described(o)
                if not a.visible(o):continue
                from .evidence_quality import assess_evidence
                if assess_evidence(o.get('evidence',{}),a.folder.parent/'evidence')['status']=='rejected':continue
                refined=a.refined_observation(o).get('refined_map_position')
                p=refined or o.get('position') or (o.get('reported_position') if o.get('localization_status')=='localized' else None)
                if p:
                    o.update(group_position=p,group_position_source='retrospective_rgbd_pose_graph' if refined else 'saved_world_position')
                    candidates.append(o)
        self.groups=build_groups(candidates)
        if not self.groups and not self.database.exists():
            self.signature=signature
            return self.groups
        self.database.parent.mkdir(parents=True,exist_ok=True)
        with closing(sqlite3.connect(self.database)) as db, db:
            db.executescript('CREATE TABLE IF NOT EXISTS group_meta(key TEXT PRIMARY KEY,value TEXT);'
                'CREATE TABLE IF NOT EXISTS entity_groups(group_id TEXT PRIMARY KEY,data TEXT);'
                'CREATE TABLE IF NOT EXISTS group_members(group_id TEXT,entity_id TEXT,PRIMARY KEY(group_id,entity_id));')
            db.execute('DELETE FROM entity_groups');db.execute('DELETE FROM group_members')
            for g in self.groups:
                db.execute('INSERT INTO entity_groups VALUES(?,?)',(g['group_id'],json.dumps(g,ensure_ascii=False)))
                db.executemany('INSERT INTO group_members VALUES(?,?)',[(g['group_id'],eid) for eid in g['member_entity_ids']])
            db.execute('INSERT OR REPLACE INTO group_meta VALUES(?,?)',('signature',signature))
        self.signature=signature
        return self.groups
