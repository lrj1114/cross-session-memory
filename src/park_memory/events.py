"""Evidence-linked episodes and conservative safety review rules.
Current caption ingestion yields review candidates, not incident diagnoses.
"""
from collections import defaultdict, Counter
from .core import uid, episode_groups

LABELS={'fire_equipment':'消防器材观测','security_camera':'监控设备观测','electrical_facility':'电气设施观测','barrier':'通道隔离设施观测','vehicle':'车辆观测','person':'人员活动线索'}


def build_episodes(observations, policy):
    buckets=defaultdict(list)
    for r in observations:
        if r['safety_relevant'] and r.get('representative_time') is not None:
            buckets[(r['session_id'],r['region_id'],r['category'])].append({'id':r['id'],'time':r['representative_time'],'observation':r})
    out=[]
    for (sid,region,cat),records in buckets.items():
        for group in episode_groups(records,policy['max_gap_s'],policy['max_span_s']):
            ids=sorted(x['id'] for x in group);rows=[x['observation'] for x in group]
            out.append({'id':uid('episode','|'.join(ids)),'session_id':sid,'region_id':region,'region_name':rows[0].get('region_name','未归属区域'),'type':cat+'_observation','label':LABELS[cat],
                'start':group[0]['time'],'end':group[-1]['time'],'status':'candidate','severity':'not_assessed','entity_ids':sorted({r['entity_id'] for r in rows}),
                'observation_ids':ids,'atomic_observations':[{'id':x['id'],'time':x['time']} for x in group],
                'coordinate_frame':'map:'+sid,'position':rows[0]['position'],'description':f'{LABELS[cat]}：同一录制区域内{len(rows)}条对象片段；类别来自自动描述，数量不是实物数量。',
                'evidence_kind':'caption_and_native_track','safety_claim':'none','rule':'observation_episode_v1',
                'limitations':'Short evidence window, not continuous duration or confirmed safety incident'})
    return out


def safety_decision(kind, evidence):
    """Generic rule interface for verified perception/review providers."""
    required={'blocked_exit':{'verified_exit_zone','persistent_obstruction','original_frames_reviewed'},
              'equipment_missing':{'identity_confirmed','registered_view','old_location_visible','negative_evidence'},
              'intrusion':{'verified_restricted_zone','access_policy','entry_evidence'}}
    if kind not in required:raise ValueError('unknown safety rule')
    missing=sorted(k for k in required[kind] if evidence.get(k) is not True)
    return {'status':'supported' if not missing else 'insufficient_evidence','missing':missing}


def recurring_observations(events,sessions):
    """Report sampling support and provenance, not unobserved-time risk rates."""
    grouped=defaultdict(list)
    for event in events:grouped[event['type']].append(event)
    out=[]
    for kind,rows in sorted(grouped.items()):
        seen=sorted({r['session_id'] for r in rows});eligible=sorted(s['id'] for s in sessions)
        out.append({'type':kind,'label':rows[0]['label'],'recordings_with_candidates':len(seen),'recordings_imported':len(eligible),
            'session_ids':seen,'episode_count':len(rows),'confirmed_safety_incidents':sum(r['status']=='confirmed' and r['safety_claim']!='none' for r in rows),
            'support_event_ids':[r['id'] for r in rows],
            'conclusion':f'{len(seen)}/{len(eligible)}期已有输出中含此类观测线索；仅说明重复观测，尚不能推断风险频率、固定地点或日常规律。',
            'coverage':'existing native output; variable detection coverage and noncontinuous sampling; denominator is recordings, not fully observed site visits',
            'status':'descriptive_observation_summary'})
    return out
