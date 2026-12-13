"""Human-readable summaries of saved evidence; never infer actions from sightings."""
from .inspection_focus import inspection_fields


def observation_segments(observations, max_gap_s=1.):
    groups = []
    for o in sorted(observations, key=lambda r:float(r['timestamp'])):
        if not groups or float(o['timestamp'])-float(groups[-1][-1]['timestamp'])>max_gap_s:
            groups.append([])
        groups[-1].append(o)
    result=[]
    for rows in groups:
        first,last=rows[0],rows[-1]
        semantic_frame=last.get('description_source_frame_id')
        representative=next((r for r in rows if str(r.get('frame_id'))==str(semantic_frame)),rows[len(rows)//2])
        result.append(dict(first=first['timestamp'],last=last['timestamp'],duration_s=last['timestamp']-first['timestamp'],
            frame_count=len(rows),first_frame_id=first.get('frame_id'),last_frame_id=last.get('frame_id'),
            first_source_time_s=first.get('source_time_s'),last_source_time_s=last.get('source_time_s'),
            representative_observation_id=representative['observation_id']))
    return result


def event_presentation(event, observations):
    changes=str(event.get('id','')).startswith('transition-') or event.get('memory_kind')=='change_candidate'
    names=list(dict.fromkeys(inspection_fields(o)['inspection_name'] for o in observations))
    subject='、'.join(names[:3]) or '目标'
    if not changes:
        return dict(display_kind='ordinary_observation',display_title='看到'+subject,
            display_summary='本段画面记录到'+subject+'。这是一次看见目标的记录，尚未判断它在做什么或是否发生变化。',
            display_status='识别结果待核对',
            evidence_explanation='下方为该轨迹的代表画面。单张代表图不能证明移动、进入、离开或前后状态变化。')
    typ=event.get('type')
    titles={'native_motion':'位置变化线索','position_difference':'位置差异待核对',
            'description_difference':'描述差异待核对','appearance_difference':'外观差异待核对'}
    reason=event.get('reason') or event.get('description') or '存在前后记录差异，仍需核实来源、身份和测量误差。'
    return dict(display_kind='change_candidate',display_title=titles.get(typ,event.get('label') or '变化线索'),
        display_summary=reason,display_status='变化待核实',
        evidence_explanation='变化线索需要前后证据。轨迹位移也可能来自误跟踪或定位误差，尚未确认实体实际移动。')
