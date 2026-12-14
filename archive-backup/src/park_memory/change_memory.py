"""Evidence-gated multi-attribute state transitions, separate from sightings.

Only explicit reviewed attributes and calibrated positions support physical
changes. Caption differences and native trajectories remain review candidates.
"""
from collections import defaultdict
from copy import deepcopy
import numpy as np
from .core import uid


LABELS = dict(position_changed='位置变化', position_consistent='位置一致',
              position_difference='位置差异待核验', reobserved='再次观测',
              appearance_changed='外观变化', description_difference='描述差异待核验',
              function_changed='功能变化', count_changed='数量变化',
              disappearance='原位置缺席', appearance='出现',
              not_observed='未观测到，状态未知', native_motion='原生轨迹位移线索',
              temporal_overlap='观测重叠，顺序未知')


def state_from_observation(row, location=None):
    location = location or {}
    return dict(id=uid('state', row['id']), observation_id=row['id'], entity_id=row['entity_id'],
                session_id=row['session_id'], start=row['first'], end=row['last'],
                presence='observed' if row.get('samples') else 'unknown',
                identity_confirmed=row.get('identity_confirmed') is True,
                entity_scope=row.get('entity_scope', 'individual'),
                position=location.get('shared_position'), coordinate_frame=location.get('coordinate_frame'),
                position_accuracy_accepted=location.get('accuracy_accepted') is True,
                uncertainty_m=location.get('uncertainty_m'),
                position_quality=location.get('quality', 'unlocated'),
                description=row.get('description', ''), appearance=None, function=None, count=None,
                reviewed_attributes={}, evidence_ids=[row['id']],
                validity_scope='observed samples only; no persistence inferred between visits')


def _event(a, b, kind, status, reason, before=None, after=None, evidence=None):
    start, end = a['end'], b['start']
    return dict(id=uid('transition', a['id'] + '|' + b['id'] + '|' + kind),
                type=kind, label=LABELS[kind], status=status, reason=reason,
                entity_id=a['entity_id'], entity_ids=sorted({a['entity_id'], b['entity_id']}),
                source_observation_id=a['observation_id'], target_observation_id=b['observation_id'],
                observation_ids=list(dict.fromkeys(a['evidence_ids'] + b['evidence_ids'])),
                session_id=b['session_id'], start=start, end=end,
                before=before, after=after, evidence=evidence or {},
                exact_change_time_known=False, safety_claim='none', severity='not_assessed',
                evidence_kind='state_comparison', retention_tier='cold',
                description=reason, rule='multi_attribute_evidence_v1',
                limitations='interval bounded by evidence; supported is not independent field validation')


def compare_states(a, b, identity_confirmed=False):
    if a['entity_scope'] != b['entity_scope']:
        raise ValueError('group and individual cannot share a state history')
    if a['entity_id'] != b['entity_id']:
        raise ValueError('a state transition requires an explicit shared entity identity')
    if a['end'] is None or b['start'] is None:
        return []
    if a['end'] > b['start']:
        event = _event(a, b, 'temporal_overlap', 'unresolved', '前后观测窗口重叠，不能确定变化顺序')
        event.update(start=min(a['start'], b['start']), end=max(a['end'], b['end']))
        return [event]
    events = []
    pa, pb = a.get('position'), b.get('position')
    if pa is not None and pb is not None and a.get('coordinate_frame') and a['coordinate_frame'] == b.get('coordinate_frame'):
        distance = float(np.linalg.norm(np.asarray(pa) - pb))
        errors = [a.get('uncertainty_m'), b.get('uncertainty_m')]
        calibrated = (a.get('position_accuracy_accepted') and b.get('position_accuracy_accepted') and
                      all(isinstance(v, (int, float)) and np.isfinite(v) and v >= 0 for v in errors))
        uncertainty = sum(errors) if calibrated else None
        proof = dict(distance_m=distance, uncertainty_m=uncertainty,
                     coordinate_frame=a['coordinate_frame'], accuracy_accepted=bool(calibrated),
                     identity_confirmed=identity_confirmed)
        if identity_confirmed and calibrated and distance - uncertainty >= .6:
            events.append(_event(a, b, 'position_changed', 'supported', '身份复核、共同坐标及误差下界支持位置变化', pa, pb, proof))
        elif identity_confirmed and calibrated and distance + uncertainty <= .15:
            events.append(_event(a, b, 'position_consistent', 'supported', '两个观测时刻的位置在误差上界内一致', pa, pb, proof))
        elif distance >= .6:
            events.append(_event(a, b, 'position_difference', 'candidate', '近似位置存在差异；身份或坐标精度未验收，不能确认物体移动', pa, pb, proof))
    for attribute, kind in [('appearance', 'appearance_changed'), ('function', 'function_changed'), ('count', 'count_changed')]:
        before, after = a.get(attribute), b.get(attribute)
        if before is None or after is None or before == after:
            continue
        reviews = [s.get('reviewed_attributes', {}).get(attribute) for s in (a, b)]
        verified = all(r and r.get('verified') is True and r.get('evidence') and r.get('reviewer') for r in reviews)
        if identity_confirmed and verified:
            events.append(_event(a, b, kind, 'supported', '同一实体的前后属性均有显式复核证据', before, after, {'reviews': reviews}))
    if a.get('description') and b.get('description') and a['description'] != b['description'] and not any(e['type'] == 'appearance_changed' for e in events):
        events.append(_event(a, b, 'description_difference', 'candidate', '模型描述不同；视角、光照或描述改写也会造成差异，未确认外观变化', a['description'], b['description']))
    if not events:
        events.append(_event(a, b, 'reobserved', 'observed', '再次拍到已关联记录；外观、功能及未观测间隔仍未知'))
    return events


def absence_event(previous, check, identity_confirmed=False):
    """Explicit revisits only; no synthetic missing-detection events per session."""
    if check.get('entity_id') != previous['entity_id']:
        raise ValueError('negative evidence references a different entity')
    if check.get('start') is None or check.get('end') is None or check['start'] < previous['end'] or check['end'] < check['start']:
        raise ValueError('negative evidence must follow the previous observation')
    required = ['registered_view', 'old_location_visible', 'detector_opportunity', 'negative_evidence', 'reviewed']
    missing = [k for k in required if check.get(k) is not True]
    if not identity_confirmed:
        missing.append('identity_confirmed')
    if not check.get('evidence_ids'):
        missing.append('evidence_ids')
    if not check.get('reviewer'):
        missing.append('reviewer')
    other = dict(previous, id=check['id'], observation_id=check.get('observation_id'),
                 session_id=check['session_id'], start=check['start'], end=check['end'],
                 evidence_ids=check.get('evidence_ids', []))
    event = _event(previous, other, 'not_observed' if missing else 'disappearance',
                   'unresolved' if missing else 'supported',
                   '缺少可见性/覆盖/负证据，只能记为未知' if missing else '复访覆盖原位置并有已复核负证据；只支持该次原位置缺席',
                   'observed', 'unknown' if missing else 'absent_at_old_location', dict(missing=missing, check=check))
    event['end'] = check['end']
    return event


def appearance_event(negative, current, identity_confirmed=False):
    required = ['registered_view', 'old_location_visible', 'detector_opportunity', 'negative_evidence', 'reviewed']
    if not identity_confirmed or not all(negative.get(k) is True for k in required) or not negative.get('evidence_ids') or not negative.get('reviewer'):
        return None
    if negative.get('entity_id') != current['entity_id'] or negative['end'] > current['start']:
        raise ValueError('appearance requires earlier absence evidence for this entity')
    before = dict(current, id=negative['id'], observation_id=negative.get('observation_id'),
                  end=negative['end'], evidence_ids=negative['evidence_ids'])
    return _event(before, current, 'appearance', 'supported', '有可比的先前负证据及后续正观测；首次入档本身不构成出现', 'absent_at_location', 'observed', {'negative': negative})


def build_state_memory(observations, locations, reviewed_states=None, negative_checks=()):
    states, grouped, events = [], defaultdict(list), []
    for row in observations:
        state = state_from_observation(row, locations.get(row['id']))
        if reviewed_states and row['id'] in reviewed_states:
            for key, review in reviewed_states[row['id']].items():
                state[key] = review['value']
                state['reviewed_attributes'][key] = review
        states.append(state)
        grouped[state['entity_id']].append(state)
        trajectory = row.get('native_trajectory', [])
        if len(trajectory) >= 3:
            displacement = float(np.linalg.norm(np.asarray(trajectory[-1]['position']) - trajectory[0]['position']))
            if displacement >= .6 and trajectory[-1]['time'] > trajectory[0]['time']:
                a, b = dict(state), dict(state)
                a.update(id=state['id'] + ':start', end=state['start'])
                b.update(id=state['id'] + ':end', start=state['end'])
                events.append(_event(a, b, 'native_motion', 'candidate', '原生单期轨迹存在位移；尚需排除误跟踪与位姿误差，未确认真实移动',
                                     trajectory[0]['position'], trajectory[-1]['position'],
                                     dict(distance_m=displacement, samples=len(trajectory), coordinate_frame=row['coordinate_frame'], source=row.get('provenance_repair'))))
    for entity, history in grouped.items():
        history.sort(key=lambda s: (s['start'] is None, s['start'] or 0, s['id']))
        timed = [s for s in history if s['start'] is not None]
        for a, b in zip(timed, timed[1:]):
            events.extend(compare_states(a, b, a['identity_confirmed'] and b['identity_confirmed']))
        for check in negative_checks:
            if check['entity_id'] != entity:
                continue
            prior = [s for s in timed if s['end'] <= check['start']]
            if prior:
                events.append(absence_event(prior[-1], check, prior[-1]['identity_confirmed']))
            after = [s for s in timed if s['start'] >= check['end']]
            if after:
                event = appearance_event(check, after[0], after[0]['identity_confirmed'])
                if event:
                    events.append(event)
    return states, sorted(events, key=lambda e: (e['start'], e['id']))


def validation_examples():
    """Fixtures are exported separately and never inserted into the real DB."""
    a = dict(id='demo:before', observation_id='demo:before', entity_id='demo:extinguisher', session_id='demo',
             start=10., end=12., entity_scope='individual', evidence_ids=['demo:before'],
             position=[0, 0, 0], coordinate_frame='demo:calibrated', position_accuracy_accepted=True,
             uncertainty_m=.03, description='red extinguisher', appearance='red', function='working', count=1,
             reviewed_attributes={k: {'verified': True, 'reviewer': 'fixture', 'evidence': ['demo:before']} for k in ['appearance', 'function', 'count']})
    b = deepcopy(a)
    b.update(id='demo:after', observation_id='demo:after', start=30., end=32., evidence_ids=['demo:after'],
             position=[2, 0, 0], appearance='blue', function='fault', count=2)
    events = compare_states(a, b, True)
    negative = dict(id='demo:negative', entity_id=a['entity_id'], session_id='demo', start=20., end=22.,
                    evidence_ids=['demo:negative'], registered_view=True, old_location_visible=True,
                    detector_opportunity=True, negative_evidence=True, reviewed=True, reviewer='fixture')
    events.append(absence_event(a, negative, True))
    events.append(appearance_event(negative, b, True))
    unknown = dict(negative, id='demo:occluded', old_location_visible=False)
    events.append(absence_event(a, unknown, True))
    for e in events:
        e['demo'] = True
        e['reason'] = '合成规则验证样例，不是园区实测。' + e['reason']
    return events
