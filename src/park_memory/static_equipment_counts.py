"""Frame-backed quantities for a persistent equipment storage group."""
from copy import deepcopy
import hashlib
from pathlib import Path

from PIL import Image

from .static_entity_merge import timestamp


def count_attributes(definition, observations, output, publish_thumbnail):
    members = set(definition['observation_ids'])
    history = []
    for fact in definition.get('count_observations', []):
        oid = fact['observation_id']
        if oid not in members:
            raise ValueError('Quantity evidence must belong to the equipment group')
        row = observations[oid]
        at = timestamp(fact['observed_at'])
        if at is None or not timestamp(row['first']) <= at <= timestamp(row['last']):
            raise ValueError('Quantity evidence is outside its source observation time')
        status = fact['status']
        if status not in ('exact', 'lower_bound', 'unknown'):
            raise ValueError('Unsupported equipment quantity status')
        value = fact.get('value')
        if status == 'unknown':
            value = None
        elif not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError('An observed quantity must be a nonnegative integer')
        source = Path(fact['source_rgb'])
        if hashlib.sha256(source.read_bytes()).hexdigest() != fact['source_rgb_sha256']:
            raise ValueError('Quantity source image hash does not match')
        with Image.open(source) as image:
            width, height = image.size
        points = fact.get('marked_centers', [])
        if status != 'unknown' and (len(points) != value or len(set(map(tuple, points))) != value):
            raise ValueError('Each counted visible object needs a distinct image mark')
        if any(not (0 <= x < width and 0 <= y < height) for x, y in points):
            raise ValueError('Quantity marks must lie in the real source image')
        if status == 'exact' and not fact.get('complete_group_visible'):
            raise ValueError('A partial view cannot establish an exact group total')
        item = {**deepcopy(fact), 'session_id': row['session_id'], 'observed_at': at,
                'value': value, 'min_value': value, 'max_value': value if status == 'exact' else None,
                'unit': '只', 'source_observation_id': oid,
                'basis': 'distinct_visible_objects_in_one_source_frame'}
        for field in ('image_path', 'annotated_image_path'):
            if fact.get(field):
                item['thumbnail' if field == 'image_path' else 'count_proof'] = publish_thumbnail(
                    fact[field], output, observation_id=oid, frame=fact['source_frame'],
                    kind='equipment_group_count_evidence',
                    caption='灭火器组数量依据' + ('（可见个体编号标注）' if field == 'annotated_image_path' else '（真实源帧）'))
        history.append(item)
    history.sort(key=lambda item: item['observed_at'])
    by_session = {}
    for fact in history:
        previous = by_session.get(fact['session_id'])
        if previous is None or (fact['value'] if fact['value'] is not None else -1) > (previous['value'] if previous['value'] is not None else -1):
            by_session[fact['session_id']] = fact
    latest_row = max((observations[i] for i in members), key=lambda row: timestamp(row['last']))
    latest = by_session.get(latest_row['session_id'])
    return dict(member_count=latest['value'] if latest else None,
                member_count_status=latest['status'] if latest else 'unknown',
                member_count_min=latest['min_value'] if latest else None,
                member_count_max=latest['max_value'] if latest else None,
                member_count_observed_at=latest['observed_at'] if latest else None,
                count_unit='只', count_history=history, count_by_session=by_session,
                count_basis='one_frame_visible_count; never sum detections or different frames',
                count_comparison_note='可见下限随视角和遮挡变化，不据此自动认定器材增加、减少或丢失。',
                individual_identities_confirmed=False)
