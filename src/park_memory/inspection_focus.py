"""Presentation policy for the facilities a patrol operator needs to inspect.

This policy selects existing observations; it does not run another detector,
rewrite captions, establish identity, or delete the source archive.  In
particular a caption mentioning a car window does not make that window a car.
"""
from __future__ import annotations

import math
import re

from .entity_labels import presentation_fields


INSPECTION_POLICY_NAME = 'patrol_facilities_v1'

_RETAINED = {
    'fire_extinguisher', 'fire_hydrant', 'fire_hose', 'fire_cabinet', 'fire_equipment',
    'emergency_exit', 'alarm', 'traffic_cone', 'bollard', 'manhole_cover', 'drain',
    'pothole', 'smoke', 'flame', 'spill', 'curb_ramp', 'ramp', 'staircase',
    'barrier', 'railing', 'fence', 'door', 'electrical_box', 'cable', 'socket',
    'traffic_light', 'motorcycle', 'bicycle', 'vehicle', 'car', 'truck', 'person',
    'pedestrian', 'bench', 'chair', 'bin', 'trashcan', 'trash_can', 'sign',
    'traffic_sign', 'parking_meter',
}
_BACKGROUND = {
    'planter', 'flower', 'hedge', 'grass', 'sky', 'cloud', 'tree', 'plant',
    'crosswalk', 'line_marking', 'arrow', 'window', 'wall', 'floor', 'road',
    'mat', 'building', 'pillar', 'pole', 'curb',
}
_PARTS = {
    'license_plate', 'tire', 'wheel', 'windshield', 'rearview_mirror', 'headlight',
    'taillight', 'door_handle', 'latch', 'clothing', 'shoe', 'hair', 'cushion',
}
_VEHICLE_PART = re.compile(
    r'\b(?:(?:car|vehicle|truck|bus|suv|van)\s+(?:side\s+|front\s+|rear\s+)?)'
    r'(?:window|door|roof|hood|bonnet|bumper|grille|mirror|wheel|tire|tyre|light|windshield|windscreen)\b'
    r'|\b(?:brake light|rear light|tail light|car body panel)\b', re.I)
_EXTRA_SUBJECTS = (
    ('vehicle', '车辆', re.compile(r'\b(?:SUV|sedan|hatchback|minivan|pickup truck)\b', re.I)),
    ('electrical_box', '电气箱', re.compile(r'\b(?:junction box|switchgear|switchboard)\b', re.I)),
    ('parking_meter', '停车计费器', re.compile(r'\bparking meter\b', re.I)),
)
_UNSAFE_CHANGE_STATUSES = {'rejected', 'dismissed', 'unresolved', 'quarantined', 'unlocalized'}
_PHYSICAL_ATTRIBUTES = {
    'blocked', 'obstructed', 'damaged', 'broken', 'open', 'closed', 'locked',
    'unlocked', 'missing', 'leaking', 'leak', 'overflowing', 'full', 'on', 'off',
    'fire', 'smoke', 'hazard', 'condition', 'state', 'status', 'count',
    'object_count', 'obstruction', 'damage', 'door_state', 'access_state',
}


def _subject(description):
    # Object names in later context ("beside a tree", "showing a man") do
    # not determine which entity the mask depicts.
    return re.split(
        r'\b(?:with|featuring|adorned|depicting|showing|containing|covered|displaying|that|'
        r'beside|behind|near|next to|in front of|surrounded by)\b|[.;。；]',
        description.strip(), maxsplit=1, flags=re.I)[0][:180]


def _person_mask_quality(entity, kind):
    """Conservative mask sanity check, anchored to the caption's source image.

    A nearly full-image segmented region described as a person is not a useful
    person localization. Both independent area checks must pass the threshold;
    a normal source region is retained even if a later tracking box expands.
    """
    if kind not in {'person', 'pedestrian'}:
        return None
    current = entity.get('evidence') or {}
    source = entity.get('semantic_source_evidence') or current.get('semantic_source_evidence') or current
    try:
        width, height = float(source['image_width']), float(source['image_height'])
        mask_area = float(source['mask_area'])
        x1, y1, x2, y2 = map(float, source['bbox'])
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (width, height, mask_area, x1, y1, x2, y2)) or width <= 0 or height <= 0:
        return None
    image_area = width*height
    bbox_area = max(0., min(width, x2)-max(0., x1))*max(0., min(height, y2)-max(0., y1))
    return dict(source='caption_source_mask', mask_image_fraction=mask_area/image_area,
                bbox_image_fraction=bbox_area/image_area,
                rejected=mask_area/image_area >= .95 and bbox_area/image_area >= .95)


def inspection_fields(entity):
    """Return a stable, non-destructive visibility decision for one observation.

    Call this after attaching the caption belonging to this observation's track.
    A final caption may describe an archived earlier frame retrospectively; an
    empty, still unnamed mask never qualifies solely through a generic category.
    """
    fields = presentation_fields(entity)
    kind, name = fields['display_category'], fields['display_name']
    description = str(entity.get('description') or '')
    subject = _subject(description)
    quality = _person_mask_quality(entity, kind)
    awaiting = (entity.get('attributes') or {}).get('semantic_status') == 'awaiting_dam_description'
    if awaiting and not description.strip():
        visible, reason = False, 'unnamed_or_unclassified'
    elif quality and quality['rejected']:
        visible, reason = False, 'invalid_person_mask'
    elif _VEHICLE_PART.search(subject):
        visible, reason = False, 'object_part'
    else:
        # Extend subject recognition for common useful objects that the older
        # display dictionary left as an English description excerpt.
        if kind == 'unclassified' or kind == 'box':
            for extra_kind, extra_name, pattern in _EXTRA_SUBJECTS:
                if pattern.search(subject):
                    kind, name = extra_kind, extra_name
                    break
        if kind in _RETAINED:
            visible, reason = True, 'retained_patrol_object'
        elif kind in _BACKGROUND:
            visible, reason = False, 'background'
        elif kind in _PARTS:
            visible, reason = False, 'object_part'
        elif kind == 'unclassified' or not description.strip():
            visible, reason = False, 'unnamed_or_unclassified'
        else:
            visible, reason = False, 'outside_patrol_scope'
    result = dict(inspection_visible=visible, inspection_category=kind,
                inspection_name=name, inspection_reason=reason,
                inspection_policy=INSPECTION_POLICY_NAME)
    if quality:
        result['inspection_quality'] = quality
    return result


def inspection_policy_metadata():
    """Human-readable policy metadata; callers may add per-request counts."""
    return dict(name=INSPECTION_POLICY_NAME,
                description='保留已命名的巡检设施、路锥、长椅、行人与整车；隐藏背景、物体部件和未命名候选。',
                excluded_reasons={
                    'background': '植物、天空、道路、地面、线条、建筑等背景',
                    'object_part': '车窗、车轮、灯罩、衣物等物体部件',
                    'unnamed_or_unclassified': '待补充名称或尚不能归类的描述',
                    'outside_patrol_scope': '本轮巡检范围以外的对象',
                    'invalid_person_mask': '行人描述来自覆盖近乎整幅图像的异常掩码',
                    'invalid_visual_evidence': '目标证据过暗、过小、过细或裁剪无效，未作为有效实体展示',
                })


def is_recordworthy_change(event, entity=None):
    """Whether a saved event justifies a red physical/state-change highlight.

    Caption changes, identity bookkeeping and ordinary 3-D position measurement
    differences are not evidence that the physical object changed.  No new
    event or confidence claim is produced by this display rule.
    """
    kind = str(event.get('type') or '')
    if event.get('status') in _UNSAFE_CHANGE_STATUSES:
        return False
    before, after = event.get('before'), event.get('after')
    if before is None or after is None or before == after:
        return False
    if entity is not None:
        if not inspection_fields(entity)['inspection_visible']:
            return False
        if entity.get('identity_status') in {'quarantined', 'aliased'}:
            return False
    if kind.startswith('attribute_difference:'):
        return kind.split(':', 1)[1] in _PHYSICAL_ATTRIBUTES
    if kind in {'state_changed', 'count_changed', 'damage_changed', 'obstruction_changed'}:
        return True
    if kind in {'position_difference', 'moved', 'movement', 'appearance_difference', 'appearance_changed'}:
        # The existing ledger emits >.25 m localization/geometry differences
        # as candidates. Such measurement jitter must not redden the whole map.
        verified = (event.get('status') in {'confirmed', 'supported', 'verified'}
                    or event.get('physical_change_verified') is True
                    or event.get('movement_verified') is True)
        if not verified:
            return False
        if entity is not None and inspection_fields(entity)['inspection_category'] in {
                'person', 'pedestrian', 'vehicle', 'car', 'truck', 'motorcycle', 'bicycle'}:
            return kind not in {'position_difference', 'moved', 'movement'}
        return True
    return False
