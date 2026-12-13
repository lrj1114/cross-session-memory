"""Publish a clean, thumbnail-backed campus inventory and facility identities.

Rejected detections leave the active inventory (including its raw-record view).
The immutable source registry and a separate exclusion ledger retain provenance.
Facility scope is explicit: door leaves and frames of the user-identified entrance
are evidence of one entrance, rather than independent world objects.
"""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from PIL import Image

from .static_entity_merge import annotate_merges, load_features, save_index
from .static_equipment_counts import count_attributes


VERSION = 'static-campus-curated-v2'


def load(path):
    return json.loads(Path(path).read_text())


def image_file(path):
    if not path:
        return False
    path = Path(path)
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, ValueError):
        return False


def public_thumbnail(path, output, *, observation_id=None, frame=None,
                     kind='quality_target_crop', caption=None):
    path, output = Path(path), Path(output)
    if not image_file(path):
        raise ValueError('Readable object thumbnail is required: '+str(path))
    name = hashlib.sha256(path.read_bytes()).hexdigest()[:24]+'.jpg'
    destination = output/'unified-appearance-crops'/name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with Image.open(path) as image:
            temporary = destination.with_name(destination.name+'.tmp')
            image.convert('RGB').save(temporary, format='JPEG', quality=94)
            temporary.replace(destination)
    return dict(file='/online/static-campus-crops/'+name, kind=kind,
                source_observation_id=observation_id, source_frame=frame,
                caption=caption or '质量筛选通过的完整目标局部图',
                source_path=str(path.resolve()), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def build_catalog(source, decisions, facility, *, features=None, output_directory):
    """Build active data from explicit quality decisions, then associate identities."""
    if decisions.get('final_ready') is not True:
        raise ValueError('Final per-image visual review is required; model proposals cannot be published')
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    source_obs = {r['id']: r for r in source['observations']}
    records = decisions.get('records', [])
    quality = {r['observation_id']: r for r in records}
    if len(quality) != len(records) or set(quality) != set(source_obs):
        raise ValueError('Quality decisions must cover each source observation exactly once')
    facility = facility or {}
    door_facilities = facility.get('facilities', [facility] if facility.get('observation_ids') else [])
    equipment_groups = facility.get('equipment_groups', [])
    facilities = [{**f, 'entity_scope': 'facility'} for f in door_facilities if f.get('observation_ids')]
    facilities += [{**f, 'entity_scope': 'equipment_group'} for f in equipment_groups if f.get('observation_ids')]
    facility_map = {f['id']: f for f in facilities}
    facility_by_obs = {oid: f for f in facilities for oid in f['observation_ids']}
    if len(facility_by_obs) != sum(len(f['observation_ids']) for f in facilities):
        raise ValueError('An observation cannot belong to two facilities or storage groups')
    facility_ids = set(facility_by_obs)
    if not facility_ids.issubset(source_obs):
        raise ValueError('Unknown facility observation IDs')
    facility_thumbs = {f['id']: public_thumbnail(f['thumbnail_path'], output,
        observation_id=f.get('thumbnail_source_observation_id'),
        frame=f.get('thumbnail_source_frame'),
        kind='reviewed_equipment_group_context' if f['entity_scope'] == 'equipment_group' else 'reviewed_context_crop',
        caption=f.get('thumbnail_caption') or (f['name_zh']+'；组内数量另按同帧证据记录'
            if f['entity_scope'] == 'equipment_group' else f['name_zh']+'；门扇、门框作为同一设施的组成部分')) for f in facilities}
    equipment_attributes = {f['id']: count_attributes(f, source_obs, output, public_thumbnail)
        for f in facilities if f['entity_scope'] == 'equipment_group'}
    data = {k: deepcopy(v) for k, v in source.items() if k not in ('merge', 'observations', 'entities', 'candidate_links')}
    active, excluded, thumbnails = [], [], {}
    source_entities = {e['id']: e for e in source['entities']}
    for oid, original in source_obs.items():
        decision = quality[oid]
        member = oid in facility_ids
        accepted = bool(decision.get('accepted'))
        proposed_category = decision.get('derived_category') or original['category']
        # A pane or car-door proposal is not evidence for another building
        # entrance. Architectural facilities need a reviewed whole-scene scope.
        if proposed_category == '门与出入口' and not member:
            decision = {**decision, 'reason_codes': ['unverified_door_fragment']}
            accepted = False
        if accepted and not image_file(decision.get('thumbnail_path')):
            decision = {**decision, 'reason_codes': ['missing_or_unreadable_thumbnail']}
            accepted = False
        if not accepted and not member:
            excluded.append(dict(observation_id=oid, entity_id=original['entity_id'],
                source_id=original.get('source_id'), session_id=original['session_id'],
                reason_codes=decision.get('reason_codes') or ['unrecognizable_target']))
            continue
        row = deepcopy(original)
        row['source_entity_id'] = original['entity_id']
        row['original_category'] = original['category']
        row['original_name_zh'] = original['name_zh']
        row['quality_validated'] = accepted
        if accepted and decision.get('inventory_admission'):
            row['inventory_admission'] = deepcopy(decision['inventory_admission'])
            row['related_native_entity_ids'] = deepcopy(decision.get('related_native_entity_ids', []))
        if accepted:
            for key in ('visual_subtype', 'visual_colors', 'visual_inscriptions'):
                if decision.get(key):
                    row[key] = deepcopy(decision[key])
            if decision.get('scene') and decision.get('visual_instance_key'):
                row['visual_scene'] = decision['scene']
                for key in ('visual_instance_key', 'visual_instance_authority', 'visual_instance_basis',
                            'co_visible_sign_bboxes', 'co_visible_sign_count'):
                    if key in decision:
                        row[key] = deepcopy(decision[key])
            row['category'] = decision.get('derived_category') or row['category']
            row['name_zh'] = decision.get('name_zh') or decision.get('derived_name_zh') or row['name_zh']
            if decision.get('description_zh'):
                row['description_zh'] = decision['description_zh']
            elif decision.get('derived_name_zh'):
                row['description_zh'] = '清晰局部图中可辨认的'+decision['derived_name_zh']+'；原始模型描述保存在来源记录中。'
            thumbnails[oid] = public_thumbnail(decision['thumbnail_path'], output,
                observation_id=oid, frame=decision.get('source_frame'),
                caption=decision.get('thumbnail_caption'))
        if member:
            f = facility_by_obs[oid]
            row['entity_id'] = f['id']
            row['category'] = f.get('category', '门与出入口')
            row['name_zh'] = f['name_zh']
            row['description_zh'] = f.get('description_zh', '门扇、门框和玻璃入口属于同一整体设施。')
            row['catalog_role'] = ('equipment_group_context_evidence' if f['entity_scope'] == 'equipment_group'
                                   else 'facility_component_evidence')
            row['thumbnail'] = facility_thumbs[f['id']]
            thumbnails[oid] = row['thumbnail']
        else:
            row['thumbnail'] = thumbnails[oid]
        active.append(row)
    data['observations'] = active
    active_ids = {r['id'] for r in active}
    entities = {}
    for row in active:
        eid = row['entity_id']
        if eid not in entities:
            original = source_entities.get(eid, {})
            entities[eid] = {**deepcopy(original), 'id': eid, 'name_zh': row['name_zh'],
                'category': row['category'], 'observation_ids': [], 'entity_scope': original.get('entity_scope', 'individual')}
        entities[eid]['observation_ids'].append(row['id'])
    for f in facilities:
        is_equipment = f['entity_scope'] == 'equipment_group'
        entities[f['id']].update(name_zh=f['name_zh'], entity_scope=f['entity_scope'],
            category=f.get('category', '门与出入口'), identity_lock=True,
            description_zh=f.get('description_zh', ''), thumbnail=facility_thumbs[f['id']],
            identity_status=('reviewed_storage_group_location' if is_equipment else
                             'user_defined_fixed_facility' if f.get('identity_authority') == 'user_defined_facility_scope'
                             else 'scene_reviewed_fixed_facility'),
            identity_label=f.get('identity_label', '按完整入口设施归并，门扇与门框不独立计实体'),
            identity_authority=f.get('identity_authority', 'scene_reviewed_facility_scope'), position=f.get('position'),
            facility_membership_evidence=f.get('membership_rule'))
        if is_equipment:
            entities[f['id']].update(equipment_attributes[f['id']])
    data['entities'] = list(entities.values())
    data['candidate_links'] = {oid: [link for link in links if link['observation_id'] in active_ids]
                               for oid, links in source.get('candidate_links', {}).items() if oid in active_ids}
    old_counts = deepcopy(source.get('meta', {}).get('counts', {}))
    latest = data.get('meta', {}).get('latest_session')
    counts = {**old_counts, 'observations': len(active), 'entities': len(entities),
        'latest_observations': sum(r['session_id'] == latest for r in active),
        'latest_entities': len({r['entity_id'] for r in active if r['session_id'] == latest}),
        'located_observations': sum(r.get('shared_position') is not None for r in active),
        'unlocated_observations': sum(r.get('shared_position') is None for r in active),
        'reviewed_entities': sum(bool(e.get('reviewed')) for e in entities.values()),
        'reviewed_observations': sum(bool(r.get('reviewed')) for r in active),
        'reviewed_cross_session_entities': sum(len({r['session_id'] for r in active
            if r['entity_id'] == eid and r.get('reviewed')}) > 1 for eid in entities),
        'by_category': dict(Counter(r['category'] for r in active)),
        'location_quality': dict(Counter(r.get('location', {}).get('quality') for r in active))}
    data['meta']['counts'] = counts
    data['meta']['selection_scope'] = '可辨认且具有清晰目标缩略图的安全对象；起点门厅按一个整体设施计数。'
    aliases = data['meta'].get('legacy_entity_aliases', {})
    facility_source_entities = {source_obs[i]['entity_id']: facility_by_obs[i]['id'] for i in facility_ids}
    data['meta']['legacy_entity_aliases'] = {alias: facility_source_entities.get(target, target)
        for alias, target in aliases.items() if target in entities or target in facility_source_entities}
    for row in active:
        for native_id in row.get('related_native_entity_ids', []):
            data['meta']['legacy_entity_aliases'][native_id] = row['entity_id']
    annotate_merges(data, features=features)
    by_id = {r['id']: r for r in active}
    for run in data['merge']['runs']:
        for entity in run['entities']:
            rows = [by_id[oid] for oid in entity['observation_ids']]
            best = max(rows, key=lambda r: (float(quality[r['id']].get('quality_score') or 0), str(r.get('first', ''))))
            entity['thumbnail'] = thumbnails[best['id']]
            entity['representative_observation_id'] = best['id']
            entity['source_entity_ids'] = sorted({r['source_entity_id'] for r in rows})
            entity['source_entity_count'] = len(entity['source_entity_ids'])
            if entity['id'] in facility_map:
                f = facility_map[entity['id']]
                entity.update(entity_scope=f['entity_scope'], name_zh=f['name_zh'],
                    description_zh=f.get('description_zh', ''), thumbnail=facility_thumbs[f['id']],
                    merge_score=None, identity_status=entities[f['id']]['identity_status'],
                    identity_label=f.get('identity_label', '原图核对的同一入口整体，门扇和门框不单独计实体'),
                    facility_membership_evidence=f.get('membership_rule'))
                if f.get('position') is not None:
                    entity['position'] = f['position']
                if f['entity_scope'] == 'equipment_group':
                    entity.update(equipment_attributes[f['id']])
        run['stats']['entities_with_thumbnails'] = len(run['entities'])
    # Raw mode is also a valid, cleaned inventory; rejected detections never
    # reappear by toggling a display control.
    for entity in data['entities']:
        rows = [by_id[oid] for oid in entity['observation_ids']]
        best = max(rows, key=lambda r: float(quality[r['id']].get('quality_score') or 0))
        entity.setdefault('thumbnail', thumbnails[best['id']])
        entity['source_entity_ids'] = sorted({r['source_entity_id'] for r in rows})
    kept_source = {r['source_entity_id'] for r in active}
    quality_report = dict(version=VERSION, source_observations=len(source_obs),
        source_entities=len(source_entities), source_counts=old_counts,
        accepted_observations=len(active), excluded_observations=len(excluded),
        excluded_entities=len(set(source_entities)-kept_source),
        clear_target_observations=sum(r['quality_validated'] for r in active),
        supplemental_restored_observations=sum(quality[r['id']].get('review_provenance', {}).get('scope')
            == 'supplemental_source_image_review' and quality[r['id']].get('accepted', False) for r in active),
        facility_context_observations=sum(r.get('catalog_role') == 'facility_component_evidence' for r in active),
        facility_entities=sum(f['entity_scope'] == 'facility' for f in facilities),
        equipment_group_entities=sum(f['entity_scope'] == 'equipment_group' for f in facilities),
        equipment_group_context_observations=sum(r.get('catalog_role') == 'equipment_group_context_evidence' for r in active),
        reasons=dict(Counter(code for r in excluded for code in r['reason_codes'])),
        pending_review_observations=sum('pending_visual_review' in r['reason_codes'] for r in excluded),
        policy=decisions.get('policy'), exclusion_ledger='unified-safety-exclusions.json',
        missing_thumbnails_in_active_inventory=0)
    data['merge'].update(version=VERSION, quality=quality_report, appearance_crops=thumbnails,
        score_formula='quality-validated pairs: .85*crop_cosine + .15*proximity; other pairs retain v1 rule',
        thumbnail_policy='Every active entity has a quality-approved object or reviewed facility thumbnail; no full-frame fallback.')
    data['merge']['constraints'].extend(['quality_thumbnail_required', 'explicit_facility_identity_scope',
                                       'reviewed_distinct_instances_separate'])
    data['catalog'] = dict(version=VERSION, exclusions=excluded,
        facility_definitions=[{k: v for k, v in f.items() if k != 'thumbnail_path'} for f in facilities if f['entity_scope'] == 'facility'],
        equipment_group_definitions=[{k: v for k, v in f.items() if k != 'thumbnail_path'} for f in facilities if f['entity_scope'] == 'equipment_group'])
    data['meta']['revision'] = hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--quality', type=Path, required=True)
    p.add_argument('--facility', type=Path)
    p.add_argument('--features', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    decisions = load(args.quality)
    expected_features = decisions.get('accepted_features_sha256')
    if expected_features and hashlib.sha256(args.features.read_bytes()).hexdigest() != expected_features:
        raise ValueError('Features must encode the final accepted thumbnails')
    data = build_catalog(load(args.data), decisions, load(args.facility) if args.facility else None,
        features=load_features(args.features), output_directory=args.output)
    data['merge']['inputs'] = {name: dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for name, path in vars(args).items() if name in ('data', 'quality', 'facility', 'features') and path}
    data['merge']['revision'] = hashlib.sha256(json.dumps(data['merge'], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    data['meta'].pop('revision', None)
    data['meta']['revision'] = hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, payload in [('unified-safety-data.json', data), ('unified-safety-exclusions.json', data['catalog'])]:
        temporary = args.output/(name+'.tmp')
        temporary.write_text(json.dumps(payload, ensure_ascii=False, separators=(',', ':')))
        temporary.replace(args.output/name)
    save_index(args.output/'unified-safety-merge.sqlite3', data)
    print(json.dumps(dict(quality=data['merge']['quality'], runs=[dict(threshold=r['threshold'], **r['stats']) for r in data['merge']['runs']]), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
