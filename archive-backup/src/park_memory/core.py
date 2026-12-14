"""Generic identity, change and retention rules. No dataset paths or model calls."""
from __future__ import annotations
import hashlib, json, re
from dataclasses import dataclass
import numpy as np


def uid(namespace: str, source: str) -> str:
    return namespace + '-' + hashlib.sha256(source.encode()).hexdigest()[:24]


def categorize(text: str, policy: dict) -> tuple[str, str]:
    text = text.lower().strip()
    # Descriptions of pictures containing a person are not person detections.
    if re.match(r'^(?:a |an |the )?(?:person|man|woman|girl|boy|individual|people|pedestrian)\b', text):
        return 'person', 'caption_subject_person'
    for category, words in policy['categories'].items():
        for word in words:
            if re.search(r'(?<![a-z])' + re.escape(word) + r'(?![a-z])', text):
                return category, 'caption_keyword:' + word
    return 'unselected', 'outside_configured_scope'


@dataclass(frozen=True)
class ChangeEvidence:
    identity_confirmed: bool = False
    comparable_coordinates: bool = False
    background_validated: bool = False
    negative_observation: bool = False
    old_location_visible: bool = False
    distance_m: float | None = None
    uncertainty_m: float | None = None


def classify_change(e: ChangeEvidence, policy: dict) -> tuple[str, str]:
    if e.negative_observation:
        if e.identity_confirmed and e.comparable_coordinates and e.background_validated and e.old_location_visible:
            return 'absence_supported', 'visible old location has explicit negative evidence'
        return 'not_observed_unknown', 'missing observation does not establish absence'
    if not (e.comparable_coordinates and e.background_validated) or e.distance_m is None:
        return 'reobserved_unresolved', 'no independently supported coordinate comparison'
    if e.uncertainty_m is None or not np.isfinite(e.distance_m) or not np.isfinite(e.uncertainty_m):
        return 'reobserved_unresolved', 'missing or invalid uncertainty'
    upper = e.distance_m + e.uncertainty_m
    lower = e.distance_m - e.uncertainty_m
    if upper <= policy['unchanged_distance_m']:
        return ('position_consistent' if e.identity_confirmed else 'position_consistent_candidate'), 'position consistent at the two observation times only'
    if lower >= policy['moved_distance_m']:
        return ('position_changed' if e.identity_confirmed else 'position_change_candidate'), 'change interval bounded by observations; exact time unknown'
    return 'reobserved_unresolved', 'uncertainty overlaps decision thresholds'


def asof_history(observations: list[dict], cutoff: float | None) -> list[dict]:
    """Filter timestamps and evidence too, not just the outer record."""
    out = []
    for source in observations:
        if not source.get('samples'):
            if cutoff is None:out.append(dict(source))
            continue
        if cutoff is not None and source['first'] > cutoff:
            continue
        r = dict(source)
        samples = [v for v in r['samples'] if cutoff is None or v['time'] <= cutoff]
        if not samples:
            continue
        r['samples'] = samples
        r['last'] = samples[-1]['time']
        r['first'] = samples[0]['time']
        if cutoff is not None and r.get('representative_time', r['first']) > cutoff:
            r['representative_frame'] = samples[-1]['frame']
            r['representative_time'] = samples[-1]['time']
            r['crop_path'] = None
        out.append(r)
    return sorted(out, key=lambda r: (r['first'] is None, r['first'] or 0, r['id']))


def episode_groups(records: list[dict], max_gap: float, max_span: float) -> list[list[dict]]:
    groups = []
    for row in sorted(records, key=lambda r: (r['time'], r['id'])):
        if not groups or row['time'] - groups[-1][-1]['time'] > max_gap or row['time'] - groups[-1][0]['time'] > max_span:
            groups.append([])
        groups[-1].append(row)
    return groups


def rank_memory(observations: list[dict], budget: int) -> dict[str, dict]:
    """Budget applies to hot metadata references; source files are never deleted.
    Novelty is lexical Jaccard, not V-JEPA/Bayesian surprise or trained policy.
    """
    history = {}; ranked = []
    for r in sorted(observations, key=lambda x: (x['first'] is None, x['first'] or 0, x['id'])):
        tokens = set(re.findall(r'\w+', r['description'].lower()))
        prior = history.get(r['entity_id']); novelty = 1.0 if prior is None else 1-len(tokens & prior)/max(1,len(tokens | prior))
        score = 4*float(r['safety_relevant']) + 2*r['quality'] + novelty
        history[r['entity_id']] = tokens
        ranked.append((score, r['last'] if r['last'] is not None else float('-inf'), r['id'], novelty))
    ranked.sort(reverse=True)
    return {rid: {'tier': 'hot' if i < budget else 'cold', 'score': score, 'novelty': novelty,
                  'reason': 'safety relevance + evidence quality + lexical novelty, then recency'}
            for i, (score, _, rid, novelty) in enumerate(ranked)}
