"""Whole-registry retrieval and version-locked location audit.

Retrieval never changes physical identity. Similarity is not a probability;
unaccepted common coordinates can rank candidates but cannot certify motion.
"""
from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import re
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from .core import uid
from .shared_coordinates import SharedCoordinates, sha256


STOP = set('a an the with and of in on at is are has its to for from featuring object surface visible small large light dark'.split())


def words(text):
    return set(re.findall(r'[a-z0-9]+', text.lower())) - STOP


def size_similarity(a, b):
    try:
        a, b = np.sort(np.asarray(a, dtype=float)), np.sort(np.asarray(b, dtype=float))
        if a.shape != (3,) or b.shape != (3,) or not np.isfinite([a, b]).all() or np.any(a <= 0) or np.any(b <= 0):
            return None
        return float(np.exp(-np.mean(abs(np.log(a / b)))))
    except (TypeError, ValueError):
        return None


def audit_coordinates(observations, runtime, memory_db):
    mapper = SharedCoordinates(runtime, memory_db=memory_db)
    mapped, provenance = {}, {}
    for i, row in enumerate(observations):
        value = mapper.map_observation(row)
        proof = value.pop('provenance', {})
        if proof:
            provenance[row['session_id']] = proof
        value['provenance_session_id'] = row['session_id']
        mapped[row['id']] = value
        if i % 1000 == 0:
            print('Coordinate audit:', i, '/', len(observations), flush=True)
    return dict(total=len(mapped), located=sum(v['shared_position'] is not None for v in mapped.values()),
                unlocated=sum(v['shared_position'] is None for v in mapped.values()),
                counts=dict(Counter(v['quality'] for v in mapped.values())),
                reason_counts=dict(Counter(s for v in mapped.values() for s in v['reasons'])),
                coordinate_frame=mapper.coordinate_frame, provenance=mapper.provenance,
                session_provenance=provenance, observations=mapped)


def _text_matrix(observations):
    tokens = [words(r.get('description', '')) for r in observations]
    frequency = Counter(t for row in tokens for t in row)
    vocabulary = {t: i for i, t in enumerate(sorted(frequency))}
    data, col, ptr = [], [], [0]
    for row in tokens:
        weights = [(vocabulary[t], math.log((1 + len(tokens)) / (1 + frequency[t])) + 1) for t in sorted(row)]
        norm = math.sqrt(sum(v * v for _, v in weights)) or 1
        col.extend(i for i, _ in weights)
        data.extend(v / norm for _, v in weights)
        ptr.append(len(data))
    return csr_matrix((data, col, ptr), shape=(len(tokens), len(vocabulary)), dtype=np.float32)


def rank_candidates(observations, locations, feature_path=None, rejected_pairs=()):
    rows = sorted(observations, key=lambda r: r['id'])
    by_source = {r['source_id']: i for i, r in enumerate(rows)}
    rejected = {frozenset(p) for p in rejected_pairs}
    matrix = _text_matrix(rows)
    pairs = set()
    session_indices = {sid: np.asarray([i for i, r in enumerate(rows) if r['session_id'] == sid])
                       for sid in {r['session_id'] for r in rows}}
    # Text-only retrieval also covers records outside the existing image cache,
    # and can find a moved object far outside its previous spatial neighborhood.
    for start in range(0, len(rows), 192):
        similarities = (matrix[start:start + 192] @ matrix.T).toarray()
        for local, scores in enumerate(similarities):
            i = start + local
            scores[session_indices[rows[i]['session_id']]] = -1
            for j in np.argsort(-scores, kind='stable')[:8]:
                if scores[j] >= .58:
                    pairs.add(tuple(sorted((i, int(j)))))
    located = [(i, locations.get(r['id'], {}).get('shared_position')) for i, r in enumerate(rows)]
    located = [(i, p) for i, p in located if p is not None]
    if located:
        tree = cKDTree([p for _, p in located])
        _, near = tree.query([p for _, p in located], k=min(32, len(located)), distance_upper_bound=8)
        for (i, _), indices in zip(located, np.atleast_2d(near)):
            for j in np.atleast_1d(indices):
                if j < len(located) and i != located[int(j)][0]:
                    pairs.add(tuple(sorted((i, located[int(j)][0]))))
    images, feature_manifest = {}, None
    if feature_path and Path(feature_path).is_file():
        with np.load(feature_path, allow_pickle=False) as features:
            vectors = np.asarray(features['clip_image'], dtype=float)
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-10)
            for source, vector in zip(features['ids'], vectors):
                if str(source) in by_source:
                    images[by_source[str(source)]] = vector
            indices = sorted(images)
            if indices:
                image_matrix = np.stack([images[i] for i in indices])
                scores = image_matrix @ image_matrix.T
                for local, i in enumerate(indices):
                    scores[local, [j for j, k in enumerate(indices) if rows[k]['session_id'] == rows[i]['session_id']]] = -1
                    for j in np.argsort(-scores[local], kind='stable')[:6]:
                        if scores[local, j] >= .82:
                            pairs.add(tuple(sorted((i, indices[int(j)]))))
        feature_manifest = dict(path=str(Path(feature_path).resolve()), sha256=sha256(feature_path),
                                matched_observations=len(images), kind='existing CLIP crop embeddings; no new model inference')
    out = []
    for i, j in sorted(pairs):
        a, b = rows[i], rows[j]
        if a['session_id'] == b['session_id'] or a['entity_id'] == b['entity_id']:
            continue
        if a['category'] != b['category'] or a['category'] == 'person':
            continue
        if a.get('entity_scope', 'individual') != b.get('entity_scope', 'individual'):
            continue
        if frozenset((a['id'], b['id'])) in rejected or frozenset((a['source_id'], b['source_id'])) in rejected:
            continue
        if not a.get('samples') or not b.get('samples'):
            continue
        text_score = float(matrix[i].multiply(matrix[j]).sum())
        image_score = float(images[i] @ images[j]) if i in images and j in images else None
        size = size_similarity(a.get('dimensions'), b.get('dimensions'))
        if text_score < .58 and (image_score is None or image_score < .90):
            continue
        if text_score < .25 or (size is not None and size < .25):
            continue
        pa, pb = locations.get(a['id'], {}).get('shared_position'), locations.get(b['id'], {}).get('shared_position')
        distance = float(np.linalg.norm(np.asarray(pa) - pb)) if pa is not None and pb is not None else None
        score = .65 * text_score + .15 * (size if size is not None else .5) + .2 * (image_score if image_score is not None else 0)
        out.append(dict(id=uid('cross', a['id'] + '|' + b['id']), source_id=a['id'], target_id=b['id'],
                        source_session=a['session_id'], target_session=b['session_id'], category=a['category'],
                        status='candidate', score=round(score, 6), text_similarity=text_score, image_cosine=image_score,
                        size_similarity=size, distance_m=distance, coordinate_accuracy_accepted=False,
                        identity_confirmed=False, auto_merged=False,
                        reason='跨期外观/描述检索线索；坐标仅为局部近似，需原图与独立身份依据复核'))
    # Reciprocal preference and ambiguity are evaluated per session pair, not
    # across all dates. Missing alternatives never mean proven uniqueness.
    choices = defaultdict(list)
    for edge in out:
        choices[(edge['source_id'], edge['target_session'])].append(edge)
        choices[(edge['target_id'], edge['source_session'])].append(edge)
    for options in choices.values():
        options.sort(key=lambda e: (-e['score'], e['id']))
    retained = {e['id'] for options in choices.values() for e in options[:3]}
    out = [e for e in out if e['id'] in retained]
    for edge in out:
        groups = [choices[(edge['source_id'], edge['target_session'])], choices[(edge['target_id'], edge['source_session'])]]
        edge['mutual_best'] = all(g[0]['id'] == edge['id'] for g in groups)
        margins = [g[0]['score'] - g[1]['score'] if len(g) > 1 else None for g in groups]
        edge['margins'] = margins
        ambiguous = any(m is not None and m < .025 for m in margins)
        edge['status'] = 'ambiguous' if ambiguous else 'candidate'
        if edge['mutual_best'] and not ambiguous and edge['image_cosine'] is not None and edge['image_cosine'] >= .9 and edge['text_similarity'] >= .7:
            edge['status'] = 'review_priority'
    out.sort(key=lambda e: (e['status'] != 'review_priority', -e['score'], e['id']))
    return dict(total_observations=len(rows), searched_descriptions=sum(bool(words(r.get('description', ''))) for r in rows),
                candidate_count=len(out), priority_count=sum(e['status'] == 'review_priority' for e in out),
                counts=dict(Counter(e['status'] for e in out)), feature_manifest=feature_manifest,
                rejected_pair_count=len(rejected), auto_merged=0, candidates=out,
                limitations=['Retrieval recall and identity precision have not been independently measured',
                             'Only existing crop embeddings are used; text-only candidates remain unverified',
                             'No transitive identity merging; group and individual scopes remain separate'])
