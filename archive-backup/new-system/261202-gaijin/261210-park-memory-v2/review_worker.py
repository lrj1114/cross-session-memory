"""Review pending changes off the ingest path with blind image comparisons."""
import argparse
import base64
import io
import json
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw

from ledger import DB, PROJECT, connect, json_text
from grate_review import ask_grate_frame, review_views

PROMPTS = {
    'appeared': 'At the same location, is a physical item clearly present in the current views and visibly absent in the historical views?',
    'replaced': 'Do these two views show the same physical object, or a clearly different object in the same location?',
    'departed': 'On the current two viewpoints, is the historical position clearly visible and physically empty?',
    'group_modified': 'Is a group member visibly missing, new, or a different color at the same location?',
    'unclassified': 'Identify the physical object if possible. Distinguish it from paint, shadows, and background.',
}


def local_client(endpoint):
    address = urlsplit(endpoint)
    if address.scheme != 'http' or address.hostname not in {'127.0.0.1', '::1', 'localhost'} or address.username or address.password:
        raise ValueError('VLM review endpoint must use local HTTP')
    return endpoint


def image_part(ref, box=None):
    with Image.open(PROJECT / ref) as source:
        image = source.convert('RGB')
    if box:
        ImageDraw.Draw(image).rectangle(box, outline='#ff6c00', width=4)
    image.thumbnail((960, 720))
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=86)
    data = base64.b64encode(buffer.getvalue()).decode('ascii')
    return {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + data}}


def compare(endpoint, model, question, parts, *, response_fields=None):
    # Only pixels and the blinded task are given to the model. Ledger descriptions stay local.
    fields = response_fields or ('verdict (confirmed, ruled_out, same, or unclear), '
                                 'confidence (high, medium, or low), evidence (short visible cue for each image), and summary_zh')
    text = (question + ' If visibility, identity or location is uncertain, say so explicitly. '
            'Return one JSON object with these fields: ' + fields + '.')
    body = {'model': model, 'temperature': 0, 'max_tokens': 450,
            'messages': [{'role': 'user', 'content': [*parts, {'type': 'text', 'text': text}]}],
            'response_format': {'type': 'json_object'}}
    request = Request(local_client(endpoint), data=json_text(body).encode(), headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=75) as response:
        raw = json.load(response)['choices'][0]['message']['content']
    try:
        verdict = json.loads(raw)
    except (TypeError, ValueError):
        return {'verdict': 'unclear', 'confidence': 'low', 'unparsed_reply': raw}
    if not isinstance(verdict, dict) or verdict.get('verdict') not in {'confirmed', 'ruled_out', 'same', 'unclear'}:
        return {'verdict': 'unclear', 'confidence': 'low', 'unparsed_reply': raw}
    return verdict


def review_pending(path, endpoint, model, limit):
    results = []
    progress = []
    with connect(path) as db:
        rows = db.execute('''SELECT * FROM review_queue WHERE state='pending' AND decision_json IS NULL
                             AND change_subtype NOT IN ('outside_map','person_identity')
                             ORDER BY session_id,review_id LIMIT ?''', (limit,)).fetchall()
        for row in rows:
            item = json.loads(row['proposal_json'])
            action = row['change_subtype']
            refs = list(dict.fromkeys(item.get('evidence_paths', [])))[:2]
            history = list(dict.fromkeys(item.get('comparison_evidence_paths', [])))[:2]
            assets = [(ref, None, 'historical') for ref in history]
            assets.extend((ref, item.get('bbox_2d') if i == 0 else None, 'current') for i, ref in enumerate(refs))
            if action in {'replaced', 'departed', 'group_modified'} and row['entity_id']:
                prior = db.execute('''SELECT source_frame_path,bbox_2d FROM entity_observations o JOIN sessions s USING(session_id)
                                  WHERE entity_id=? AND s.seq_no < (SELECT seq_no FROM sessions WHERE session_id=?)
                                  AND source_frame_path IS NOT NULL AND observation_kind='seen' ORDER BY s.seq_no DESC LIMIT 1''',
                                   (row['entity_id'], row['session_id'])).fetchone()
                if prior:
                    assets.insert(0, (prior[0], json.loads(prior[1]) if prior[1] else None, 'historical'))
            required = 3 if action == 'departed' else 2
            if action == 'appeared' and not history:
                results.append({'review_id': row['review_id'], 'reason': 'historical_views_missing'})
                continue
            if len({ref for ref, _, _ in assets}) < required and action not in {'unclassified', 'grate'}:
                results.append({'review_id': row['review_id'], 'reason': 'independent_images_missing'})
                continue
            try:
                if action == 'grate':
                    decision = review_views(row['session_id'], item.get('review_views', []),
                                            lambda wide, detail: ask_grate_frame(wide, detail, endpoint=local_client(endpoint)))
                else:
                    parts = []
                    for index, (ref, box, role) in enumerate(assets, 1):
                        parts.extend([{'type': 'text', 'text': f'Image {index}, {role} view'}, image_part(ref, box)])
                    decision = compare(endpoint, model, PROMPTS[action], parts)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                results.append({'review_id': row['review_id'], 'error': type(exc).__name__, 'message': str(exc)})
                continue
            progress.append((json_text({'source': model, 'pipeline': 'blind_images_v2', 'evidence_paths': [ref for ref, _, _ in assets],
                                       'result': decision}), row['review_id']))
            results.append({'review_id': row['review_id'], 'verdict': decision['verdict'], 'confidence': decision.get('confidence')})
        db.executemany("UPDATE review_queue SET decision_json=? WHERE review_id=? AND state='pending' AND decision_json IS NULL", progress)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=Path, default=DB)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8799/v1/chat/completions')
    parser.add_argument('--model', default='qwen2.5-vl-7b')
    parser.add_argument('--limit', type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.limit <= 100:
        parser.error('--limit must be 1 to 100')
    print(json.dumps(review_pending(args.db, args.endpoint, args.model, args.limit), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
