"""Draft detailed object records from original RGB evidence in a perception report."""

import argparse
import hashlib
import json
import math
from collections import Counter
from functools import partial
from itertools import combinations
from pathlib import Path
from time import perf_counter
from PIL import Image

from grate_review import MIN_BASELINE_M, GrateView, ask_grate_frame, crop_for_review, image_message, review_views
from ingestion import atomic_json
from review_worker import PROJECT, compare, local_client


QUESTION = (
    '检查两张原始画面的橙框，判断它们是否指同一个真实物体。只描述两图支持的主体，'
    '不要把旁边的物体、地面喷漆、反光或阴影当作主体。保持未知细节为空。'
    '在 summary_zh 用中文描述物体用途（能直接辨认时）、颜色、形状和可辨结构。'
    '档案只写实际物体，不提画面、框的颜色、车牌或身份信息。'
    '无法确认是同一物体时返回 unclear，并在 summary_zh 写明不确定原因。'
)
FIELDS = (
    'verdict (same, ruled_out, or unclear), class_name (English snake_case name of the visible physical object or null), '
    'confidence (high, medium, or low), evidence (exactly two Chinese strings, one distinctive visible cue per image), '
    'summary_zh (concrete Chinese description of the shared object, with no license plate numbers)'
)


def read_view(row, rgb_dir):
    ref = Path(row['image_path'])
    image = PROJECT / ref
    frame = row['frame']
    box = row['bbox_2d']
    camera = row['camera_position_m']
    if (type(frame) is not int or frame < 0 or image.stem != f'{frame:06d}' or image.parent.resolve() != rgb_dir
            or image.suffix.lower() not in {'.png', '.jpg'} or len(box) != 4 or len(camera) != 3
            or not image.resolve(strict=True).is_relative_to(PROJECT)
            or row.get('box_source') != 'tracked_segmentation'
            or not all(math.isfinite(value) for value in [*box, *camera])):
        raise ValueError('Invalid original frame, evidence box, or camera position')
    with Image.open(image) as rgb:
        left, top, right, bottom = box
        if not (0 <= left < right <= rgb.width and 0 <= top < bottom <= rgb.height):
            raise ValueError('Evidence box is outside its original frame')
        crop = crop_for_review(GrateView(frame, box, image, (0, 0), 'tracked_segmentation'),
                               rgb.convert('RGB'), 2.0, True)
    return {**row, 'image_path': str(image.relative_to(PROJECT))}, image_message(crop)


def evidence_pair(track, rgb_dir):
    for first, alternative in combinations(track.get('review_views', []), 2):
        if (alternative['frame'] != first['frame'] and
                math.dist(first['camera_position_m'], alternative['camera_position_m']) >= MIN_BASELINE_M):
            return [read_view(row, rgb_dir) for row in (first, alternative)]
    return []


def draft(track, session_id, rgb_dir, endpoint, model):
    record = {key: track[key] for key in ('track_id', 'class_name', 'mobility', 'position_m', 'valid_interval')}
    record['support_frames'] = track.get('support_frames', [])
    record['localization'] = track.get('localization')
    record['position_status'] = 'truncated_views_only' if track.get('truncated_only') else 'pending_verification'
    record['status'] = 'pending_review'
    try:
        evidence = evidence_pair(track, rgb_dir)
    except (KeyError, OSError, ValueError, TypeError) as error:
        return {**record, 'reason': 'invalid_frame_evidence', 'error': str(error)}
    if not evidence:
        return {**record, 'reason': 'independent_views_missing'}
    record['review_views'] = [row for row, _ in evidence]
    try:
        if record['class_name'] == 'drain_grate':
            reply = review_views(session_id, record['review_views'], partial(ask_grate_frame, endpoint=endpoint))
            record['model_review'] = reply
            if reply['verdict'] == 'verified':
                return {**record, 'status': 'described_pending_review',
                        'summary_zh': '路面的固定盖板或排水格栅，两处视角均可见独立边缘或排水结构。'}
            return {**record, 'reason': reply['reason']}
        reply = compare(endpoint, model, QUESTION, [part for _, part in evidence], response_fields=FIELDS)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        return {**record, 'reason': 'model_review_failed', 'error': str(error)}
    record['model_review'] = reply
    summary = reply.get('summary_zh')
    cues = reply.get('evidence')
    if (reply['verdict'] != 'same' or reply.get('confidence') not in {'high', 'medium'}
            or reply.get('class_name') != record['class_name']
            or not isinstance(summary, str) or not summary.strip() or not isinstance(cues, list) or len(cues) != 2
            or not all(isinstance(cue, str) and cue.strip() for cue in cues)):
        return {**record, 'reason': 'evidence_or_class_unconfirmed'}
    return {**record, 'status': 'described_pending_review', 'summary_zh': summary.strip()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('perception_report', type=Path)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--track-id', action='append', help='Only draft the specified track ID. May be repeated.')
    parser.add_argument('--endpoint', default='http://127.0.0.1:8799/v1/chat/completions')
    parser.add_argument('--model', default='Qwen2.5-VL-7B-Instruct-Q4_K_M')
    args = parser.parse_args()
    local_client(args.endpoint)
    rgb_dir = (args.dataset / 'rgb').resolve(strict=True)
    rgb_dir.relative_to(PROJECT)
    if args.output.resolve() == args.perception_report.resolve() or args.output.exists():
        parser.error('Use a new output file for object dossier drafts')
    start = perf_counter()
    source = args.perception_report.read_bytes()
    report = json.loads(source)
    if report['map_version'] != 'map_v1':
        parser.error('Object draft positions must reference map_v1')
    tracks = report['tracks']
    by_id = {track['track_id']: track for track in tracks}
    if len(by_id) != len(tracks) or set(args.track_id or []) - set(by_id):
        parser.error('Track IDs must be unique and present in the perception report')
    selected = [by_id[key] for key in (dict.fromkeys(args.track_id) if args.track_id else by_id)]
    drafts = [draft(track, report['session_id'], rgb_dir, args.endpoint, args.model) for track in selected]
    result = {'session_id': report['session_id'], 'map_version': report['map_version'],
              'perception_sha256': hashlib.sha256(source).hexdigest(), 'model': args.model,
              'counts': dict(Counter(row['status'] for row in drafts)), 'dossier_drafts': drafts,
              'elapsed_s': round(perf_counter() - start, 3)}
    atomic_json(args.output, result)
    print(json.dumps(result['counts'], ensure_ascii=False))


if __name__ == '__main__':
    main()
