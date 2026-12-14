"""Build a ledger input from segment tracks and a separate accepted localization review."""
import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from ledger import (COLD, DB, PROJECT, apply_session, entrance_reviews, prepare_tracks,
                    validate_localization, validate_sign_images)


def project_ref(path):
    path = Path(os.path.abspath(path))
    return path.relative_to(PROJECT).as_posix()


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def make_payload(track_report, review_path, dataset):
    perception = json.loads(track_report.read_text())
    review = json.loads(review_path.read_text())
    sid = perception['session_id']
    if not isinstance(sid, str) or not re.fullmatch(r'\d{8}_\d{6}', sid):
        raise ValueError('Expected a recording session identifier')
    if review.get('session_id') != sid or perception.get('map_version') != 'map_v1':
        raise ValueError('Review and track report must apply to the same session on map_v1')
    if review.get('perception_sha256') != file_digest(track_report):
        raise ValueError('Review must refer to this version of the tracking report')
    local = dict(review['localization'], audit_path=project_ref(review_path))
    validate_localization(local)
    for required in ('rgb', 'depth', 'camera_info.json', 'timestamps.json'):
        if not (dataset / required).exists():
            raise ValueError(f'Missing admitted dataset asset {required}')
    times = json.loads((dataset / 'timestamps.json').read_text())
    recorded = datetime.fromtimestamp(float(times[0]),timezone.utc).isoformat()
    counts = perception.get('counts', {})
    complete = review.get('complete_patrol') is True
    if complete and counts.get('seen_frames') != len(times):
        raise ValueError('Tracking report does not cover all frames of this claimed complete patrol')
    payload = {'session_id':sid,'captured_at':recorded,'localization':local,
               'complete_patrol':complete,'frames':len(times),'dataset_path':project_ref(dataset),
               'timestamps_path':project_ref(dataset/'timestamps.json'),'tracks':perception['tracks'],
               'open_vocab_candidates':perception.get('open_vocab_candidates', []),
               'absence_candidates':review.get('absence_candidates', [])}
    for field in ('entrance_sign_reviews', 'entrance_sign_review'):
        if field in perception:
            payload[field] = perception[field]
    if 'poses_path' in review:
        pose_path = PROJECT / review['poses_path']
        if not pose_path.is_file():
            raise ValueError('Reviewed trajectory file is missing')
        payload['poses_path'] = project_ref(pose_path)
    return payload


def stage_cold(payload, dataset, cold):
    out = cold / payload['session_id']
    out.mkdir(parents=True, exist_ok=True)
    sources = {name:dataset/name for name in ('rgb', 'depth', 'timestamps.json', 'camera_info.json')}
    if 'poses_path' in payload:
        sources['poses.txt'] = PROJECT / payload['poses_path']
    for name, source in sources.items():
        target = out / name
        if target.exists() and target.resolve() == source.resolve():
            continue
        target.symlink_to(os.path.relpath(source.resolve(),out), target_is_directory=source.is_dir())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('track_report', type=Path)
    parser.add_argument('localization_review', type=Path)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--db', type=Path, default=DB)
    parser.add_argument('--cold-root', type=Path, default=COLD)
    parser.add_argument('--commit', action='store_true')
    args = parser.parse_args()
    result = make_payload(args.track_report,args.localization_review,args.dataset)
    if args.commit:
        stage_cold(result,args.dataset,args.cold_root)
        result = apply_session(result,args.db)
    else:
        sites, reviews, _ = entrance_reviews(result)
        prepare_tracks(result, sites, reviews)
        for review in reviews.values():
            validate_sign_images(PROJECT / result['dataset_path'], review)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
