"""Summarize full visual replays, including continuous holes in map-frame positions."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

from ingestion import atomic_json
from ledger import HERE


def summarize(report_path):
    report = json.loads(report_path.read_text())
    if report.get('covers_source') is not True:
        raise ValueError(f'{report_path.name} does not describe a full contiguous replay')
    frames_path = report_path.with_suffix('.ndjson')
    frame_count = 0
    missing = None
    gaps = []
    previous = None
    speed_over_limit = 0
    reasons = Counter()
    with frames_path.open() as stream:
        for line in stream:
            frame = json.loads(line)
            if frame['frame_id'] != frame_count:
                raise ValueError(f'Unexpected frame sequence in {frames_path.name}')
            loc = frame['localization']
            body = frame.get('world_T_camera')
            frame_count += 1
            if loc['status'] != 'localized' or body is None:
                reasons[loc['reason']] += 1
                previous_pos = previous[1] if previous else None
                if missing is None:
                    missing = {'first_frame':frame['frame_id'],'start_time':frame['timestamp'],
                               'last_known_point_m':previous_pos}
                missing['last_frame'] = frame['frame_id']
                missing['duration_s'] = frame['timestamp'] - missing['start_time']
                previous = None
                continue
            p = [row[3] for row in body[:3]]
            if missing is not None:
                missing['reacquired_point_m'] = p
                gaps.append(missing)
                missing = None
            if previous and 0 < frame['timestamp'] - previous[0]:
                speed = math.dist(previous[1], p) / (frame['timestamp'] - previous[0])
                speed_over_limit += speed > 5
            previous = (frame['timestamp'],p)
    if missing is not None:
        gaps.append(missing)
    absent = sum(reasons.values())
    if frame_count != report['frame_count'] or frame_count - absent != report['counts']['localized']:
        raise ValueError(f'Summary differs from frame log for {report["session_id"]}')
    gaps.sort(key=lambda gap: gap['last_frame']-gap['first_frame'],reverse=True)
    for gap in gaps:
        gap['missing_frames'] = gap['last_frame']-gap['first_frame']+1
        gap.pop('start_time')
    return {'session_id':report['session_id'],'frames':frame_count,'localized':frame_count-absent,
            'unlocalized':absent,'localized_fraction':(frame_count-absent)/frame_count,
            'pnp_depth_residual_median_m':report['pnp_depth_residual_median_m'],
            'adjacent_position_steps_estimated_over_5_m_s':speed_over_limit,
            'independent_accuracy_accepted':report['independent_accuracy_accepted'],
            'failure_reasons':dict(reasons),'longest_gaps':gaps[:5],'source_report':report_path.name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,default=HERE/'audit')
    args = parser.parse_args()
    intake = json.loads((args.audit/'intake.json').read_text())
    sessions = [row['session_id'] for row in intake['sessions'] if row['group']=='B']
    rows = []
    for sid in sessions:
        path = args.audit / f'visual-full-{sid}.json'
        if path.is_file():
            rows.append(summarize(path))
    total = sum(row['frames'] for row in rows)
    localized = sum(row['localized'] for row in rows)
    result = {'cohort':'B','sessions_total':len(sessions),'full_replays_completed':len(rows),
              'frames':total,'localized':localized,'localized_fraction':localized/total if total else None,
              'independent_admissions':sum(row['independent_accuracy_accepted'] for row in rows),'sessions':rows}
    atomic_json(args.audit/'visual-B-full-coverage.json',result)
    print(json.dumps({key:value for key,value in result.items() if key!='sessions'},indent=2))


if __name__ == '__main__':
    main()
