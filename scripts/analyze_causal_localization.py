#!/usr/bin/env python3
"""Summarize measured causal tracking gaps without reading any pose reference."""
import argparse
from collections import Counter
import json
from pathlib import Path


def analyze(directory):
    directory=Path(directory)
    rows=[json.loads(line) for line in (directory/'frames.ndjson').read_text().splitlines()]
    report=json.loads((directory/'report.json').read_text())
    origin=rows[0]['timestamp'];gaps=[];active=[]
    def finish_gap():
        if not active:return
        end=active[-1]['timestamp']+(rows[1]['timestamp']-origin if len(rows)>1 else 0.)
        gaps.append({'first_frame':active[0]['frame_id'],'last_frame':active[-1]['frame_id'],
            'start_s':active[0]['timestamp']-origin,'end_s':end-origin,'duration_s':end-active[0]['timestamp'],
            'frames':len(active),'dominant_reasons':dict(Counter(r['localization'].get('reason') for r in active)),
            'midpoint_rgb_path':str(Path(report['provenance']['query_dataset'])/'rgb'/f"{active[len(active)//2]['frame_id']:06d}.png")})
        active.clear()
    for row in rows:
        if row['world_T_camera'] is None:active.append(row)
        else:finish_gap()
    finish_gap()
    first=next((r for r in rows if r['world_T_camera'] is not None),None)
    valid=sum(r['world_T_camera'] is not None for r in rows)
    reasons=Counter(r['localization'].get('reason') for r in rows if r['world_T_camera'] is None)
    attempts=[r for r in rows if r['relocalization_attempt'] is not None]
    geometric=[r for r in attempts if r['relocalization_attempt']['status']=='localized']
    result={'completed':report['completed'],'frames':len(rows),'world_pose_valid_fraction':valid/len(rows),
        'first_acquisition_s':first['timestamp']-origin if first else None,
        'longest_gap_s':max((g['duration_s'] for g in gaps),default=0.),
        'unlocalized_reason_counts':dict(reasons),'unlocalized_reason_fraction_all_frames':{k:v/len(rows) for k,v in reasons.items()},
        'geometric_landmark_acceptance_fraction':len(geometric)/max(1,len(attempts)),
        'odometry_reason_counts':dict(Counter(r['odometry'].get('reason') for r in rows)),
        'ten_longest_gaps':sorted(gaps,key=lambda r:-r['duration_s'])[:10],
        'read_only_analysis_no_query_pose_used':True,'metric_accuracy_independently_verified':False}
    (directory/'coverage-analysis.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();analyze(a.directory)
