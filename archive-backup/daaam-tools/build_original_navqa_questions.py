"""Rebuild original NaVQA labels from public CSV, windows and CODa dense poses.

Caption text is not needed to rebuild the pose/time averages. This reproduces
the public ReMEmbR 3-second grouping, not OC-NaVQA's corrected object positions.
Output contains targets: keep separate from the agent's query inputs.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np

def caption_metadata(poses, image_times, seconds):
    # Mirror preprocess_coda.py: skip repeated searchsorted frame indices;
    # last_frame starts at zero, so the very first frame is intentionally absent.
    kept = []
    last = 0
    for pose in poses:
        frame = int(np.searchsorted(image_times, pose[0], side='left'))
        if frame == last:
            continue
        last = frame
        if frame >= len(image_times):
            raise ValueError('Pose maps past final frame; public preprocessing would fail')
        kept.append(pose)
    groups = []
    current = []
    start = kept[0][0]
    for pose in kept:
        if pose[0] - start > seconds:
            groups.append(np.asarray(current))
            current = [pose]
            start = pose[0]
        else:
            current.append(pose)
    # The public caption script drops the final incomplete segment.
    return [dict(time=float(g[:,0].mean()), position=g[:,1:4].mean(axis=0).tolist(),
                 first_pose_time=float(g[0,0]), last_pose_time=float(g[-1,0]), n=len(g)) for g in groups]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--navqa-root',type=Path,required=True)
    p.add_argument('--coda-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sequence',type=int,required=True)
    p.add_argument('--timezone',required=True,help='Explicit annotation clock timezone, independent of host timezone')
    p.add_argument('--seconds-per-caption',type=float,default=3)
    args=p.parse_args()
    zone=ZoneInfo(args.timezone)
    posepath=args.coda_root/'poses/dense'/f'{args.sequence}.txt'
    timepath=args.coda_root/'timestamps'/f'{args.sequence}.txt'
    poses=np.loadtxt(posepath); stamps=np.loadtxt(timepath)
    captions=caption_metadata(poses,stamps,args.seconds_per_caption)
    cap_times=np.asarray([c['first_pose_time'] for c in captions])
    windows={q['id']:q for q in json.loads((args.navqa_root/str(args.sequence)/'qa_unfilled.json').read_text())['data']}
    rows=[r for r in csv.DictReader((args.navqa_root/'data.csv').open()) if r['Seq ID']==str(args.sequence)]
    result=[]
    for row in rows:
        q=dict(windows[row['UUID']]); kind=row['Type \n(binary, position, time, text)']
        day=datetime.fromtimestamp(q['start_time'],zone).date()
        event_times=[datetime.combine(day,datetime.strptime(s.strip(),'%H:%M:%S').time(),zone).timestamp() for s in row['Timestamp \nwith answer'].split(',')]
        def preceding(t):
            # Same np.argmax(diff > 0)-1 expression as public question generator;
            # flag out-of-range cases instead of hiding the source's wraparound.
            return captions[int(np.argmax(cap_times-t>0))-1]
        contexts=[preceding(t) for t in event_times]
        current=preceding(q['end_time'])
        if kind=='position' and len(contexts)==1:
            answer={'position':contexts[0]['position']}
        elif kind=='time' and len(contexts)==1:
            value=float(np.round((q['end_time']-contexts[0]['time'])/60,2))
            answer={'time':value,'text':[f'{value} minutes ago']}
        elif kind=='duration':
            answer={'duration':float(row['Parsable answer'].strip()),'text':[row['Parsable answer'].strip()+' minutes']}
        elif kind=='binary':
            answer={'text':[row['Parsable answer'],row['Parsable answer']]}
        elif kind=='text':
            answer={'text':[row['Text answer']]}
        else:
            raise ValueError(f'Unsupported reference: {q["id"]}')
        position=np.round(np.asarray(current['position']),2).tolist()
        q.update(question=f'The current time is {q["end_time"]-poses[0,0]:.2f} seconds from start and you are located at {position}.\n'+row['Question'],
                 raw_question=row['Question'],type=kind,answers=answer,current_time=q['end_time'],
                 reference_event_times_unix=event_times,sequence=args.sequence,
                 annotation_outside_window=any(not q['start_time']<=t<=q['end_time'] for t in event_times),
                 caption_reference_outside_range=any(not cap_times[0]<=t<=cap_times[-1] for t in event_times))
        result.append(q)
    args.output.mkdir(parents=True,exist_ok=True)
    metadata={'protocol':'original NaVQA public 3-second reference reconstruction',
              'warning':'Not an author-supplied filled reference. Confirm caption interval and clock timezone before claiming Table 1 equivalence.',
              'sequence':args.sequence,'pose_source':'dense','timezone':args.timezone,
              'seconds_per_caption':args.seconds_per_caption,'samples':len(result),
              'pose_sha256':hashlib.sha256(posepath.read_bytes()).hexdigest(),
              'caption_segments':len(captions)}
    (args.output/f'questions-{args.sequence}.json').write_text(json.dumps(dict(metadata=metadata,data=result),indent=2))
    (args.output/f'caption-metadata-{args.sequence}.json').write_text(json.dumps(captions,indent=2))
    print(json.dumps(metadata,indent=2))

if __name__=='__main__':
    main()
