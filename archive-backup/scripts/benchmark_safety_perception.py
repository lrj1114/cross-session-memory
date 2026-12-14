"""Measure current RGB-D inference; never read offline camera poses or captions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw

from park_memory.realtime_perception import SafetyPerception, PROMPT, CATEGORY_THRESHOLDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', default='0:20,3640:3700,4800:4850', help='Increasing comma-separated indices or start:end ranges')
    parser.add_argument('--short-side', type=int, default=640)
    args = parser.parse_args()
    frames=[]
    for part in args.frames.split(','):
        if ':' in part:
            a,b=part.split(':'); frames.extend(range(int(a),int(b)))
        else:
            frames.append(int(part))
    if frames != sorted(set(frames)):
        parser.error('frame indices must increase without repetition')
    camera=json.loads((args.dataset/'camera_info.json').read_text())
    k=np.asarray(camera['intrinsics'])
    timestamps=json.loads((args.dataset/'timestamps.json').read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    perception=SafetyPerception(detector_short_side=args.short_side)
    startup=time.perf_counter()-started
    rows=[]; categories=Counter()
    with (args.output/'observations.ndjson').open('w') as log:
        for frame in frames:
            rgb_path=args.dataset/'rgb'/f'{frame:06d}.png'
            depth_path=args.dataset/'depth'/f'{frame:06d}.npy'
            rgb=np.asarray(Image.open(rgb_path).convert('RGB'))
            depth=np.load(depth_path)
            result=perception.process(rgb,frame,timestamps[frame],depth=depth,camera_intrinsics=k)
            rows.append(result)
            for observation in result['observations']:
                observation['evidence'].update(rgb_path=str(rgb_path),depth_path=str(depth_path))
                categories[observation['category']]+=1
            log.write(json.dumps(result)+'\n'); log.flush()
            if result['detector_ran'] and result['observations']:
                image=Image.fromarray(rgb); draw=ImageDraw.Draw(image)
                for observation in result['observations']:
                    box=observation['evidence']['bbox']
                    color='#e32f37' if observation['category'].startswith('fire_') else '#00a281'
                    draw.rectangle(box,outline=color,width=2)
                    draw.text((box[0],max(0,box[1]-12)),observation['category']+' '+observation['track_id'],fill=color)
                image.save(args.output/f'frame-{frame:06d}.jpg')
            print(frame,round(result['timings']['total_ms'],1),result['detector_ran'],[(o['category'],round(o['evidence']['detector_score'],3)) for o in result['observations']],flush=True)
    steady=rows[3:]
    timing=lambda key: [row['timings'][key] for row in steady]
    summary=dict(frames=len(rows),startup_s=startup,mean_ms=float(np.mean(timing('total_ms'))),
        p95_ms=float(np.quantile(timing('total_ms'),.95)),
        segmentation_mean_ms=float(np.mean(timing('segmentation_ms'))),tracking_mean_ms=float(np.mean(timing('tracking_ms'))),
        detector_call_mean_ms=float(np.mean([row['timings']['detector_ms'] for row in steady if row['detector_ran']])),
        observation_categories=dict(categories),prompt=PROMPT,category_score_gates=CATEGORY_THRESHOLDS,
        short_side=args.short_side,excluded_warmup_frames=3,
        limitations=['Sampled RGB-D inference only; excludes localization, persistence, HTTP and decoding.',
                     'Model labels and local tracking links unverified; no labeled precision/recall benchmark.',
                     'Sample ranges contain gaps and changed visual context; no offline pose or caption is read.'])
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print('SUMMARY',json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
