#!/usr/bin/env python3
"""Encode every exported RGB source exactly once for browser-clock playback.

The MP4 uses the source's average cadence. Individual sensor timestamp jitter
remains in the receipt's mapping; the viewer never assumes frame = time * 10.
No model, localization or memory ingestion is performed here.
"""
import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess


def build(raw, *, crf=23):
    raw = Path(raw).resolve()
    config = json.loads((raw/'comparison.json').read_text())
    source = Path(config['source_dataset']).resolve()
    timestamps = [float(t) for t in json.loads((source/'timestamps.json').read_text())]
    if len(timestamps) < 2 or any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError('Need strictly increasing source timestamps')
    cadence = Fraction((len(timestamps)-1)/(timestamps[-1]-timestamps[0])).limit_denominator(1_000_000)
    output = raw/'comparison-playback.mp4'
    temporary = output.with_name('comparison-playback.pending.mp4')
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
        '-framerate', str(cadence.numerator)+'/'+str(cadence.denominator),
        '-start_number', '0', '-i', str(source/'rgb'/'%06d.png'),
        '-frames:v', str(len(timestamps)), '-an', '-c:v', 'libx264',
        '-preset', 'veryfast', '-crf', str(crf), '-threads', '4',
        '-pix_fmt', 'yuv420p', '-g', '50', '-bf', '0', '-vsync', '0',
        '-video_track_timescale', '1000000', '-movflags', '+faststart', str(temporary)]
    subprocess.run(command, check=True)
    probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error',
        '-select_streams', 'v:0', '-show_frames', '-show_streams', '-show_format',
        '-show_entries', 'frame=best_effort_timestamp_time,pkt_duration_time:stream=width,height,nb_frames:format=duration,size',
        '-of', 'json', str(temporary)]))
    encoded = probe['frames']
    if len(encoded) != len(timestamps):
        raise ValueError(f'Encoded {len(encoded)} frames for {len(timestamps)} sources')
    pts = [float(row['best_effort_timestamp_time']) for row in encoded]
    if any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError('Encoded presentation timestamps are not ordered')
    duration = float(probe['format']['duration'])
    mapping = [dict(frame_id=i, source_time_s=at-timestamps[0], video_time_s=pts[i],
                    video_end_time_s=pts[i+1] if i+1 < len(pts) else duration)
               for i, at in enumerate(timestamps)]
    temporary.replace(output)
    receipt = dict(session_id=config['session_id'], generated_at=datetime.now(timezone.utc).isoformat(),
        video_path=str(output), source_dataset=str(source), source_frames=len(timestamps),
        encoded_frames=len(encoded), source_duration_s=timestamps[-1]-timestamps[0],
        duration=duration, width=probe['streams'][0]['width'], height=probe['streams'][0]['height'],
        bytes=output.stat().st_size, sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        source_timestamps_sha256=hashlib.sha256((source/'timestamps.json').read_bytes()).hexdigest(),
        frame_alignment='one_exported_png_per_encoded_frame_in_source_order',
        exact_source_alignment=True, cadence_mode='constant_average_source_cadence',
        note='Frame identity is exact. Source capture times and encoded video PTS are mapped separately; sensor interval jitter is not discarded from the source timeline.',
        encoder_command=command, frames=mapping)
    path = raw/'comparison-video.json'
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n')
    pending.replace(path)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=Path('artifacts/online/raw-stream'))
    parser.add_argument('--crf', type=int, default=23)
    args = parser.parse_args()
    result = build(args.folder, crf=args.crf)
    print(json.dumps({k: result[k] for k in ('video_path', 'source_frames', 'encoded_frames', 'duration', 'bytes')}))
