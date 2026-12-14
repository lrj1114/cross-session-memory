#!/usr/bin/env python3
"""Make browser-compatible copies of the archived RealSense color recordings."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[3] / "data" / "original-recordings"
MEDIA = HERE / "media"
MANIFEST = HERE / "recordings.json"


def probe(path):
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=codec_name,width,height,pix_fmt,avg_frame_rate,nb_frames,duration,duration_ts,time_base",
        "-of", "json", str(path),
    ])
    stream, = json.loads(data)["streams"]
    return stream


def verified(source, video):
    return (
        video["codec_name"] == "h264"
        and video["pix_fmt"] == "yuv420p"
        and all(video[key] == source[key] for key in ("width", "height", "nb_frames"))
        and Fraction(video["avg_frame_rate"]) == Fraction(source["avg_frame_rate"])
        and int(video["duration_ts"]) * Fraction(video["time_base"])
        == int(source["duration_ts"]) * Fraction(source["time_base"])
    )


def encode(source_path):
    recording_id = source_path.parent.name
    source = probe(source_path)
    target = MEDIA / f"{recording_id}.mp4"
    needs_encoding = True
    if target.is_file():
        try:
            needs_encoding = not verified(source, probe(target))
        except (ValueError, KeyError, subprocess.CalledProcessError):
            pass
    if needs_encoding:
        with TemporaryDirectory(dir=MEDIA, prefix=f".{recording_id}-") as work:
            pending = Path(work) / target.name
            subprocess.run([
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-xerror", "-threads", "2", "-i", str(source_path), "-map", "0:v:0", "-an",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-threads", "4",
                "-pix_fmt", "yuv420p", "-g", "60", "-vsync", "0",
                "-movflags", "+faststart", str(pending),
            ], check=True)
            video = probe(pending)
            if not verified(source, video):
                raise ValueError(f"{recording_id} output metadata {video} differs from source {source}")
            pending.replace(target)
    return {
        "id": recording_id,
        "fps": float(Fraction(source["avg_frame_rate"])),
        "frames": int(source["nb_frames"]),
        "duration": float(source["duration"]),
    }


def publish_manifest(recordings):
    with TemporaryDirectory(dir=HERE, prefix=".video-manifest-") as work:
        pending = Path(work) / MANIFEST.name
        pending.write_text(json.dumps(recordings, indent=2) + "\n", encoding="utf-8")
        pending.replace(MANIFEST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4, help="maximum concurrent video encodes")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    sources = [
        path for path in sorted(SOURCE.glob("*/realsense.mp4"))
        if re.fullmatch(r"\d{8}_\d{6}", path.parent.name)
    ]
    if not sources:
        parser.error(f"no recordings found under {SOURCE}")
    priority = {"20260813_152548": 0, "20260827_151638": 1}
    sources.sort(key=lambda path: priority.get(path.parent.name, len(priority)))
    MEDIA.mkdir(exist_ok=True)
    fd = os.open(MEDIA, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        first_catalog = not MANIFEST.exists()
        with ThreadPoolExecutor(max_workers=args.jobs) as workers:
            jobs = {workers.submit(encode, path): path for path in sources}
            recordings = []
            failures = []
            for job in as_completed(jobs):
                try:
                    row = job.result()
                except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
                    failures.append(jobs[job])
                    print(f"{jobs[job].parent.name}: {error}", flush=True)
                    continue
                recordings.append(row)
                if first_catalog:
                    publish_manifest(sorted(recordings, key=lambda item: item["id"]))
                print(f"{len(recordings)}/{len(sources)} ready: {row['id']} ({row['frames']} frames)", flush=True)
            if not first_catalog and not failures:
                publish_manifest(sorted(recordings, key=lambda item: item["id"]))
    finally:
        os.close(fd)
    if failures:
        raise SystemExit(f"{len(failures)} recording(s) could not be encoded")


if __name__ == "__main__":
    main()
