"""Recreate local review clips without touching the source recordings."""

import json
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = HERE.parents[4] / "data/original-recordings"


def export(clip):
    source = SOURCES / clip["session"] / "realsense.mp4"
    dest = HERE / (clip["id"] + ".mp4")
    duration = clip["end"] - clip["start"]
    if dest.exists():
        return
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        path = Path(tmp) / dest.name
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-threads",
                "2",
                "-ss",
                str(clip["start"]),
                "-i",
                str(source),
                "-an",
                "-t",
                str(duration),
                "-map",
                "0:v:0",
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-preset",
                "veryfast",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            check=True,
        )
        meta = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-loglevel",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_frames,width,height",
                    "-of",
                    "json",
                    str(path),
                ]
            )
        )["streams"][0]
        if int(meta["nb_frames"]) != 30 * duration or (
            meta["width"],
            meta["height"],
        ) != (1280, 720):
            raise ValueError(f"Unexpected recording format or truncated clip: {source}")
        path.rename(dest)


if __name__ == "__main__":
    for row in json.loads((HERE / "clips.json").read_text()):
        export(row)
