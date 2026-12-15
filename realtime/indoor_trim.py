"""Find confidently indoor prefixes and suffixes in a complete RGB recording."""

from __future__ import annotations

import math
import time
from bisect import bisect_left, bisect_right
from itertools import pairwise
from pathlib import Path

import numpy as np
from memory_visual import Clip

SEARCH_SECONDS = 90
SAMPLE_SECONDS = 1

# Each group contrasts where the camera is, including when a window fills the image.
INDOOR = (
    "an indoor scene inside a building lobby",
    "a photo inside a building with an indoor floor and ceiling",
    "a lobby reception area inside a glass building entrance",
    "a photo from inside a building looking outdoors through a glass door",
    "an indoor potted plant next to a window inside a building",
)
INDOOR_CLOSE = (
    "a photograph of a potted palm inside a building lobby against a grey stone wall",
    "an indoor tropical houseplant next to a wall mounted red fire safety cabinet",
    "an indoor office potted palm in front of a stone wall and fire extinguisher cabinet",
    "a potted palm in a building foyer beside an emergency cabinet",
    "an interior of a building lobby with large palm plants and indoor stone walls",
)
OUTDOOR = (
    "an outdoor scene in an open paved courtyard under the sky",
    "a photo taken outdoors on a sidewalk outside a building",
    "a plaza outside a glass building entrance",
    "an outdoor road or parking lot with trees",
    "a photo from outside the building at the entrance looking through a glass door",
)
OUTDOOR_CLOSE = (
    "a palm tree planted outside a building in an outdoor garden against a stone wall",
    "a close view of outdoor plants, a building exterior wall and a paved sidewalk",
)


def _edge_frames(timestamps: list[float], *, tail: bool) -> list[int]:
    edge = timestamps[-1] if tail else timestamps[0]
    duration = timestamps[-1] - timestamps[0]
    frames = []
    for offset in range(0, SEARCH_SECONDS + 1, SAMPLE_SECONDS):
        if offset > duration:
            break
        frame = (
            bisect_left(timestamps, edge - offset)
            if tail
            else bisect_right(timestamps, edge + offset) - 1
        )
        if not frames or frame != frames[-1]:
            frames.append(frame)
    return frames


def _classify_scores(scores: np.ndarray) -> list[dict]:
    """Use cosine score margins as evidence, without interpreting them as probabilities."""
    group_sizes = (len(INDOOR), len(INDOOR_CLOSE), len(OUTDOOR), len(OUTDOOR_CLOSE))
    indoor, interior_detail, outdoor, exterior_detail = np.split(
        scores, np.cumsum(group_sizes)[:-1], axis=1
    )
    general = indoor.mean(axis=1) - outdoor.mean(axis=1)
    detail = interior_detail.mean(axis=1) - exterior_detail.mean(axis=1)
    strongest = np.maximum(
        indoor.max(axis=1), interior_detail.max(axis=1)
    ) - np.maximum(outdoor.max(axis=1), exterior_detail.max(axis=1))
    rows = []
    for g, d, s in zip(general, detail, strongest):
        label = "uncertain"
        if (g >= 0.008 and s >= -0.012) or (d >= 0.006 and s >= 0.012):
            label = "indoor"
        elif g <= -0.008 and s <= -0.010:
            label = "outdoor"
        rows.append(
            {
                "label": label,
                "general_margin": round(float(g), 5),
                "detail_margin": round(float(d), 5),
                "strongest_margin": round(float(s), 5),
            }
        )
    return rows


def _edge_transition(samples: list[dict]) -> dict:
    """Work from the outside edge inward. Preserve ambiguous doorway views."""
    if len(samples) < 6:
        return {"status": "insufficient_samples"}
    labels = [row["label"] for row in samples]
    leading = labels[:4]
    if labels[0] == "outdoor" and leading.count("outdoor") >= 2:
        return {"status": "already_outdoor"}
    if leading.count("indoor") < 2 or "outdoor" in leading:
        return {"status": "edge_uncertain"}

    last_indoor = None
    for i, label in enumerate(labels):
        if label == "indoor":
            last_indoor = samples[i]["frame"]
        window = labels[i : i + 4]
        if (
            label == "outdoor"
            and last_indoor is not None
            and len(window) == 4
            and window.count("outdoor") >= 3
            and "indoor" not in window
        ):
            return {
                "status": "trimmed",
                "last_indoor_frame": last_indoor,
                "first_outdoor_frame": samples[i]["frame"],
                "confirmed_through_frame": samples[i + 3]["frame"],
            }
    return {"status": "outdoor_transition_not_found"}


def detect_outdoor_range(dataset: Path, timestamps, device: str) -> dict:
    """Return the original frame interval and the evidence for any terminal trims."""
    started = time.perf_counter()
    times = [float(ts) for ts in timestamps]
    report = {
        "start_frame": 0,
        "end_frame_exclusive": len(times),
        "method": "clip_terminal_scene",
        "status": "unchanged",
        "search_seconds_per_edge": SEARCH_SECONDS,
        "sample_seconds": SAMPLE_SECONDS,
    }

    def finish():
        report["elapsed_s"] = round(time.perf_counter() - started, 3)
        return report

    if (
        not times
        or not all(map(math.isfinite, times))
        or any(a > b for a, b in pairwise(times))
    ):
        report["head"] = report["tail"] = {"status": "invalid_timestamps"}
        return finish()
    head_frames = _edge_frames(times, tail=False)
    tail_frames = _edge_frames(times, tail=True)
    if min(len(head_frames), len(tail_frames)) < 6:
        report["head"] = report["tail"] = {"status": "insufficient_samples"}
        return finish()

    try:
        import torch

        classifier_device = (
            "cpu"
            if device.startswith("cuda") and not torch.cuda.is_available()
            else device
        )
        clip = Clip(classifier_device)
        prompt_vectors = np.stack(
            [
                clip.encode(text=prompt)[0]
                for prompt in (*INDOOR, *INDOOR_CLOSE, *OUTDOOR, *OUTDOOR_CLOSE)
            ]
        )
    except (ImportError, OSError, RuntimeError) as exc:
        report["head"] = report["tail"] = {
            "status": "classifier_unavailable",
            "reason": str(exc),
        }
        return finish()

    def scan(frames):
        samples = []
        try:
            for position in range(0, len(frames), 16):
                batch = frames[position : position + 16]
                images = [
                    clip.image(dataset / "rgb" / f"{frame:06d}.png") for frame in batch
                ]
                scores = clip.encode(images=images) @ prompt_vectors.T
                samples.extend(
                    {"frame": frame, **evidence}
                    for frame, evidence in zip(batch, _classify_scores(scores))
                )
                result = _edge_transition(samples)
                if result["status"] in {"trimmed", "already_outdoor", "edge_uncertain"}:
                    return {**result, "samples": samples}
        except (OSError, RuntimeError) as exc:
            return {
                "status": "evidence_unavailable",
                "reason": str(exc),
                "samples": samples,
            }
        return {**_edge_transition(samples), "samples": samples}

    head = report["head"] = scan(head_frames)
    tail = report["tail"] = scan(tail_frames)
    start = head.get("last_indoor_frame", -1) + 1
    end = tail.get("last_indoor_frame", len(times))
    if start >= end:
        report["status"] = "unclear_overlap"
    elif start > 0 or end < len(times):
        report.update(start_frame=start, end_frame_exclusive=end, status="trimmed")
    return finish()
