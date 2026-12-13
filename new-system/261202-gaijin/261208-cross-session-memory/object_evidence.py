"""Validate framed RGB evidence and read append-only observation supplements."""

import json
import math
from numbers import Real

from PIL import Image


def validate_image_box(path, box):
    if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(
        isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
        for value in box
    ):
        return False
    left, top, right, bottom = box
    try:
        with Image.open(path) as image:
            width, height = image.size
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                return False
            image.verify()
            return True
    except (OSError, TypeError, ValueError):
        return False


def box_reviews(connection):
    if not connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='observation_box_reviews'"
    ).fetchone():
        return {}
    return {
        obs_id: (path, box, json.loads(details))
        for obs_id, path, box, details in connection.execute(
            "SELECT obs_id, source_frame_path, bbox_2d, details_json FROM observation_box_reviews"
        )
    }


def reviewed_observation(row, reviews):
    review = reviews.get(row["obs_id"])
    if review is None:
        return dict(row)
    path, box, details = review
    return {**dict(row), "source_frame_path": path, "bbox_2d": box, "box_review": details}
