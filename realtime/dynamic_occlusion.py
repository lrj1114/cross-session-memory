"""Short-lived guard for a bus so close that the detector loses its outline."""

from __future__ import annotations

import numpy as np
from dynamic_mask import dynamic_boxes


class DynamicBoxFilter:
    """One per sequential stream. A detection gap alone never creates a mask."""

    def __init__(self):
        self._last_frame = None
        self._last_time = None
        self._hold = 0

    def __call__(
        self,
        people,
        vehicles,
        width,
        height,
        *,
        depth=None,
        timestamp=None,
        frame_idx=None,
    ):
        if (
            self._last_frame is not None
            and frame_idx is not None
            and frame_idx != self._last_frame + 1
        ) or (
            self._last_time is not None
            and timestamp is not None
            and not 0 <= timestamp - self._last_time <= 0.5
        ):
            self._hold = 0
        self._last_frame, self._last_time = frame_idx, timestamp
        selected = dynamic_boxes(people, vehicles, width, height)
        if depth is None:
            self._hold = 0
            return selected

        # A large bus/truck crossing an image edge can become unrecognizable
        # at close range. Require independent metric evidence every frame.
        for vehicle in vehicles:
            if vehicle.get("class_name") not in ("bus", "truck"):
                continue
            boxes = dynamic_boxes([], [vehicle], width, height)
            if boxes:
                x, y, r, b = boxes[0]
                if (r - x) * (b - y) >= width * height / 3:
                    self._hold = 30
                    break
        if not self._hold:
            return selected
        self._hold -= 1
        samples = depth[::8, ::8]
        valid = np.isfinite(samples) & (samples > 0.4)
        near = np.count_nonzero(valid & (samples < 2.5))
        if near >= max(0.5 * samples.size, 0.7 * np.count_nonzero(valid)):
            # Depth supports the occlusion even if the side of the bus no
            # longer looks like a bus. No static motion estimate is reliable.
            return [(0, 0, width, height)]
        self._hold = min(self._hold, 2)
        return selected
