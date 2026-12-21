"""RGB-D recording image decoding shared by the live stream and instance review."""
from pathlib import Path

import cv2
import numpy as np

try:
    from imagecodecs import SPNG, SpngError, spng_decode
except ImportError:
    spng_decode = None
else:
    if not SPNG.available:
        spng_decode = None


def load_color(rgb_path: Path):
    # The SDK exporter writes 8-bit RGB PNGs. libspng releases the GIL while
    # decoding, so the input worker can overlap with localization and tracking.
    if spng_decode is not None:
        try:
            rgb = spng_decode(rgb_path.read_bytes())
        except (SpngError, ValueError, OSError):
            pass
        else:
            if rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3:
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), rgb
    bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"missing RGB frame: {rgb_path}")
    return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
