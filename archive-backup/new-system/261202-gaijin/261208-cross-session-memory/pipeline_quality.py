"""Run the existing mapper with the reviewed vocabulary and depth-aware subpart gate."""
from contextvars import ContextVar
from pathlib import Path
import re
import sys

import numpy as np

PARENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PARENT))
import object_quality as quality

depth_for_frame = ContextVar("depth_for_frame", default=None)
legacy_suppress = quality.suppress_contained_label_boxes
legacy_detect = quality.detect_instances


def positive_depth(patch):
    valid = patch[np.isfinite(patch) & (patch > .25)]
    return float(np.median(valid)) if valid.size >= 16 else None


def suppress(objects, ioa_threshold=.75):
    rows = legacy_suppress(objects, ioa_threshold)
    depth = depth_for_frame.get()
    if depth is None:
        return rows
    benches = [r["bbox_xyxy"] for r in rows if r["class_name"] == "bench"]
    kept = []
    for row in rows:
        if row["class_name"] not in quality._LABEL_SUBPART_CLASSES:
            kept.append(row)
            continue
        x0,y0,x1,y1 = row["bbox_xyxy"]
        subpart = False
        for bx0,by0,bx1,by1 in benches:
            if not (bx0 < x0 < x1 < bx1 and by0 < y0 < y1 < by1):
                continue
            if (x1-x0)*(y1-y0) > .16*(bx1-bx0)*(by1-by0):
                continue
            a = positive_depth(depth[y0:y1, x0:x1])
            ring = depth[max(by0,y0-12):min(by1,y1+12), max(bx0,x0-12):min(bx1,x1+12)].copy()
            ty,tx = y0-max(by0,y0-12),x0-max(bx0,x0-12)
            ring[ty:ty+y1-y0,tx:tx+x1-x0] = 0
            b = positive_depth(ring)
            if a is not None and b is not None and abs(a-b) <= .13:
                subpart = True
                break
        if not subpart:
            kept.append(row)
    return kept


def detect(*args, **kwargs):
    token = depth_for_frame.set(kwargs.get("depth"))
    try:
        return legacy_detect(*args, **kwargs)
    finally:
        depth_for_frame.reset(token)


def main():
    quality._CLASSES["charging_station"] = re.compile(r"\b(?:electric vehicle charging station|ev charger|charging pedestal)\b|充电桩", re.I)
    quality.MAPPING_VOCABULARY += ("electric vehicle charging station", "EV charger")
    quality.KEY_FACILITIES = quality.KEY_FACILITIES | {"charging_station"}
    quality.suppress_contained_label_boxes = suppress
    quality.detect_instances = detect
    import pipeline_gdino_sam2
    pipeline_gdino_sam2.main()


if __name__ == "__main__":
    main()
