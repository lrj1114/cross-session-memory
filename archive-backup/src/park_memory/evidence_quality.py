"""Conservative pixel evidence gate, independent of captions and identity.

Passing these checks only means the crop is usable for inspection. It does not
validate the model's object class. Raw evidence is retained for audit.
"""
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from PIL import Image

POLICY = 'crop_evidence_v1'
LABELS = {
    'invalid_box': '目标框无效或超出原图',
    'insufficient_resolution': '目标裁剪像素过少，无法可靠核对',
    'thin_fragment': '目标框过细，疑似物体碎片',
    'dark_low_information': '目标裁剪过暗且缺少可辨细节',
    'bright_low_information': '目标裁剪过曝且缺少可辨细节',
    'source_unavailable': '原始图片暂不可读取，质量待核对',
    'box_unavailable': '没有保存目标框，无法核对裁剪质量',
}


def assess_crop(rgb, box):
    if box is None:
        return decision('unassessed', ['box_unavailable'])
    image = np.asarray(rgb)
    height, width = image.shape[:2]
    try:
        x1, y1, x2, y2 = map(float, box)
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise ValueError('nonfinite box')
        x1, y1 = max(0, math.floor(x1)), max(0, math.floor(y1))
        x2, y2 = min(width, math.ceil(x2)), min(height, math.ceil(y2))
        if x2 <= x1 or y2 <= y1:
            raise ValueError('empty box')
    except (TypeError, ValueError, OverflowError):
        return decision('rejected', ['invalid_box'])
    crop = Image.fromarray(image[y1:y2, x1:x2].astype('uint8')).convert('L')
    gray = np.asarray(crop, dtype=float)
    low, high = np.percentile(gray, [5, 95])
    area = (x2-x1)*(y2-y1)
    min_area = max(16., 256.*width*height/(640*360))
    min_side = max(2., 6.*min(width/640., height/360.))
    reasons = []
    if area < min_area:
        reasons.append('insufficient_resolution')
    short_side = min(x2-x1, y2-y1)
    if short_side < min_side or (max(x2-x1, y2-y1)/short_side > 18 and short_side < 2*min_side):
        reasons.append('thin_fragment')
    if gray.mean() < 40 and high-low < 18:
        reasons.append('dark_low_information')
    if gray.mean() > 245 and high-low < 8:
        reasons.append('bright_low_information')
    return decision('rejected' if reasons else 'accepted', reasons, dict(
        crop_width=x2-x1, crop_height=y2-y1, crop_area=area,
        image_width=width, image_height=height, mean_luminance=round(float(gray.mean()), 3),
        luminance_p95_p05=round(float(high-low), 3), min_crop_area=round(min_area, 3),
        min_crop_side=round(min_side, 3)))


def decision(status, reasons, metrics=None):
    return dict(policy=POLICY, status=status, reasons=reasons,
        explanation='；'.join(LABELS[r] for r in reasons) if reasons else '裁剪通过基本像素质量检查；类别与实物身份仍待核实',
        metrics=metrics or {}, semantic_correctness_verified=False)


@lru_cache(maxsize=8192)
def _file_crop(path, mtime, box):
    return assess_crop(_image_pixels(path,mtime), box)


@lru_cache(maxsize=4)
def _image_pixels(path,mtime):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'))


def assess_evidence(evidence, evidence_dir=None):
    box = evidence.get('bbox_xyxy') or evidence.get('bbox')
    if box is None:
        return decision('unassessed', ['box_unavailable'])
    try:
        if len(box)!=4 or not all(math.isfinite(float(v)) for v in box) or box[2]<=box[0] or box[3]<=box[1]:
            return decision('rejected', ['invalid_box'])
    except (ValueError, TypeError):
        return decision('rejected', ['invalid_box'])
    key = evidence.get('sha256', '')
    path = (Path(evidence_dir)/(key+'.jpg') if evidence_dir is not None
            and len(key) == 64 and all(c in '0123456789abcdef' for c in key)
            else Path(evidence.get('rgb_path') or '/nonexistent'))
    try:
        return _file_crop(str(path), path.stat().st_mtime_ns, tuple(box))
    except (OSError, TypeError, ValueError):
        return decision('unassessed', ['source_unavailable'])
