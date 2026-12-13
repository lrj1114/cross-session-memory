#!/usr/bin/env python3
"""Benchmark GroundingDINO + SAM2 (OpenVocabularySAM2) on hard Phase 1 frames and render visual previews."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from object_quality import MAPPING_VOCABULARY, OpenVocabularySAM2

DATASET_RGB = ROOT / "new-system/261130/dataset-1280x720/rgb"
GDINO_DIR = ROOT / "daaam-runtime/models/grounding-dino-tiny"
SAM2_WEIGHTS = ROOT / "daaam-runtime/models/sam2/sam2.1_b.pt"
OUT_DIR = HERE / "verification/gdino-sam2-preview"

FRAMES = [
    (8859, "女士坐长椅（验证整把长椅不截半 + 人分流事件）"),
    (8830, "绿叶丛 308128（验证不切灌木/草叶伪物体）"),
    (2680, "消防柜/柜箱 307202（验证整柜不拆碎）"),
    (1860, "蓝色A字停车牌+井盖 003708（验证不误识成石长椅）"),
    (1546, "停车场整车 307098（验证整车不拆车灯/轮胎）"),
]

PALETTE = [
    (34, 197, 94),    # green
    (59, 130, 246),   # blue
    (249, 115, 22),   # orange
    (236, 72, 153),   # pink
    (20, 184, 166),   # teal
    (234, 179, 8),    # yellow
    (14, 165, 233),   # sky
    (239, 68, 68),    # red
]


def draw_result(rgb: np.ndarray, res: dict, frame_idx: int, title: str, elapsed_ms: float) -> Image.Image:
    base = rgb.astype(np.float32).copy()
    objs = res["objects"]
    humans = res["humans"]

    # Overlay translucent SAM2 masks for non-human objects
    for i, obj in enumerate(objs):
        mask = obj["mask"]
        color = np.array(PALETTE[i % len(PALETTE)], dtype=np.float32)
        base[mask] = base[mask] * 0.55 + color * 0.45

    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        font = font_sm = ImageFont.load_default()

    # Draw object boxes & labels
    for i, obj in enumerate(objs):
        x0, y0, x1, y1 = obj["bbox_xyxy"]
        col = PALETTE[i % len(PALETTE)]
        draw.rectangle([x0, y0, x1, y1], outline=col, width=3)
        tag = f"{obj['class_name']} ({obj['mobility'][:5]}, {obj['confidence']:.2f})"
        tb = draw.textbbox((x0, max(0, y0 - 22)), tag, font=font_sm)
        draw.rectangle([tb[0] - 3, tb[1] - 2, tb[2] + 3, tb[3] + 2], fill=col)
        draw.text((x0, max(0, y0 - 22)), tag, fill=(255, 255, 255), font=font_sm)

    # Draw human boxes in bright purple (Event Memory branch)
    for h in humans:
        x0, y0, x1, y1 = h["bbox_xyxy"]
        pcol = (168, 85, 247)
        draw.rectangle([x0, y0, x1, y1], outline=pcol, width=4)
        tag = f"PERSON -> Event ({h['confidence']:.2f})"
        tb = draw.textbbox((x0, max(0, y0 - 22)), tag, font=font_sm)
        draw.rectangle([tb[0] - 3, tb[1] - 2, tb[2] + 3, tb[3] + 2], fill=pcol)
        draw.text((x0, max(0, y0 - 22)), tag, fill=(255, 255, 255), font=font_sm)

    # Top banner
    banner = f"Frame {frame_idx} | GroundingDINO + SAM2.1-B | Objects: {len(objs)} | Humans->Event: {len(humans)} | {elapsed_ms:.0f} ms"
    draw.rectangle([0, 0, im.width, 32], fill=(20, 42, 52))
    draw.text((10, 7), banner, fill=(255, 255, 255), font=font)
    return im


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pipe = OpenVocabularySAM2(GDINO_DIR, SAM2_WEIGHTS, device="cuda:0", confidence=0.35)
    pipe.warmup()
    summary = []
    rendered = []

    for idx, (frame_idx, desc) in enumerate(FRAMES):
        rgb_path = DATASET_RGB / f"{frame_idx:06d}.png"
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        t0 = time.perf_counter()
        res = pipe.detect_instances(
            rgb,
            vocabulary=MAPPING_VOCABULARY,
            cross_class_nms_iou=0.6,
            max_box_area_ratio=0.45,
            subtract_humans=True,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        vis = draw_result(rgb, res, frame_idx, desc, dt_ms)
        out_png = OUT_DIR / f"frame_{frame_idx:06d}_gdino_sam2.png"
        vis.save(out_png)
        rendered.append((frame_idx, vis))
        item = {
            "frame": frame_idx,
            "scene": desc,
            "elapsed_ms": round(dt_ms, 1),
            "objects": [
                {
                    "class_name": o["class_name"],
                    "mobility": o["mobility"],
                    "confidence": round(o["confidence"], 3),
                    "bbox_xyxy": o["bbox_xyxy"],
                    "mask_px": int(np.count_nonzero(o["mask"])),
                }
                for o in res["objects"]
            ],
            "humans": [
                {
                    "class_name": h["class_name"],
                    "confidence": round(h["confidence"], 3),
                    "bbox_xyxy": h["bbox_xyxy"],
                }
                for h in res["humans"]
            ],
            "image": str(out_png),
        }
        summary.append(item)
        print(
            f"[Frame {frame_idx}] {dt_ms:.0f} ms | objs={len(item['objects'])} "
            f"({[o['class_name'] for o in item['objects']]}) | humans={len(item['humans'])}",
            flush=True,
        )

    # Also build a 2x3 contact sheet for quick visual review
    tw, th = 640, 360
    sheet = Image.new("RGB", (tw * 2, th * 3), (240, 244, 242))
    for k, (_, vis) in enumerate(rendered):
        r, c = divmod(k, 2)
        sheet.paste(vis.resize((tw, th), Image.Resampling.LANCZOS), (c * tw, r * th))
    sheet_path = OUT_DIR / "gdino_sam2_5frames_overview.jpg"
    sheet.save(sheet_path, quality=90)

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved overview:", sheet_path)


if __name__ == "__main__":
    main()
