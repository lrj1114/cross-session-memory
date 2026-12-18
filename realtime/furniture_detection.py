"""Furniture proposals from the detector already in the loop and sparse open-vocabulary views."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

COCO_ROLES = {56: "chair", 60: "table"}
PROMPT = "office chair . folding table . gray table on wheels . desk . table . shelf ."


class FurnitureDetector:
    """Run a phrase detector only during a likely furniture encounter."""

    def __init__(self, model_dir, device, interval=8):
        self.device = device
        self.directory = Path(model_dir) / "grounding-dino-tiny"
        self.model = None
        self.processor = None
        self.interval = interval
        self.wait = 0

    def load(self):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(self.directory, local_files_only=True)
        self.model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(self.directory, local_files_only=True)
            .to(self.device)
            .eval()
        )

    def proposals(self, rgb, *, fast=False):
        import torch

        if self.model is None:
            self.load()
        h, w = rgb.shape[:2]
        image = Image.fromarray(rgb).resize((960, 540), Image.Resampling.BILINEAR)
        inputs = self.processor(images=image, text=PROMPT, return_tensors="pt", do_resize=not fast).to(self.device)
        with (
            torch.inference_mode(),
            torch.amp.autocast("cuda", dtype=torch.float16, enabled=str(self.device).startswith("cuda")),
        ):
            out = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            out, inputs["input_ids"], threshold=0.20, text_threshold=0.14, target_sizes=[(h, w)]
        )[0]
        boxes = results["boxes"].detach().cpu().numpy()
        scores = results["scores"].detach().cpu().numpy()
        furniture = []
        for box, score, label in zip(boxes, scores, results["text_labels"]):
            words = set(label.lower().split())
            chair = "chair" in words
            table = bool({"desk", "table"} & words)
            if chair == table or "shelf" in words:
                continue
            box = np.clip(box, [0, 0, 0, 0], [w, h, w, h])
            if min(box[2] - box[0], box[3] - box[1]) < 0.045 * h:
                continue
            furniture.append(
                {
                    "cls": "furniture",
                    "instance_type": "chair" if chair else "table",
                    "box": box.tolist(),
                    "conf": float(score),
                    "source": "gdino_furniture",
                    "phrase": label,
                }
            )
        return furniture

    def online(self, rgb, detections):
        if self.wait:
            self.wait -= 1
            return []
        rows = [d for d in detections if d["cls"] == "furniture"]
        if not rows or not (any(d.get("instance_type") for d in rows) or len(rows) >= 2):
            return []
        self.wait = self.interval - 1
        return self.proposals(rgb, fast=True)
