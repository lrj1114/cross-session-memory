"""Furniture proposals from the detector already in the loop and sparse open-vocabulary views."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

COCO_ROLES = {56: "chair", 60: "table"}
PROMPT = "office chair . folding table . gray table on wheels . desk . table . shelf ."
INPUT_SIZE = (960, 540)


class _OnlineInputs:
    """Reusable inputs for the single RGB image and fixed prompt used online."""

    def __init__(self, processor, device):
        import torch

        self.processor = processor
        self.device = device
        # With resize disabled this processor transforms each channel independently.
        # Ask it for all possible uint8 values, preserving its exact rounding and
        # tokenizer settings without normalizing and stacking a full image each time.
        ramp = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, :, None], (2, 256, 3))
        sample = processor(images=Image.fromarray(ramp), text=PROMPT, return_tensors="pt", do_resize=False)
        values = sample.pop("pixel_values")
        self.lut = np.ascontiguousarray(values[0, :, 0, :].T.numpy()[None])
        width, height = INPUT_SIZE
        # A single image with no explicit padding size has an all-valid mask.
        sample["pixel_mask"] = sample["pixel_mask"].new_ones((1, height, width))
        self.static = sample.to(device)
        self.interleaved = np.empty((height, width, 3), dtype=np.float32)
        self.pixels = torch.empty((1, 3, height, width), dtype=torch.float32, device="cpu")
        self.channels = tuple(self.pixels[0].numpy())

    def __call__(self, image):
        # The online detector consumes one frame synchronously before the next.
        cv2.LUT(np.asarray(image), self.lut, dst=self.interleaved)
        cv2.split(self.interleaved, self.channels)
        return {**self.static, "pixel_values": self.pixels.to(self.device)}


class FurnitureDetector:
    """Run a phrase detector only during a likely furniture encounter."""

    def __init__(self, model_dir, device, interval=8):
        self.device = device
        self.directory = Path(model_dir) / "grounding-dino-tiny"
        self.model = None
        self.processor = None
        self._online = None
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

    def _inputs(self, image, *, fast):
        if fast and image.mode == "RGB" and image.size == INPUT_SIZE:
            from transformers import GroundingDinoImageProcessor

            config = getattr(self.processor, "image_processor", None)
            if (
                type(config) is GroundingDinoImageProcessor
                and config.do_rescale
                and config.do_normalize
                and config.do_pad
                and config.pad_size is None
            ):
                if (
                    self._online is None
                    or self._online.processor is not self.processor
                    or self._online.device != self.device
                ):
                    self._online = _OnlineInputs(self.processor, self.device)
                return self._online(image)
        return self.processor(images=image, text=PROMPT, return_tensors="pt", do_resize=not fast).to(self.device)

    def proposals(self, rgb, *, fast=False):
        import torch

        if self.model is None:
            self.load()
        h, w = rgb.shape[:2]
        image = Image.fromarray(rgb).resize(INPUT_SIZE, Image.Resampling.BILINEAR)
        inputs = self._inputs(image, fast=fast)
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
