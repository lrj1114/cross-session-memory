#!/usr/bin/env python3
"""Drop-in wrapper around pipeline_261130.py that replaces FastSAM with GroundingDINO + SAM2.1-B."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SCRIPTS_261130 = PROJECT / "new-system/261130/scripts"

for p in (str(HERE), str(PROJECT / "src"), str(SCRIPTS_261130)):
    if p not in sys.path:
        sys.path.insert(0, p)

from object_quality import MAPPING_VOCABULARY, OpenVocabularySAM2, filter_human_event_boxes


class OpenVocabularySAM2Service:
    """DAAAM SegmentationService drop-in backed by GroundingDINO-tiny + SAM2.1-B."""

    def __init__(self, seg_config, logger=None):
        gdino_dir = Path(os.environ.get("GDINO_MODEL_DIR", PROJECT / "daaam-runtime/models/grounding-dino-tiny"))
        sam2_weights = Path(os.environ.get("SAM2_WEIGHTS", PROJECT / "daaam-runtime/models/sam2/sam2.1_b.pt"))
        conf = float(os.environ.get("GDINO_CONFIDENCE", "0.32"))
        humans_log = os.environ.get("GDINO_HUMANS_LOG", "")
        self.humans_log = Path(humans_log) if humans_log else None
        depth_dir_env = os.environ.get("GDINO_DEPTH_DIR", str(PROJECT / "new-system/261130/dataset-1280x720/depth"))
        self.depth_dir = Path(depth_dir_env) if depth_dir_env else None
        self.max_depth_m = float(os.environ.get("GDINO_MAX_DEPTH_M", "8.5"))
        self.logger = logger
        self.frame_idx = 0
        device = str(getattr(seg_config, "device", "cuda:0") or "cuda:0")
        self.pipe = OpenVocabularySAM2(gdino_dir, sam2_weights, device=device, confidence=conf)
        if self.logger:
            self.logger.info(
                f"OpenVocabularySAM2Service initialized: gdino={gdino_dir.name}, "
                f"sam2={sam2_weights.name}, conf={conf}, max_depth_m={self.max_depth_m}, device={device}"
            )

    def warmup(self):
        self.pipe.warmup()

    def _on_humans(self, humans):
        if self.humans_log and humans:
            clean = filter_human_event_boxes(humans)
            if not clean:
                return
            self.humans_log.parent.mkdir(parents=True, exist_ok=True)
            with self.humans_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"frame_index": self.frame_idx, "humans": clean}, ensure_ascii=False) + "\n")

    def segment(self, frame: np.ndarray):
        depth = None
        if self.depth_dir is not None and self.max_depth_m > 0:
            dp = self.depth_dir / f"{self.frame_idx:06d}.npy"
            if dp.is_file():
                depth = np.load(dp)
        dets, masks = self.pipe.segment(
            frame,
            on_humans=self._on_humans,
            vocabulary=MAPPING_VOCABULARY,
            cross_class_nms_iou=0.6,
            max_box_area_ratio=0.45,
            subtract_humans=True,
            depth=depth,
            max_depth_m=self.max_depth_m if depth is not None else None,
        )
        self.frame_idx += 1
        if len(dets):
            # Map calibrated GroundingDINO scores (>= conf) above BoT-SORT's new_track_thresh (0.7)
            # and keep tracking class-agnostic (cls=0) so label flicker never shatters a track.
            dets = dets.copy()
            dets[:, 4] = np.clip(0.75 + 0.24 * dets[:, 4], 0.75, 0.99)
            dets[:, 5] = 0.0
        # CRITICAL: orchestrator.py does `combined_mask[mask] = track_id`, which REQUIRES dtype=bool!
        return dets, [np.asarray(m, dtype=bool) for m in masks]


def main():
    import hydra_python  # noqa: F401 - load conda libjpeg/libtiff before cv2/PIL
    import daaam.pipeline.orchestrator as orch_mod

    orch_mod.SegmentationService = OpenVocabularySAM2Service
    import pipeline_261130

    pipeline_261130.main()


if __name__ == "__main__":
    main()
