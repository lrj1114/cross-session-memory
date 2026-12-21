"""Check the online Grounding DINO inputs using a local vocabulary and no model weights."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from transformers import (
    BertTokenizer,
    GroundingDinoImageProcessor,
    GroundingDinoProcessor,
)

from furniture_detection import INPUT_SIZE, PROMPT, FurnitureDetector


class TestFurnitureInputs(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        vocab = Path(folder.name) / "vocab.txt"
        vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n" + "\n".join(sorted(set(PROMPT.split()))))
        self.tokenizer = BertTokenizer(vocab_file=str(vocab))
        self.detector = FurnitureDetector(folder.name, "cpu")
        self.detector.processor = GroundingDinoProcessor(GroundingDinoImageProcessor(), self.tokenizer)
        w, h = INPUT_SIZE
        rgb = np.random.default_rng(19).integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        self.image = Image.fromarray(rgb)

    def check_inputs(self, image, fast=True):
        reference = self.detector.processor(images=image, text=PROMPT, return_tensors="pt", do_resize=not fast)
        actual = self.detector._inputs(image, fast=fast)
        self.assertEqual(reference.keys(), actual.keys())
        for key, expected in reference.items():
            self.assertEqual(actual[key].dtype, expected.dtype, key)
            self.assertEqual(actual[key].stride(), expected.stride(), key)
            self.assertTrue(torch.equal(actual[key], expected), key)
        return actual

    def test_online_normalization_is_exact_across_frames_and_reuses_storage(self):
        first = self.check_inputs(self.image)
        white = Image.new("RGB", INPUT_SIZE, color="white")
        processor = self.detector.processor.image_processor
        with patch.object(processor, "preprocess", side_effect=AssertionError("repeated image preprocessing")):
            second = self.detector._inputs(white, fast=True)
        for key, value in first.items():
            self.assertEqual(value.data_ptr(), second[key].data_ptr(), key)
        self.check_inputs(white)
        self.check_inputs(self.image)

    def test_new_model_gets_its_own_normalization(self):
        self.check_inputs(self.image)
        other = GroundingDinoImageProcessor(image_mean=[0.15, 0.3, 0.4], image_std=[.18, .21, .19])
        self.detector.processor = GroundingDinoProcessor(other, self.tokenizer)
        self.check_inputs(self.image)

    def test_offline_resize_and_nonstandard_padding_keep_the_original_processor(self):
        self.check_inputs(self.image, fast=False)
        self.assertIsNone(self.detector._online)
        for cfg in (
            GroundingDinoImageProcessor(pad_size={"height": 548, "width": 980}),
            GroundingDinoImageProcessor(do_rescale=False, do_normalize=False),
            GroundingDinoImageProcessor(do_pad=False),
        ):
            self.detector.processor = GroundingDinoProcessor(cfg, self.tokenizer)
            self.check_inputs(self.image)
            self.assertIsNone(self.detector._online)
