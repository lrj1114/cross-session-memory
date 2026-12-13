"""Input contract regressions: timestamp mispairing, invalid poses, missing data."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

spec = importlib.util.spec_from_file_location('preprocessing_dataset', Path(__file__).resolve().parents[1]/'dataset.py')
dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset)


class DatasetContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rgbd = self.root/'rgbd'
        for name in ('rgb', 'depth'):
            (self.rgbd/name).mkdir(parents=True)
        self.times = [1786605961.0, 1786605961.1, 1786605961.2]
        (self.rgbd/'timestamps.json').write_text(json.dumps(self.times))
        (self.rgbd/'camera_info.json').write_text(json.dumps({
            'width': 4, 'height': 3, 'intrinsics': [[2, 0, 2], [0, 2, 1], [0, 0, 1]],
            'distortion_model': 'none', 'distortion': [0]*5}))
        for i in range(3):
            Image.new('RGB', (4, 3)).save(self.rgbd/'rgb'/f'{i:06d}.png')
            np.save(self.rgbd/'depth'/f'{i:06d}.npy', np.ones((3, 4), np.float32))
        self.pose_file = self.root/'poses.txt'
        np.savetxt(self.pose_file, np.tile(np.eye(4), (3, 1, 1)).reshape(3, 16))

    def test_assemble_without_custom_motion_masks(self):
        output = self.root/'dataset'
        report = dataset.assemble(self.rgbd, self.pose_file, self.rgbd/'timestamps.json', output, 'fixture')
        self.assertFalse(report['motion_masks_required'])
        self.assertFalse(report['independent_accuracy_verified'])
        self.assertTrue((output/'rgb').is_symlink())
        self.assertEqual(dataset.check(output)['frames'], 3)

    def test_equal_counts_with_wrong_epoch_timestamps_are_rejected(self):
        wrong = self.root/'wrong-times.json'
        wrong.write_text(json.dumps([t+.01 for t in self.times]))
        output = self.root/'dataset'
        with self.assertRaisesRegex(ValueError, 'Pose timestamps'):
            dataset.assemble(self.rgbd, self.pose_file, wrong, output, 'fixture')
        self.assertFalse(output.exists())

    def test_reflected_coordinate_frame_is_rejected(self):
        poses = np.tile(np.eye(4), (3, 1, 1))
        poses[1, 0, 0] = -1
        np.savetxt(self.pose_file, poses.reshape(3, 16))
        with self.assertRaisesRegex(ValueError, 'SE\\(3\\)'):
            dataset.check(self.rgbd, self.pose_file)

    def test_missing_middle_frame_is_rejected(self):
        (self.rgbd/'depth/000001.npy').unlink()
        with self.assertRaises(FileNotFoundError):
            dataset.check(self.rgbd, self.pose_file)


if __name__ == '__main__':
    unittest.main()
