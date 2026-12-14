"""Check the official Hydra binding and configuration on five recorded frames."""
import sys
from pathlib import Path
import numpy as np

from daaam.datasets.loaders.image_sequence import ImageSequenceDataset
from daaam.hydra.integration import HydraIntegration

root = Path(sys.argv[1]).resolve(strict=True)
labels = root.parents[1] / 'first-session/config'
output = root / 'rebuilt-native-probe'
output.mkdir(exist_ok=False)
sequence = ImageSequenceDataset(root / 'input', {'fps': 9.987936285680947}, depth_scale=1, compute_velocities=False)
first = sequence[0]
k = first.camera_info['intrinsics']
height, width = first.depth_image.shape
hydra = HydraIntegration(str(root / 'official-hydra.yaml'), str(labels / 'labels-8192.yaml'), str(labels / 'labels-8192.csv'), output_dir=output)
assert hydra.initialize_pipeline(dict(width=width, height=height, fx=k[0][0], fy=k[1][1], cx=k[0][2], cy=k[1][2], min_range=0.25, max_range=8.0))
for index in range(5):
    frame = sequence[index]
    labels = np.zeros((height, width), dtype=np.int32)
    successful = hydra.process_frame(frame.timestamp, frame.rgb_image, frame.depth_image, labels, frame.transform)
    print(f'Frame {index}: accepted={successful}', flush=True)
    assert successful
assert hydra.save_results()
print('Official native probe completed', flush=True)
