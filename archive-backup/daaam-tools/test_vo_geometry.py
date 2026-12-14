"""Check metric scale, pose direction and tracking-loss rejection on known input."""
import cv2
import numpy as np
import pyrealsense2 as rs
from rgbd_vo import estimate

cv2.setNumThreads(4)
cv2.setRNGSeed(0)
rng = np.random.default_rng(2)
image = cv2.GaussianBlur(rng.integers(0, 256, (480, 640), dtype=np.uint8), (3, 3), 0)
shift_px = 6.0
target = cv2.warpAffine(image, np.float32([[1, 0, shift_px], [0, 1, 0]]), (640, 480))
depth = np.full(image.shape, 2.0, dtype=np.float32)
intr = rs.intrinsics()
intr.width, intr.height = 640, 480
intr.fx = intr.fy = 500
intr.ppx, intr.ppy = 320, 240
intr.model = rs.distortion.none
intr.coeffs = [0.0]*5
for method in ('lk', 'orb'):
    delta, stats = estimate(image, target, depth, intr, 0.1, method)
    expected = shift_px*2.0/500
    assert abs(delta[0, 3]-expected) < 0.002, (method, delta)
    assert np.linalg.norm(delta[1:3, 3]) < 0.002
    assert np.linalg.norm(delta[:3, :3]-np.eye(3)) < 0.003
    world_camera = np.linalg.inv(delta)
    assert abs(world_camera[0, 3]+expected) < 0.002
    print(method, 'metric scale and camera-to-world direction: PASS', stats)
try:
    estimate(np.zeros_like(image), np.zeros_like(image), depth, intr, 0.1)
except RuntimeError:
    print('Blank image rejected: PASS')
else:
    raise AssertionError('Blank image incorrectly accepted')
