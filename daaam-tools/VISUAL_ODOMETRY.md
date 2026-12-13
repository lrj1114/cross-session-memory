# Camera-only RGB-D odometry baseline

This supersedes the earlier camera=body approximation for the samples produced
by `rgbd_vo.py`. It reads only the RealSense bag: no lidar point clouds, no
`lidar/trajectory.csv`, and no assumed body-to-camera transform.

## Method and coordinates

1. Librealsense synchronizes color/depth and aligns depth to color.
2. Shi–Tomasi features are tracked with pyramidal LK; forward/backward checks
   reject inconsistent matches. ORB descriptor matching is a fallback.
3. Previous-frame pixel/depth samples are deprojected with the SDK, respecting
   the actual inverse Brown–Conrady calibration. Current pixels are converted
   to normalized rays with the same calibration.
4. OpenCV PnP/RANSAC followed by LM estimates `T_current_previous`.
5. Camera poses accumulate as `T_world_current = T_world_previous @ inverse(T_current_previous)`.

All translations are in metres. World is the first camera's optical frame
(x right, y down, z forward), not a gravity-aligned robot frame.

References:
- https://docs.opencv.org/4.12.0/d9/d0c/group__calib3d.html
- https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0

## Run

Environment: `/home/jialianzheng/.venvs/daaam-probe`.

```bash
~/.venvs/daaam-probe/bin/python ~/daaam-tools/rgbd_vo.py \
  --bag ~/daaam-probe/realsense-vo-61s.bag \
  --output ~/daaam-probe/my-new-vo-run \
  --stride 1 --max-frames 1800

~/.venvs/daaam-probe/bin/python ~/daaam-tools/test_vo_geometry.py
~/.venvs/daaam-probe/bin/python ~/daaam-tools/plot_vo.py ~/daaam-probe/my-new-vo-run
```

The output directory must be new. Original recordings and earlier sample
outputs are preserved. If tracking fails, the program exports the valid prefix
and returns exit code 2. It never fills missing camera poses with body poses
or silently treats tracking failure as zero camera motion.

## Outputs

- `trajectory.tum`: timestamp, tx ty tz qx qy qz qw; camera-to-world poses.
- `pose/poses.txt`: flattened 4x4 camera-to-world matrices for DAAAM.
- `rgb/`, `depth/`, `camera_info.json`: corresponding input samples, metres.
- `timestamps.json`: original global camera timestamps.
- `tracking.csv`: inlier counts, reprojection errors, estimated step sizes.
- `vo_report.json`: coverage, failure state and DAAAM loader verification.
- `trajectory.png`: visualization produced by `plot_vo.py`.

## Validation and limits

Synthetic planar-translation tests check metric scale and pose inversion for
both matching methods. Blank images must be rejected. Real-data acceptance
depends on correspondence counts, inlier ratio, forward/backward consistency,
RANSAC reprojection threshold and motion plausibility.

The initial 100-frame / 9.91-second test completed. A 10 Hz extended test
tracked 22.12 seconds before stopping on insufficient matches; the original
30 Hz sequence completed 1,800 frames covering 60.03 seconds without tracking
loss in `~/daaam-probe/vo-60s-30fps`. It estimated 38.15 m of travelled path
and 22.59 m net displacement; these are estimates, not ground-truth measurements.
Median reprojection residual was 0.14 px and DAAAM loader verification passed.
See each run's report
for its actual coverage; these runs are not full-recording trajectories.

This baseline has no loop closure, global bundle adjustment or ground-truth
accuracy measurement. Low reprojection residuals do not establish trajectory
accuracy. People, reflections and low-texture surfaces can cause drift or loss.
For the full approximately ten-minute sequence, a mature RGB-D SLAM system
with relocalization/loop closure should be evaluated before using the trajectory
for a final map. IMU data is present but is not fused by this implementation.

The exported images retain lens distortion; SDK deprojection accounts for it
inside VO, but a pinhole-only mapping backend still needs image/depth
rectification. DAAAM's simple image loader also assumes uniform fps; original
timestamps are retained separately for a proper timestamp-aware integration.
