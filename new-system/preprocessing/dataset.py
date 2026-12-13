"""Assemble/check per-session inputs; no invented poses, time samples or motion masks."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read_geometry(rgbd, pose_file):
    times = np.asarray(json.loads((rgbd/'timestamps.json').read_text()), dtype=float)
    camera = json.loads((rgbd/'camera_info.json').read_text())
    poses = np.loadtxt(pose_file).reshape(-1, 4, 4)
    if times.ndim != 1 or not len(times) or len(times) != len(poses):
        raise ValueError('Pose/time counts differ or dataset is empty')
    if not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
        raise ValueError('Timestamps must be finite and strictly increasing')
    rotations = poses[:, :3, :3]
    if (not np.isfinite(poses).all()
            or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6, rtol=0)
            or not np.allclose(rotations.transpose(0, 2, 1)@rotations, np.eye(3), atol=1e-4, rtol=0)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-4, rtol=0)):
        raise ValueError('Poses must be finite camera-to-world SE(3) matrices')
    k = np.asarray(camera['intrinsics'], dtype=float)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError('Invalid camera intrinsics')
    if camera.get('distortion_model') not in ('none', 'distortion.none') or any(camera.get('distortion', [])):
        raise ValueError('This prepared-input interface requires rectified pinhole images')
    return times, camera, poses


def check(rgbd, pose_file=None):
    times, camera, poses = read_geometry(rgbd, pose_file or rgbd/'pose/poses.txt')
    width, height = int(camera['width']), int(camera['height'])
    if width <= 0 or height <= 0:
        raise ValueError('Invalid image dimensions')
    for i in range(len(times)):
        for part, suffix in [('rgb', 'png'), ('depth', 'npy')]:
            path = rgbd/part/f'{i:06d}.{suffix}'
            if not path.is_file():
                raise FileNotFoundError(path)
    samples = sorted({0, len(times)//2, len(times)-1})
    for i in samples:
        with Image.open(rgbd/'rgb'/f'{i:06d}.png') as im:
            size = im.size
        depth = np.load(rgbd/'depth'/f'{i:06d}.npy', allow_pickle=False)
        if (size != (width, height) or depth.shape != (height, width)
                or depth.dtype.kind != 'f' or not np.isfinite(depth).all() or (depth < 0).any()):
            raise ValueError(f'Invalid prepared RGB-D sample at frame {i}')
    return {'frames': len(times), 'width': width, 'height': height,
            'span_s': float(times[-1]-times[0]),
            'nominal_fps': float((len(times)-1)/(times[-1]-times[0])) if len(times) > 1 else None,
            'all_rgb_depth_paths_checked': True, 'finite_se3_and_times_checked': True,
            'image_depth_content_sample_frames': samples,
            'depth_unit_note': 'Metres required by contract; numerical values alone cannot prove physical units.',
            'motion_masks_required': False, 'independent_accuracy_verified': False}


def assemble(rgbd, pose_file, pose_timestamps, output, method):
    if output.exists():
        raise FileExistsError(output)
    summary = check(rgbd, pose_file)
    times = np.asarray(json.loads((rgbd/'timestamps.json').read_text()), dtype=float)
    pt = np.asarray(json.loads(pose_timestamps.read_text()), dtype=float)
    if pt.shape != times.shape or not np.isfinite(pt).all() or not np.allclose(pt, times, atol=1e-6, rtol=0):
        raise ValueError('Pose timestamps must match every RGB-D frame; refusing count-only matching')
    output.mkdir(parents=True)
    for name in ('rgb', 'depth', 'camera_info.json', 'timestamps.json'):
        (output/name).symlink_to((rgbd/name).resolve(), target_is_directory=(rgbd/name).is_dir())
    (output/'pose').mkdir()
    (output/'pose/poses.txt').symlink_to(pose_file.resolve())
    for name in ('frame-index.json', 'source-calibration.json', 'export-report.json'):
        if (rgbd/name).is_file():
            (output/name).symlink_to((rgbd/name).resolve())
    manifest = {**summary, 'session_id': rgbd.parent.name, 'source_rgbd': str(rgbd.resolve()),
                'source_poses': str(pose_file.resolve()), 'pose_timestamps': str(pose_timestamps.resolve()),
                'selected_pose_method': method, 'pose_timestamp_alignment_checked': True,
                'custom_motion_gate': False,
                'mapping_runner_note': 'For first-session mapping, generate motion masks for this dataset and pass both paths to the mapping runner.'}
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    c = sub.add_parser('check')
    c.add_argument('--dataset', type=Path, required=True)
    c.add_argument('--output', type=Path, help='Optional new JSON report path')
    a = sub.add_parser('assemble')
    a.add_argument('--rgbd', type=Path, required=True)
    a.add_argument('--poses', type=Path, required=True, help='Camera-to-world poses.txt')
    a.add_argument('--pose-timestamps', type=Path, required=True, help='One real timestamp per pose')
    a.add_argument('--pose-method', required=True, help='Provenance, e.g. droid or calibrated-external')
    a.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'assemble':
        report = assemble(args.rgbd, args.poses, args.pose_timestamps, args.output, args.pose_method)
    else:
        report = check(args.dataset)
        if args.output:
            with args.output.open('x') as handle:
                handle.write(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
