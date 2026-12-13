"""Export native-size, consecutive RGB-D pairs; no pose estimation or temporal stride.

Default: replay to EOF. --max-frames explicitly limits a prefix for a smoke test.
Depth is aligned to color, rectified using SDK rays and converted to float32 metres.
"""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pyrealsense2 as rs


def intrinsics_dict(intr):
    return {'width': intr.width, 'height': intr.height,
            'intrinsics': [[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]],
            'distortion': list(intr.coeffs), 'distortion_model': str(intr.model)}


def rectification_map(intr):
    """Invert SDK pixel-to-pinhole mapping, including inverse Brown-Conrady."""
    w, h = intr.width, intr.height
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    if not any(intr.coeffs):
        return (gx, gy), {'valid_fraction': 1., 'max_valid_residual_px': 0.}
    rays = np.array([rs.rs2_deproject_pixel_to_point(intr, [float(x), float(y)], 1.)
                     for y in range(h) for x in range(w)], dtype=np.float32).reshape(h, w, 3)
    fx = rays[:, :, 0] * intr.fx + intr.ppx
    fy = rays[:, :, 1] * intr.fy + intr.ppy
    mx, my = gx.copy(), gy.copy()
    for _ in range(12):
        mx += gx - cv2.remap(fx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        my += gy - cv2.remap(fy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    residual = np.hypot(cv2.remap(fx, mx, my, cv2.INTER_LINEAR) - gx,
                        cv2.remap(fy, mx, my, cv2.INTER_LINEAR) - gy)
    valid = (mx >= 0) & (mx < w-1) & (my >= 0) & (my < h-1) & (residual < .08)
    if valid.mean() < .9:
        raise RuntimeError('SDK rectification valid area below 90%')
    mx[~valid] = -1
    my[~valid] = -1
    return (mx, my), {'valid_fraction': float(valid.mean()),
                      'max_valid_residual_px': float(residual[valid].max()),
                      'method': 'SDK deprojection grid, numerical inverse, 12 iterations; invalid borders set to zero'}


def export(recording, output, max_frames):
    output.mkdir(parents=True, exist_ok=False)
    for part in ('rgb', 'depth'):
        (output/part).mkdir()
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device_from_file(str(recording/'realsense.bag'), repeat_playback=False)
    config.enable_stream(rs.stream.color)
    config.enable_stream(rs.stream.depth)
    started = time.monotonic()
    profile = pipeline.start(config)
    playback = profile.get_device().as_playback()
    playback.set_real_time(False)
    frames_info, depths, duplicates = [], [], 0
    reached_eof = False
    calibration = {'device': profile.get_device().get_info(rs.camera_info.name),
                   'depth_unit_m': profile.get_device().first_depth_sensor().get_depth_scale(),
                   'sdk_duration_s': playback.get_duration().total_seconds(),
                   'streams': [], 'extrinsics': []}
    streams = profile.get_streams()
    for stream in streams:
        calibration['streams'].append({'type': str(stream.stream_type()), 'fps': stream.fps(),
                                      'format': str(stream.format()),
                                      **intrinsics_dict(stream.as_video_stream_profile().get_intrinsics())})
        for target in streams:
            ext = stream.get_extrinsics_to(target)
            calibration['extrinsics'].append({'source': str(stream.stream_type()), 'target': str(target.stream_type()),
                                             'rotation_column_major': list(ext.rotation), 'translation_m': list(ext.translation)})
    (output/'source-calibration.json').write_text(json.dumps(calibration, indent=2)+'\n')
    align = rs.align(rs.stream.color)
    mapping = None
    z_corrections = []
    try:
        while max_frames is None or len(frames_info) < max_frames:
            try:
                frames = pipeline.wait_for_frames(10000)
            except RuntimeError:
                if playback.current_status() == rs.playback_status.stopped:
                    reached_eof = True
                    break
                raise
            color, depth = frames.get_color_frame(), frames.get_depth_frame()
            if not color or not depth:
                raise RuntimeError('SDK returned a frameset without RGB or depth')
            if frames_info and color.get_frame_number() == frames_info[-1]['source_color_frame']:
                duplicates += 1
                continue
            row = {'index': len(frames_info), 'source_color_frame': color.get_frame_number(),
                   'source_depth_frame': depth.get_frame_number(),
                   'color_timestamp_s': color.get_timestamp()/1000,
                   'depth_timestamp_s': depth.get_timestamp()/1000,
                   'color_timestamp_domain': str(color.get_frame_timestamp_domain()),
                   'depth_timestamp_domain': str(depth.get_frame_timestamp_domain())}
            row['color_minus_depth_ms'] = (row['color_timestamp_s']-row['depth_timestamp_s'])*1000
            if row['color_timestamp_domain'] != row['depth_timestamp_domain'] or abs(row['color_minus_depth_ms']) > 17:
                raise RuntimeError('RGB-D pair exceeds half-frame synchronization tolerance')
            if frames_info and row['color_timestamp_s'] <= frames_info[-1]['color_timestamp_s']:
                raise RuntimeError('Nonincreasing color timestamps')
            aligned = align.process(frames)
            color, depth = aligned.get_color_frame(), aligned.get_depth_frame()
            if mapping is None:
                intr = color.profile.as_video_stream_profile().get_intrinsics()
                mapping, rectification = rectification_map(intr)
                camera = intrinsics_dict(intr)
                camera.update(distortion=[0.]*5, distortion_model='none', depth_units='metres',
                              depth_reference='Z in the color camera optical frame')
                color_profile = next(s for s in streams if s.stream_type() == rs.stream.color)
                depth_profile = next(s for s in streams if s.stream_type() == rs.stream.depth)
                ext = color_profile.get_extrinsics_to(depth_profile)
                rotation = np.array(ext.rotation).reshape(3, 3, order='F')
                translation = np.array(ext.translation)
                gx, gy = np.meshgrid(np.arange(intr.width), np.arange(intr.height))
                z_denominator = (rotation[2, 0]*(gx-intr.ppx)/intr.fx
                                 + rotation[2, 1]*(gy-intr.ppy)/intr.fy + rotation[2, 2])
                if np.any(z_denominator <= 0):
                    raise RuntimeError('Unsupported color/depth viewing geometry')
                (output/'camera_info.json').write_text(json.dumps(camera, indent=2)+'\n')
            image = np.asanyarray(color.get_data())
            if color.profile.format() == rs.format.rgb8:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            elif color.profile.format() != rs.format.bgr8:
                raise RuntimeError('Unsupported color format')
            image = cv2.remap(image, *mapping, cv2.INTER_LINEAR)
            distance = np.asanyarray(depth.get_data()).astype(np.float32)*calibration['depth_unit_m']
            distance = cv2.remap(distance, *mapping, cv2.INTER_NEAREST)
            # SDK align copies source depth Z16 values onto color pixels. Convert
            # source-camera Z to color-camera Z, using p_depth=R*p_color+t.
            valid = distance > 0
            color_z = np.where(valid, (distance-translation[2])/z_denominator, 0).astype(np.float32)
            if np.any(color_z[valid] <= 0):
                raise RuntimeError('Nonpositive target-camera Z after conversion')
            z_corrections.append(float(np.max(np.abs(color_z-distance))))
            distance = color_z
            if distance.shape != image.shape[:2] or not np.isfinite(distance).all():
                raise RuntimeError('Invalid aligned depth shape or values')
            index = len(frames_info)
            if not cv2.imwrite(str(output/'rgb'/f'{index:06d}.png'), image):
                raise RuntimeError('Failed writing RGB image')
            np.save(output/'depth'/f'{index:06d}.npy', distance)
            frames_info.append(row)
            depths.append(float((distance > 0).mean()))
            if index % 30 == 0:
                print(f'Exported {index+1} pairs; source color frame {row["source_color_frame"]}', flush=True)
    finally:
        pipeline.stop()
    if not frames_info:
        raise RuntimeError('No RGB-D pairs exported')
    timestamps = [r['color_timestamp_s'] for r in frames_info]
    (output/'timestamps.json').write_text(json.dumps(timestamps)+'\n')
    (output/'frame-index.json').write_text(json.dumps(frames_info, indent=2)+'\n')
    color_steps = np.diff([r['source_color_frame'] for r in frames_info])
    depth_steps = np.diff([r['source_depth_frame'] for r in frames_info])
    report = {'recording': str(recording.resolve()), 'frames': len(timestamps),
              'limit_frames': max_frames, 'reached_eof': reached_eof,
              'span_s': timestamps[-1]-timestamps[0], 'stride': 1, 'image_scale': 1,
              'width': intr.width, 'height': intr.height, 'depth_units': 'metres',
              'source_color_first': frames_info[0]['source_color_frame'],
              'source_color_last': frames_info[-1]['source_color_frame'],
              'source_depth_first': frames_info[0]['source_depth_frame'],
              'source_depth_last': frames_info[-1]['source_depth_frame'],
              'color_frame_number_gaps': int(np.maximum(color_steps-1, 0).sum()),
              'depth_frame_number_gaps': int(np.maximum(depth_steps-1, 0).sum()),
              'depth_frame_reuses': int((depth_steps == 0).sum()), 'duplicate_color_framesets_ignored': duplicates,
              'max_abs_pair_delta_ms': max(abs(r['color_minus_depth_ms']) for r in frames_info),
              'nonzero_depth_fraction_min_median_max': [float(min(depths)), float(np.median(depths)), float(max(depths))],
              'rectification': rectification, 'poses': 'missing; not fabricated',
              'depth_reference': 'Color optical Z, metres; SDK aligned source Z converted with color-to-depth extrinsics',
              'maximum_z_reference_correction_m': max(z_corrections),
              'alignment_limit': 'SDK pixel-footprint rasterization and nearest-neighbor resampling remain; no independent surface-accuracy acceptance.',
              'elapsed_s': time.monotonic()-started,
              'scope': 'SDK synchronized RGB-D pairs; no temporal stride, image resizing, depth hole filling or pose estimation. '
                       'Frames before the first synchronized pair are not represented; see complete bag counts.'}
    (output/'export-report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-frames', type=int, help='Explicit prefix limit; default is EOF')
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max-frames must be positive')
    cv2.setNumThreads(4)
    export(args.recording, args.output, args.max_frames)


if __name__ == '__main__':
    main()
