"""Compare a timestamp-matched raw RGB-D pair with the saved first-session input.

Input: original bag, historical RGB-D, DROID/raw and oriented poses, motion gate.
Processing: replay only to one matching frame; reconstruct the historical export
steps without overwriting inputs; plot calibration, depth, pose and gate evidence.
Output: four comparison PNGs, numerical/source JSON and raw sample assets.
Validation: timestamps, historical RGB/depth reconstruction, K scaling and SE(3).
This is a visualization/audit, not a new pose estimate or accuracy certification.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image
import pyrealsense2 as rs

PROJECT = Path(__file__).resolve().parents[2]
SESSION = PROJECT/'data/processed-recordings/20260813_152548'


def read_json(path):
    return json.loads(path.read_text())


def raw_pair(bag, target):
    pipeline, config = rs.pipeline(), rs.config()
    config.enable_device_from_file(str(bag), repeat_playback=False)
    config.enable_stream(rs.stream.color)
    config.enable_stream(rs.stream.depth)
    profile = pipeline.start(config)
    profile.get_device().as_playback().set_real_time(False)
    align = rs.align(rs.stream.color)
    unit = profile.get_device().first_depth_sensor().get_depth_scale()
    try:
        for _ in range(1000):
            frames = pipeline.wait_for_frames(10000)
            color, depth = frames.get_color_frame(), frames.get_depth_frame()
            if not color or not depth:
                continue
            ts = color.get_timestamp()/1000
            if ts < target-1e-5:
                continue
            if abs(ts-target) > 1e-5:
                raise ValueError(f'Raw replay skipped selected timestamp: {ts} vs {target}')
            image = np.asanyarray(color.get_data()).copy()
            if color.profile.format() == rs.format.bgr8:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            elif color.profile.format() != rs.format.rgb8:
                raise ValueError('Unsupported color format')
            z16 = np.asanyarray(depth.get_data()).copy()
            ci = color.profile.as_video_stream_profile().get_intrinsics()
            di = depth.profile.as_video_stream_profile().get_intrinsics()
            ext = color.profile.get_extrinsics_to(depth.profile)
            aligned = align.process(frames)
            az = np.asanyarray(aligned.get_depth_frame().get_data()).astype(np.float32)*unit
            return image, z16, az, ci, di, ext, {
                'color_timestamp_s': ts, 'depth_timestamp_s': depth.get_timestamp()/1000,
                'color_frame': color.get_frame_number(), 'depth_frame': depth.get_frame_number(),
                'depth_unit_m': unit}
        raise ValueError('Timestamp not found in the bounded raw replay')
    finally:
        pipeline.stop()


def depth_show(ax, depth, title):
    ax.set_facecolor('black')
    cmap = plt.get_cmap('turbo').copy()
    cmap.set_bad('black')
    im = ax.imshow(np.ma.masked_where(depth <= 0, depth), cmap=cmap, vmin=.25, vmax=8)
    ax.set_title(title, fontsize=13)
    ax.axis('off')
    return im


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--frame', type=int, default=32, help='Index in the historical 9940-frame export')
    parser.add_argument('--overwrite', action='store_true', help='Replace only generated comparison files in an existing directory')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=args.overwrite)
    out, base, index = args.output, SESSION, args.frame
    cv2.setNumThreads(4)
    font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(), 'axes.unicode_minus': False})
    times = np.asarray(read_json(base/'rgbd/timestamps.json'))
    camera = read_json(base/'rgbd/camera_info.json')
    target = float(times[index])
    raw, z16, aligned, ci, di, ext, pair = raw_pair(
        PROJECT/'data/original-recordings/20260813_152548/realsense.bag', target)
    # Share the SDK inverse-Brown rectification helper; the historical exporter
    # uses the same twelve-iteration inverse mapping and border validity rule.
    path = PROJECT/'new-system/preprocessing/export_rgbd.py'
    spec = importlib.util.spec_from_file_location('rgbd_prepare', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    maps, rectification = module.rectification_map(ci)
    rect_rgb = cv2.remap(raw, *maps, cv2.INTER_LINEAR)
    rect_z = cv2.remap(aligned, *maps, cv2.INTER_NEAREST)
    historical_rgb = np.asarray(Image.open(base/'rgbd/rgb'/f'{index:06d}.png').convert('RGB'))
    historical_z = np.load(base/'rgbd/depth'/f'{index:06d}.npy')
    width, height = camera['width'], camera['height']
    recreated_rgb = cv2.resize(rect_rgb, (width, height), interpolation=cv2.INTER_AREA)
    recreated_z = cv2.resize(rect_z, (width, height), interpolation=cv2.INTER_NEAREST)
    rgb_difference = abs(recreated_rgb.astype(int)-historical_rgb.astype(int))
    z_difference = abs(recreated_z-historical_z)
    original_k = np.array([[ci.fx, 0, ci.ppx], [0, ci.fy, ci.ppy], [0, 0, 1]])
    expected_k = original_k.copy()
    sx, sy = width/ci.width, height/ci.height
    expected_k[0, 0] *= sx; expected_k[1, 1] *= sy
    expected_k[0, 2] = (ci.ppx+.5)*sx-.5
    expected_k[1, 2] = (ci.ppy+.5)*sy-.5
    saved_k = np.asarray(camera['intrinsics'])
    k_error = float(np.max(abs(expected_k-saved_k)))
    if k_error > 1e-6:
        raise ValueError('Saved K does not match the historical resize convention')
    Image.fromarray(raw).save(out/'raw-color.png')
    np.save(out/'raw-depth-z16.npy', z16)
    np.save(out/'raw-depth-metres.npy', z16.astype(np.float32)*pair['depth_unit_m'])
    Image.fromarray(historical_rgb).save(out/'processed-color.png')
    np.save(out/'processed-depth-metres.npy', historical_z)
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    for a, im, title in zip(ax[0], [raw, rect_rgb, historical_rgb],
            ['原包彩色 1280×720', 'SDK去畸变后的彩色 1280×720', '历史实际输入 640×360']):
        a.imshow(im); a.set_title(title, fontsize=14); a.axis('off')
    for a, z, title in zip(ax[1], [z16.astype(np.float32)*pair['depth_unit_m'], rect_z, historical_z],
            ['原包深度 848×480（已换米以统一色标）', 'SDK对齐彩色 + 去畸变 1280×720', '历史实际深度 640×360']):
        im = depth_show(a, z, title)
    fig.subplots_adjust(left=.02, right=.93, bottom=.08, top=.89, wspace=.07, hspace=.15)
    fig.colorbar(im, cax=fig.add_axes([.945, .15, .012, .29]), label='深度 / 米；黑色为无效值')
    fig.suptitle(f'同一RGB-D时刻的真实前后对照 · 历史索引 {index} · 起点后 {target-times[0]:.3f} 秒', fontsize=20)
    fig.text(.03, .025, '统一深度色标0.25–8米；仅显示处理过程，不表示深度更准确。原始深度与彩色的分辨率、视场本来不同。', fontsize=12)
    fig.savefig(out/'rgbd-comparison.png', dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(17, 6), gridspec_kw={'width_ratios': [1.2, 1.2, 1]})
    for a, k, title, dims, distortion in [
            (ax[0], original_k, '原包彩色标定', [ci.width, ci.height], str(ci.model)),
            (ax[1], saved_k, '历史导出后的彩色标定', [width, height], camera['distortion_model'])]:
        a.axis('off'); a.set_title(title, fontsize=17, pad=20)
        rows = [['宽 × 高', f'{dims[0]} × {dims[1]}'], ['fx', f'{k[0,0]:.6f}'], ['fy', f'{k[1,1]:.6f}'],
                ['cx', f'{k[0,2]:.6f}'], ['cy', f'{k[1,2]:.6f}'], ['畸变模型', distortion.replace('distortion.', '')]]
        table = a.table(cellText=rows, colWidths=[.33, .67], loc='center', cellLoc='left')
        table.auto_set_font_size(False); table.set_fontsize(13); table.scale(1, 2.35)
    gx, gy = np.meshgrid(np.arange(ci.width), np.arange(ci.height))
    valid = (maps[0] >= 0)&(maps[1] >= 0)
    displacement = np.ma.masked_where(~valid, np.hypot(maps[0]-gx, maps[1]-gy))
    im = ax[2].imshow(displacement, cmap='magma'); ax[2].set_title('去畸变采样位置的位移 / 原图像素', fontsize=13)
    fig.colorbar(im, ax=ax[2], shrink=.6); ax[2].axis('off')
    fig.suptitle('标定参数的适配：沿用原参数，配合去畸变和缩放改写像素坐标', fontsize=20)
    fig.text(.045, .08, "fx'=sx·fx，fy'=sy·fy；cx'=sx·(cx+0.5)−0.5，cy'=sy·(cy+0.5)−0.5", fontsize=14)
    fig.text(.045, .025, '导出畸变参数为0表示畸变已通过图像重采样处理；不是相机重新标定，也不证明原标定精度。', fontsize=12)
    fig.subplots_adjust(left=.04, right=.98, top=.85, bottom=.16, wspace=.22)
    fig.savefig(out/'calibration-comparison.png', dpi=150); plt.close(fig)

    before = np.loadtxt(base/'droid-1/pose/poses.txt').reshape(-1, 4, 4)
    after = np.loadtxt(base/'droid-world/pose/poses.txt').reshape(-1, 4, 4)
    orientation = read_json(base/'droid-world/world-orientation.json')
    transform = np.asarray(orientation['fixed_transform'])
    delta_before = np.linalg.inv(before[:-1])@before[1:]
    delta_after = np.linalg.inv(after[:-1])@after[1:]
    relative_error = float(np.max(abs(delta_before-delta_after)))
    transform_error = float(np.max(abs(after-transform@before)))
    np.savez_compressed(out/'pose-before-after.npz', timestamps=times,
                        droid_T_world_camera=before, oriented_T_world_camera=after,
                        fixed_transform=transform)
    fig = plt.figure(figsize=(17, 6))
    for position, poses, title in [(1, before, 'DROID估计结果：初始世界坐标'), (2, after, '固定旋转、平移后的世界坐标')]:
        a = fig.add_subplot(1, 3, position, projection='3d')
        xyz = poses[:, :3, 3]
        a.plot(*xyz.T, lw=.9, c='#26729b'); a.scatter(*xyz[0], c='green', s=35); a.scatter(*xyz[-1], c='red', s=35)
        a.set_box_aspect(np.maximum(np.ptp(xyz, axis=0), 2)); a.set_title(title, fontsize=14)
        a.set_xlabel('X / m'); a.set_ylabel('Y / m'); a.set_zlabel('Z / m')
        for coordinate, setter in enumerate([a.set_xticks, a.set_yticks, a.set_zticks]):
            lo, hi = xyz[:, coordinate].min(), xyz[:, coordinate].max()
            setter([float((lo+hi)/2)] if hi-lo < 5 else np.linspace(lo, hi, 3))
        a.tick_params(labelsize=8, pad=0)
    a = fig.add_subplot(1, 3, 3)
    distance_before = np.linalg.norm(np.diff(before[:, :3, 3], axis=0), axis=1)
    distance_after = np.linalg.norm(np.diff(after[:, :3, 3], axis=0), axis=1)
    a.plot(times[1:]-times[0], distance_before, lw=1, label='变换前')
    a.plot(times[1:]-times[0], distance_after, '--', lw=.8, label='变换后（曲线重合）')
    a.set_xlabel('相对时间 / 秒'); a.set_ylabel('相邻帧移动距离 / 米'); a.legend(); a.grid(alpha=.2)
    a.set_title(f'相对位姿最大变化 {relative_error:.2e}', fontsize=13)
    fig.suptitle('位姿对照：从“DROID估计”到“统一坐标系”，不是从测量真值到修正轨迹', fontsize=19)
    fig.text(.03, .03, '原录制没有这条逐帧相机真值轨迹。整体旋转/平移不改善定位精度；绿色起点、红色终点，均未被强制重合。', fontsize=12)
    fig.subplots_adjust(left=.03, right=.97, top=.84, bottom=.16, wspace=.3)
    fig.savefig(out/'pose-comparison.png', dpi=150); plt.close(fig)

    report = read_json(base/'mapping-1/motion-evidence/report.json')
    row = report['samples'][index]
    mask = np.fromfile(base/'mapping-1/motion-evidence'/f'{int(target*1e9)}.bin', np.uint8).reshape(height, width)
    reference = np.asarray(Image.open(base/'rgbd/rgb'/f'{row["reference_frame"]:06d}.png'))
    overlay = historical_rgb.copy().astype(float)
    overlay[mask>0] = overlay[mask>0]*.35+np.array([255,0,180])*.65
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    for a, im, title in zip(ax.flat, [reference, historical_rgb, mask, overlay.astype(np.uint8)],
            [f'参考画面 · 索引 {row["reference_frame"]}', f'当前画面 · 索引 {index}',
             f'保存的运动证据掩码 · {int((mask>0).sum())} 个允许像素', '紫色：允许进入原生动态判定的区域']):
        a.imshow(im, cmap='gray' if im.ndim==2 else None, vmin=0 if im.ndim==2 else None, vmax=255 if im.ndim==2 else None)
        a.set_title(title, fontsize=14); a.axis('off')
    fig.suptitle('额外运动证据只是门控：白/紫像素允许检查，不代表已确认的动态物体', fontsize=19)
    fig.text(.025, .025, '黑色像素在本机修改的Khronos动态种子及聚类支持阶段被跳过；RGB-D本身没有被删除。未提供未加门控的同段重跑，不能据此量化改进。', fontsize=11)
    fig.subplots_adjust(left=.02, right=.98, bottom=.08, top=.9, wspace=.04, hspace=.12)
    fig.savefig(out/'motion-gate-comparison.png', dpi=150); plt.close(fig)

    # Audit the additional Z convention correction used only in the newer probe.
    rotation = np.asarray(ext.rotation).reshape(3, 3, order='F')
    translation = np.asarray(ext.translation)
    denominator = rotation[2,0]*(gx-ci.ppx)/ci.fx + rotation[2,1]*(gy-ci.ppy)/ci.fy + rotation[2,2]
    color_z = np.where(rect_z>0, (rect_z-translation[2])/denominator, 0)
    z_correction = abs(color_z[rect_z>0]-rect_z[rect_z>0])
    evidence = {'historical_frame_index': index, 'relative_s': target-float(times[0]), 'raw_pair': pair,
        'historical_rgb': str(base/'rgbd/rgb'/f'{index:06d}.png'),
        'historical_depth': str(base/'rgbd/depth'/f'{index:06d}.npy'),
        'raw_color_calibration': module.intrinsics_dict(ci), 'raw_depth_calibration': module.intrinsics_dict(di),
        'processed_camera': camera, 'color_to_depth_extrinsic': {'rotation':rotation.tolist(),'translation_m':translation.tolist()},
        'historical_reconstruction_check': {'rgb_max_abs_difference_8bit':int(rgb_difference.max()),
            'rgb_mean_abs_difference_8bit':float(rgb_difference.mean()),'depth_max_abs_difference_m':float(z_difference.max()),
            'K_max_difference':k_error,'rectification':rectification},
        'pose_coordinate_check': {'frames':len(before),'fixed_transform':transform.tolist(),
            'max_final_minus_C_times_DROID':transform_error,'max_relative_pose_change':relative_error,
            'ground_truth_trajectory_available_for_comparison':False},
        'motion_gate_sample':row,
        'depth_version_note':'The historical full-session exporter retains SDK-aligned depth-camera Z values after remapping. '
            'The native-size probe using preprocessing/export_rgbd.py additionally converts them to color-camera optical Z; these versions are not identical.',
        'newer_color_Z_correction_for_this_frame_m':{'median':float(np.median(z_correction)),'max':float(z_correction.max())},
        'accuracy_acceptance':False,'no_ungated_mapping_rerun_performed':True}
    (out/'comparison-evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'output':str(out),'raw_pair':pair,'reconstruction':evidence['historical_reconstruction_check'],
                      'pose':evidence['pose_coordinate_check'],'depth_version_note':evidence['depth_version_note']},ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    main()
