"""Export viewable images from an existing first-session DAAAM map.

Input: map/ with ASCII mesh + report, and its prepared RGB-D/pose dataset.
Output: native mesh/trajectory overview, source-image contact sheet, result summary.
Only the preview samples mesh vertices or resizes thumbnails; mapping data is untouched.
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_mesh(path):
    with path.open() as stream:
        vertices = faces = 0
        for line in stream:
            if line.startswith('format ') and 'ascii' not in line:
                raise ValueError('Expected ASCII PLY')
            if line.startswith('element vertex '):
                vertices = int(line.split()[-1])
            if line.startswith('element face '):
                faces = int(line.split()[-1])
            if line.strip() == 'end_header':
                break
        points = np.loadtxt(stream, max_rows=vertices, usecols=range(6))
    if points.shape != (vertices, 6) or not np.isfinite(points).all():
        raise ValueError('Mesh vertex count or content mismatch')
    return points, vertices, faces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = json.loads((args.map/'end-to-end-report.json').read_text())
    points, vertices, faces = read_mesh(args.map/'hydra_output/backend/mesh.ply')
    poses = np.loadtxt(args.dataset/'pose/poses.txt').reshape(-1, 4, 4)[:report['processed_frames']]
    timestamps = json.loads((args.dataset/'timestamps.json').read_text())[:len(poses)]
    if report.get('mesh_vertices', vertices) != vertices or report.get('mesh_faces', faces) != faces:
        raise ValueError('Saved report and actual mesh counts differ')
    preview = points[np.linspace(0, len(points)-1, min(60000, len(points)), dtype=int)]
    xyz, colors = preview[:, :3], preview[:, 3:6]/255
    fig = plt.figure(figsize=(14, 6))
    ax = fig.add_subplot(121)
    ax.scatter(xyz[:, 0], xyz[:, 1], c=colors, s=.5, rasterized=True)
    ax.plot(poses[:, 0, 3], poses[:, 1, 3], c='#e5484d', linewidth=1, label='Saved camera trajectory')
    ax.set(xlabel='Map x (m)', ylabel='Map y (m)', title='Map XY projection')
    ax.axis('equal')
    ax.grid(alpha=.2)
    ax.legend()
    ax3 = fig.add_subplot(122, projection='3d')
    ax3.scatter(*xyz.T, c=colors, s=.6, rasterized=True)
    ax3.plot(*poses[:, :3, 3].T, c='#e5484d', linewidth=1)
    ax3.set(xlabel='Map x (m)', ylabel='Map y (m)', zlabel='Map z (m)', title='RGB mesh vertices and camera trajectory')
    ax3.set_box_aspect(np.maximum(np.ptp(xyz, axis=0), .1))
    ax3.view_init(elev=25, azim=-60)
    fig.suptitle(f'First session 20260813_152548 | {len(poses):,} prepared frames\n'
                 'DAAAM reconstruction result; independent geometry/identity accuracy not verified')
    fig.tight_layout()
    fig.savefig(args.output/'map-overview.png', dpi=160)
    plt.close(fig)
    sheet = Image.new('RGB', (1280, 420), '#f4f4f4')
    draw = ImageDraw.Draw(sheet)
    for j, i in enumerate(np.linspace(0, len(poses)-1, 8, dtype=int)):
        image = Image.open(args.dataset/'rgb'/f'{i:06d}.png').convert('RGB')
        image.thumbnail((320, 180))
        x, y = j%4*320, j//4*210
        sheet.paste(image, (x, y))
        draw.text((x+5, y+185), f'Frame {i} | t={timestamps[i]-timestamps[0]:.1f}s', fill='black')
    sheet.save(args.output/'source-frames.jpg', quality=92)
    if (args.map/'map-viewer.html').is_file():
        shutil.copy2(args.map/'map-viewer.html', args.output/'map-viewer.html')
    summary = {'map_source': str(args.map.resolve()), 'dataset_source': str(args.dataset.resolve()),
               'input_frames': report['input_frames'], 'processed_frames': report['processed_frames'],
               'hydra_successful_steps': report['hydra_successful_steps'], 'native_fused_inputs': report['native_fused_inputs'],
               'actual_mesh_vertices': vertices, 'actual_mesh_faces': faces,
               'object_nodes': report.get('object_nodes'), 'described_object_nodes': report.get('described_object_nodes'),
               'source_span_s': timestamps[-1]-timestamps[0],
               'mesh_preview_vertices': len(preview), 'preview_only_sampling': True,
               'independent_geometry_and_identity_accuracy_verified': False,
               'description_examples_are_model_outputs_not_ground_truth': report.get('description_examples', [])}
    (args.output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if not isinstance(v,list)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
