"""First-session RGB-D map preview, in the live localizer's native frame.

Only historical reference pixels and poses are read. No query poses or
multi-session mesh are used to make a live result look better localized.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

RENDER_VERSION = 'voxel-support-20261116-v1'


def supported_voxels(points, colors, size=.12):
    """Average repeated 3-D samples and reject isolated display noise only."""
    from scipy.spatial import cKDTree
    valid = np.isfinite(points).all(axis=1)
    points, colors = np.asarray(points)[valid], np.asarray(colors)[valid]
    keys, inverse = np.unique(np.floor(points/size).astype(np.int64), axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    positions = np.column_stack([np.bincount(inverse, weights=points[:,i])/counts for i in range(3)])
    rgb = np.column_stack([np.bincount(inverse, weights=colors[:,i])/counts for i in range(3)])
    neighbors = cKDTree(positions).query_ball_point(positions, size*2.5, return_length=True)
    keep = (neighbors >= 3) | (counts >= 4)
    return positions[keep], rgb[keep].astype(np.uint8)


def camera_context(result, k, width, axes):
    matrix = (result or {}).get('pose', {}).get('world_T_camera')
    if matrix is None:
        return None
    matrix = np.asarray(matrix, dtype=float).reshape(4, 4)
    forward = matrix[axes, 2]
    length = np.linalg.norm(forward)
    if not np.isfinite(matrix).all() or length < 1e-6:
        return None
    return dict(forward=(forward/length).tolist(),
                hfov_deg=math.degrees(math.atan(k[0, 2]/k[0, 0])+math.atan((width-k[0, 2])/k[0, 0])),
                source='current_raw_rgbd_pose', range_is_illustrative=True)


class RawMapContext:
    def __init__(self, folder):
        self.folder = Path(folder)/'raw-stream'
        self.image = self.folder/'reference-top.png'
        self.descriptor = self.folder/'reference-top.json'

    def metadata(self):
        config = json.loads((self.folder/'config.json').read_text())
        root = Path(config['reference_dataset'])
        poses_path = root/'pose/poses.txt'
        signature = hashlib.sha256(poses_path.read_bytes()+(root/'camera_info.json').read_bytes()+
                                  json.dumps(config.get('map_axes', [0, 2])).encode()+RENDER_VERSION.encode()).hexdigest()
        if self.descriptor.exists() and self.image.exists():
            data = json.loads(self.descriptor.read_text())
            if data.get('signature') == signature:
                return data
        from PIL import Image, ImageDraw
        import cv2
        poses = np.loadtxt(poses_path).reshape(-1, 4, 4)
        info = json.loads((root/'camera_info.json').read_text())
        k = np.asarray(info['intrinsics'])
        axes = config.get('map_axes', [0, 2])
        points, colors = [], []
        for i in range(0, len(poses), max(1, len(poses)//150)):
            depth = np.load(root/'depth'/f'{i:06d}.npy')
            rgb = cv2.imread(str(root/'rgb'/f'{i:06d}.png'))
            if rgb is None:
                continue
            yy, xx = np.mgrid[0:depth.shape[0]:5, 0:depth.shape[1]:5]
            z = depth[yy, xx]
            valid = np.isfinite(z) & (z > .3) & (z < 18)
            xx, yy, z = xx[valid], yy[valid], z[valid]
            camera = np.column_stack(((xx-k[0, 2])*z/k[0, 0], (yy-k[1, 2])*z/k[1, 1], z))
            world = camera@poses[i, :3, :3].T+poses[i, :3, 3]
            points.append(world)
            colors.append(rgb[yy, xx, ::-1])
        points, colors = np.concatenate(points), np.concatenate(colors)
        raw_count = len(points)
        plane = points[:, axes]
        projected = np.column_stack(((plane[:,0]-plane[:,1])*math.sqrt(.5), (plane[:,0]+plane[:,1])*math.sqrt(.5)))
        lo, hi = projected.min(axis=0), projected.max(axis=0)
        points, colors = supported_voxels(points, colors)
        plane = points[:, axes]
        points = np.column_stack(((plane[:,0]-plane[:,1])*math.sqrt(.5), (plane[:,0]+plane[:,1])*math.sqrt(.5)))
        # Metric cells replace millions of overlapping screen-space speckles.
        # Empty cells remain transparent; no surfaces or gaps are invented.
        scale = 1/.12
        size = np.ceil((hi-lo)*scale).astype(int)+1
        image = Image.new('RGBA', tuple(size), (237, 243, 242, 0))
        pixels = np.column_stack(((points[:,0]-lo[0])*scale, (hi[1]-points[:,1])*scale)).astype(int)
        keys, inverse = np.unique(pixels, axis=0, return_inverse=True)
        count = np.bincount(inverse)
        rgb = np.column_stack([np.bincount(inverse, weights=colors[:,i])/count for i in range(3)])
        array = np.asarray(image).copy()
        array[keys[:,1],keys[:,0],:3] = rgb.astype(np.uint8)
        array[keys[:,1],keys[:,0],3] = 210
        image = Image.fromarray(array)
        self.folder.mkdir(parents=True, exist_ok=True)
        temporary = self.image.with_suffix('.tmp.png'); image.save(temporary); temporary.replace(self.image)
        data = dict(available=True, signature=signature, bounds=[*lo.tolist(), *hi.tolist()],
                    image_url='/raw-reference-top.png', coordinate_frame=config['coordinate_frame'],
                    source_scope='historical_first_session_only', reference_session=config['reference_session'],
                    projection_degrees=45, map_axes=axes, render_version=RENDER_VERSION,
                    rendering=dict(voxel_m=.12, raw_samples=raw_count, supported_voxels=len(points),
                        display_cells=len(keys), empty_cells_filled=False,
                        scope='display filtering only; source RGB-D and localization unchanged'))
        self.descriptor.write_text(json.dumps(data))
        return data
