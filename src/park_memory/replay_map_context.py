"""Read-only camera context and a cached top view of the published campus mesh."""
from bisect import bisect_right
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unit_xy(vector):
    xy = np.asarray(vector, dtype=float)[:2]
    length = np.linalg.norm(xy)
    return (xy / length).tolist() if length > 1e-6 else None


class ReplayMapContext:
    def __init__(self, folder, manifest, *, runtime=None):
        self.folder, self.manifest = Path(folder), manifest
        self.runtime = Path(runtime or '/home/jialianzheng/daaam-runtime')
        self.metadata = {'available': False}
        self.poses = None
        try:
            self._load()
        except (OSError, ValueError, KeyError) as error:
            self.metadata = {'available': False, 'reason': str(error)}

    def _load(self):
        sid = self.manifest['session_id']
        root = self.runtime / 'unified-registration-road-core-20261113'
        pose_path = root / 'joint' / (sid + '-poses.txt')
        # Replay and the published campus mesh use these exact joint poses.
        # Their coordinate labels fingerprint different artifacts; compare the
        # source versions instead of fitting an arbitrary image transform.
        fingerprint = hashlib.sha256()
        for session in sorted([sid] + self.manifest.get('seed_sessions', [])):
            fingerprint.update((session + _sha(root / 'joint' / (session + '-poses.txt'))).encode())
        if self.manifest.get('coordinate_frame') != 'offline_pose_replay:' + fingerprint.hexdigest()[:16]:
            raise ValueError('campus mesh and replay pose versions differ')
        status = json.loads((self.runtime / 'shared-tsdf-road-26-20261113/status.json').read_text())
        if status['pose_sha256'][sid] != _sha(pose_path):
            raise ValueError('published mesh camera pose checksum differs')
        dataset = Path(self.manifest['dataset'])
        self.poses = np.loadtxt(pose_path).reshape(-1, 4, 4)
        self.times = np.asarray(json.loads((dataset / 'timestamps.json').read_text()), dtype=float)
        if len(self.poses) != len(self.times) or np.any(np.diff(self.times) < 0):
            raise ValueError('camera pose/timestamp count mismatch')
        info = json.loads((dataset / 'camera_info.json').read_text())
        self.width = info['width']
        self.K = np.asarray(info['intrinsics'])
        self.start = self.manifest['start_timestamp']
        self.hfov = math.atan(self.K[0, 2] / self.K[0, 0]) + math.atan((self.width-self.K[0, 2])/self.K[0, 0])
        guide = self.runtime / 'multi-session-20261031/technical-guide'
        mesh_path, data_path = guide/'unified-safety-mesh.json', guide/'unified-safety-data.json'
        signature = _sha(mesh_path)
        image_path, descriptor = self.folder/'campus-top.png', self.folder/'campus-top.json'
        if not image_path.exists() or not descriptor.exists() or (json.loads(descriptor.read_text()).get('mesh_sha256') != signature or json.loads(descriptor.read_text()).get('projection_degrees') != 45):
            from PIL import Image, ImageDraw
            mesh = json.loads(mesh_path.read_text())
            vertices = np.asarray(mesh['v'])
            projected = np.column_stack(((vertices[:,0]-vertices[:,1])*math.sqrt(.5), (vertices[:,0]+vertices[:,1])*math.sqrt(.5)))
            lo, hi = projected.min(axis=0), projected.max(axis=0)
            scale = 2200 / max(hi-lo)
            width, height = np.ceil((hi-lo)*scale).astype(int)+1
            image = Image.new('RGBA', (int(width), int(height)), (237,243,242,0))
            draw = ImageDraw.Draw(image)
            pixels = np.column_stack(((projected[:,0]-lo[0])*scale, (hi[1]-projected[:,1])*scale))
            rgb = np.asarray(mesh['rgb'])
            if rgb.max() <= 1:
                rgb = rgb*255
            for face in mesh['f']:
                polygon = [tuple(pixels[i]) for i in face]
                color = tuple(np.clip(rgb[face[0]][:3],0,255).astype(int))+(255,)
                draw.polygon(polygon, fill=color)
            temporary = image_path.with_suffix('.tmp.png');image.save(temporary);temporary.replace(image_path)
            descriptor.write_text(json.dumps({'bounds': [*lo.tolist(), *hi.tolist()], 'mesh_sha256':signature,
                'source':str(mesh_path), 'projection_degrees':45, 'coordinate_frame':self.manifest['coordinate_frame']}))
        self.metadata = json.loads(descriptor.read_text())
        data = json.loads(data_path.read_text())
        self.metadata.update(available=True, image_url='/campus-top.png', hfov_deg=math.degrees(self.hfov),
            regions=[{k:r[k] for k in ('id','name','center','color')} for r in data.get('regions', [])],
            source_scope='published_all_session_mesh_context_only', pose_sha256=_sha(pose_path))

    def camera(self, at):
        if self.poses is None:
            return None
        target = self.start + float(at)
        i = max(0, min(len(self.times)-1, bisect_right(self.times, target)-1))
        j = min(i+1,len(self.times)-1)
        alpha = min(1.,max(0.,(target-self.times[i])/(self.times[j]-self.times[i]))) if j!=i and self.times[j]>self.times[i] else 0.
        pose, following = self.poses[i], self.poses[j]
        position = (1-alpha)*pose[:3,3]+alpha*following[:3,3]
        forward = unit_xy((1-alpha)*pose[:3,2]+alpha*following[:3,2])
        movement = None
        for previous in range(max(0,i-5),max(-1,i-25),-1):
            delta = position-self.poses[previous,:3,3]
            if np.linalg.norm(delta[:2])>.08:
                movement = unit_xy(delta);break
        return dict(position=position.tolist(), forward_xy=forward, movement_xy=movement,
                    hfov_deg=math.degrees(self.hfov), frame_id=i, offset_s=float(at),
                    source='saved_camera_to_world_rotation_and_intrinsics', range_kind='user_selected_illustration_no_occlusion')
