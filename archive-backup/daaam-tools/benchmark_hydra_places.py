"""Isolate native fusion/place extraction; this is NOT an end-to-end DAAAM benchmark."""
import argparse
import json
import time
from pathlib import Path

import cv2
import hydra_python as hydra
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from daaam.hydra.config_loader import load_hydra_config

p = argparse.ArgumentParser()
p.add_argument('--output', type=Path, required=True)
p.add_argument('--frames', type=int, default=150)
p.add_argument('--scale', type=float, default=1)
p.add_argument('--places', choices=['baseline', 'observed'], default='baseline')
p.add_argument('--start', type=int, default=0)
p.add_argument('--parallel', action='store_true')
p.add_argument('--hydra-config',type=Path)
args = p.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
root = Path('/home/jialianzheng/daaam-runtime')
data = root / 'trajectory-fix-20261030/data'
cfg = load_hydra_config(str((args.hydra_config or root/'config/hydra_realsense.yaml').resolve()),
                        str(root/'config/labels_pseudo.yaml'))
cfg['log_path'] = str(args.output/'hydra')
if args.places == 'observed':
    # An explicitly exploratory occupancy criterion, NOT a safety-certified planner.
    e = cfg['frontend']['traversability_places']['estimator']
    e.update(height_below=0.8, height_above=0.2, min_confidence=0.3,
             min_traversability=0.8, pessimistic=True)
(args.output/'config.yaml').write_text(yaml.safe_dump(cfg))
plugins = hydra.ExternalPluginConfig()
plugins.paths = ['khronos']
hydra.init_plugins(plugins)
cam = json.loads((data/'camera_info.json').read_text())
K = np.asarray(cam['intrinsics'])
w, h = round(cam['width']*args.scale), round(cam['height']*args.scale)
sx, sy = w/cam['width'], h/cam['height']
sensor = hydra.make_camera(fx=K[0,0]*sx, fy=K[1,1]*sy,
    cx=(K[0,2]+0.5)*sx-0.5, cy=(K[1,2]+0.5)*sy-0.5,
    width=w, height=h, min_range=0.25, max_range=8)
pipeline = hydra.HydraPipeline.from_config(yaml.safe_dump(cfg), sensor,
    config_verbosity=0, use_step_mode=True, zmq_url='')
if args.parallel:
    pipeline.enable_parallel(2)
poses = np.loadtxt(data/'pose/poses.txt').reshape(-1,4,4)
times = json.loads((data/'timestamps.json').read_text())
elapsed, load_times = [], []
wall_start = time.perf_counter()
for i in range(args.start, min(len(poses), args.start+args.frames)):
    t = time.perf_counter()
    rgb = cv2.cvtColor(cv2.imread(str(data/'rgb'/f'{i:06d}.png')), cv2.COLOR_BGR2RGB)
    depth = np.load(data/'depth'/f'{i:06d}.npy')
    if args.scale != 1:
        rgb = cv2.resize(rgb, (w,h), interpolation=cv2.INTER_AREA)
        depth = cv2.resize(depth, (w,h), interpolation=cv2.INTER_NEAREST)
    mm = np.clip(depth*1000,0,65535).astype(np.uint16)
    labels = np.zeros((h,w),np.int32)
    load_times.append(time.perf_counter()-t)
    q = Rotation.from_matrix(poses[i,:3,:3]).as_quat()
    t = time.perf_counter()
    assert pipeline.step(int(times[i]*1e9), poses[i,:3,3], q[[3,0,1,2]], mm,labels,rgb)
    elapsed.append(time.perf_counter()-t)
    if len(elapsed)%50==0:
        print(f'{len(elapsed)} frames: native mean {np.mean(elapsed)*1000:.1f} ms',flush=True)
if args.parallel:
    pipeline.finish_parallel()
wall_s = time.perf_counter()-wall_start
pipeline.save(args.output/'hydra')
graph = pipeline.graph
counts = {str(layer): graph.get_layer(layer).num_nodes() if graph.has_layer(layer) else 0
          for layer in [2,3,4,5]}
report = dict(kind='geometry-only isolation, zero semantic labels; not DAAAM throughput',
    frames=len(elapsed), scale=args.scale, places=args.places,
    parallel=args.parallel, wall_including_load_and_drain_s=wall_s,
    throughput_including_load_and_drain_hz=len(elapsed)/wall_s,
    native_mean_ms=float(np.mean(elapsed)*1000),
    native_steady_mean_ms=float(np.mean(elapsed[20:])*1000),
    native_p95_ms=float(np.percentile(elapsed,95)*1000),
    load_mean_ms=float(np.mean(load_times)*1000), layers=counts,
    named_layers={name:graph.get_layer(name).num_nodes()
                  for name in ['TRAVERSABILITY','ROOMS','BUILDINGS'] if graph.has_layer(name)})
if hasattr(pipeline,'processed_input_frames'):
    report['native_fused_inputs']=pipeline.processed_input_frames
    assert report['native_fused_inputs']==len(elapsed),'Native frame counter mismatch'
(args.output/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
