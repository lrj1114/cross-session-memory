"""Run DAAAM on arriving RGB-D frames and incrementally persist map/entity memory.

Input is a blocking JSON-lines stream (stdin or a FIFO/file). Each record has
timestamp, rgb_path, depth_path (.npy metres), and camera_intrinsics. By default
motion and cross-session localization are computed from current/past RGB-D.
The producer supplies a new session ID after local
odometry resets. One process owns DAAAM and optional native Hydra continuously.
No historical RGB-D is reprocessed and no Open3D TSDF is invoked.
"""
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
from PIL import Image

from park_memory.online import OnlineMemory
from park_memory.live_bridge import DAAAMMemoryBridge, KeyframeLocalizer, intrinsics_matrix, pose_matrix, prepare_causal_native_frame


def wait_for_workers(pipeline, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        health = pipeline.get_health_status()
        workers = [worker for name in ('assignment_service', 'grounding_service')
                   for worker in health.get(name, {}).get('workers', [])]
        if workers and all(w.get('is_alive') and w.get('is_ready') for w in workers):
            return
        time.sleep(.5)
    raise TimeoutError('DAAAM workers did not become ready before the startup deadline')


def drain_semantics(pipeline, bridge, output, timeout):
    """Finish queued local model work before shutdown cancels worker queues."""
    pipeline._trigger_query_assignment()
    started, quiet_since = time.monotonic(), None
    report = {}
    while time.monotonic() - started < timeout:
        for revision in bridge.flush_semantics(pipeline):
            with (output/'ingestion-results.ndjson').open('a') as log:
                log.write(json.dumps(revision, ensure_ascii=False, allow_nan=False)+'\n')
        expected = set(pipeline.prompted_track_semantic_map.values())
        completed = set(pipeline.scene_graph_service.corrections.keys())
        sizes = []
        for queue in (pipeline.assignment_task_queue, pipeline.selected_groups_queue,
                      pipeline.query_group_queue, pipeline.correction_queue):
            try:
                sizes.append(queue.qsize())
            except NotImplementedError:
                sizes.append(-1)
        now = time.monotonic()
        idle = all(size == 0 for size in sizes) and expected.issubset(completed)
        quiet_since = (quiet_since or now) if idle else None
        report = dict(wait_s=now-started, queued=sizes, prompted_semantic_ids=len(expected),
                      corrected_semantic_ids=len(completed), pending_prompted_ids=len(expected-completed),
                      completed=bool(quiet_since and now-quiet_since >= 3 and now-started >= 5))
        if report['completed']:
            break
        time.sleep(.5)
    (output/'semantic-drain.json').write_text(json.dumps(report, indent=2))
    return report


def run(args):
    if getattr(args, 'droid_warmup', False) and (args.pose_source != 'rgbd' or args.odometry != 'droid'):
        raise ValueError('--droid-warmup requires --pose-source rgbd --odometry droid')
    from daaam import ROOT_DIR
    from daaam.config import PipelineConfig
    from daaam.pipeline import PipelineOrchestrator
    from daaam.pipeline.models import Frame
    from daaam.utils.logging import get_default_logger
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = PipelineConfig.from_yaml(str(args.config))
    config.output_dir = str(output/'native-runs')
    for name in ('semantic_config_path', 'labelspace_colors_path'):
        path = Path(getattr(config, name))
        if not path.is_absolute():
            setattr(config, name, str(Path(ROOT_DIR)/path))
    # The native health monitor requires an explicit logger even though the
    # orchestrator's public constructor describes this argument as optional.
    pipeline = PipelineOrchestrator(config, logger=get_default_logger())
    memory = OnlineMemory(output/'live.sqlite3')
    tracker = None
    if args.pose_source == 'rgbd':
        from park_memory.online_localization import LearnedLandmarkLocalizer, StreamingRGBDTracker
        localizer = LearnedLandmarkLocalizer(args.landmarks or output/'learned-landmarks.sqlite3',
            device=args.localization_device, weights_dir=args.localization_weights,
            max_features=2048, retrieval_count=10, match_score_threshold=.3)
        odometry = None
        if args.odometry == 'droid':
            from park_memory.online_droid_odometry import CausalDroidOdometry
            odometry = CausalDroidOdometry()
        tracker = StreamingRGBDTracker(localizer, args.session, bootstrap=args.bootstrap, odometry=odometry)
        bridge_localizer = None
    else:
        localizer = KeyframeLocalizer(output/'landmarks.sqlite3')
        bridge_localizer = localizer
    bridge = DAAAMMemoryBridge(memory, bridge_localizer, args.session, output/'evidence',
                              bootstrap=args.bootstrap, mission=args.mission)
    source = None
    hydra = None
    started = False
    try:
        # start() can fail after launching some subprocesses. Cleanup must also
        # run for that partial-start case.
        started = True
        pipeline.start()
        wait_for_workers(pipeline, args.worker_ready_timeout)
        startup = {'status': 'ready', 'pose_source': args.pose_source, 'sensor_frames_consumed': 0}
        if tracker is not None:
            # Historical descriptor decompression/upload belongs to startup,
            # not the first incoming frame's latency budget.
            startup['landmark_preload'] = localizer.preload()
            if getattr(args, 'droid_warmup', False):
                startup['droid_warmup'] = odometry.warmup(image_shape=(
                    getattr(args, 'warmup_image_height', 360), getattr(args, 'warmup_image_width', 640)))
        (output/'startup.json').write_text(json.dumps(startup, indent=2))
        # In particular, do not open a FIFO and release its producer before
        # model workers and historical-map caches are ready for actual input.
        source = args.input.open() if args.input else sys.stdin
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            rgb = np.asarray(Image.open(record['rgb_path']).convert('RGB'))
            depth = np.load(record['depth_path']).astype(np.float32)
            if depth.shape != rgb.shape[:2]:
                raise ValueError('aligned RGB and depth shapes must match')
            k = intrinsics_matrix(record['camera_intrinsics'])
            calibration = dict(fx=k[0,0], fy=k[1,1], cx=k[0,2], cy=k[1,2])
            if args.hydra_config and hydra is None:
                from daaam.hydra.integration import HydraIntegration
                import hashlib
                run_id = hashlib.sha256(args.session.encode()).hexdigest()[:16]
                hydra = HydraIntegration(hydra_config_path=str(args.hydra_config),
                    labelspace_path=config.semantic_config_path, labelspace_colors=config.labelspace_colors_path,
                    output_dir=output/'native-submaps'/run_id)
                hydra.initialize_camera(width=rgb.shape[1], height=rgb.shape[0], **calibration)
                if not hydra.initialize_pipeline():
                    raise RuntimeError('native Hydra initialization failed')
            from scipy.spatial.transform import Rotation
            pose_result = tracker.process(rgb, depth, k, float(record['timestamp']), pipeline.frame_count+1) if tracker else None
            transform = None
            if pose_result is None:
                pose = pose_matrix(record['local_pose'])
                transform = np.r_[pose[:3,3], Rotation.from_matrix(pose[:3,:3]).as_quat()]
            frame = Frame(frame_id=0, timestamp=float(record['timestamp']), rgb_image=rgb,
                depth_image=depth, transform=transform, camera_intrinsics=calibration)
            if pose_result is not None:
                frame.memory_pose_result = pose_result
                prepare_causal_native_frame(frame)
            result, _, _ = bridge.step(pipeline, frame, hydra)
            # Exact observed packet log fixes the old exports' missing-frame gap.
            with (output/'frame-packets.ndjson').open('a') as log:
                log.write(json.dumps(bridge.last_packet, ensure_ascii=False, allow_nan=False)+'\n')
            with (output/'ingestion-results.ndjson').open('a') as log:
                log.write(json.dumps(result, ensure_ascii=False, allow_nan=False)+'\n')
                for revision in bridge.semantic_deltas:
                    log.write(json.dumps(revision, ensure_ascii=False, allow_nan=False)+'\n')
        drain_semantics(pipeline, bridge, output, args.drain_timeout)
    finally:
        active_error = sys.exc_info()[0] is not None
        cleanup_errors = []

        def cleanup(operation):
            try:
                operation()
            except Exception as error:
                cleanup_errors.append(error)
                print(f'Cleanup failed: {error}', file=sys.stderr)

        def flush_final_semantics():
            with (output/'ingestion-results.ndjson').open('a') as log:
                for revision in bridge.flush_semantics(pipeline):
                    log.write(json.dumps(revision, ensure_ascii=False, allow_nan=False)+'\n')

        if started:
            cleanup(pipeline.stop)
            cleanup(flush_final_semantics)
        if hydra is not None:
            cleanup(hydra.save_results)
            cleanup(hydra.shutdown)
        cleanup(localizer.close)
        cleanup(memory.close)
        if args.input and source is not None:
            cleanup(source.close)
        if cleanup_errors and not active_error:
            raise cleanup_errors[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--hydra-config', type=Path, help='Use the existing DAAAM native TSDF integration')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--session', required=True, help='Unique local-odometry epoch, change on restart')
    parser.add_argument('--bootstrap', action='store_true', help='Set the first map origin only when landmark DB is empty')
    parser.add_argument('--pose-source', choices=('rgbd', 'supplied'), default='rgbd',
                        help='rgbd computes motion from pixels; supplied is explicit legacy odometry integration')
    parser.add_argument('--landmarks', type=Path, help='Historical learned RGB-D landmark database')
    parser.add_argument('--localization-device', default='cuda:0')
    parser.add_argument('--odometry', choices=('droid', 'lk'), default='droid',
                        help='Causal DROID frontend or lightweight RGB-D optical-flow odometry')
    parser.add_argument('--localization-weights', default='/home/jialianzheng/daaam-runtime/models/lightglue')
    parser.add_argument('--droid-warmup', action='store_true',
                        help='Before intake, warm CUDA with synthetic RGB-D and discard its complete native state')
    parser.add_argument('--warmup-image-width', type=int, default=640, help='Expected input width for optional synthetic warmup')
    parser.add_argument('--warmup-image-height', type=int, default=360, help='Expected input height for optional synthetic warmup')
    parser.add_argument('--mission', choices=('all', 'safety'), default='all',
                        help='Prioritize safety-related identity updates; deferred observations remain stored')
    parser.add_argument('--input', type=Path, help='JSONL file or FIFO; omit for a live stdin stream')
    parser.add_argument('--worker-ready-timeout', type=float, default=180, help='Seconds to wait for local DAAAM model workers')
    parser.add_argument('--drain-timeout', type=float, default=120, help='Maximum EOF wait for queued semantic results')
    run(parser.parse_args())
