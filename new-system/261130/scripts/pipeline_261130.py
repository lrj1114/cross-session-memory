"""261130 Full-resolution multi-GPU DAAAM + Hydra/Khronos mapping runner.

Enhancements over first-session/pipeline.py:
1. Full 1280x720 RGB-D resolution with multi-GPU worker placement.
2. Online OpenCLIP ViT-L-14 + Sentence-T5-XL feature extraction in GroundingWorkers.
3. Live feature streaming into C++ Hydra backend via FileMetaDataSyncFunctor plugin
   so UpdateObjectsFunctor executes genuine online object merging during mapping.
4. Semantic queue drain happens BEFORE finish_parallel() so the final backend flush
   evaluates 100% of extracted object features online before Hydra writes backend/dsg.json.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import yaml

# Share output helpers with the first-session pipeline.
FIRST_SESSION_DIR = Path(__file__).resolve().parents[2] / "first-session"
if str(FIRST_SESSION_DIR) not in sys.path:
    sys.path.insert(0, str(FIRST_SESSION_DIR))


def write_live_features(orch, features_path: Path, last_count: int) -> int:
    with orch.scene_graph_service.correction_lock:
        corrections_snapshot = dict(orch.scene_graph_service.corrections)
    if len(corrections_snapshot) <= last_count:
        return last_count
    features = {}
    for sem_id, corr in corrections_snapshot.items():
        clip_f = getattr(corr, "selectframe_clip_feature", None)
        sent_f = getattr(corr, "embedding", None)
        if clip_f is not None or sent_f is not None:
            entry = {}
            if clip_f is not None:
                entry["clip_feature"] = list(clip_f) if not isinstance(clip_f, list) else clip_f
            if sent_f is not None:
                entry["sentence_embedding_feature"] = (
                    sent_f.tolist() if hasattr(sent_f, "tolist") else list(sent_f)
                )
            features[str(sem_id)] = entry
    if features:
        tmp = features_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"features": features}))
        tmp.replace(features_path)
    return len(corrections_snapshot)


def main():
    from daaam.assignment.services import AssignmentService
    from daaam.config import PipelineConfig
    from daaam.datasets import ImageSequenceDataset
    from daaam.grounding.services import GroundingService
    from daaam.hydra.runner import HydraPipelineRunner
    import hydra_python
    import threading

    def _make_cached_ready_checker():
        lock = threading.Lock()

        def _check_worker_ready(self, worker_name: str) -> bool:
            with lock:
                cache = getattr(self, "_cached_ready_workers", None)
                if cache is None:
                    cache = set()
                    self._cached_ready_workers = cache
                if self.worker_ready_queue:
                    try:
                        while True:
                            cache.add(self.worker_ready_queue.get_nowait())
                    except Exception:
                        pass
                return worker_name in cache

        return _check_worker_ready

    AssignmentService.check_worker_ready = _make_cached_ready_checker()
    GroundingService.check_worker_ready = _make_cached_ready_checker()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-frames", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--drain-timeout", type=float, default=2400)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--pipeline-config", type=Path, required=True)
    parser.add_argument("--hydra-config", type=Path, required=True)
    parser.add_argument("--metadata-sync-plugin", type=Path, required=True)
    parser.add_argument("--live-features-json", type=Path, required=True)
    parser.add_argument("--parallel-hydra", action="store_true")
    parser.add_argument("--overlap-hydra", action="store_true")
    parser.add_argument("--prefetch", action="store_true")
    args = parser.parse_args()

    verification = Path("/home/jialianzheng/DAAAM/checkpoints/dam/DAM-3B/download-verification.json")
    assert verification.exists(), "DAM verification missing"
    if args.output.exists():
        raise FileExistsError(f"Use a fresh output folder: {args.output}")

    # Inject our self-contained FileMetaDataSyncFunctor C++ plugin alongside libkhronos.so
    sync_so = str(args.metadata_sync_plugin.resolve())
    orig_init_plugins = hydra_python.init_plugins

    def _patched_init_plugins(plugin_cfg):
        paths = list(plugin_cfg.paths)
        if sync_so not in paths:
            paths.append(sync_so)
        plugin_cfg.paths = paths
        return orig_init_plugins(plugin_cfg)

    hydra_python.init_plugins = _patched_init_plugins

    config = PipelineConfig.from_yaml(str(args.pipeline_config))
    import torch

    if str(config.segmentation.device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_device(config.segmentation.device)

    data = args.dataset.resolve()
    manifest = json.loads((data / "manifest.json").read_text())
    config.dataset.fps = manifest["nominal_fps"]
    dataset = ImageSequenceDataset(data, config={"fps": config.dataset.fps}, depth_scale=1.0)
    if dataset.poses is None or len(dataset.poses) != len(dataset):
        raise ValueError("One camera pose per RGB-D frame is required")

    frames = min(args.max_frames, len(dataset))
    timestamps = json.loads((data / "timestamps.json").read_text())

    class StandaloneRunner(HydraPipelineRunner):
        def wait_for_workers_ready(self, timeout=60.0, check_interval=1.0):
            return super().wait_for_workers_ready(timeout=420.0, check_interval=check_interval)

    runner = StandaloneRunner(
        config,
        dataset,
        hydra_config_path=str(args.hydra_config.resolve()),
        output_dir=args.output,
        match_ros_log_dir=False,
        zmq_url=None,
        enable_logging=True,
        wait_for_workers=True,
        show_progress=False,
    )
    runner.orchestrator.output_dir = args.output
    runner.hydra.parallel_mode = args.parallel_hydra
    runner.overlap_hydra = args.overlap_hydra
    runner.prefetch_frames = args.prefetch
    runner.orchestrator.collect_latency = True
    runner.orchestrator.frame_wall_times = {}
    runner.orchestrator.caption_latency_samples = []

    drain_report = {}
    frame_clock = {}
    sync_state = {"last_count": 0}
    live_features_path = args.live_features_json.resolve()
    live_features_path.parent.mkdir(parents=True, exist_ok=True)

    def drain_semantics(tag: str):
        runner.orchestrator._trigger_query_assignment()
        started = time.monotonic()
        quiet_since = None
        while time.monotonic() - started < args.drain_timeout:
            orch = runner.orchestrator
            sync_state["last_count"] = write_live_features(orch, live_features_path, sync_state["last_count"])
            expected = set(orch.prompted_track_semantic_map.values())
            completed = set(orch.scene_graph_service.corrections.keys())
            sizes = []
            for q in (
                orch.assignment_task_queue,
                orch.selected_groups_queue,
                orch.query_group_queue,
                orch.correction_queue,
            ):
                try:
                    sizes.append(q.qsize())
                except NotImplementedError:
                    sizes.append(-1)
            idle = all(size == 0 for size in sizes) and expected.issubset(completed)
            now = time.monotonic()
            quiet_since = (quiet_since or now) if idle else None
            drain_report.update(
                tag=tag,
                wait_s=round(now - started, 2),
                queued=sizes,
                prompted_semantic_ids=len(expected),
                corrected_semantic_ids=len(completed),
                pending_prompted_ids=len(expected - completed),
                synced_live_corrections=sync_state["last_count"],
            )
            min_wait = min(25.0, args.drain_timeout / 4)
            min_quiet = min(15.0, args.drain_timeout / 6)
            if now - started >= min_wait and quiet_since and now - quiet_since >= min_quiet:
                drain_report["finished"] = True
                break
            if int(now - started) % 15 == 0:
                print(f"Draining semantic work ({tag}):", drain_report, flush=True)
            time.sleep(1.0)
        else:
            drain_report["finished"] = False
            print(f"Semantic drain reached time limit ({tag}):", drain_report, flush=True)
        sync_state["last_count"] = write_live_features(
            runner.orchestrator, live_features_path, sync_state["last_count"]
        )

    def callback(frame_id, frame, label_image, color_image, stats):
        frame_clock.setdefault("first_callback", time.monotonic())
        if (frame_id + 1) % 10 == 0:
            sync_state["last_count"] = write_live_features(
                runner.orchestrator, live_features_path, sync_state["last_count"]
            )
        if (frame_id + 1) % 50 == 0 or frame_id == frames - 1:
            elapsed = time.monotonic() - frame_clock["first_callback"]
            progress = dict(
                stage="mapping_1280x720",
                processed_frames=frame_id + 1,
                total_frames=frames,
                processing_elapsed_s=round(elapsed, 2),
                stream_fps=round(frame_id / max(elapsed, 1e-6), 3),
                recent_cv_ms=round(
                    sum(stats["cv_processing_times"][-100:])
                    / len(stats["cv_processing_times"][-100:])
                    * 1000,
                    2,
                ),
                description_corrections=runner.orchestrator._corrections_stored,
                live_synced_features=sync_state["last_count"],
            )
            print(
                f"Pipeline frame {frame_id+1}/{frames} | fps={progress['stream_fps']} | "
                f"corrections={progress['description_corrections']} | synced={sync_state['last_count']}",
                flush=True,
            )
            (args.output / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")

        # At penultimate frame, drain nearly all semantic batches while Hydra threads are still live
        if frames >= 2 and frame_id == frames - 2:
            frame_clock["steady_stream_end_before_drain"] = time.monotonic()
            if frames > 2:
                frame_clock["steady_frames_per_second"] = (frames - 2) / (
                    frame_clock["steady_stream_end_before_drain"] - frame_clock["first_callback"]
                )
            drain_semantics("pre_final_frame")

        if frame_id != frames - 1:
            return

        # Final frame: drain any remaining track, sync 100% of features to live_features_path,
        # THEN call finish_parallel() so active_window_->flushOutput() triggers a final backend spin
        # that reads all synced features and runs UpdateObjectsFunctor online!
        drain_semantics("final_frame")
        if args.parallel_hydra:
            runner.hydra.pipeline.finish_parallel()
            frame_clock["parallel_finished"] = True
        frame_clock["last_callback_after_geometry_flush"] = time.monotonic()

    started = time.monotonic()
    try:
        stats = runner.run(max_frames=frames, frame_callback=callback)
    finally:
        if args.parallel_hydra and not frame_clock.get("parallel_finished"):
            try:
                runner.hydra.pipeline.finish_parallel()
            except Exception:
                pass

    from object_thumbnails import save_object_thumbnails
    from semantic_request_accounting import summarize_semantic_requests

    final_semantics = summarize_semantic_requests(
        runner.orchestrator.prompted_track_semantic_map,
        runner.orchestrator.scene_graph_service.corrections,
    )
    (args.output / "semantic-request-accounting.json").write_text(json.dumps(final_semantics, indent=2) + "\n")

    captions = (
        yaml.safe_load((args.output / "corrections.yaml").read_text())
        if (args.output / "corrections.yaml").exists()
        else {}
    )
    annotations = captions.get("label_names", []) if isinstance(captions, dict) else []
    described = [
        item for item in annotations if item.get("name", "").strip().lower() not in ("", "unknown")
    ]
    mesh = args.output / "hydra_output/backend/mesh.ply"
    merge_audit_path = args.output / "online-merge-audit.json"
    merge_audit = json.loads(merge_audit_path.read_text()) if merge_audit_path.exists() else {}

    report = dict(
        input_frames=frames,
        processed_frames=stats.get("frames_processed"),
        hydra_successful_steps=runner.hydra.stats.get("frames_processed"),
        native_fused_inputs=runner.hydra.stats.get("native_fused_inputs"),
        elapsed_s=round(time.monotonic() - started, 2),
        semantic_drain=drain_report,
        final_semantic_accounting=final_semantics,
        online_merge_audit=merge_audit,
        mesh=str(mesh),
        mesh_exists=mesh.exists(),
        annotation_entries=len(annotations),
        described_semantic_ids=len(described),
        dataset=str(data),
        resolution=[manifest["width"], manifest["height"]],
        recording_span_s=float(timestamps[frames - 1] - timestamps[0]),
        frame_loop_timing=frame_clock,
        feature_configuration=dict(
            selected_image_clip=config.workers.dam_grounding_config.enable_selectframe_clip_features,
            image_clip_backend=config.workers.dam_grounding_config.selectframe_clip_backend,
            image_clip_model=config.workers.dam_grounding_config.selectframe_clip_model_name,
            sentence_embedding_model=config.workers.dam_grounding_config.sentence_embedding_model_name,
            num_grounding_workers=config.workers.num_grounding_workers,
            grounding_cuda_devices=list(config.grounding.cuda_devices or []),
        ),
    )
    try:
        assert stats.get("frames_processed") == frames, "Incomplete frame processing"
        assert runner.hydra.stats.get("frames_processed") == frames, "Hydra rejected frames"
        if report["native_fused_inputs"] is not None:
            assert report["native_fused_inputs"] == frames, "Native fusion counter mismatch"
        assert mesh.exists(), "No map mesh saved"
        assert described, "No model-generated semantic annotations saved"
        report["object_thumbnails"] = save_object_thumbnails(args.output / "dsg.json", data)
    finally:
        (args.output / "end-to-end-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
