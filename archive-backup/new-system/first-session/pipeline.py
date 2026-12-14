"""First-session mapping runner, copied from the successful historical entry.

Input: prepared RGB-D, camera calibration, timestamps and T_world_camera poses.
Processing: DAAAM FastSAM/BoT-SORT/DAM plus native Hydra/Khronos fusion.
Output: mesh, scene graph, descriptions and exact frame/semantic accounting.
Launch via ../run_first_session.py, which supplies environment and configuration.
"""
import argparse
import json
from pathlib import Path
import time
import yaml


def main():
    from daaam.config import PipelineConfig
    from daaam.datasets import ImageSequenceDataset
    from daaam.hydra.runner import HydraPipelineRunner

    parser=argparse.ArgumentParser()
    parser.add_argument('--max-frames',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--drain-timeout',type=float,default=300)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--pipeline-config',type=Path,required=True)
    parser.add_argument('--hydra-config',type=Path,required=True)
    parser.add_argument('--scale',type=float,default=1)
    parser.add_argument('--parallel-hydra',action='store_true')
    parser.add_argument('--overlap-hydra',action='store_true')
    parser.add_argument('--prefetch',action='store_true')
    args=parser.parse_args()
    verification=Path('/home/jialianzheng/DAAAM/checkpoints/dam/DAM-3B/download-verification.json')
    assert verification.exists(),'DAM download/verification must finish first'
    for item in json.loads(verification.read_text())['files']:
        assert item['sha256']==item['expected_sha256'],'Unverified model file'
    if args.output.exists():
        raise FileExistsError('Use a fresh output folder')
    config=PipelineConfig.from_yaml(str(args.pipeline_config))
    import torch
    if str(config.segmentation.device).startswith('cuda') and torch.cuda.is_available():
        torch.cuda.set_device(config.segmentation.device)
    data=args.dataset
    manifest_path=data/'manifest.json'
    input_manifest={}
    if manifest_path.exists():
        input_manifest=json.loads(manifest_path.read_text())
        config.dataset.fps=input_manifest['nominal_fps']
    dataset=ImageSequenceDataset(data,config={'fps':config.dataset.fps},depth_scale=1.0)
    if dataset.poses is None or len(dataset.poses) != len(dataset):
        raise ValueError('One camera pose per RGB-D frame is required; no identity fallback')
    input_manifest['pose_source'] = input_manifest.get('pose_source', input_manifest.get('selected_pose_method', 'saved camera poses'))
    if not 0 < args.scale <= 1:
        raise ValueError('scale must be in (0,1]')
    if args.scale != 1:
        import copy
        import cv2
        import numpy as np
        base=dataset
        class ScaledDataset:
            def __len__(self):return len(base)
            def __getitem__(self,index):
                frame=base[index]
                h,w=frame.rgb_image.shape[:2]
                nw,nh=round(w*args.scale),round(h*args.scale)
                sx,sy=nw/w,nh/h
                frame.rgb_image=cv2.resize(frame.rgb_image,(nw,nh),interpolation=cv2.INTER_AREA)
                frame.depth_image=cv2.resize(frame.depth_image,(nw,nh),interpolation=cv2.INTER_NEAREST)
                frame.camera_info=copy.deepcopy(frame.camera_info)
                K=np.asarray(frame.camera_info['intrinsics'],dtype=float)
                K[0,0]*=sx;K[1,1]*=sy
                K[0,2]=(K[0,2]+0.5)*sx-0.5;K[1,2]=(K[1,2]+0.5)*sy-0.5
                frame.camera_info.update(intrinsics=K.tolist(),width=nw,height=nh)
                return frame
        dataset=ScaledDataset()
        # Preserve area thresholds in angular/image-relative units.
        config.segmentation.min_mask_region_area=max(1,round(config.segmentation.min_mask_region_area*args.scale**2))
        config.workers.assignment_config.min_mask_region_area=max(1,round(config.workers.assignment_config.min_mask_region_area*args.scale**2))
    frames=min(args.max_frames,len(dataset))
    timestamps=json.loads((data/'timestamps.json').read_text())

    class StandaloneRunner(HydraPipelineRunner):
        def wait_for_workers_ready(self,timeout=60.0,check_interval=1.0):
            return super().wait_for_workers_ready(timeout=300.0,check_interval=check_interval)

    runner=StandaloneRunner(config,dataset,
        hydra_config_path=str(args.hydra_config.resolve()),
        output_dir=args.output,match_ros_log_dir=False,zmq_url=None,
        enable_logging=True,wait_for_workers=True,show_progress=False)
    runner.orchestrator.output_dir = args.output
    runner.hydra.parallel_mode=args.parallel_hydra
    runner.overlap_hydra=args.overlap_hydra
    runner.prefetch_frames=args.prefetch
    runner.orchestrator.collect_latency=True
    runner.orchestrator.frame_wall_times={}
    runner.orchestrator.caption_latency_samples=[]
    drain_report={}
    frame_clock={}

    def callback(frame_id,frame,label_image,color_image,stats):
        frame_clock.setdefault('first_callback',time.monotonic())
        if (frame_id+1)%50==0:
            print(f'Pipeline frame {frame_id+1}/{frames}; corrections={runner.orchestrator._corrections_stored}',flush=True)
            elapsed=time.monotonic()-frame_clock['first_callback']
            progress=dict(stage='mapping',processed_frames=frame_id+1,total_frames=frames,
                processing_elapsed_s=elapsed,stream_fps=frame_id/max(elapsed,1e-6),
                recent_cv_ms=sum(stats['cv_processing_times'][-100:])/len(stats['cv_processing_times'][-100:])*1000,
                description_corrections=runner.orchestrator._corrections_stored)
            (args.output/'progress.json').write_text(json.dumps(progress,indent=2))
        if frame_id!=frames-1:
            return
        if args.parallel_hydra:
            runner.hydra.pipeline.finish_parallel()
        frame_clock['last_callback_after_geometry_flush']=time.monotonic()
        if frames>1:
            frame_clock['steady_frames_per_second']=(frames-1)/(frame_clock['last_callback_after_geometry_flush']-frame_clock['first_callback'])
        # Cover eligible tracks from the final partial assignment interval.
        runner.orchestrator._trigger_query_assignment()
        started=time.monotonic()
        quiet_since=None
        while time.monotonic()-started<args.drain_timeout:
            orch=runner.orchestrator
            expected=set(orch.prompted_track_semantic_map.values())
            completed=set(orch.scene_graph_service.corrections.keys())
            sizes=[]
            for q in (orch.assignment_task_queue,orch.selected_groups_queue,orch.query_group_queue,orch.correction_queue):
                try:sizes.append(q.qsize())
                except NotImplementedError:sizes.append(-1)
            idle=all(size==0 for size in sizes) and expected.issubset(completed)
            now=time.monotonic()
            quiet_since=(quiet_since or now) if idle else None
            drain_report.update(wait_s=now-started,queued=sizes,prompted_semantic_ids=len(expected),
                                corrected_semantic_ids=len(completed),pending_prompted_ids=len(expected-completed))
            if now-started>=min(60,args.drain_timeout/2) and quiet_since and now-quiet_since>=min(30,args.drain_timeout/3):
                drain_report['finished']=True
                break
            if int(now-started)%15==0:
                print('Draining semantic work:',drain_report,flush=True)
            time.sleep(1)
        else:
            drain_report['finished']=False
            print('Semantic drain reached time limit:',drain_report,flush=True)

    started=time.monotonic()
    stats=runner.run(max_frames=frames,frame_callback=callback)
    # Drain-loop counters describe the final-frame wait, not necessarily post-shutdown state.
    # Preserve them and separately save exact remaining IDs after all shutdown stages.
    from object_thumbnails import save_object_thumbnails
    from semantic_request_accounting import summarize_semantic_requests
    final_semantics=summarize_semantic_requests(
        runner.orchestrator.prompted_track_semantic_map,
        runner.orchestrator.scene_graph_service.corrections)
    (args.output/'semantic-request-accounting.json').write_text(json.dumps(final_semantics,indent=2))
    captions=yaml.safe_load((args.output/'corrections.yaml').read_text()) if (args.output/'corrections.yaml').exists() else {}
    annotations=captions.get('label_names',[]) if isinstance(captions,dict) else []
    described=[item for item in annotations if item.get('name','').strip().lower() not in ('','unknown')]
    mesh=args.output/'hydra_output/backend/mesh.ply'
    report=dict(input_frames=frames,processed_frames=stats.get('frames_processed'),
                hydra_successful_steps=runner.hydra.stats.get('frames_processed'),
                native_fused_inputs=runner.hydra.stats.get('native_fused_inputs'),
                elapsed_s=time.monotonic()-started,semantic_drain=drain_report,
                final_semantic_accounting=final_semantics,
                mesh=str(mesh),mesh_exists=mesh.exists(),
                annotation_entries=len(annotations),described_semantic_ids=len(described),
                uses_lidar=input_manifest.get('uses_lidar',False),
                uses_body_trajectory=input_manifest.get('uses_body_trajectory',False),
                pose_source=input_manifest.get('pose_source','camera-only RGB-D visual odometry'),
                loop_constraints_used=input_manifest.get('loop_constraints_used'),
                image_scale=args.scale,parallel_hydra=args.parallel_hydra,
                overlap_hydra=args.overlap_hydra,
                prefetch=args.prefetch,
                frame_loop_timing=frame_clock,
                caption_latency_samples=runner.orchestrator.caption_latency_samples,
                dataset=str(data),
                recording_span_s=float(timestamps[frames-1]-timestamps[0]),
                limitations=[input_manifest.get('pose_limitations') or
                              'Saved camera poses are reused. Independent geometry accuracy is unverified; the manifest does not establish the loop-closure configuration.',
                             'Region clustering/summaries are separate postprocessing; feature execution is recorded in feature_configuration.'],
                feature_configuration=dict(selected_image_clip=config.workers.dam_grounding_config.enable_selectframe_clip_features,
                    sentence_embedding_model=config.workers.dam_grounding_config.sentence_embedding_model_name,
                    image_clip_model=config.workers.dam_grounding_config.selectframe_clip_model_name))
    try:
        assert stats.get('frames_processed')==frames,'Incomplete frame processing'
        assert runner.hydra.stats.get('frames_processed')==frames,'Hydra rejected frames'
        if report['native_fused_inputs'] is not None:
            assert report['native_fused_inputs']==frames,'Native fusion counter mismatch'
        assert mesh.exists(),'No map mesh saved'
        assert described,'No model-generated semantic annotations saved'
        report['object_thumbnails'] = save_object_thumbnails(args.output/'dsg.json', data)
    finally:
        (args.output/'end-to-end-report.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
