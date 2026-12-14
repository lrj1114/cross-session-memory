# CODa seq0官方路径：本轮结果

{
  "stage": "seq0_mapping_and_local_comparison_finished",
  "started_unix": 1793799263.693339,
  "completed": false,
  "strict_single_gpu": false,
  "gpu_devices": [
    0,
    1
  ],
  "qa_embedding_gpu": 4,
  "local_llm_gpu": 3,
  "transport_config": "reliable bag topics + TF max_tries50 + clock tail5s",
  "playback_rate": 0.5,
  "input_frames": 8213,
  "paper_table1_equivalent": false,
  "exact_gpt_evaluation": "not attempted; user has no API service",
  "questions_scored": 26,
  "pid": 381361,
  "updated_unix": 1793801632.9514983,
  "pe_weight_verification": {
    "repo": "facebook/PE-Core-L14-336",
    "revision": "bafb0f76541d399057e980a25947f67acec76575",
    "bytes": 2684747432,
    "sha256": "0cdab5b338cbaa1e7a5dcd1b2fb4c9f4d5df1abd289564658edbab64a650e7e8",
    "payload_proxy_used": false,
    "probe_bytes": 1024,
    "completed": true,
    "elapsed_s": 1420.4981427192688,
    "path": "/home/jialianzheng/daaam-runtime/reproduction-20261104/models/PE-Core-L14-336/PE-Core-L14-336.pt",
    "sha256_verified": true
  },
  "mapping_started_unix": 1793799263.6941578,
  "gpu_peak_total_used_mib": {
    "0": 5840,
    "1": 15770,
    "3": 4065,
    "4": 8412
  },
  "replay_started_unix": 1793799280.5611596,
  "cv_frames_logged": 2260,
  "replay_finished_unix": 1793800933.1274464,
  "mapping_finished_unix": 1793801040.6700754,
  "map_output_dir": "/home/jialianzheng/daaam-runtime/reproduction-20261104/runs/ros-seq0-pe-full-reliable/out_20261104_133434",
  "frontend_statistics": {
    "operation": "process_frame",
    "count": "7436",
    "mean_ms": "82.80891397969339",
    "std_ms": "27.119420205942923",
    "min_ms": "46.166713",
    "max_ms": "889.824206",
    "total_ms": "615767.084353",
    "p50_ms": "78.931861",
    "p95_ms": "117.83946525",
    "p99_ms": "140.1334818999999"
  },
  "native_geometry_timing_entries": 6110,
  "mesh_bytes": 110792401,
  "map_node_prefix_counts": {
    "O": 883,
    "o": 678,
    "a": 1398,
    "t": 4345
  },
  "questions_attempted": 30,
  "questions_answered": 26,
  "seq0_pipeline_completed": true,
  "finished_unix": 1793801632.951496,
  "remaining": [
    "Other six benchmark sequences not downloaded",
    "Exact GPT-5-mini scores unavailable",
    "Paper-matched depth, TensorRT, dependency and single-GPU runtime evaluation pending",
    "Text answers require manual grading; reconstructed references need verification"
  ]
}

本地问答分类指标（不是论文表1）：

{
  "ALL": {
    "attempted": 30,
    "answered": 26,
    "binary_questions": 4,
    "binary_accuracy_failures_count_wrong": 0.75,
    "position_error_m_valid_answers": 11,
    "position_error_m_mean_on_valid_answers": 46.546973096354854,
    "temporal_error_min_valid_answers": 8,
    "temporal_error_min_mean_on_valid_answers": 1.4078737500000005
  },
  "SHORT": {
    "attempted": 10,
    "answered": 8,
    "binary_questions": 3,
    "binary_accuracy_failures_count_wrong": 1.0,
    "position_error_m_valid_answers": 2,
    "position_error_m_mean_on_valid_answers": 14.378506304595291,
    "temporal_error_min_valid_answers": 2,
    "temporal_error_min_mean_on_valid_answers": 3.244434166666668
  },
  "MEDIUM": {
    "attempted": 10,
    "answered": 8,
    "binary_questions": 0,
    "position_error_m_valid_answers": 3,
    "position_error_m_mean_on_valid_answers": 41.15754077406803,
    "temporal_error_min_valid_answers": 3,
    "temporal_error_min_mean_on_valid_answers": 0.9888405555555558
  },
  "LONG": {
    "attempted": 10,
    "answered": 10,
    "binary_questions": 1,
    "binary_accuracy_failures_count_wrong": 0.0,
    "position_error_m_valid_answers": 6,
    "position_error_m_mean_on_valid_answers": 59.96451152141813,
    "temporal_error_min_valid_answers": 3,
    "temporal_error_min_mean_on_valid_answers": 0.6025333333333334
  }
}
