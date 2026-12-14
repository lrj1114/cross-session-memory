# 实验结果

{
  "stage": "finished",
  "input_frames_requested": 8213,
  "completed": true,
  "started_unix": 1793841817.8714976,
  "dynamic_config_experiment": false,
  "real_time_benchmark": false,
  "pid": 2289465,
  "updated_unix": 1793846296.5105808,
  "mapping_gpu_sample_peak_mib": {
    "0": 5840,
    "1": 15756
  },
  "replay": {
    "mode": "offline_acknowledged",
    "real_time_benchmark": false,
    "started_unix": 1793841829.5869074,
    "input_bag": "/home/jialianzheng/daaam-runtime/reproduction-20261104/bags/seq0-full_20261104_131350",
    "completed": false,
    "stage": "draining_output",
    "updated_unix": 1793846174.3136203,
    "frames_sent": 8213,
    "frames_integrated": 8213,
    "current_timestamp_ns": 1673885006859862016
  },
  "integrity_passed": true,
  "finished_unix": 1793846296.501671,
  "frontend_statistics": {
    "operation": "process_frame",
    "count": "8213",
    "mean_ms": "83.47302255716548",
    "std_ms": "29.537322526562725",
    "min_ms": "47.255698",
    "max_ms": "1008.72219",
    "total_ms": "685563.934262",
    "p50_ms": "79.993675",
    "p95_ms": "118.7285892",
    "p99_ms": "141.31338712000002"
  },
  "native_geometry_timing_entries": 8213,
  "mesh_bytes": 113183250,
  "map_output_dir": "/home/jialianzheng/daaam-runtime/integrity-fix-20261105/full8213/map/out_20261105_012348"
}

逐级帧对应：frame-integrity-report.json。离线模式，不能当作10Hz性能或动态准确率成绩。
