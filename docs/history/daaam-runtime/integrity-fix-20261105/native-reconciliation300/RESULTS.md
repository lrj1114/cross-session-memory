# 实验结果

{
  "stage": "finished",
  "input_frames_requested": 300,
  "completed": true,
  "started_unix": 1793846300.613364,
  "dynamic_config_experiment": true,
  "real_time_benchmark": false,
  "pid": 1861095,
  "updated_unix": 1793846442.2462277,
  "native_change_backend_experiment": true,
  "mapping_gpu_sample_peak_mib": {
    "0": 5412,
    "1": 15660
  },
  "replay": {
    "mode": "offline_acknowledged",
    "real_time_benchmark": false,
    "started_unix": 1793846312.3666532,
    "input_bag": "/home/jialianzheng/daaam-runtime/reproduction-20261104/bags/seq0-full_20261104_131350",
    "completed": false,
    "stage": "draining_output",
    "updated_unix": 1793846411.038814,
    "frames_sent": 300,
    "frames_integrated": 300,
    "current_timestamp_ns": 1673884215492676864
  },
  "integrity_passed": true,
  "finished_unix": 1793846442.2451932,
  "frontend_statistics": {
    "operation": "process_frame",
    "count": "300",
    "mean_ms": "112.44123591999998",
    "std_ms": "24.15795028878567",
    "min_ms": "90.650271",
    "max_ms": "467.560426",
    "total_ms": "33732.370775999996",
    "p50_ms": "110.806703",
    "p95_ms": "126.46840095000002",
    "p99_ms": "145.0788205499997"
  },
  "native_geometry_timing_entries": 300,
  "map_output_dir": "/home/jialianzheng/daaam-runtime/integrity-fix-20261105/native-reconciliation300/map/out_20261105_023831"
}

逐级帧对应：frame-integrity-report.json。离线模式，不能当作10Hz性能或动态准确率成绩。
