# 新完整seq0的小模型对照结果

{
  "pid": 2448425,
  "started_unix": 1793864940.969448,
  "stage": "finished",
  "completed": true,
  "model": "Qwen3-4B-Q4_K_M",
  "source_complete_frames": 8213,
  "paper_equivalent": false,
  "new_network_downloads": false,
  "embedding_gpu": 4,
  "llm_gpu": 5,
  "updated_unix": 1793865577.791745,
  "sampled_total_gpu_peak_mib": {
    "4": 8412,
    "5": 7508
  },
  "questions_attempted": 30,
  "questions_answered": 28,
  "metrics": {
    "ALL": {
      "attempted": 30,
      "answered": 28,
      "binary_questions": 4,
      "binary_accuracy_failures_count_wrong": 0.5,
      "position_error_m_valid_answers": 12,
      "position_error_m_mean_on_valid_answers": 29.424558193229444,
      "temporal_error_min_valid_answers": 8,
      "temporal_error_min_mean_on_valid_answers": 1.7659468749999998
    },
    "SHORT": {
      "attempted": 10,
      "answered": 9,
      "binary_questions": 3,
      "binary_accuracy_failures_count_wrong": 0.6666666666666666,
      "position_error_m_valid_answers": 2,
      "position_error_m_mean_on_valid_answers": 11.173611261638435,
      "temporal_error_min_valid_answers": 2,
      "temporal_error_min_mean_on_valid_answers": 3.176100833333334
    },
    "MEDIUM": {
      "attempted": 10,
      "answered": 9,
      "binary_questions": 0,
      "position_error_m_valid_answers": 4,
      "position_error_m_mean_on_valid_answers": 29.454253568976483,
      "temporal_error_min_valid_answers": 3,
      "temporal_error_min_mean_on_valid_answers": 0.9326116666666661
    },
    "LONG": {
      "attempted": 10,
      "answered": 10,
      "binary_questions": 1,
      "binary_accuracy_failures_count_wrong": 0.0,
      "position_error_m_valid_answers": 6,
      "position_error_m_mean_on_valid_answers": 35.488410253261755,
      "temporal_error_min_valid_answers": 3,
      "temporal_error_min_mean_on_valid_answers": 1.6591794444444445
    }
  },
  "finished_unix": 1793865577.7917416
}

仅本地4B量化模型、单序列、公开重建参考；可解析不等于正确，文字题仍需人工评分，非论文同协议成绩。
