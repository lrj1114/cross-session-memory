"""Read-only diagnosis of the active static tracking path and recorded timings."""
import csv
import json
from pathlib import Path
import re
import statistics
from datetime import datetime
from zoneinfo import ZoneInfo
import yaml

ROOT=Path('/home/jialianzheng')
OUT=ROOT/'daaam-runtime/4d-runtime-audit-20261104'
OUT.mkdir(exist_ok=True)

def scan_run(name):
    path=ROOT/'daaam-runtime/improvements-20261102'/name
    audit=json.loads((path/'semantic-lifecycle-audit.json').read_text())
    job=json.loads((path/'end-to-end-report.json').read_text())
    profiler={row['operation']:{k:float(row[k]) for k in ['count','mean_ms','p95_ms','total_ms']} for row in csv.DictReader((path/'performance_statistics.csv').open())}
    logs='\n'.join(p.read_text() for p in (path/'logs').glob('*Ground*'))
    masks=[int(x) for x in re.findall(r'Querying DAM agent with \d+ images and (\d+) total masks',logs)]
    seconds=[float(x)/1000 for x in re.findall(r'dam_agent.query_multi_image_multi_mask - execution time: ([\d.]+) ms',logs)]
    assert len(masks)==len(seconds)>0
    events=[json.loads(s) for s in (path/'semantic-lifecycle.jsonl').read_text().splitlines()]
    return dict(input_frames=job['input_frames'],main_loop_fps=job['frame_loop_timing']['steady_frames_per_second'],
                job_seconds=job['elapsed_s'],dynamic_trajectory_objects=audit['native_dynamic_objects_with_nonempty_trajectory'],
                latency_mean_seconds={k:statistics.mean(s[k] for s in job['caption_latency_samples'] if k in s) for k in ['request_to_caption_wall_s','first_observation_to_caption_wall_s']},
                latency_percentiles=audit['caption_latency'],queue_full_rejections=sum(e['event']=='prompt_rejected' and e.get('reason')=='queue_full' for e in events),
                pure_dam_calls=len(seconds),pure_dam_total_seconds=sum(seconds),pure_dam_mean_batch_seconds=statistics.mean(seconds),
                mask_batch_sizes=dict(min=min(masks),max=max(masks),mean=statistics.mean(masks)),
                amortized_pure_dam_seconds_per_mask=sum(seconds)/sum(masks),profile=profiler,
                caveat='Request/object weighted delay is not paper batch semantic lifting latency; pure DAM call excludes CLIP, selection, waiting and map application. Timers may contain async work and CPU scheduling; not a CUDA kernel profile.')

tracker=ROOT/'daaam-ws/src/khronos/khronos/src/active_window/tracking/external_tracker.cpp'
code=tracker.read_text()
assert 'track.is_dynamic = false;' in code
assert 'track.observations.emplace_back(processing_stamp_, observation.id, -1);' in code
config=ROOT/'daaam-runtime/multi-session-20261031/hydra-grounded.yaml'
cfg=yaml.safe_load(config.read_text())
assert cfg['active_window']['tracker']['type']=='ExternalTracker'
merge=json.loads((ROOT/'daaam-runtime/multi-session-20261031/merged/merge-report.json').read_text())
report=dict(checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            static_path=dict(active_tracker_type=cfg['active_window']['tracker']['type'],config=str(config),source=str(tracker),
                             creation_dynamic_flag=False,observation_dynamic_cluster_id=-1,
                             explanation='This selected tracker does not generate dynamic observations. Flipping one flag cannot create missing dynamic clusters.',
                             provenance='Source unmodified in current Khronos working tree; source-level diagnosis, no new binary-instrumented dynamic run.'),
            cross_session_identity=merge['cross_session_object_identity'],
            runs={name:scan_run(name) for name in ['isolated-single-gpu-600','refined-full']},
            scope='Analysis of existing runs only; no new FPS experiment or completed 4D fix claimed')
(OUT/'evidence.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='runs'},ensure_ascii=False,indent=2))
for name,run in report['runs'].items():
    print(name,json.dumps({k:v for k,v in run.items() if k!='profile'},ensure_ascii=False))
