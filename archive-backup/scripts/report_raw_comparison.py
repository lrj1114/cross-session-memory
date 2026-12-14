#!/usr/bin/env python3
"""Read-only, reproducible summaries of the two recorded RGB-D processing runs.

No model, replay ingestion, or localization is run by this report. A running
worker may continue writing; the report records the status publication frontier
and only compares complete frame-log records at or before that frontier.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import statistics


DEFAULT_FOLDER = Path('artifacts/online/raw-stream')
DEFAULT_METADATA = Path('/home/jialianzheng/demo-l3/20260914_111154/realsense.metadata.json')
DEFAULT_EXPORTER = Path('/home/jialianzheng/daaam-tools/export_realsense_rgbd.py')
DINO_CATEGORIES = ['fire_extinguisher', 'fire_hydrant', 'fire_cabinet', 'drain',
                   'manhole_cover', 'barrier', 'traffic_cone', 'electrical_box']


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    at = (len(values)-1)*fraction
    low = int(at)
    return values[low] + (values[min(low+1, len(values)-1)]-values[low])*(at-low)


def summarize_frames(frames):
    """Describe evaluated samples, breaking localization streaks at input gaps.

    The outage value is the timestamp span from the first through the last
    consecutively evaluated unlocalized sample. It deliberately does not fill
    skipped or unevaluated source frames, and is not a pose accuracy measure.
    """
    frames = sorted(frames, key=lambda row: row['frame_id'])
    localized = sum(row.get('localization', {}).get('status') == 'localized' for row in frames)
    longest = dict(frames=0, duration_s=0., start_frame_id=None, end_frame_id=None,
                   start_timestamp=None, end_timestamp=None)
    streak = []
    previous = None
    for row in frames:
        if row['frame_id'] != (previous+1 if previous is not None else row['frame_id']):
            streak = []
        if row.get('localization', {}).get('status') == 'localized':
            streak = []
        else:
            streak.append(row)
            duration = float(row['timestamp'])-float(streak[0]['timestamp'])
            if duration > longest['duration_s'] or len(streak) > longest['frames'] and duration == longest['duration_s']:
                longest = dict(frames=len(streak), duration_s=duration,
                    start_frame_id=streak[0]['frame_id'], end_frame_id=row['frame_id'],
                    start_timestamp=streak[0]['timestamp'], end_timestamp=row['timestamp'])
        previous = row['frame_id']
    latencies = [float(row['latency_ms']) for row in frames if row.get('latency_ms') is not None]
    totals = [float(row['frame_total_ms']) for row in frames if row.get('frame_total_ms') is not None]
    return dict(evaluated_frames=len(frames), first_frame_id=frames[0]['frame_id'] if frames else None,
        last_frame_id=frames[-1]['frame_id'] if frames else None,
        first_timestamp=frames[0]['timestamp'] if frames else None,
        last_timestamp=frames[-1]['timestamp'] if frames else None,
        input_sample_span_s=float(frames[-1]['timestamp'])-float(frames[0]['timestamp']) if frames else 0.,
        source_frame_gaps=sum(max(0, right['frame_id']-left['frame_id']-1) for left, right in zip(frames, frames[1:])),
        localized_frames=localized, localization_gate_pass_fraction=localized/len(frames) if frames else None,
        longest_consecutive_unlocalized=longest,
        callback_total_s=sum(latencies)/1000,
        callback_fps=len(latencies)*1000/sum(latencies) if sum(latencies) else None,
        callback_latency_mean_ms=statistics.mean(latencies) if latencies else None,
        callback_latency_p95_ms=percentile(latencies, .95),
        frame_total_samples=len(totals), frame_total_sum_s=sum(totals)/1000,
        frame_total_p95_ms=percentile(totals, .95))


def load_frames(path, frontier):
    frames, incomplete = [], 0
    if not path.is_file():
        return frames, incomplete
    with path.open() as stream:
        for line in stream:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                # A concurrent worker can leave its current last line partial.
                if not line.endswith('\n'):
                    incomplete += 1
                    break
                raise
            if frontier is None or int(item['frame_id']) <= frontier:
                # Do not retain huge association/event lists for reporting.
                frames.append({key: item.get(key) for key in
                    ['frame_id', 'timestamp', 'localization', 'latency_ms', 'frame_total_ms']})
    return frames, incomplete


def database_metrics(path, session, frame_ids):
    empty = dict(observations=0, observed_entities=0, observed_tracks=0, track_id_observations=0,
                 semantic_revisions=0, described_tracks=0, described_entities=0,
                 category_counts={}, semantic_timeline_lag_mean_s=None,
                 semantic_timeline_lag_p95_s=None, semantic_return_delay_mean_s=None,
                 semantic_return_delay_p95_s=None, dam_grounding_batches=0,
                 dam_grounding_batch_latency_mean_s=None, dam_grounding_batch_latency_p95_s=None,
                 description_completed_wall_first_unix_s=None, description_completed_wall_last_unix_s=None)
    if not path.is_file() or not frame_ids:
        return empty
    # The connection and transaction are read-only, even while the worker runs.
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        low, high = min(frame_ids), max(frame_ids)
        ids = set(frame_ids)
        entities, tracks, categories = set(), set(), {}
        observations = track_observations = 0
        for frame, entity, track, category, count in db.execute('''SELECT frame_id,entity_id,
                json_extract(data,'$.track_id'),json_extract(data,'$.category'),count(*)
                FROM online_observations WHERE session_id=? AND CAST(frame_id AS INTEGER) BETWEEN ? AND ?
                GROUP BY frame_id,entity_id,json_extract(data,'$.track_id'),json_extract(data,'$.category')''',
                (session, low, high)):
            if int(frame) not in ids:
                continue
            observations += count
            entities.add(entity)
            if track:
                tracks.add(track)
                track_observations += count
            categories[category or 'unknown'] = categories.get(category or 'unknown', 0)+count
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        revisions, described_tracks, described_entities, delays = 0, set(), set(), []
        batch_latencies, completion_wall_times = {}, []
        if 'online_semantic_revisions' in tables:
            for (data,) in db.execute('''SELECT data FROM online_semantic_revisions
                    WHERE json_extract(data,'$.session_id')=?''', (session,)):
                revision = json.loads(data)
                source_frame = revision.get('evidence', {}).get('source_frame_id',
                    revision.get('evidence', {}).get('frame_id'))
                if source_frame is None or int(source_frame) not in ids:
                    continue
                if not str(revision.get('description', '')).strip():
                    continue
                revisions += 1
                if revision.get('track_id'):
                    described_tracks.add(revision['track_id'])
                described_entities.add(revision['entity_id'])
                if revision.get('available_at') is not None and revision.get('observed_at') is not None:
                    delays.append(float(revision['available_at'])-float(revision['observed_at']))
                evidence = revision.get('evidence', {})
                latency = evidence.get('grounding_latency_s')
                if latency is not None:
                    # All masks in one request carry the batch's elapsed time;
                    # avoid counting the same inference call once per mask.
                    batch_id = evidence.get('request_id') or revision.get('revision_id') or str(revisions)
                    batch_latencies[batch_id] = max(batch_latencies.get(batch_id, 0.), float(latency))
                if evidence.get('description_generated_at') is not None:
                    completion_wall_times.append(float(evidence['description_generated_at']))
    lag_mean = statistics.mean(delays) if delays else None
    lag_p95 = percentile(delays, .95)
    return dict(observations=observations, observed_entities=len(entities),
        observed_tracks=len(tracks) if tracks or not observations else None,
        track_id_observations=track_observations,
        semantic_revisions=revisions, described_tracks=len(described_tracks),
        described_entities=len(described_entities), category_counts=categories,
        semantic_timeline_lag_mean_s=lag_mean, semantic_timeline_lag_p95_s=lag_p95,
        # Retained for readers of reports generated before these names were
        # clarified. These aliases are not pure model inference durations.
        semantic_return_delay_mean_s=lag_mean, semantic_return_delay_p95_s=lag_p95,
        dam_grounding_batches=len(batch_latencies),
        dam_grounding_batch_latency_mean_s=statistics.mean(batch_latencies.values()) if batch_latencies else None,
        dam_grounding_batch_latency_p95_s=percentile(batch_latencies.values(), .95),
        description_completed_wall_first_unix_s=min(completion_wall_times) if completion_wall_times else None,
        description_completed_wall_last_unix_s=max(completion_wall_times) if completion_wall_times else None)


def run_report(folder, run_id):
    run_dir = folder/run_id
    status = read_json(run_dir/'status.json', {})
    # Older runs have metrics_frame_id but no input duration field.
    frontier = status.get('metrics_frame_id')
    if frontier is None:
        frontier = status.get('latest_frame', {}).get('frame_id')
    if frontier is None and status.get('processed_frames') == 0:
        frontier = -1
    frames, incomplete = load_frames(run_dir/'frames.ndjson', frontier)
    session = f"{status.get('source_session', '')}-{run_id}"
    model = status.get('semantic_model', 'grounding_dino')
    elapsed = status.get('wall_s')
    if elapsed is None and status.get('fps') and status.get('processed_frames') is not None:
        elapsed = status['processed_frames']/status['fps']
    return dict(run_id=run_id, status=status.get('status', 'missing'),
        complete=status.get('status') == 'completed' and not status.get('running'),
        running=bool(status.get('running')), source_session=status.get('source_session'),
        coordinate_frame=status.get('coordinate_frame'), paced=status.get('paced'),
        model=model, category_scope='all FastSAM/BoT-SORT mask tracks' if model == 'daaam_native_dam' else 'eight prompted facility classes',
        prompted_categories=None if model == 'daaam_native_dam' else DINO_CATEGORIES,
        tracking=dict(with_reid=model == 'daaam_native_dam', track_buffer=30 if model == 'daaam_native_dam' else 10,
            source='src/park_memory/realtime_perception.py; configuration for these comparison runs'),
        input_frames=status.get('input_frames'), dropped_input_frames=status.get('dropped_frames'),
        input_duration_s=status.get('source_duration_s'),
        status_processed_frames=status.get('processed_frames'), status_updated_at=status.get('updated_at'),
        input_sensor_elapsed_s=status.get('sensor_elapsed_s'), startup_s=status.get('startup_s'),
        wall_s=elapsed, wall_s_is_final=status.get('wall_s') is not None,
        startup_plus_wall_s=(status.get('startup_s', 0.)+elapsed) if elapsed is not None else None,
        end_to_end_fps=status.get('fps'), processing_callback_fps=status.get('processing_fps'),
        semantic_drain_s=status.get('semantic_drain_s'), semantics=status.get('semantics', {}),
        frame_log=str(run_dir/'frames.ndjson'), database=str(run_dir/'live.sqlite3'),
        partial_trailing_log_records_ignored=incomplete,
        all_evaluated=summarize_frames(frames),
        database_all_evaluated=database_metrics(run_dir/'live.sqlite3', session, {row['frame_id'] for row in frames}),
        _frames=frames, _session=session)


def resolution_evidence(config, metadata_path, exporter_path):
    dataset = Path(config.get('source_dataset', ''))
    metadata = read_json(metadata_path, {})
    export = read_json(dataset/'export-report.json', {})
    color = metadata.get('profiles', {}).get('color', '')
    dimensions = re.fullmatch(r'(\d+)x(\d+)@(\d+)', color)
    original = [int(dimensions[1]), int(dimensions[2])] if dimensions else None
    source_fps = int(dimensions[3]) if dimensions else None
    scale = export.get('image_scale')
    resized = [round(x*scale) for x in original] if original and scale else config.get('input_resolution')
    duration = export.get('duration_s')
    return dict(recording_metadata=str(metadata_path), original_color_profile=color,
        original_color_resolution=original, original_color_fps=source_fps,
        depth_profile=metadata.get('profiles', {}).get('depth'),
        recording_duration_s=metadata.get('duration_s'), export_report=str(dataset/'export-report.json'),
        exporter=str(exporter_path), exporter_defaults=dict(stride=3, scale=.5),
        stride=export.get('stride'), image_scale=scale, processing_resolution=resized,
        source_color_frames_seen=export.get('source_color_frames_seen'),
        exported_frames=export.get('frames'), exported_duration_s=duration,
        exported_average_fps=(export['frames']-1)/duration if duration and export.get('frames') else None,
        reason='已有 RGB-D 导出预处理按 stride=3 取帧，并将宽高各缩小一半；不是浏览器播放时缩小，也不是原始相机只拍到 640×360。',
        tradeoff='像素数量降至原来的四分之一，降低读取、计算和存储开销，同时损失远处小物体细节；本报告不量化准确率。')


def build_report(folder=DEFAULT_FOLDER, *, metadata_path=DEFAULT_METADATA, exporter_path=DEFAULT_EXPORTER):
    folder, metadata_path, exporter_path = Path(folder), Path(metadata_path), Path(exporter_path)
    config = read_json(folder/'comparison.json', {})
    runs = {key: run_report(folder, config[key+'_run']) for key in ['baseline', 'native']}
    shared = set(row['frame_id'] for row in runs['baseline']['_frames']) & set(row['frame_id'] for row in runs['native']['_frames'])
    for run in runs.values():
        run['matched_inputs'] = summarize_frames([row for row in run['_frames'] if row['frame_id'] in shared])
        run['database_matched_inputs'] = database_metrics(Path(run['database']), run['_session'], shared)
        run.pop('_frames')
        run.pop('_session')
    exported = resolution_evidence(config, metadata_path, exporter_path)
    for run in runs.values():
        if run['input_duration_s'] is None:
            run['input_duration_s'] = exported['exported_duration_s']
    complete = all(run['complete'] and run['all_evaluated']['evaluated_frames'] == run['input_frames'] and not run['dropped_input_frames'] for run in runs.values())
    return dict(schema_version='raw-comparison-v1', generated_at=datetime.now(timezone.utc).isoformat(),
        session_id=config.get('session_id'), complete=complete,
        status='complete' if complete else 'partial',
        comparison_scope=config.get('comparison_scope'), input=exported,
        matched_source_frame_count=len(shared), matched_source_frame_first=min(shared) if shared else None,
        matched_source_frame_last=max(shared) if shared else None,
        matched_source_frame_gaps=(max(shared)-min(shared)+1-len(shared)) if shared else 0,
        runs=runs,
        definitions=dict(localization_gate_pass_fraction='处理帧中通过程序定位门槛的比例，不是定位准确率；未与真值轨迹比较。',
            longest_consecutive_unlocalized='连续输入帧均未通过定位门槛时，首末已处理样本时间戳之差；跳过或未评估的输入帧会中断区间，末样本后的时间不补算。',
            wall_s='输入处理循环至最终结果发布，包含帧读取、处理、发布及语义收尾；不包含启动准备。运行中的数值由已发布 processed_frames/fps 推算。',
            callback_fps='仅 process_rgbd 回调耗时的吞吐，不等于包含读取和发布的全流程吞吐。',
            matched_inputs='两次已发布帧日志的相同源 frame_id 交集；局部对比不借用 baseline 的整段吞吐。',
            database_scope='仅本次视频派生 session_id 的观测与这些输入帧对应的描述；第一期基线历史不计入。',
            observed_tracks='本次范围内存档中有 track_id 的不同跟踪轨迹数；同一物体断轨后可能占多个轨迹。旧 DINO 存档未保存 track_id 时为 null，不能当作零条轨迹。',
            described_tracks='本范围内至少有一条成功写入 DAM 描述的不同源 track_id 数；以 observed_tracks 为分母时只表示跟踪轨迹的描述覆盖率，不是物理物体识别率或准确率。',
            semantic_timeline_lag='available_at-observed_at：逻辑可用时间减源画面拍摄时间。当前未限速运行采用 max(当前源帧时间, 首帧源时间+处理墙钟已用时) 作为 available_at，因此包含处理落后、选帧、排队和写回等影响，不是纯模型推理延迟，也不是纯粹的源视频帧间隔。',
            semantic_return_delay='兼容旧字段 semantic_return_delay_* 的别名；含义与 semantic_timeline_lag_* 相同，不是模型推理耗时。',
            dam_grounding_batch_latency='源 evidence.grounding_latency_s：DAM 批次调用开始至返回并整理描述的墙钟耗时，不含此前选帧和排队；按 request_id 去重，同一批多个物体不重复计数，不是逐个物体的独立推理耗时。',
            description_completed_wall_time='evidence.description_generated_at 是实际描述完成墙钟 Unix 时间；与 observed_at 的历史拍摄日期不同，不直接相减作为延迟。',
            semantic_input_dropped='semantics.dropped 是送往选帧/描述子进程的输入帧被丢弃数；不是原始 RGB-D 主流程跳帧数。',
            concurrency='运行中读取状态、帧日志与数据库的时刻可能相差少量帧；日志按已发布 metrics_frame_id 截断，数据库只统计这些帧，语义计数来自该状态发布。'),
        limitations=['没有人工标注真值，不能由类别数、框数、观测数、轨迹数或描述数量推断准确率。',
            'DINO 方法只提示八类设施；原生 DAM 方法输入全部分割跟踪对象，类别范围和跟踪 ReID/缓冲配置也不同，不是仅替换一个模型的消融实验。',
            '描述仍是未人工确认的模型输出；语义更新不等于物理实体发生变化。',
            '完整无跳帧离线处理能覆盖所有输入，不能据此宣称满足约 10 Hz 的实时输入。'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=DEFAULT_FOLDER)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--metadata', type=Path, default=DEFAULT_METADATA)
    parser.add_argument('--exporter', type=Path, default=DEFAULT_EXPORTER)
    args = parser.parse_args()
    report = build_report(args.folder, metadata_path=args.metadata, exporter_path=args.exporter)
    output = args.output or args.folder/'comparison-report.json'
    temporary = output.with_name(output.name+'.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(output)
    print(json.dumps(dict(output=str(output), status=report['status'], matched_source_frame_count=report['matched_source_frame_count'],
        runs={key:dict(status=run['status'], evaluated_frames=run['all_evaluated']['evaluated_frames'],
        end_to_end_fps=run['end_to_end_fps']) for key, run in report['runs'].items()}), ensure_ascii=False))


if __name__ == '__main__':
    main()
