"""Persistent full-recording job: VO, preparation, DAAAM, audit and viewers."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path('/home/jialianzheng/daaam-runtime')
TOOLS = Path('/home/jialianzheng/daaam-tools')
SOURCE = Path('/home/jialianzheng/20260827_151638')
PROBE_PYTHON = '/home/jialianzheng/.venvs/daaam-probe/bin/python'
DOC = ROOT / 'DAAAM完整流程与地图查看指南.md'


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, obj):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, required=True)
    args = parser.parse_args()
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=False)
    logs = work/'logs'
    logs.mkdir()
    vo, data, output = work/'vo', work/'data', work/'map'
    state = dict(status='running', stage='initializing', started_at=now(), pid=os.getpid(),
                 source=str(SOURCE/'realsense.bag'), work_dir=str(work), uses_lidar=False,
                 uses_body_trajectory=False, stages=[])
    lock = threading.Lock()
    stopped = threading.Event()
    begun = time.monotonic()
    peaks = {}
    monitor_errors = []

    def status():
        with lock:
            state['updated_at'] = now()
            state['elapsed_s'] = time.monotonic()-begun
            write_json(work/'status.json', state)

    def monitor():
        with (work/'gpu-memory.csv').open('w', newline='', buffering=1) as handle, \
             (work/'gpu-processes.jsonl').open('w', buffering=1) as processes:
            writer = csv.writer(handle)
            writer.writerow(['utc', 'stage', 'gpu_index', 'used_MiB', 'total_MiB', 'utilization_pct'])
            while not stopped.is_set():
                stamp = now()
                try:
                    result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
                                             '--format=csv,noheader,nounits'], capture_output=True, text=True,
                                            check=True, timeout=10)
                    for row in csv.reader(result.stdout.splitlines()):
                        index, used, total, utilization = [int(x.strip()) for x in row]
                        writer.writerow([stamp, state['stage'], index, used, total, utilization])
                        peaks[str(index)] = max(peaks.get(str(index), 0), used)
                    active = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_gpu_memory',
                                             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
                    processes.write(json.dumps(dict(utc=stamp, stage=state['stage'],
                                                    query_returncode=active.returncode, csv=active.stdout))+'\n')
                    write_json(work/'resource-summary.json', dict(
                        sampled_at=stamp, sample_interval_s=2, peak_device_used_MiB=peaks,
                        note='Sampled whole-device memory including baseline/other tasks; not allocator peak or exact process-only memory.',
                        monitoring_errors=monitor_errors[-10:]))
                except Exception as exc:
                    monitor_errors.append(str(exc))
                status()
                stopped.wait(2)

    def stage(name, command):
        state['stage'] = name
        log = logs/f'{name}.log'
        record = dict(name=name, started_at=now(), command=[str(x) for x in command], log=str(log))
        state['stages'].append(record)
        status()
        print(f'[{now()}] START {name}: {command}', flush=True)
        started = time.monotonic()
        with log.open('w') as handle:
            proc = subprocess.Popen([str(x) for x in command], stdout=handle, stderr=subprocess.STDOUT)
            record['pid'] = proc.pid
            status()
            code = proc.wait()
        record.update(returncode=code, finished_at=now(), elapsed_s=time.monotonic()-started)
        status()
        print(f'[{now()}] END {name}: code={code}, elapsed={record["elapsed_s"]:.1f}s', flush=True)
        if code:
            raise RuntimeError(f'{name} exited {code}; see {log}')

    def update_doc():
        begin = '<!-- FULL_RECORDING_STATUS_BEGIN -->'
        end = '<!-- FULL_RECORDING_STATUS_END -->'
        lines = [begin, '## 10. 全段录制运行记录', '',
                 '用户已要求处理这一份录制的完整图像序列。本次使用独立目录，保留原 60 秒实验。', '',
                 f'- 任务目录：`{work}`', f'- 状态：`{state["status"]}`；阶段：`{state["stage"]}`',
                 f'- 启动时间（UTC）：`{state["started_at"]}`',
                 f'- 状态文件：`{work}/status.json`',
                 f'- 分阶段日志：`{logs}/`', f'- 显存采样：`{work}/gpu-memory.csv`（约 2 秒一次）',
                 f'- 显存汇总：`{work}/resource-summary.json`',
                 '- 显存口径为整卡采样占用，含驱动基线及可能的其他任务；同时保留 GPU 进程记录。',
                 '- 当前前端仍无回环；全段覆盖成功也不等于已验证几何精度。', '']
        if state.get('error'):
            lines += [f'任务未完整完成，原因：`{state["error"]}`。已保存的前缀不能作为全段地图。', '']
        if state['status'] == 'complete':
            report = json.loads((output/'end-to-end-report.json').read_text())
            lines += [f'- 全段 VO：{state["coverage"]["vo_frames"]} 帧，跨度 {state["coverage"]["vo_span_s"]:.2f} 秒。',
                      f'- 建图：{report["processed_frames"]} 帧；网格 {report["mesh_vertices"]} 顶点 / {report["mesh_faces"]} 面。',
                      f'- 对象节点：{report["object_nodes"]}；带描述节点：{report["described_object_nodes"]}。',
                      f'- DAAAM 语义等待状态：`{json.dumps(report["semantic_drain"], ensure_ascii=False)}`。',
                      f'- 各层节点：`{report.get("native_layer_node_counts", {})}`。',
                      f'- 交互地图：[{output.name}/map-viewer.html]({output}/map-viewer.html)',
                      f'- 预览：[{output.name}/map-preview.png]({output}/map-preview.png)',
                      f'- 全流程耗时：约 {state["elapsed_s"]/60:.1f} 分钟，不包含环境搭建。',
                      f'- 各卡采样峰值（MiB）：`{peaks}`；与旧的 DAM 独立测试口径不同。', '']
        lines += [end]
        content = DOC.read_text()
        block = '\n'.join(lines)
        if begin in content:
            a, b = content.index(begin), content.index(end)+len(end)
            content = content[:a]+block+content[b:]
        else:
            content += '\n\n'+block+'\n'
        DOC.write_text(content)

    status()
    update_doc()
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        source_ts = []
        with (SOURCE/'realsense.timestamps.csv').open() as f:
            for row in csv.DictReader(f):
                if row['stream_name'].lower() == 'color':
                    source_ts.append(float(row['rs_timestamp_ms'])/1000)
        write_json(work/'source-coverage.json', dict(color_frames=len(source_ts), first_s=min(source_ts),
                                                   last_s=max(source_ts), span_s=max(source_ts)-min(source_ts)))
        stage('01-vo', [PROBE_PYTHON, '-u', TOOLS/'rgbd_vo.py', '--bag', SOURCE/'realsense.bag',
                        '--output', vo, '--stride', '1', '--max-frames', '1000000'])
        vr = json.loads((vo/'vo_report.json').read_text())
        timestamps = json.loads((vo/'timestamps.json').read_text())
        coverage = dict(vo_frames=vr['frames'], source_color_frames=len(source_ts), vo_span_s=vr['duration_s'],
                        source_span_s=max(source_ts)-min(source_ts),
                        missing_start_s=timestamps[0]-min(source_ts), missing_end_s=max(source_ts)-timestamps[-1])
        state['coverage'] = coverage
        write_json(work/'coverage-report.json', coverage)
        if (vr['stopped_reason'] or vr['frames'] < .98*len(source_ts)
                or abs(coverage['missing_start_s']) > 1 or abs(coverage['missing_end_s']) > 1):
            raise RuntimeError(f'VO failed full-recording coverage check: {coverage}')
        stage('02-vo-preview', [PROBE_PYTHON, '-u', TOOLS/'plot_vo.py', vo])
        stage('03-prepare', [PROBE_PYTHON, '-u', TOOLS/'prepare_mapping_sample.py',
                            '--source', vo, '--output', data, '--stride', '3'])
        stage('04-daaam', [sys.executable, '-u', TOOLS/'run_realsense_daaam.py', '--dataset', data,
                          '--max-frames', '1000000', '--drain-timeout', '900', '--output', output])
        stage('05-audit', [sys.executable, '-u', TOOLS/'audit_map.py', output])
        stage('06-preview', [sys.executable, '-u', TOOLS/'render_map.py', output/'hydra_output/backend/mesh.ply',
                            '--output', output/'map-preview.png', '--title', 'DAAAM: full recording, camera-only VO',
                            '--dsg', output/'dsg.json', '--poses', data/'pose/poses.txt'])
        stage('07-html', [sys.executable, '-u', TOOLS/'view_map_html.py', output,
                         '--poses', data/'pose/poses.txt', '--title', 'DAAAM: full recording, camera-only VO'])
        state.update(status='complete', stage='finished', finished_at=now())
    except Exception as exc:
        state.update(status='failed', error=str(exc), finished_at=now())
        traceback.print_exc()
    finally:
        stopped.set()
        thread.join(timeout=30)
        status()
        update_doc()
        print(json.dumps(state, indent=2, ensure_ascii=False), flush=True)
    if state['status'] != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
