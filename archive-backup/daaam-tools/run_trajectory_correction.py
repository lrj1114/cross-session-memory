"""Finish verified return-constraint experiments and rebuild a separate map."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

ROOT=Path('/home/jialianzheng/daaam-runtime')
TOOLS=Path('/home/jialianzheng/daaam-tools')
BASE=ROOT/'full-recording-20261029'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--colmap-pid',type=int,required=True)
    parser.add_argument('--colmap-dir',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    work=ROOT/'trajectory-fix-20261030'
    work.mkdir(exist_ok=args.resume)
    logs=work/'logs';logs.mkdir(exist_ok=args.resume)
    if args.resume:
        previous=json.loads((work/'status.json').read_text())
        if previous.get('stages'):raise RuntimeError('Cannot resume controller after child stages have started')
    state=dict(status='running',stage='waiting_for_multiview_return_reconstruction',pid=os.getpid(),
               started_at=datetime.now(timezone.utc).isoformat(),uses_endpoint_identity_prior=False,
               colmap_pid=args.colmap_pid,work_dir=str(work),stages=[])
    lock=threading.Lock();stop=threading.Event();started=time.monotonic();peaks={}
    def save():
        with lock:
            state['elapsed_s']=time.monotonic()-started
            state['updated_at']=datetime.now(timezone.utc).isoformat()
            tmp=work/'status.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(work/'status.json')
    def monitor():
        with (work/'gpu-memory.csv').open('w',buffering=1) as f:
            f.write('utc,stage,index,used_MiB,total_MiB\n')
            while not stop.is_set():
                try:
                    result=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,memory.total',
                                           '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
                    for line in result.stdout.splitlines():
                        i,m,total=[int(x.strip()) for x in line.split(',')]
                        peaks[str(i)]=max(peaks.get(str(i),0),m)
                        f.write(f'{datetime.now(timezone.utc).isoformat()},{state["stage"]},{i},{m},{total}\n')
                    (work/'resource-summary.json').write_text(json.dumps(dict(peak_device_used_MiB=peaks,
                        note='Whole-device samples, including other users and baseline; not process-only peaks.'),indent=2))
                except Exception as exc:state['monitor_error']=str(exc)
                save();stop.wait(2)
    def stage(name,command,allow_failure=False):
        state['stage']=name
        row=dict(name=name,command=[str(x) for x in command],log=str(logs/f'{name}.log'))
        state['stages'].append(row);save();begin=time.monotonic()
        with Path(row['log']).open('w') as f:
            p=subprocess.Popen([str(x) for x in command],stdout=f,stderr=subprocess.STDOUT)
            row['pid']=p.pid;save();code=p.wait()
        row.update(returncode=code,elapsed_s=time.monotonic()-begin);save()
        if code and not allow_failure:raise RuntimeError(f'{name} failed: see {row["log"]}')
        return code
    save();thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
        colmap=args.colmap_dir
        while Path(f'/proc/{args.colmap_pid}').exists():
            if time.monotonic()-started>7200:raise RuntimeError('Return reconstruction exceeded two-hour wait limit')
            time.sleep(5)
        if not (colmap/'loops.json').exists():
            stage('01-resume-return-export',[sys.executable,'-u',TOOLS/'colmap_return_segment.py',
                  '--source',BASE/'data','--output',colmap,'--resume'])
        sources=[BASE/'vo']
        keyframe=BASE/'vo-keyframe-v2'
        if (keyframe/'trajectory_metadata.json').exists():sources.append(keyframe)
        candidates=[]
        for i,source in enumerate(sources):
            dest=work/f'poses-{i}'
            code=stage(f'02-optimize-{i}',[sys.executable,'-u',TOOLS/'optimize_rgbd_loops.py',
                       '--source',source,'--loops',colmap/'loops.json','--output',dest],allow_failure=True)
            if not code:
                report=json.loads((dest/'trajectory_metadata.json').read_text())
                candidates.append((report['new_endpoint_separation_m'],dest,report))
        if not candidates:raise RuntimeError('No multiview constraints passed temporal consistency; no corrected map generated')
        error,trajectory,report=min(candidates,key=lambda x:x[0])
        state['candidate_trajectory']=str(trajectory)
        state['candidate_endpoint_separation_m']=error
        state['baseline_endpoint_separation_m']=37.02526744073724
        # Engineering gate based on the known return, not a ground-truth score.
        if error>5:
            raise RuntimeError(f'Return gap still {error:.2f} m (>5 m provisional gate); refusing to label correction successful')
        state['geometry_gate']='candidate_improved; not ground-truth accuracy validation'
        data=work/'data';output=work/'map'
        stage('03-prepare',[sys.executable,'-u',TOOLS/'prepare_corrected_mapping.py',
              '--trajectory',trajectory,'--base-data',BASE/'data','--output',data])
        stage('04-daaam',[sys.executable,'-u',TOOLS/'run_realsense_daaam.py','--dataset',data,
              '--max-frames','1000000','--drain-timeout','900','--output',output])
        stage('05-audit',[sys.executable,'-u',TOOLS/'audit_map.py',output])
        stage('06-preview',[sys.executable,'-u',TOOLS/'render_map.py',output/'hydra_output/backend/mesh.ply',
              '--output',output/'map-preview.png','--dsg',output/'dsg.json','--poses',data/'pose/poses.txt',
              '--title','DAAAM: multiview return constraints, experimental trajectory correction'])
        stage('07-html',[sys.executable,'-u',TOOLS/'view_map_html.py',output,'--poses',data/'pose/poses.txt',
              '--title','DAAAM: multiview return constraints, experimental trajectory correction'])
        summary=json.loads((output/'end-to-end-report.json').read_text())
        summary['trajectory_correction']=report
        summary['endpoint_return_check']=dict(estimated_endpoint_separation_m=error,uses_endpoint_identity_prior=False,
                                             status='improved_under_multiview_constraints; no ground truth')
        (output/'end-to-end-report.json').write_text(json.dumps(summary,indent=2))
        state.update(status='complete',stage='finished',map=str(output))
    except Exception as exc:
        state.update(status='failed',error=str(exc));traceback.print_exc()
    finally:
        stop.set();thread.join(timeout=30);save()
        doc=ROOT/'DAAAM完整流程与地图查看指南.md'
        begin='<!-- TRAJECTORY_FIX_STATUS_BEGIN -->';end='<!-- TRAJECTORY_FIX_STATUS_END -->'
        block=(begin+'\n## 11. 定位修正作业记录（2026-10-30）\n\n'
                       +f'- 状态：`{state["status"]}`；阶段：`{state["stage"]}`。\n'
                       +f'- 任务目录：`{work}`；详情见该目录 `status.json`。\n'
                       +(f'- 原因：`{state["error"]}`。未生成可验收的新地图。\n' if state.get('error') else
                         f'- 候选首尾间隔：{state["candidate_endpoint_separation_m"]:.3f} 米；没有首尾强制相等先验，仍无真值评估。\n'
                         +f'- 新地图：`{work}/map/`。\n')+end)
        content=doc.read_text()
        if begin in content:
            a,b=content.index(begin),content.index(end)+len(end)
            content=content[:a]+block+content[b:]
        else:content+='\n\n'+block+'\n'
        doc.write_text(content)
    if state['status']!='complete':raise SystemExit(1)


if __name__=='__main__':main()
