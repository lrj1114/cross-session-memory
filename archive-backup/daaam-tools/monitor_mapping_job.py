"""Separate this job's process VRAM from whole-card usage on a shared server."""
import argparse
import json
import subprocess
import time
from datetime import datetime,timezone
from pathlib import Path
import psutil

p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);p.add_argument('--output',type=Path,required=True)
args=p.parse_args();peak={};whole_peak={};samples=0
# The mapping runner deliberately refuses pre-existing output directories.
# Wait for it to create its own directory rather than racing its safety check.
while not args.output.exists() and psutil.pid_exists(args.pid):
    if psutil.Process(args.pid).status()==psutil.STATUS_ZOMBIE:break
    time.sleep(0.1)
if not args.output.exists():raise RuntimeError('Job exited before creating output directory')
with (args.output/'gpu-job-samples.jsonl').open('w') as out:
    while psutil.pid_exists(args.pid):
        try:
            proc=psutil.Process(args.pid)
            if proc.status()==psutil.STATUS_ZOMBIE:break
            processes=[proc]+proc.children(recursive=True);pids={x.pid for x in processes}
            gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            rows={r.split(',')[0].strip():r.split(',') for r in gpu.strip().splitlines()}
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True)
            own={};others={}
            for line in apps.strip().splitlines():
                if not line:continue
                pid,uid,mem=[x.strip() for x in line.split(',')]
                index=rows[uid][1].strip()
                if mem.isdigit():
                    target=own if int(pid) in pids else others
                    target[index]=target.get(index,0)+int(mem)
            for k,v in own.items():peak[k]=max(peak.get(k,0),v)
            for row in rows.values():
                k=row[1].strip();whole_peak[k]=max(whole_peak.get(k,0),int(row[2]))
            record=dict(utc=datetime.now(timezone.utc).isoformat(),job_process_vram_mib=own,
                other_process_vram_mib=others,whole_card={r[1].strip():{'used_mib':int(r[2]),'utilization_percent':int(r[3])} for r in rows.values()})
            out.write(json.dumps(record)+'\n');out.flush();samples+=1
        except (psutil.Error,subprocess.SubprocessError,ValueError,KeyError) as e:
            out.write(json.dumps({'sampling_error':str(e)})+'\n');out.flush()
        time.sleep(2)
(args.output/'gpu-job-summary.json').write_text(json.dumps(dict(samples=samples,
    sampled_job_process_peak_vram_mib=peak,whole_card_peak_vram_mib=whole_peak,
    caveat='2-second sampling; process VRAM is not a CUDA allocator peak; sampling began after job launch'),indent=2))
