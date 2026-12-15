"""Continuous multi-GPU VRAM, utilization, power, and per-PID telemetry logger."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import time


def query_gpus() -> list[dict]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 9:
            continue
        rows.append(
            {
                "index": int(parts[0]),
                "uuid": parts[1],
                "name": parts[2],
                "memory_used_mib": float(parts[3]),
                "memory_total_mib": float(parts[4]),
                "gpu_util_pct": float(parts[5]) if parts[5] != "[N/A]" else 0.0,
                "mem_util_pct": float(parts[6]) if parts[6] != "[N/A]" else 0.0,
                "power_w": float(parts[7]) if parts[7] != "[N/A]" else 0.0,
                "temp_c": float(parts[8]) if parts[8] != "[N/A]" else 0.0,
            }
        )
    return rows


def query_processes(uuid_to_idx: dict[str, int]) -> list[dict]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    procs = []
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        pid = int(parts[1])
        cmdline = ""
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "ignore").strip()
        except Exception:
            pass
        procs.append(
            {
                "gpu_index": uuid_to_idx.get(parts[0], -1),
                "pid": pid,
                "process_name": parts[2],
                "used_memory_mib": float(parts[3]) if parts[3] != "[N/A]" else 0.0,
                "cmdline": cmdline[:240],
            }
        )
    return procs


def is_descendant(pid: int, root_pid: int) -> bool:
    cur = pid
    visited = set()
    while cur > 1 and cur not in visited:
        if cur == root_pid:
            return True
        visited.add(cur)
        try:
            stat = Path(f"/proc/{cur}/stat").read_text()
            rparen = stat.rfind(")")
            ppid = int(stat[rparen + 2 :].split()[1])
            cur = ppid
        except Exception:
            return False
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--gpus", type=str, required=True, help="Comma-separated physical GPU IDs")
    p.add_argument("--root-pid", type=int, default=0, help="Track compute apps descended from this PID")
    p.add_argument("--interval", type=float, default=1.5)
    p.add_argument("--stage", type=str, default="mapping")
    args = p.parse_args()

    target_gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_path = out_dir / f"gpu_samples_{args.stage}.jsonl"
    summary_path = out_dir / f"gpu_summary_{args.stage}.json"

    stop = False

    def _handle_sig(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    t0 = time.monotonic()
    baseline = {}
    stats = {
        g: {
            "gpu_index": g,
            "name": "",
            "memory_total_mib": 0.0,
            "baseline_used_mib": None,
            "peak_total_used_mib": 0.0,
            "peak_delta_over_baseline_mib": 0.0,
            "peak_our_processes_mib": 0.0,
            "mean_gpu_util_pct": 0.0,
            "peak_gpu_util_pct": 0.0,
            "mean_power_w": 0.0,
            "peak_power_w": 0.0,
            "peak_temp_c": 0.0,
            "samples": 0,
            "_util_sum": 0.0,
            "_power_sum": 0.0,
            "observed_our_pids": {},
        }
        for g in target_gpus
    }

    with samples_path.open("w") as sf:
        while not stop:
            now = time.time()
            elapsed = time.monotonic() - t0
            gpus = query_gpus()
            uuid_map = {g["uuid"]: g["index"] for g in gpus}
            procs = query_processes(uuid_map)

            our_procs_by_gpu = {g: 0.0 for g in target_gpus}
            filtered_procs = []
            for pr in procs:
                gidx = pr["gpu_index"]
                if gidx not in stats:
                    continue
                ours = (
                    (args.root_pid > 0 and is_descendant(pr["pid"], args.root_pid))
                    or ("261130" in pr["cmdline"] or "GroundingWorker" in pr["cmdline"])
                    or (args.stage == "postprocess" and "llama-server" in (pr["process_name"] + " " + pr["cmdline"]))
                )
                pr["is_our_job"] = ours
                filtered_procs.append(pr)
                if ours:
                    our_procs_by_gpu[gidx] += pr["used_memory_mib"]
                    prev_entry = stats[gidx]["observed_our_pids"].get(str(pr["pid"]), {})
                    prev_peak = prev_entry.get("peak_mib", 0.0)
                    prev_cmd = prev_entry.get("cmdline", "")
                    stats[gidx]["observed_our_pids"][str(pr["pid"])] = {
                        "peak_mib": max(prev_peak, pr["used_memory_mib"]),
                        "cmdline": pr["cmdline"] or prev_cmd,
                    }

            sample_gpus = []
            for g in gpus:
                idx = g["index"]
                if idx not in stats:
                    continue
                st = stats[idx]
                st["name"] = g["name"]
                st["memory_total_mib"] = g["memory_total_mib"]
                if st["baseline_used_mib"] is None:
                    st["baseline_used_mib"] = g["memory_used_mib"]
                    baseline[idx] = g["memory_used_mib"]
                st["peak_total_used_mib"] = max(st["peak_total_used_mib"], g["memory_used_mib"])
                st["peak_delta_over_baseline_mib"] = max(
                    st["peak_delta_over_baseline_mib"], g["memory_used_mib"] - st["baseline_used_mib"]
                )
                st["peak_our_processes_mib"] = max(st["peak_our_processes_mib"], our_procs_by_gpu[idx])
                st["peak_gpu_util_pct"] = max(st["peak_gpu_util_pct"], g["gpu_util_pct"])
                st["peak_power_w"] = max(st["peak_power_w"], g["power_w"])
                st["peak_temp_c"] = max(st["peak_temp_c"], g["temp_c"])
                st["_util_sum"] += g["gpu_util_pct"]
                st["_power_sum"] += g["power_w"]
                st["samples"] += 1
                sample_gpus.append({**g, "our_processes_mib": our_procs_by_gpu[idx]})

            sf.write(
                json.dumps(
                    {
                        "ts": now,
                        "elapsed_s": round(elapsed, 2),
                        "gpus": sample_gpus,
                        "processes": filtered_procs,
                    }
                )
                + "\n"
            )
            sf.flush()
            if args.root_pid > 0 and elapsed > 5.0 and not Path(f"/proc/{args.root_pid}").exists():
                break
            time.sleep(args.interval)

    final_gpus = []
    for g in target_gpus:
        st = stats[g]
        n = max(1, st["samples"])
        st["mean_gpu_util_pct"] = round(st["_util_sum"] / n, 2)
        st["mean_power_w"] = round(st["_power_sum"] / n, 2)
        del st["_util_sum"]
        del st["_power_sum"]
        final_gpus.append(st)

    summary = {
        "stage": args.stage,
        "monitored_physical_gpus": target_gpus,
        "gpu_count": len(target_gpus),
        "sample_interval_s": args.interval,
        "duration_s": round(time.monotonic() - t0, 2),
        "aggregate_peak_our_vram_mib": sum(g["peak_our_processes_mib"] for g in final_gpus),
        "aggregate_peak_total_vram_mib": sum(g["peak_total_used_mib"] for g in final_gpus),
        "per_gpu": final_gpus,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
