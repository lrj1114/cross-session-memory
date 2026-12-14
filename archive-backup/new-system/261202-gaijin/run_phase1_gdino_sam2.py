#!/usr/bin/env python3
"""Top-level Phase 1 full-resolution (1280x720) remapping runner using GroundingDINO-tiny + SAM2.1-B."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import yaml

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DIR_261130 = PROJECT / "new-system/261130"
RUNTIME = PROJECT / "daaam-runtime"


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build_env(cv_gpu: int, humans_log: Path, confidence: float) -> dict:
    home = Path.home()
    python = home / ".venvs/daaam/bin/python"
    workspace = home / "daaam-ws"
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=str(cv_gpu),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="8",
        GDINO_MODEL_DIR=str(RUNTIME / "models/grounding-dino-tiny"),
        SAM2_WEIGHTS=str(RUNTIME / "models/sam2/sam2.1_b.pt"),
        GDINO_CONFIDENCE=str(confidence),
        GDINO_HUMANS_LOG=str(humans_log),
    )
    env["PATH"] = os.pathsep.join([str(python.parent), str(RUNTIME / "env/bin"), env.get("PATH", "")])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(workspace / "install/lib"), str(RUNTIME / "env/lib"), env.get("LD_LIBRARY_PATH", "")]
    )
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(HERE),
            str(PROJECT / "src"),
            str(workspace / "src/hydra/python/src"),
            str(workspace / "build/hydra/python"),
            str(workspace / "src/spark_dsg/python"),
            env.get("PYTHONPATH", ""),
        ]
    )
    return env


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dataset", type=Path, default=DIR_261130 / "dataset-1280x720")
    p.add_argument("--motion-evidence-dir", type=Path, default=DIR_261130 / "motion-evidence-1280x720")
    p.add_argument("--cv-gpu", type=int, default=4, help="Physical GPU for GroundingDINO + SAM2 + BoT-SORT")
    p.add_argument("--grounding-gpus", type=str, default="5,7", help="Physical GPUs for DAM-3B + CLIP + T5 workers")
    p.add_argument("--confidence", type=float, default=0.32)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--drain-timeout", type=float, default=2400)
    p.add_argument("--skip-postprocess", action="store_true")
    args = p.parse_args()

    python = Path.home() / ".venvs/daaam/bin/python"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    dataset = args.dataset.resolve()
    motion_dir = args.motion_evidence_dir.resolve()
    manifest = json.loads((dataset / "manifest.json").read_text())
    cam = json.loads((dataset / "camera_info.json").read_text())
    total_frames = int(manifest["frames"])
    selected_frames = total_frames if args.max_frames is None else min(args.max_frames, total_frames)

    grounding_gpus = [g.strip() for g in args.grounding_gpus.split(",") if g.strip()]
    all_monitored_gpus = sorted({args.cv_gpu, *[int(g) for g in grounding_gpus], 3})

    pipe_cfg = yaml.safe_load((DIR_261130 / "config/pipeline.yaml").read_text())
    pipe_cfg["dataset"]["fps"] = manifest["nominal_fps"]
    pipe_cfg["grounding"]["cuda_device"] = grounding_gpus[0]
    pipe_cfg["grounding"]["cuda_devices"] = grounding_gpus
    pipe_cfg["workers"]["num_grounding_workers"] = len(grounding_gpus)
    (output / "pipeline.yaml").write_text(yaml.safe_dump(pipe_cfg, sort_keys=False))

    live_features_json = output / "live-features.json"
    online_merge_audit_json = output / "map/online-merge-audit.json"
    hydra_cfg = yaml.safe_load((DIR_261130 / "config/hydra.yaml").read_text())
    hydra_cfg["active_window"]["motion_detector"]["verification_mask_dir"] = str(motion_dir)
    hydra_cfg["backend"]["update_functors"]["metadata_sync"]["features_json_path"] = str(live_features_json)
    hydra_cfg["backend"]["update_functors"]["metadata_sync"]["audit_json_path"] = str(online_merge_audit_json)
    hydra_cfg["backend"]["update_functors"]["zz_metadata_audit"] = {
        "type": "FileMetaDataAuditFunctor",
        "audit_json_path": str(online_merge_audit_json),
    }
    (output / "hydra.yaml").write_text(yaml.safe_dump(hydra_cfg, sort_keys=False))

    khronos_plugin = RUNTIME / "recovery-quality-20261110/native/lib/libkhronos.so"
    sync_plugin = DIR_261130 / "native/libdaaam_metadata_sync.so"
    assert khronos_plugin.is_file(), f"Missing {khronos_plugin}"
    assert sync_plugin.is_file(), f"Missing {sync_plugin}"

    humans_log = output / "map/humans-detected.jsonl"
    env = build_env(args.cv_gpu, humans_log, args.confidence)
    env["DAAAM_KHRONOS_PLUGIN_PATH"] = str(khronos_plugin)

    cmd = [
        str(python),
        "-u",
        str(HERE / "pipeline_gdino_sam2.py"),
        "--dataset", str(dataset),
        "--output", str(output / "map"),
        "--max-frames", str(selected_frames),
        "--pipeline-config", str(output / "pipeline.yaml"),
        "--hydra-config", str(output / "hydra.yaml"),
        "--metadata-sync-plugin", str(sync_plugin),
        "--live-features-json", str(live_features_json),
        "--parallel-hydra",
        "--overlap-hydra",
        "--prefetch",
        "--drain-timeout", str(args.drain_timeout),
    ]
    run_meta = {
        "segmenter": "GroundingDINO-tiny + SAM2.1-B",
        "confidence": args.confidence,
        "command": cmd,
        "resolution": [cam["width"], cam["height"]],
        "selected_frames": selected_frames,
        "cv_physical_gpu": args.cv_gpu,
        "grounding_physical_gpus": [int(g) for g in grounding_gpus],
    }
    (output / "command.json").write_text(json.dumps(run_meta, ensure_ascii=False, indent=2) + "\n")

    map_log = output / "mapping.log"
    telemetry_dir = output / "telemetry"
    telemetry_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    with map_log.open("w") as log_f:
        map_proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        mon_proc = subprocess.Popen([
            str(python), "-u", str(DIR_261130 / "scripts/gpu_monitor.py"),
            "--output-dir", str(telemetry_dir),
            "--gpus", ",".join(str(g) for g in all_monitored_gpus),
            "--root-pid", str(map_proc.pid),
            "--interval", "2.0", "--stage", "mapping",
        ])
        try:
            while map_proc.poll() is None:
                print(f"[gdino-sam2] Mapping running ({time.monotonic()-t0:.0f}s); log: {map_log}", flush=True)
                time.sleep(30)
        finally:
            if mon_proc.poll() is None:
                mon_proc.send_signal(signal.SIGTERM)
                try:
                    mon_proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    mon_proc.kill()

    if map_proc.returncode != 0:
        raise RuntimeError(f"Mapping failed with exit code {map_proc.returncode}; see {map_log}")

    e2e = json.loads((output / "map/end-to-end-report.json").read_text())
    post_report = None
    if not args.skip_postprocess:
        post_log = output / "postprocess.log"
        post_cmd = [
            str(python), "-u", str(DIR_261130 / "scripts/postprocess_261130.py"),
            "--map-dir", str(output / "map"),
            "--output-dir", str(output / "semantics"),
            "--cluster-template", str(DIR_261130 / "config/cluster-both.yaml"),
            "--llm",
        ]
        with post_log.open("w") as pf:
            post_proc = subprocess.Popen(post_cmd, env=env, stdout=pf, stderr=subprocess.STDOUT)
            post_rc = post_proc.wait()
        if post_rc != 0:
            raise RuntimeError(f"Postprocessing failed with exit code {post_rc}; see {post_log}")
        post_report = json.loads((output / "semantics/hierarchy-report.json").read_text())

    final_summary = {
        "run_metadata": run_meta,
        "mapping_report": e2e,
        "postprocess_report": post_report,
        "total_wall_s": round(time.monotonic() - t0, 2),
    }
    (output / "summary-gdino-sam2.json").write_text(json.dumps(final_summary, ensure_ascii=False, indent=2) + "\n")
    print("COMPLETE PHASE 1 GDINO+SAM2 RUN:", output / "summary-gdino-sam2.json", flush=True)


if __name__ == "__main__":
    main()
