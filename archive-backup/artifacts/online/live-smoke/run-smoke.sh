#!/usr/bin/env bash
# Run from a shell with access to physical GPUs 4 and 5.
# Use a new output directory so a previous experiment stays reviewable.
set -euo pipefail
source /home/jialianzheng/daaam-runtime/activate.sh
project_root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$project_root"
export PYTHONPATH="$project_root/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
smoke_output=${1:-"$project_root/artifacts/online/live-smoke/reproduction-$(date -u +%Y%m%dT%H%M%SZ)"}
if [[ -e "$smoke_output" ]]; then
  echo "Choose a fresh smoke output directory: $smoke_output" >&2
  exit 1
fi
mkdir -p "$smoke_output"
python_bin=/home/jialianzheng/.venvs/daaam/bin/python
"$python_bin" -u integrations/run_daaam_online.py \
  --config artifacts/online/live-smoke/pipeline.yaml --output "$smoke_output" \
  --session live-smoke-first-20260813 --bootstrap \
  --input artifacts/online/live-smoke/frames.ndjson \
  --worker-ready-timeout 180 --drain-timeout 90 > "$smoke_output/first.log" 2>&1
cp "$smoke_output/semantic-drain.json" "$smoke_output/first-semantic-drain.json"
"$python_bin" -u integrations/run_daaam_online.py \
  --config artifacts/online/live-smoke/pipeline.yaml --output "$smoke_output" \
  --session live-smoke-next-20260914 \
  --input artifacts/online/live-smoke/frames-next.ndjson \
  --worker-ready-timeout 180 --drain-timeout 90 > "$smoke_output/next.log" 2>&1
