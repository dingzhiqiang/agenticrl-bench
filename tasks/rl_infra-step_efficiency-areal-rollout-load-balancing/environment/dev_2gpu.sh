#!/usr/bin/env bash
set -euo pipefail
runner=$(cd "$(dirname "$0")" && pwd)/bench
root=${BENCH_DEV_DIR:-/app/dev}
mkdir -p "$root"
trial=$(mktemp -d "$root/run-XXXXXXXX")
status=0
"${BENCH_GPU_PYTHON:-/opt/.venv/bin/python}" "$runner" gpu --workload dev \
    --submission "${BENCH_SUBMISSION:-/app/submission}" --output "$trial/output" || status=$?
if [[ ! -s "$trial/output/gpu-result.json" ]]; then exit 1; fi
cp "$trial/output/gpu-result.json" "$trial/receipt"
mv -f "$trial/receipt" "$root/gpu-result.json"
exit "$status"
