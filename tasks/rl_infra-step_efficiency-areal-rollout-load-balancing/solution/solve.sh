#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${BENCH_SUBMISSION:-/app/submission}"
git apply --whitespace=nowarn "$here/routing.patch"
exec /opt/routing/dev_2gpu.sh
