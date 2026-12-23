# AReaL rollout load balancing

[Participant instructions](../instruction.md) · [Correctness checks](../tests/__engine__/routing_cases.py) · [Incident replays](../tests/__engine__/incidents.py) · [Integration checks](../tests/__engine__/boundaries.py) · [Placement oracle](../tests/__engine__/placement.py) · [Calibration](CALIBRATION.md)

## Run with Harbor

From the benchmark checkout, use Harbor 0.23.0 and a GPU provider supported by
the repository runner. Each trial uses a two-[GPU] agent environment and a
separate two-[GPU] verifier environment.

```bash
task=rl_infra-step_efficiency-areal-rollout-load-balancing
bash run/run.sh "$task" --agent oracle --print-config
bash run/run.sh "$task" --agent nop
bash run/run.sh "$task" --agent oracle
```

Each image has its own Docker build context. Both use the pinned AReaL GPU
image and download the model and training split at build time. CPU tests use
their own virtual environment. The participant receives the round-robin starter
in `/app/submission`, a read-only GPU runner and a round-robin comparison
runtime. The oracle applies the reference patch and runs the public recipe.
Harbor transfers the submitted source and public receipt to the verifier.
The verifier evaluates all CPU cases. The five [safety groups](../tests/__engine__/groups.py)
preserve the individual incident checks. Eight placement cases and three
[closed-loop cases](../tests/__engine__/continuous.py) measure scheduling.
Passing all safety groups and completing the public run on the same
source enables independent public and held-out GPU verification. Each GPU workload requires the exact
peak in two live probes with opposite busy replicas, correct token and
lease accounting in the three-turn replay, and the Megatron/AWEX checks.
The public run only establishes eligibility. Both workloads run again
in the verifier. Measured latency and utilization are diagnostics.

RewardKit writes `reward` (all checks pass) and `score` (fraction passed across
16 CPU checks and two verifier GPU workloads) to `/logs/verifier/reward.json`.
See `cases.json` for the CPU breakdown and GPU status. Unrun GPU checks count as zero.
A verifier runtime failure before standalone SGLang warm-up completes is
recorded as an invalid trial. Each completed replay reports performance in `paired-replay.json`.

## Run on an existing machine

Use two dedicated GPUs and the compatible SGLang/Megatron GPU environment.
The public launcher and verifier can also use explicit local paths.
Install `harbor-rewardkit==0.2.3` in a separate tool environment and put `rewardkit` on PATH.
From the task root, set `WORK` to a fresh working directory, `BENCH_MODEL` to the
local Qwen3-0.6B model, and `BENCH_DATA` to the directory containing
`train-00000-of-00001.parquet`. Use Python 3.12 with `environment/requirements.txt` for the CPU tests and the pinned GPU interpreter for training.

```bash
mkdir -p "$WORK/submission"
cp -r environment/areal environment/{smoke.py,cpu_support.py,lease-contract.md} "$WORK/submission/"
export BENCH_SUBMISSION="$WORK/submission" BENCH_DEV_DIR="$WORK/dev"
export BENCH_REPO="$PWD/environment/runtime.tar.gz" BENCH_RUNNER="$PWD/environment/bench"
export BENCH_DEV_RECEIPT="$WORK/dev/gpu-result.json" BENCH_LOG_DIR="$WORK/verifier"
export BENCH_GPU_PYTHON BENCH_CPU_PYTHON BENCH_MODEL BENCH_DATA
"$BENCH_CPU_PYTHON" "$BENCH_SUBMISSION/smoke.py"
# To evaluate the reference, apply the patch before the public run.
(cd "$BENCH_SUBMISSION" && git apply "$OLDPWD/solution/routing.patch")
bash environment/dev_2gpu.sh
export BENCH_RUNNER="$PWD/tests/__image__/bench"
bash tests/test.sh
```

For a CPU-only comparison, run the following command before and after
applying the patch. The starter should pass 0/16 and the reference 16/16.
A failed peak comparison reports the observed and optimal ratios at
the simulated decision time. CPU-only grading does not issue a Harbor reward.

```bash
"$BENCH_CPU_PYTHON" tests/__engine__/grade.py --cpu-only "$BENCH_SUBMISSION"
```

## Why the answer is checkable

The [contract](../environment/lease-contract.md) fixes the data visible at
one admission. Charge active work, forecasts and fixed-owner requests
first. Merge each free session's siblings into one job. Every feasible
solution assigns these jobs to healthy replicas. With at most ten jobs
and four replicas there are at most 4^10 = 1,048,576 assignments.
The objective is a rational number even when capacity ratios are close.

The [reference](routing.patch) visits assignments in decreasing job size.
It scales the ratios to a common integer denominator. Work only increases,
so a partial peak already at or above the best complete peak cannot improve
it. Two replicas with equal work and capacity have interchangeable
continuations because all pinned work has already been charged. These are
the only branches skipped. The first complete solution supplies an upper
bound, and every improvement survives both pruning rules.

The [grader](../tests/__engine__/placement.py) independently computes the
minimum using subsets. Let D(k,S) be the least peak after distributing
the jobs in S across the first k healthy replicas. For a single replica,
charge all of S to that replica on top of its fixed load. For each next
replica, try every subset T of S, including the empty set. Take the larger
of its loaded work divided by its capacity and D(k−1,S−T), then minimize
over T. Every allocation has exactly one such last subset. This proves
the recurrence by induction. The grader checks feasibility and compares
the submitted peak with that value. It carries forward the actual owners,
so ties remain valid on subsequent turns.

The [GPU probe](../environment/pilot/live_replay.py) uses a third calculation.
On two equally fast empty replicas, the first replica's possible loads are
the subset sums of the input. The second gets the complement. Enumerate
those sums and minimize the larger load, then verify every generation on
its assigned endpoint. The guarantee applies to estimated work per wave.
A better outcome on future traffic or a faster kernel is possible.

Run this extra author check on a solved tree to compare the reference and
the grader with direct enumeration on 1,200 small inputs.

```bash
"$BENCH_CPU_PYTHON" solution/check_optimum.py "$BENCH_SUBMISSION"
```

## Updating the task

`solution/prepare.py` exports a starter or reference from the pinned AReaL Git checkout.
`environment/build_runtime.py REPO REVISION OUTPUT` builds the comparison tarball
from that commit, retaining only runtime files and switching new sessions to round
robin. Mirror the public runner, pilot scripts, runtime archive, license, asset
installer and CPU requirements under `tests/__image__/` when changing them.
Keep the held-out traffic file in the verifier image only.
The reference patch and hidden CPU cases are outside the agent build context.
