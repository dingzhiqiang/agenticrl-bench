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
The verifier runs 31 checks in fresh processes and groups them into
[ten CPU scenarios](../tests/__engine__/groups.py). Seven individual checks
cover the safety prerequisites for running submitted code on GPUs. The
public run must also pass with a matching submitted source digest. It
earns no points on its own. The verifier runs dev and held-out from
scratch and checks distinct run IDs. Each requires real SGLang generation,
the optimal live placements in both orientations, three-turn traffic,
two Megatron updates and AWEX publication. Timing and utilization are
diagnostics.

RewardKit writes the fraction of the 12 scenarios passed as `score` and
the all-pass indicator as `reward` to `/logs/verifier/reward.json`.
`cases.json` contains the individual checks. Unrun GPU checks score zero.
If a verifier environment fails before its SGLang servers are ready, the
trial is invalid. Each completed replay produces `paired-replay.json`.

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
applying the patch. The starter should pass 0/10 and the reference 10/10.
A failed peak comparison reports the observed and optimal ratios at
the simulated decision time. CPU-only grading does not issue a Harbor reward.

```bash
"$BENCH_CPU_PYTHON" tests/__engine__/grade.py --cpu-only "$BENCH_SUBMISSION"
```

## Exact optimum and scope

The [contract](../environment/lease-contract.md) fixes the estimates
available at one admission. The decision is the destination of each
group of fresh siblings and each independent sessionless turn. An
existing active session and a returning session without a cost map each
have a single legal destination. An unavailable owner blocks the call.
Retries keep their existing grants. Load already includes remaining work,
outstanding prefill and unconsumed tool forecasts. These terms are fixed
before assigning new turns.

Each legal assignment determines a tuple of peak load per unit of
capacity, extra prefill and number of moved sessions. All terms are
nonnegative. There are at most ten groups and four healthy replicas,
hence at most 4^10 = 1,048,576 leaves. Staying on all existing owners
always satisfies the nonnegative move budget after admission checks,
and new sessions can start on any healthy replica.

The [reference](routing.patch) visits legal destinations one group at a
time, scaling each normalized load by the least common multiple of the
capacities. This preserves exact rational order. Every feasible placement
has a path in this tree. A partial path over budget has no legal extension.
Adding groups can only increase or preserve each component of its tuple,
so a path whose current tuple is lexicographically at least the best
complete tuple cannot improve it. Pruning just those paths preserves a
global minimum. Equal peak alone is insufficient to prune a branch that
could improve prefill or move count. The returned assignment therefore
attains the minimum under the published model. No claim about unknown
future arrivals, cache eviction or hardware wall time follows from this
bound.

The verifier uses [subset dynamic programming](../tests/__engine__/placement.py)
for free jobs with fixed owners. For each replica it tries every subset of
the remaining jobs and minimizes the maximum of that replica's load ratio
and the best ratio on the complement. Every allocation occurs in one of
those partitions. For [migration](../tests/__engine__/migration.py) an
independent event ledger enumerates the Cartesian product of allowed
destinations and compares all three costs using exact fractions. Later
events follow the submitted owners, including ties.

The [GPU verifier](../tests/__image__/pilot/live_replay.py) computes the
best two-way partition from subset sums. A second probe seeds two sessions
on the same endpoint and compares all three legal choices with at most one
move. Each choice executes against real SGLang endpoints when selected.
The next turn checks the new ownership with no migration budget. The
dynamic replay then exercises arrivals over HTTP. Its timings cannot
override a failed correctness check.

Check 1,200 fixed-owner and 240 migration instances on the solved tree.

```bash
"$BENCH_CPU_PYTHON" solution/check_optimum.py "$BENCH_SUBMISSION"
# Run the 24 negative controls on disposable copies of the reference tree.
"$BENCH_CPU_PYTHON" solution/check_controls.py "$BENCH_SUBMISSION"
```

## Updating the task

`solution/prepare.py` exports a starter or reference from the pinned AReaL Git checkout.
`environment/build_runtime.py REPO REVISION OUTPUT` builds the comparison tarball
from that commit, retaining only runtime files and switching new sessions to round
robin. Mirror the public runner, pilot scripts, runtime archive, license, asset
installer and CPU requirements under `tests/__image__/` when changing them.
Keep the held-out traffic file in the verifier image only.
The reference patch and hidden CPU cases are outside the agent build context.
