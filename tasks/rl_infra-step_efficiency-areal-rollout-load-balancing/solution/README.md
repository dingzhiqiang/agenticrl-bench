# AReaL rollout load balancing

[Participant instructions](../instruction.md) · [Correctness checks](../tests/__engine__/routing_cases.py) · [Incident replays](../tests/__engine__/incidents.py) · [Integration checks](../tests/__engine__/boundaries.py) · [Placement profiles](../tests/__engine__/placement.py) · [Calibration](CALIBRATION.md)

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
The verifier runs eleven routing checks, two integration checks with the
workflow executor and OpenAI SDK, and three placement checks. These checks
group the eight traffic patterns by the decisions they exercise. A check
passes when each of its regimes saves at least 60% of avoidable interference.
After all 16 pass, the verifier checks that the
receipt matches those sources, then runs both the public and held-out GPU loads.
Each GPU run includes replay and two Megatron/AWEX training updates.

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
bash tests/test.sh
```

For a CPU-only comparison, run the following command before and after
applying the patch. The starter should pass 0/16 and the reference 16/16.
The JSON report includes selected, uniform and hindsight costs for passing
checks. Failed placement checks list the regimes below the threshold. This diagnostic does not issue
a Harbor reward.

```bash
"$BENCH_CPU_PYTHON" tests/__engine__/grade.py --cpu-only "$BENCH_SUBMISSION"
```

## Updating the task

`solution/prepare.py` exports a starter or reference from the pinned AReaL Git checkout.
`environment/build_runtime.py REPO REVISION OUTPUT` builds the comparison tarball
from that commit, retaining only runtime files and switching new sessions to round
robin. Mirror the public runner, pilot scripts, runtime archive, license, asset
installer and CPU requirements under `tests/__image__/` when changing them.
The reference patch and hidden CPU cases are outside the agent build context.
