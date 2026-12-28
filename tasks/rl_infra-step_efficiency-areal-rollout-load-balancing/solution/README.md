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
The verifier runs 37 checks in fresh processes and groups them into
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

## Why the controller has an exact answer

The [window contract](../environment/lease-contract.md#training-windows)
defines a finite distribution of potential tool runs. A policy never
receives the realized path index. At the first stage the same action must
work on every path. Executing a turn can reveal both its length and
whether the session ends. Deferring it reveals neither and can shift
later tool events. A policy can use the resulting observations only on
subsequent decisions.

**Feasibility.** At a decision, every ready session is either deferred
or placed in one ordered replica queue. Each choice determines the
owner changes, credit use and prefix state. The service time of each
turn is fixed on each possible path. A choice is admissible only if
every lane fits on every path that is still possible. Empty service is
always allowed. Finite memory and a shared budget apply across stages.

**Objective.** For each path count the consumed groups, negate the sum
of their finish times including the specified miss penalties, count the
served turns, negate the prefill work and negate migrations. Compare
these five-component vectors lexicographically after summing over paths
with their integer weights. Normalizing by the constant sum of weights
would preserve every comparison. A group remains pending until a
consume boundary. The oldest adopted token in any member determines
eligibility there. A later publication cannot undo a consumed group.

**Induction.** For a fixed history let S be the compatible paths. At
the last decision, trying every admissible set of lanes and taking the
best weighted vector is exact. Earlier, fix one common action and split
S by the observations it produces and the next visible inputs. Within
each class the next action must be common. Across classes the controller
can act independently. By induction each class has an attainable best
continuation. Lexicographic order is preserved by addition, so using
each of those continuations attains the best sum for this action. Taking
the maximum over common actions gives the optimum for S. The empty
action and finite horizon make this recursion well-defined. This
argument does not presume that future requests are known.

The [reference](routing.patch) enumerates destination choices and
permutations within lanes. The state records queue progress, tool
delays, remaining credits and moves, ordered resident prefixes, owners,
the oldest valid versions, completions and groups already consumed.
The controller sees first release and every actual service time. Thus
for a previously served turn its nominal position is reconstructible
from observed release gaps and actual service stages. The stored
offset does not reveal an unobserved outcome. Cache eviction and
admission use only the public state.

The [independent verifier](../tests/__engine__/window_oracle.py) instead
enumerates partial permutations of session IDs with queue dividers. It
rebuilds execution from the original releases and the complete action
log on each path. It compares the best value extending the submitted
first action with the unrestricted optimum. No tie-breaking rule or
particular solver is required.

For n ready sessions and m replicas there are at most
`sum(P(n,k) * C(k+m-1,m-1), k=0..n)` ordered partial schedules. Each
term selects and orders k distinct sessions and divides them into m
possibly empty lanes. The horizon is at most three stages and four
possible paths. An action is checked against every compatible path
before optimizing the branches. Averaging independent perfect-future
answers would give the controller information it cannot observe.

### A case where balancing this wave loses a group

Two unit-rate replicas start with 12 and 0 busy ticks. Both agents in
a group have a two-tick turn plus four ticks of cold prefill. Stage one
lasts 18 ticks. Each agent returns for 12 ticks in stage two, which
lasts 12 ticks. At most one may move and moving costs four ticks.
Sending both to the idle replica balances stage one at 12 and 12.
Neither keeping both there nor moving one can finish both returns by
the deadline. Splitting the initial pair gives 18 and 6, retains two
hits and finishes the group at tick 30. This attains the group-count
upper bound of one and the earliest possible finish.

### What the GPU checks prove

The [live runner](../tests/__image__/pilot/live_replay.py) checks that
the submitted plan drives real leases and SGLang generation across two
tool stages in both replica orientations. The dev window uses the
example above. Held-out has three sessions with final service times
10, 10 and 6 on two replicas and a width of 16. Serving all three
requires separating the long turns and pairing one with the short
turn. No schedule can beat 16, and a zero-move placement attains it.
The controller replans on the actual first owners. Lease identity,
generation length and finite token log probabilities are checked.
The memory limits are modeled and hardware cache hits are recorded.

A separate [colocated training probe](../environment/pilot/weight_probe.py)
generates a real prefix before the first update and continues it on
the new weights after a delayed grant is retired. The training checks
cover both publication cycles. The latency comparisons use the
separate paired dynamic and uniform replays. They do not establish a
hardware optimum or isolate the effect of planning.

### Optional physical cache experiment

With the same two GPUs and `BENCH_MODEL` set, run this organizer
diagnostic on a solved tree with a self-contained planner. It uses a
fresh output directory. Additional solved trees can be passed as extra
positional arguments.

```bash
"$BENCH_GPU_PYTHON" solution/check_eviction.py "$BENCH_SUBMISSION" --output "$WORK/radix"
```

This experiment calls the submitted planner on a two-agent window and
submits the selected lanes directly to SGLang. It compares them with
sending both agents to the initially idle replica. Each replica has a
3,072-token KV pool. The first calls have 1,792-token inputs, so both
prefixes cannot stay fully resident on a single replica. Both calls
finish before the tools return. Continuations use the same owners in
reverse order within each lane. The runner alternates policy order,
clears the cache between policies, checks real token log probabilities
and saves `cached` and `prefill` counts in `results.json`. These
measurements do not affect the grade.

## Single-wave compatibility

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

Check 1,200 fixed-owner, 240 migration and 180 cross-turn instances on the solved tree.

```bash
"$BENCH_CPU_PYTHON" solution/check_optimum.py "$BENCH_SUBMISSION"
# Run the 43 negative controls on disposable copies of the reference tree.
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
