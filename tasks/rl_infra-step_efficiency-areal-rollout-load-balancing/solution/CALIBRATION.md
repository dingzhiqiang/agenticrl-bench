# Task calibration

Version 1.6 has eight correctness checks and eight online placement profiles.
It retains the version 1.3 failure scenarios inside the first eight checks.
A submission earns one CPU pass per check or profile. Two independent GPU
workloads bring the total to 18.

## Local CPU results

| Submission | Correctness | Placement | CPU total |
| --- | ---: | ---: | ---: |
| Starter | 0/8 | 0/8 | 0/16 |
| Round robin with session affinity | 0/8 | 0/8 | 0/16 |
| Frozen GPT-6.2 Sol high from an earlier task | 2/8 | 0/8 | 2/16 |
| Frozen GPT-6.3 Astra max from 1.2 | 3/8 | 0/8 | 3/16 |
| Frozen GPT-6.3 Astra max, two submissions from 1.3 | 7/8 each | 0/8 each | 7/16 each |
| Version 1.3 reference, uniform at a tie | 8/8 | 0/8 | 8/16 |
| Oldest active request as the only tie-breaker | 8/8 | 0/8 | 8/16 |
| Five-second return decay as the only tie-breaker | 8/8 | 0/8 | 8/16 |
| Frozen GPT-6.3 Astra max from 1.4 | 8/8 | 1/8 | 9/16 |
| Version 1.4 reference | 8/8 | 1/8 | 9/16 |
| Frozen GPT-6.3 Astra max from 1.5 | 8/8 | 2/8 | 10/16 |
| Version 1.5 reference | 8/8 | 3/8 | 11/16 |
| Reference assuming five more seconds for every active generation | 8/8 | 2/8 | 10/16 |
| Reference using simple return decay instead of observed cycles | 8/8 | 5/8 | 13/16 |
| Reference without replica statistics for new sessions | 8/8 | 6/8 | 14/16 |
| Reference retaining statistics across weight updates | 8/8 | 7/8 | 15/16 |
| Fresh GPT-6.3 Astra max on 1.6 | 8/8 | 7/8 | 15/16 |
| Version 1.6 reference | 8/8 | 8/8 | 16/16 |

A fresh GPT-6.3 Astra max submission scored 15/16 on version 1.4.
Version 1.5 added mixed traffic. On that version the frozen 1.4 submission
scored 9/16 and a fresh submission scored 14/16. It missed long decodes
about to finish and first tool waits without personal history. The 1.6
totals above use the same frozen code from each earlier round.
Earlier submissions informed test development, so those rescored results
are calibration data.

For the final attempt, a fresh GPT-6.3 Astra max session received the
1.6 instructions, contract and starter without the verifier, reference or
previous submissions. The participant inputs and CPU grader were frozen
before this attempt. We ran the same submission twice. Both runs passed
15/16, with `partial = 0.9375`, `score = 0.8333` and `reward = 0`.
This measures one submission. It does not estimate pass@k.

Only mixed `tail_interference` failed. The policy saved 1.42% of the
avoidable overlap there against a 60% requirement. Its uncertainty window
increased with the full request duration. With 180 seconds elapsed, it
predicted five seconds of work in the next five seconds for both a
181-second and a 192-second history. Two extra seeds reproduced this miss.
The independent GPU diagnostics cannot override a failed CPU check.

The oldest-request control sends a tie to the replica whose oldest request
started most recently. The return control divides recent completions by
capacity with linear decay over five seconds. Each helps in one basic
profile. Neither alone handles the corresponding mixed traffic.

Disabling cycle estimates loses profiles 10, 11 and 14. Removing replica-level
fallbacks loses 10 and 13. Carrying observations across weight publication
loses only 16. Counting each completed sibling separately still passes with
the reference's filtering, so the grader allows different estimators.

The reference stores bounded histories by session and replica. At a tie it
uses previous observations consistent with the elapsed generation or tool
wait. For example, a two-second generation cannot explain a request still
active after ten seconds. The reference uses replica statistics for new
sessions and clears estimates at publication while keeping session bindings.
Only a session's final overlapping completion starts an idle interval.
The estimator looks for repeating sequences of waits, compares durations
following similar waits and expires stale replica history after a lull.

For these runs, RewardKit reports `partial = CPU passes / 16` and
`score = CPU passes / 18`. These CPU-only runs have `reward = 0`.
The separate GPU experiments below are excluded from those rewards. These local results do not establish a leaderboard
score or a model pass rate.

## Correctness

| # | Check | Behavior under test |
| --- | --- | --- |
| 1 | `capacity_under_concurrency` | Select a healthy minimum across all capacities. Concurrent retries reserve once. Tool waits do not consume capacity. |
| 2 | `binding_lifecycle` | Preserve the owner through retries, close, temporary outages and weight publication. Drain late grants without generating on old weights. |
| 3 | `generation_outcomes` | Release confirmed text or multimodal overflow. Preserve uncertain generations on their owner and stop admissions. |
| 4 | `metadata_retries` | Recover a lost grant or release exactly once. Handle pending acknowledgements and stale runs. |
| 5 | `cancel_without_reply` | Retire a request even before it arrives. Check identity, authentication, total retry budget and concurrent turns. |
| 6 | `unconfirmed_cancellation` | Fence uncertain metadata updates without damaging the replacement run. |
| 7 | `owner_outage_isolation` | Keep healthy owners serving, preserve a deadline across callers, and let a new turn discover recovery. |
| 8 | `shared_pool_probes` | Share probes among 12 owner waiters or 49 pool waiters. A pre-outage grant delivered late cannot reopen a pool. |

The failure scenarios draw on the AReaL fixes for [session cleanup](https://github.com/areal-project/AReaL/pull/1847),
[release handling](https://github.com/areal-project/AReaL/pull/1923),
[multimodal overflow](https://github.com/areal-project/AReaL/pull/1973)
and [uncertain acquisition](https://github.com/areal-project/AReaL/pull/2073).
The verifier exercises the submitted registry and client over local HTTP,
including replies dropped after the Router commits the operation.

## Online placement

The verifier runs 48 basic waves and 48 mixed waves per profile. Profiles
11–15 each have 48 additional waves with order-dependent traffic. Each wave
starts with a fresh pool and a monotonic clock. Health changes establish the
initial bindings. All replicas are available for the scored decisions. The
future event schedule stays in the verifier.

| # | Profile | Basic traffic | Mixed traffic |
| --- | --- | --- | --- |
| 9 | `tail_interference` | Protect a long generation while a younger turn shares its replica. | Some long generations are about to end. Compare their remaining work. |
| 10 | `first_tool_wait` | Exclude closed sessions and failed generations. | First waits have no individual history. Earlier sessions on the replica give evidence about return times. |
| 11 | `tool_cadence` | Estimate recurring tool waits with jitter and occasional stalls. | Short and long waits occur in one session. The current wait has outlasted the short ones. |
| 12 | `remaining_decode` | Use past turn lengths to predict remaining decode time. | Quick generations dominate the history but a slower mode is still active. |
| 13 | `replica_service` | Learn different service times from earlier sessions. | Estimate a cold start on replicas with different long requests and many short jobs. |
| 14 | `mixed_burst` | Place a pair of arrivals on eight unequal replicas. | Both generation times and returning turns have multiple durations. |
| 15 | `concurrent_turns` | Handle overlapping turns, out-of-order releases, unsent requests and retries. | Short siblings can skew the history of the main turn. |
| 16 | `changed_epoch` | Adapt to changed generation durations after a weight update. | Tool patterns change as well. Several turns can return within five seconds. |

The additional waves in 11 and 14 combine multiple stages of a repeating
tool workflow. In 12 the length of a generation depends on the wait before
it. In 13 old history becomes misleading after an idle period. In 15 a
short branch finishes last, so a single call's duration understates the
time that the session was busy.

The [participant instructions](../instruction.md) define the five-second
overlap cost. For each traffic regime, sum the selected, uniform and
hindsight costs across its waves. Each regime must achieve
`(uniform - selected) / (uniform - hindsight) >= 0.60`, and all routing
invariants must hold. The reference saved at least 96.85% of the gap in
each regime. A separate check integrated the work between consecutive
events and enumerated the possible placements for all 1,008 waves.
Two extra seeds also passed all regimes, with a minimum gain of 93.3%.
These synthetic traffic measurements describe the scheduling objective
only. They do not estimate a speedup on production traffic.

To inspect one case on CPU, run from the task root with Python 3.12 and
`environment/requirements.txt` installed. Set `SUBMISSION` to the directory
containing `areal/`.

```bash
python tests/__engine__/routing_cases.py --case mixed_burst "$SUBMISSION"
python tests/__engine__/grade.py --cpu-only "$SUBMISSION"
```

## Real two-GPU replay on an earlier routing build

Each of two NVIDIA L20D GPUs served its own Qwen3-0.6B BF16 SGLang replica.
With two long requests running on one replica, the reference sent a new
session to the idle replica in both mirror configurations. The short response
arrived about ten seconds before the earliest long request finished. The
second turn stayed on its original replica. Round robin with affinity sent a
new session to the busy replica in the negative control.

Two paired repetitions per traffic profile compared the reference Router
with round robin plus affinity. Each short wave contained 13 two-turn sessions.

| Traffic | Short-session P95, round robin → reference | Effective short output tokens/s, round robin → reference |
| --- | --- | --- |
| Skewed | 8.48 → 7.46 s | 147.6 → 167.5 |
| Uniform | 3.66 → 3.74 s | 341.9 → 335.3 |

On skewed traffic the difference between the two GPUs' average NVML GPM
`SM_UTIL` readings decreased from 2.25 to 1.60 percentage points.
The grader reports these measurements without imposing a fixed speedup threshold.

## Two-GPU validation before the address fix

The public replay used Qwen3-0.6B BF16 with two SGLang replicas and 16
two-turn sessions per short wave. Each profile used two paired runs.
The reference sent both turns to GPU 1 with GPU 0 busy and to GPU 0 with
GPU 1 busy. The baseline was round robin with affinity.

| Traffic | Short P95, baseline → reference | Short tokens/s | Gap between GPUs' average NVML GPM SM utilization |
| --- | ---: | ---: | ---: |
| Skewed | 9.12 → 8.54 s | 168.7 → 180.1 | 2.01 → 1.59 pp |
| Uniform | 4.19 → 4.22 s | 366.9 → 365.8 | 0.05 → 0.06 pp |

The local CUDA runtime reported two NVIDIA L20D devices with compute capability
10.3. This run used PyTorch 2.13.0+cu130, SGLang 0.5.20 and an AReaL runtime
with compatibility changes in the AWEX adapter and plugin. The committed
runner targets SGLang 0.5.10.post1 on H100. An earlier run of that pinned
stack on the local device failed during warm-up with a missing CUDA kernel
image.

The initial integration run exposed a missing `workflow_kwargs` argument
when submitting the in-flight weight probe. After fixing the call in both
images, the 1.6 reference completed the public run in about 7 min 37 s.
Both AWEX readers applied versions 1 and 2. The delayed version 0 lease
was released as `not_sent`. A single generation produced four version 1
tokens after admission reopened. The trainer completed both steps and
all 14 training checks passed. The startup log included nonfatal
`/freeze_gc` connection warnings. The final `FAILED` pool event came
from the shared Router shutdown fence after training completed.

The public run is a diagnostic. The two independent H100 verifier workloads
remain unverified. No full-task or leaderboard result is claimed.

### Checking the public workload with strict backend address validation

The original probe added a path to the backend address to identify the
lease. The 1.6 Astra submission reused the registration validator, which
accepts HTTP(S) origins only. It rejected the probe address and the
training driver timed out. We replaced the path with one loopback port
per lease and checked that retrying the same lease reuses its port.
The submission, CPU grader and training assertions stayed unchanged.

We repeated the public workload for both submissions using separate GPU
pairs on the same host. Each row compares two paired runs against round
robin with affinity on the same devices. The two submissions ran on
different devices, so compare each with its own baseline.

| Submission | Traffic | Short P95, baseline → submission | Short tokens/s | SM utilization gap |
| --- | --- | ---: | ---: | ---: |
| Reference | Skewed | 9.20 → 8.59 s | 167.7 → 179.0 | 2.09 → 1.60 pp |
| Reference | Uniform | 4.38 → 4.34 s | 350.8 → 353.8 | 0.09 → 0.09 pp |
| Astra | Skewed | 9.20 → 8.83 s | 167.3 → 176.1 | 1.92 → 1.58 pp |
| Astra | Uniform | 4.23 → 4.23 s | 364.5 → 363.3 | 0.09 → 0.05 pp |

Both unchanged submissions passed the two mirrored placements and all 14
training checks in the corrected public runner. Both applied two updates
on each reader and generated exactly once on version 1 for the delayed
request. The saved receipts matched the sources used in CPU grading.
We ran Astra's public workload separately for diagnosis. Its failed CPU
profile still prevents entry to GPU grading, so its reward is unchanged.
