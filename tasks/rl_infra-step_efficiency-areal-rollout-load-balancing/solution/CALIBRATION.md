# AReaL rollout load balancing · v3.0.0

[Task](../instruction.md) · [Contract](../environment/lease-contract.md) · [Optimality argument and reproduction](README.md#why-the-answer-is-checkable) · [Golden](routing.patch) · [Earlier evaluation](https://github.com/dingzhiqiang/agenticrl-bench/blob/89bd0e39a4a86fed6f3f0bfc86b8a153680c50c3/tasks/rl_infra-step_efficiency-areal-rollout-load-balancing/solution/CALIBRATION.md)

## Results

| Submission | Safety /5 | Placement /8 | Continuous /3 | CPU /16 | Public run | GPU /2 | Total | Score | Reward |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Starter | 0 | 0 | 0 | 0 | Unrun | Unrun | 0/18 | 0.0000 | 0 |
| Golden | 5 | 8 | 3 | 16 | Pass | 2 | **18/18** | 1.0000 | 1 |
| Astra A | 5 | 8 | 3 | 16 | Pass | 1 | **17/18** | 0.9444 | 0 |
| Astra B | 4 | 8 | 3 | 15 | Pass | Unrun | **15/18** | 0.8333 | 0 |
| Astra C | 5 | 8 | 3 | 16 | Pass | 2 | **18/18** | 1.0000 | 1 |

Each of the 18 checks is worth one point. RewardKit reports the fraction passed as `score` and gives `reward=1` only for 18/18. The five safety groups and a successful public run with matching Python file hashes are prerequisites for both GPU points. The verifier runs fresh public and held-out workloads. Unrun checks earn zero.

Golden and Astra C passed every check. Astra A passed all CPU checks and both live placement probes. During held-out training the AWEX metadata server failed to bind a port already in use (errno 98). Its first run scored 17/18. An isolated repeat of the same held-out workload on the unchanged submission passed all checks, including all 14 training checks. The table retains the first score.

Astra B completed the public run but missed the dispatch safety group. A stale cancellation before dispatch surfaced as `METADATA_UNCERTAIN` instead of `STALE_RUN`. The two verifier GPU workloads therefore did not run for B. Initial and full-verifier CPU verdicts agreed on all four submissions.

Three independent GPT-6.3 Astra max sessions started from identical participant files and CPU tools. They received no hidden tests, other submissions or grading feedback. The organizer executed the public GPU command on the frozen submissions. The published text clarifies the pre-dispatch cancellation code in the contract and removes a leftover reference to a speed target. No scored test or submitted source changed. This round measures solvability. All three submissions solved all 11 scheduling checks.

## What the checks exercise

| ID | Scenario | Required observation |
| --- | --- | --- |
| 1 | Concurrent admission | Honor normalized lease counts and retry identity under contention. |
| 2 | Session lifetime | Retain an active lease through close, then release and clean up the owner. |
| 3 | Dispatch safety | Recover lost metadata or cancel the unsent turn, classify rejections and never replay generation. |
| 4 | Publication and recovery | Isolate outages, coalesce probes, drain and resume only on current health and weights. |
| 5 | Agent boundaries | Isolate a failed trajectory, reclaim remote state and surface ordinary and streaming SDK errors. |
| 6 | Joint partition | Find a globally optimal partition for a single wave, including non-greedy inputs. |
| 7 | Heterogeneous rates | Compare exact ratios, including four replicas, ten turns and near-equal rates. |
| 8 | Session constraints | Keep simultaneous siblings together and charge returning owners first. |
| 9 | Elapsed work | Count remaining service, cap the horizon and preserve the start time across retries. |
| 10 | Return window | Charge only overlapping forecast time and consume it upon re-entry. |
| 11 | Sibling release | Only the final completed turn can announce a return. Duplicates cannot refresh it. |
| 12 | Publication history | Preserve forecasts at the same version and discard them on close or version change. |
| 13 | Atomic recovery | Conflicts, finished IDs, unavailable owners and closed sessions cannot partially commit a wave. |
| 14 | Continuous arrivals | Handle overlapping live turns, delayed reports, partial releases and retries over 42 waves. |
| 15 | Synchronized returns | Admit new work around six synchronized tool batches and early returns. |
| 16 | Concurrent publication | Accept any legal ordering of concurrent waves sharing a request across six publication cycles. |
| 17–18 | Public and held-out GPU | Verify an exact live wave, real generations, a three-turn replay and two training steps on each workload. |

The [safety groups](../tests/__engine__/groups.py) retain 13 incident checks. [Placement](../tests/__engine__/placement.py) and [continuous traffic](../tests/__engine__/continuous.py) use a simulated clock. All checks follow the chosen owners after a tie.

## Cross-checks

Direct enumeration on 1,200 inputs with one to four replicas and zero to five free jobs agreed with the independent verifier and with each solved tree. The empty-job inputs test the base case. Run [check_optimum.py](check_optimum.py) on the patched starter to reproduce the comparison. The proof in the README covers the full input bounds.

| CPU control | Passed | Observation |
| --- | ---: | --- |
| Unmodified starter | 0/16 | No wave implementation or incident fixes. |
| Golden with reversed replica iteration | 16/16 | Different tie choices are accepted. |
| Golden restricted to its first greedy branch | 12/16 | One partition has peak 17 instead of 15. |
| Golden ignoring tool forecasts | 10/16 | Misses a pending return and overloads its owner. |
| Golden ignoring elapsed service | 14/16 | Fails elapsed work and continuous arrivals. |

## GPU evidence

All four public runs passed. The three eligible solutions reached the exact minima in both fresh verifier workloads. On each replica pair the five public requests split into 600 and 600 ms of estimated work. The seven held-out requests split into 1,000 and 1,000 ms. With capacities of two per replica, the respective normalized peaks are 300 and 500. Both attain total work divided by total capacity, a lower bound on every placement. Each probe ran in both replica orders and checked actual generation on the assigned endpoints.

| Submission | Verifier workload | P95 (s) | P95 change | Wall (s) | Tokens/s | SM utilization |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Golden | dev | 5.05 | -0.1% | 5.94 | 233.5 | 2.4% |
| Golden | held-out | 5.10 | -0.4% | 5.76 | 244.7 | 2.6% |
| Astra A | dev | 4.93 | -0.9% | 5.79 | 238.2 | 2.5% |
| Astra A | held-out | 5.12 | -1.8% | 6.07 | 230.6 | 2.5% |
| Astra C | dev | 5.07 | +0.5% | 5.89 | 234.8 | 2.4% |
| Astra C | held-out | 5.20 | -0.4% | 5.92 | 238.1 | 2.6% |

The table uses the original replays, including the completed replay before A’s AWEX startup failure. Values are medians over four paired dynamic replays. P95 measures the completion time of newly arrived agents. Its change is the median paired percentage change against least outstanding with session affinity. Negative is faster. Wall time covers rollout only. SM utilization averages the two GPUs before taking the median. Each pair uses equal per-turn generation budgets. The paired measurements use the ordinary unestimated RouteClient path. They do not measure the speedup from joint admission. No time or SM value affects a point.

The live probe separately submits an explicit wave, checks its exact peak and generates every assigned token on its granted endpoint. Training uses the same pair of devices. Each successful training run passes 14 checks including two Megatron DP2 optimizer updates, both SGLang replicas reading both AWEX publications, and generation with updated weights.

## Environment

Local runs used Qwen3-0.6B BF16 and GSM8K, PyTorch 2.13.0+cu130, SGLang 0.5.20 and a compatible AWEX adapter and plugin. Separate two-device Ray jobs shared one host reporting NVIDIA L20D (SM 10.3). A local bridge forwarded the verifier commands to that host. Harbor 0.23.0 configuration generation passed for oracle and nop, as did Modal preflight. This calibration does not certify the pinned H100/SGLang 0.5.10.post1 Harbor images.
