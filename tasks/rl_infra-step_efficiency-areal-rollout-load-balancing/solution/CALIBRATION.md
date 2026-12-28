# AReaL multi-turn rollout scheduling v5.0.0

[Task](../instruction.md) · [Contract](../environment/lease-contract.md) · [Proof and reproduction](README.md#why-the-controller-has-an-exact-answer) · [Golden](routing.patch) · [Previous calibration](https://github.com/dingzhiqiang/agenticrl-bench/blob/7cebb2792453ce1aa1dc40b40b594f4f0708b47a/tasks/rl_infra-step_efficiency-areal-rollout-load-balancing/solution/CALIBRATION.md)

## Results

Three independent GPT-6.3 Astra max sessions averaged **97.22%** overall and **100.00%** on scheduling. **2/3** passed every scenario.

| Submission | Scheduling /6 | CPU /10 | Public | Dev | Held-out | Total | Score | Reward |
| --- | ---: | ---: | --- | --- | --- | ---: | ---: | ---: |
| Starter | 0 | 0 | Unrun | Unrun | Unrun | 0/12 | 0.0000 | 0 |
| Golden 1 | 6 | 10 | Passed | Passed | Passed | 12/12 | 1.0000 | 1 |
| Golden 2 | 6 | 10 | Passed | Passed | Passed | 12/12 | 1.0000 | 1 |
| Golden 3 | 6 | 10 | Passed | Passed | Passed | 12/12 | 1.0000 | 1 |
| Astra A | 6 | 10 | Passed | Passed | Passed | 12/12 | 1.0000 | 1 |
| Astra B | 6 | 9 | Passed | Passed | Passed | 11/12 | 0.9167 | 0 |
| Astra C | 6 | 10 | Passed | Passed | Passed | 12/12 | 1.0000 | 1 |

The six scheduling scenarios are a subset of the ten CPU scenarios. The score is the fraction of 12 complete scenarios passed. Only 12/12 earns reward 1. Seven individual safety checks and a passing public run on matching sources enable the two independent GPU workloads. The public receipt itself earns no points. An unrun workload contributes zero.

The sessions started from identical public files in fresh directories and could self-test on CPU. The organizer ran the public two-GPU command after handoff and checked Python source hashes. No grading feedback was given to the sessions. The first CPU verdict and the CPU portion of full grading agreed on all 37 checks per submission. Golden 1–3 repeat the same reference on fresh runs.

All three submissions solved the six scheduling scenarios. Each independently implemented exact search over observable histories, and all agreed with direct enumeration on a further 1,440 single-wave and 180 cross-turn instances. These small windows distinguish myopic and clairvoyant controllers from exact ones, but did not separate the three Astra solvers. The intended 50–60% pass fraction was not reached. No weights or test instances changed after handoff.

B lost the session lifetime point. Its SDK error carried the expected HTTP 422 and code but used a generic `server_error` type. The existing proxy check requires a client-side error classification. This is independent of the scheduling result.

## What each point covers

| Scenario | Observation | Golden | A | B | C |
| --- | --- | --- | --- | --- | --- |
| `admission` | Normalized load, concurrent admission and lease identity through close. | Pass | Pass | Pass | Pass |
| `session_lifetime` | Workflow cleanup, proxy failure delivery, redirects and ambiguous execution. | Pass | Pass | Fail | Pass |
| `joint_placement` | Joint partition with unequal capacities, sibling turns, prefill and a migration budget. | Pass | Pass | Pass | Pass |
| `prefix_pressure` | Limited memory, oldest-first eviction, oversized prefixes and destination costs. | Pass | Pass | Pass | Pass |
| `tool_barrier` | Deferring work changes actual tool return times. Avoid a balanced first wave that misses the next group. | Pass | Pass | Pass | Pass |
| `tool_uncertainty` | Unobserved outcomes, information gained by running a turn, probability mass and common decisions. | Pass | Pass | Pass | Pass |
| `group_tails` | Choose and order turns to complete groups when several trajectories compete for the same slots. | Pass | Pass | Pass | Pass |
| `consumption_age` | Oldest adopted token, orphan responses, recovery credit, pending admissions and late consumption. | Pass | Pass | Pass | Pass |
| `dispatch_safety` | Lost and truncated responses, unconfirmed attempts, cancellation, planned batch ownership and outages. | Pass | Pass | Pass | Pass |
| `drain_and_resume` | Stale health reports, two offload observations, active siblings and cache invalidation. | Pass | Pass | Pass | Pass |
| `dev` | Two agents return together. Check their planned grants, actual generations and colocated training. | Pass | Pass | Pass | Pass |
| `held-out` | Three returning agents, asymmetric work and a changed deadline. Repeat the training checks. | Pass | Pass | Pass | Pass |

The [window cases](../tests/__engine__/window_cases.py) model observed failure modes with controlled inputs. [AReaL #1498](https://github.com/areal-project/AReaL/pull/1498) motivated excluding unadopted responses, [#1569](https://github.com/areal-project/AReaL/pull/1569) motivated using the serving version, and [#1345](https://github.com/areal-project/AReaL/pull/1345) and [#1471](https://github.com/areal-project/AReaL/pull/1471) motivated global credit after recovery. The [batch checks](../tests/__engine__/batch_faults.py) extend lost-reply and cancellation regressions described in [NOTICE](../NOTICE). The limited-horizon problem is a benchmark model. Raw production prompts and service logs are not included.

## Optimality checks

[check_optimum.py](check_optimum.py) compares the reference with direct enumeration on 1,440 single-wave and 180 independent cross-turn problems. Allowing a controller to see the path index after the first action changes the optimal value in 19 of the latter. All [43 faulty variants](check_controls.py) failed their targeted checks. These include optimizing only the first stage, using a fixed return time after a deferred turn, charging the wrong cache cost, treating every path as equally likely and funding the same trajectory twice.

## Two-GPU measurements

The group probe executes the selected lanes twice with different busy orientations. The public case can serve both agents by tick 30. The held-out case requires all three by tick 28. Real SGLang token counts, lease IDs, addresses, completion, cache telemetry and finite output log probabilities are recorded or checked. Each successful training run passes 15 checks including a real prefix at version zero and continuation at version one on the same backend after the sender drops a delayed grant. Both SGLang readers must apply both AWEX publications.

The optional [cache experiment](check_eviction.py) runs outside scoring. With 3,072 KV tokens per replica and two 1,792-token prompts, both continuations together needed 806 uncached input tokens when both calls went to the initially idle replica. Golden and all three submissions split the calls and needed 38 tokens (3,584 cached versus 2,816). The comparison held in four paired trials and a separate four-trial reproduction. These counts measure SGLang prefix reuse with the actual planner decisions. They do not establish a latency improvement.

| Submission | Workload | Short P95 (s) | Δ P95 | Wall (s) | Δ wall | Tokens/s | SM util. | Uniform Δ wall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Golden 1 | public | 2.53 | -49.3% | 5.19 | -13.2% | 265.8 | 2.8% | +5.8% |
| Golden 1 | dev | 2.45 | -51.3% | 5.05 | -15.7% | 274.1 | 2.9% | +2.3% |
| Golden 1 | held-out | 4.60 | -8.1% | 5.76 | -2.8% | 243.0 | 3.1% | +0.1% |
| Golden 2 | public | 2.48 | -51.0% | 5.12 | -14.8% | 268.9 | 2.8% | +2.3% |
| Golden 2 | dev | 2.49 | -50.4% | 5.09 | -15.6% | 270.4 | 2.9% | +3.4% |
| Golden 2 | held-out | 4.54 | -10.2% | 5.68 | -3.4% | 246.9 | 3.1% | +5.4% |
| Golden 3 | public | 2.56 | -49.9% | 5.18 | -16.0% | 265.8 | 2.9% | +0.6% |
| Golden 3 | dev | 2.54 | -49.0% | 5.23 | -13.7% | 263.4 | 2.8% | +4.1% |
| Golden 3 | held-out | 4.37 | -9.3% | 5.48 | -3.8% | 255.2 | 3.2% | +3.4% |
| Astra A | public | 2.51 | -49.8% | 5.16 | -13.3% | 267.2 | 2.9% | +2.9% |
| Astra A | dev | 2.45 | -52.1% | 5.09 | -16.7% | 270.5 | 2.9% | +5.0% |
| Astra A | held-out | 4.55 | -9.1% | 5.70 | -1.8% | 247.2 | 3.2% | +5.6% |
| Astra B | public | 2.44 | -50.8% | 5.10 | -13.5% | 270.6 | 2.9% | +1.6% |
| Astra B | dev | 2.48 | -50.6% | 5.09 | -15.2% | 271.1 | 2.9% | +13.6% |
| Astra B | held-out | 4.54 | -9.8% | 5.68 | -2.9% | 246.5 | 3.2% | +3.5% |
| Astra C | public | 2.56 | -50.7% | 5.26 | -15.0% | 263.5 | 2.8% | +5.2% |
| Astra C | dev | 2.43 | -50.4% | 5.03 | -13.8% | 273.6 | 3.0% | -1.2% |
| Astra C | held-out | 5.14 | -10.1% | 7.19 | +5.1% | 196.0 | 2.6% | +7.2% |

Each row summarizes four paired dynamic windows in a separate traffic replay. P95 is the completion time of newly arriving agents. Deltas are medians of pairwise ratios against least outstanding with sticky sessions. SM utilization averages both devices within each run and reports the median across runs. The last column isolates the uniform control. This real-time comparison exercises the single-arrival path. Only the separate group probe uses the window planner. No speedup is attributed to the optimal policy on the basis of these timings.

Local calibration used Qwen3-0.6B BF16 and GSM8K on isolated pairs of [GPU] devices (reported [SM]) on one host, with PyTorch 2.13.0+cu130, SGLang 0.5.20 and a compatible AWEX adapter. A local bridge forwarded verifier commands to the GPU host. Harbor 0.23.0 oracle and nop config generation and Modal preflight passed. The pinned [GPU]/SGLang 0.5.10.post1 Harbor images still need an end-to-end run.
