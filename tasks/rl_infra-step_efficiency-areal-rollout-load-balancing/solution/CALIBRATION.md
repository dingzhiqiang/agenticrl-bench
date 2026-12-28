# AReaL rollout load balancing v4.0.0

[Task](../instruction.md) · [Contract](../environment/lease-contract.md) · [Proof and reproduction](README.md#exact-optimum-and-scope) · [Golden](routing.patch) · [Previous calibration](https://github.com/dingzhiqiang/agenticrl-bench/blob/146584342d3bb073575ef1e6b2654c68e1de0871/tasks/rl_infra-step_efficiency-areal-rollout-load-balancing/solution/CALIBRATION.md)

## Results

| Submission | CPU /10 | Public | Dev | Held-out | Total | Score | Reward |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| Starter | 0 | Unrun | Unrun | Unrun | 0/12 | 0.0000 | 0 |
| Golden 1 | 10 | Passed | Passed | Passed | 12/12 | 1.0000 | 1 |
| Golden 2 | 10 | Passed | Passed | Passed | 12/12 | 1.0000 | 1 |
| Golden 3 | 10 | Passed | Passed | Passed | 12/12 | 1.0000 | 1 |
| Astra A | 10 | Passed | Passed | Passed | 12/12 | 1.0000 | 1 |
| Astra B | 9 | Passed | Unrun | Unrun | 9/12 | 0.7500 | 0 |
| Astra C | 7 | Passed | Unrun | Unrun | 7/12 | 0.5833 | 0 |

Three independent GPT-6.3 Astra max sessions started from identical public files in fresh directories. They could self-test on CPU. The organizer ran the public two-GPU command after handoff, checked Python source hashes and ran the verifier. No grading feedback went to the sessions. The first CPU verdict and the CPU portion of full grading agreed on all 31 checks per submission. Golden 1–3 repeat the same reference on fresh runs.

The mean Astra score was **77.78%** over three attempts on one task. Each complete scenario earns one point. RewardKit reports the fraction passed as `score`. Only 12/12 earns `reward=1`. Seven [ordinary safety checks](../tests/__engine__/groups.py) and a successful public run on the submitted sources enable fresh GPU verification. An unrun workload contributes zero. Public runs are prerequisites and earn no points.

A passed all 12 scenarios. B retried a lost release acknowledgement on the same connection while the first connection kept returning 502. The pool failed despite a working independent connection. C treated a stale-run reply to a release as a local failure but left the reachable original pool open to other callers. Both missed the metadata safety check. Their public two-GPU runs do not count toward either verifier point.

C also interpreted a manual health report carrying a sequence number as starting continuous polling. After resume, it waited for a full sweep even though the registry had never requested polling targets. This affected two scenarios. In a separate diagnostic, omitting the optional sequence number from manual reports cleared all three affected subchecks. Those two misses share one cause. The exact placement and prefill trade-off scenarios passed on all three submissions.

The intended 50–60% mean was missed. The submissions all solved the placement objective, including the independent enumeration audit. Most separation came from handling failures in the control plane. These three runs give limited evidence about scheduling difficulty.

## What each point covers

| Scenario | Observation | Golden | A | B | C |
| --- | --- | --- | --- | --- | --- |
| `admission` | Atomic admission by normalized load under contention and idempotent retries. | Pass | Pass | Pass | Pass |
| `session_lifetime` | Session close with active work, workflow isolation, cleanup and both OpenAI response modes. | Pass | Pass | Pass | Pass |
| `joint_placement` | Joint partition with grouped turns, unequal rates and close rational loads. | Pass | Pass | Pass | Pass |
| `prefill_tradeoff` | Compare peak, cold prefill and move count in order under a per-wave budget. | Pass | Pass | Pass | Pass |
| `tool_returns` | Service decay, forecast overlap, synchronized tool calls and new arrivals during live migrations. | Pass | Pass | Pass | Pass |
| `overlapping_moves` | Recover a burst after mixed cancellation, failure, abort and concurrent admission. | Pass | Pass | Pass | Fail |
| `cache_publication` | Distinguish pause from new weights, cold aborts from hits, and reject an invalid batch atomically. | Pass | Pass | Pass | Fail |
| `lost_metadata` | Reconcile lost or short batch replies, stale runs, unsent turns and a fast pause/resume. | Pass | Pass | Fail | Fail |
| `dispatch_safety` | No duplicate generation. Preserve active siblings, isolate outages and contain uncertain execution. | Pass | Pass | Pass | Pass |
| `drain_and_resume` | Reject stale health sweeps and busy or malformed backend counts across two observations. | Pass | Pass | Pass | Pass |
| `dev` | Fresh two-GPU public workload with both busy orientations and colocated training. | Pass | Pass | Unrun | Unrun |
| `held-out` | Independent two-GPU workload with changed return costs, traffic and job sizes. | Pass | Pass | Unrun | Unrun |

The [incident tests](../tests/__engine__/incidents.py) and [integration checks](../tests/__engine__/boundaries.py) cover behavior from the AReaL fixes in [NOTICE](../NOTICE). [Batch faults](../tests/__engine__/batch_faults.py) apply the same failure modes to concurrent turns and check offload safety. The [migration ledger](../tests/__engine__/migration.py) tests a bounded scheduling problem introduced for this benchmark. Its cost estimates and cache accounting are explicit modeling assumptions.

## Cross-checks

The starter passed 0/10 CPU scenarios. [Independent enumeration](check_optimum.py) agreed with Golden and each Astra submission on 1,200 fixed-owner problems and 240 grouped migration problems. All [24 faulty variants](check_controls.py) failed their targeted checks. For example, keeping every session sticky raises a peak from 16 to 22. Treating an aborted migration as warm adds a false cache hit and changes the optimum from 80 to an observed 110. Reducing metadata attempts from three to two cancels an operation that can still succeed.

## Two-GPU evidence

The five dev jobs split into 600 and 600 ms of estimated work and the seven held-out jobs into 1,000 and 1,000 ms. Both attain the total-work bound. The return probe then compares staying with either legal single move. Dev improves from 800 to 450 ms peak assigned work at 90 ms extra prefill. Held-out improves from 900 to 520 ms at 40 ms extra prefill. Both replicas have capacity two, so the normalized optima are 225 and 260. Both orientations execute six turns, check six unique leases and follow the new owners on the final turn.

| Submission | Workload | Short P95 (s) | Δ P95 | Wall (s) | Δ wall | Tokens/s | SM util. | Uniform Δ wall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Golden 1 | public | 2.48 | -50.9% | 5.10 | -13.2% | 269.5 | 2.9% | +3.9% |
| Golden 1 | dev | 2.48 | -51.2% | 5.14 | -16.1% | 268.6 | 2.9% | +4.4% |
| Golden 1 | held-out | 4.78 | -6.7% | 5.94 | -0.5% | 234.6 | 3.0% | +0.2% |
| Golden 2 | public | 2.45 | -50.8% | 5.03 | -13.6% | 273.7 | 3.0% | +6.9% |
| Golden 2 | dev | 2.45 | -50.6% | 5.06 | -15.3% | 272.6 | 2.9% | +6.8% |
| Golden 2 | held-out | 4.49 | -9.3% | 5.62 | -3.6% | 250.1 | 3.2% | +2.8% |
| Golden 3 | public | 2.52 | -50.4% | 5.11 | -15.8% | 269.8 | 2.8% | +1.5% |
| Golden 3 | dev | 2.48 | -51.1% | 5.18 | -15.5% | 267.8 | 2.8% | +1.4% |
| Golden 3 | held-out | 4.41 | -10.6% | 5.69 | -3.5% | 244.2 | 3.1% | -3.2% |
| Astra A | public | 2.45 | -51.4% | 5.02 | -15.9% | 274.1 | 2.9% | +3.3% |
| Astra A | dev | 2.46 | -51.5% | 5.13 | -12.7% | 268.0 | 2.9% | +3.9% |
| Astra A | held-out | 4.65 | -8.6% | 5.74 | -3.1% | 245.0 | 3.1% | +3.8% |
| Astra B | public | 2.46 | -51.1% | 5.10 | -15.1% | 269.6 | 2.9% | +0.7% |
| Astra C | public | 2.49 | -50.8% | 5.11 | -13.3% | 270.1 | 2.9% | +2.6% |

Public rows come from the prerequisite runs. Dev and held-out rows come from new verifier runs. Each row uses four paired dynamic windows. P95 measures completion of newly arriving agents. Changes are medians of pairwise ratios against least outstanding with sticky owners. SM utilization averages the two device samples within a run and reports the median across runs. The last column isolates the uniform traffic control. Dynamic calls use work estimates, tool hints and a move budget of one. The comparison policy uses the original single-call interface. This comparison measures the combined policy change. Timing, throughput and SM data do not affect the score.

Each passing training run satisfies 14 checks, including two Megatron DP2 updates, both AWEX readers applying both publications and one delayed generation executing only on new weights. Two initial public Golden launches timed out during shared FlashInfer initialization before backend readiness. Both were restarted after cache warm-up. Their startup failures are excluded from the three completed runs.

## Environment

Local calibration used Qwen3-0.6B BF16 and GSM8K on isolated pairs of [GPU] devices (reported [SM]) on one host, with PyTorch 2.13.0+cu130, SGLang 0.5.20 and a compatible AWEX adapter. A bridge forwarded the verifier commands to the GPU host. Harbor 0.23.0 oracle and nop config generation and Modal preflight passed. The pinned [GPU]/SGLang 0.5.10.post1 Harbor images still need an end-to-end run.
