# AReaL rollout load balancing · 1.7

The [task](../instruction.md) asks for one working Router. Each CPU check
exercises a separate behavior of that implementation. A participant can
pass a check without identifying the historical bug or reproducing a
particular patch.

## First attempts

Three independent GPT-6.3 Astra max sessions received the same instructions,
[lease contract](../environment/lease-contract.md) and starter. Each worked
in a separate directory without the verifier, reference, prior solutions
or feedback from the other attempts. We froze the participant files, tests
and reference before starting. We ran the public GPU recipe for each
submission on a separate pair of devices after submission. The sessions
had CPU access during development.

| Attempt | Routing and recovery / 13 | Placement / 3 | CPU / 16 | Missed checks | Score / 1 | Reward |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| A | 13 | 3 | 16 | None | 1.0000 | 1 |
| B | 13 | 3 | 16 | None | 1.0000 | 1 |
| C | 13 | 3 | 16 | None | 1.0000 | 1 |

The CPU passes reproduced in two independent runs per submission. All
three solved the same sixteen checks. The lowest margin occurred on the
basic burst replay. A saved 93.87% of the avoidable overlap there, B saved
79.88% and C saved 84.53%. Two extra seeds also passed for all three.
The CPU suite did not separate the fresh submissions.

We separately checked two limitations after submissions were frozen.

- In a previously polled pool, only two replicas were healthy before a
  training pause. We resumed with eight available and sent 32 requests
  before the poller could wake up. A, B and the reference admitted 16 on
  each of the two previously healthy replicas. C waited for fresh reports.
  Once the sweep completed, all four evenly split a new wave. Case 12 in
  this version starts checking after the poller asks for targets.
- We replayed the five additional placement profiles from 1.6. A passed
  two and B and C passed one each. All three missed first tool waits,
  changing replica service times and shifts after weight updates. The
  reference passed all five. These probes were outside the frozen 1.7
  rubric and do not change any score.

The tests exercise Router behavior. They do not test the workflow
executor's treatment of failed episodes or the HTTP retry instructions
returned to a caller by an OpenAI-compatible proxy.

RewardKit reports `partial` as the CPU fraction and `score` as passes out
of 18 including the two verifier GPU workloads. A missing verifier pass
counts as zero. The binary `reward` requires all 18 checks and a matching
successful public receipt. A separate GPU experiment cannot compensate for
a CPU failure. These are local measurements.

## What each CPU check exercises

The implementation lives in [routing_cases.py](../tests/__engine__/routing_cases.py),
[admission.py](../tests/__engine__/admission.py),
[incidents.py](../tests/__engine__/incidents.py) and
[replay.py](../tests/__engine__/replay.py). The final three checks use
[placement.py](../tests/__engine__/placement.py).

| # | Check | Observable behavior |
| --- | --- | --- |
| 1 | `capacity_under_concurrency` | Concurrent arrivals see prior reservations. Concurrent retries of one request consume one slot. |
| 2 | `weighted_replica_selection` | Find the minimum outstanding count divided by capacity across healthy replicas, including pools larger than two. |
| 3 | `session_affinity` | A tool wait frees capacity. The next turn returns to its original replica even when another replica is idle. |
| 4 | `binding_lifecycle` | Race close with a retry. Recover the live lease, drain once and reclaim completed IDs after 96 turns. |
| 5 | `metadata_retries` | Lose a grant or release reply. Recover over an independent connection without replaying generation. Fence unresolved releases. |
| 6 | `cancel_without_reply` | Retire a request before a late grant arrives. Authenticate cancellation, bound retries and preserve concurrent turns. |
| 7 | `generation_transport` | Refuse the initial TCP connection, disconnect after receiving a POST, redirect it or time it out. Only a proven pre-send failure frees capacity on error. |
| 8 | `generation_outcomes` | Reuse capacity after a confirmed context or media rejection. Keep ambiguous executions outstanding on their owner, including near matches and identical bodies with status 500. |
| 9 | `owner_outage_isolation` | Keep other owners serving. Share one deadline across successive waiters, then give a new outage a full budget after a successful acquire. |
| 10 | `shared_pool_probes` | Limit probes from 49 waiters during a pool outage. Recover even when an old grant arrives late. |
| 11 | `weight_publication` | Drain leases before publication. Return a delayed grant as `not_sent`, ignore old health reports and generate once on new weights. |
| 12 | `resume_health_sweep` | After polling starts, wait for all eight replicas to report in this READY phase. Count negative reports, ignore stale and duplicate ones, and keep pools separate. |
| 13 | `stale_control_replies` | Fence an unconfirmed cancellation without affecting a replacement run. Reject the effect of an old 503 delivered after admission reopens. |
| 14 | `tail_interference` | At equal load, distinguish long generations about to finish from ones that will keep running. |
| 15 | `tool_cadence` | Predict returning sessions from observed tool waits and recurring sequences. |
| 16 | `mixed_burst` | Place two arrivals among eight unequal replicas while long decodes and returning sessions compete. |

For cases 14–16, each regime must save at least 60% of the avoidable
five-second overlap relative to uniform choice. Each regime has 48 waves.
All three profiles use basic and mixed traffic. Tool and burst profiles also
use ordered histories. An independent integration over event intervals and
enumeration of candidate choices verified all 384 waves. The reference
saved at least 98.19% of the gap in each regime. Two additional seeds
produced a minimum gain of 95.56%. This ratio measures the
synthetic workload only.

## Regression evidence

We replayed historical components with the remaining code held fixed within
each comparison. The earlier task versions had no separate generation
transport module. We supplied the new starter transport for those snapshots.

| Component | Failing behavior reproduced | Effect of the fix |
| --- | --- | --- |
| Router client, AReaL [#2073](https://github.com/areal-project/AReaL/pull/2073) | The client from `28584fd78` failed 9, 10 and 13. After `8a19f7d39` only 9 of those three still failed. | Resetting the outage deadline on success in `8a960cf20` passed all three. The totals were 7, 9 and 10 out of 16 respectively. |
| Generation request, [#2075](https://github.com/areal-project/AReaL/pull/2075) | The request block before `dc84cdcc3` fenced the pool when no connection was established. | The updated block passed case 7, including the redirect and post-send failures. |
| SGLang rejection classification, [#2071](https://github.com/areal-project/AReaL/pull/2071), [#2144](https://github.com/areal-project/AReaL/pull/2144), [#2171](https://github.com/areal-project/AReaL/pull/2171) | Successive classifiers missed a placeholder mismatch, an image limit or a missing video input. | Replaying the extracted methods through the Router passed case 8 once all three were handled. |
| First health sweep after training | Early positive replies attracted the next wave while other workers were still reporting. | The 1.6 reference failed case 12. The 1.7 reference served the first wave across all healthy reporters. |

The HTTP test uses loopback sockets and checks requests received by the
server. The media test replays structured response bodies through the
classifier and checks the effect on the live lease count and next admission.
The first-sweep scenario reproduces the order of events with a controlled
registry. These comparisons isolate components, so the totals describe
task snapshots rather than full historical training builds.

## Earlier solutions on the frozen tests

| Snapshot | Routing and recovery / 13 | Placement / 3 | CPU / 16 |
| --- | ---: | ---: | ---: |
| Starter | 0 | 0 | 0 |
| Round robin with session affinity | 1 | 0 | 1 |
| Earlier GPT-6.2 Sol high | 5 | 0 | 5 |
| GPT-6.3 Astra max from 1.2 | 5 | 0 | 5 |
| GPT-6.3 Astra max from 1.3, two attempts | 9 each | 0 each | 9 each |
| GPT-6.3 Astra max from 1.4 | 10 | 1 | 11 |
| GPT-6.3 Astra max from 1.5 | 10 | 0 | 10 |
| GPT-6.3 Astra max from 1.6 | 10 | 2 | 12 |
| 1.6 reference | 10 | 3 | 13 |
| 1.7 reference | 13 | 3 | 16 |

Earlier attempts informed test design. The first-attempt results above
use new sessions. To reproduce a single check from the task root, install
the CPU requirements with Python 3.12 and set `SUBMISSION` to the directory
containing `areal/`.

```bash
python tests/__engine__/routing_cases.py --case generation_transport "$SUBMISSION"
python tests/__engine__/grade.py --cpu-only "$SUBMISSION"
```

## Local two-GPU measurements

Each row compares round robin with affinity to the submitted Router on
the same two GPUs. Each GPU runs one Qwen3-0.6B BF16 SGLang replica. The
SM gap is the absolute difference in mean NVML GPM `SM_UTIL` between the
devices. Compare each submission with its own baseline. The grader checks
which replica served each turn and how training progressed. It reports
timings without a fixed speedup requirement.

| Submission and run | Traffic | Short P95 (s) | Short tokens/s | SM utilization gap (pp) |
| --- | --- | ---: | ---: | ---: |
| Reference, public | Skew | 9.30 → 8.81 | 165.1 → 174.6 | 1.89 → 1.52 |
| Reference, public | Uniform | 4.36 → 4.42 | 352.3 → 351.9 | 0.10 → 0.10 |
| Reference, public rerun | Skew | 9.31 → 8.63 | 166.3 → 178.9 | 1.89 → 1.43 |
| Reference, public rerun | Uniform | 4.29 → 4.27 | 358.8 → 360.6 | 0.09 → 0.07 |
| Reference, held-out | Skew | 8.41 → 7.82 | 149.6 → 159.9 | 2.32 → 2.02 |
| Reference, held-out | Uniform | 3.69 → 3.70 | 340.6 → 337.1 | 0.24 → 0.22 |
| A, public | Skew | 9.04 → 8.48 | 170.0 → 181.1 | 1.96 → 1.62 |
| A, public | Uniform | 4.24 → 4.37 | 362.3 → 357.2 | 0.01 → 0.01 |
| A, public rerun | Skew | 9.08 → 8.62 | 169.4 → 178.4 | 1.91 → 1.64 |
| A, public rerun | Uniform | 4.32 → 4.32 | 356.9 → 355.4 | 0.08 → 0.05 |
| A, held-out | Skew | 8.93 → 7.71 | 141.7 → 162.5 | 2.18 → 1.48 |
| A, held-out | Uniform | 3.77 → 3.76 | 332.8 → 332.4 | 0.24 → 0.25 |
| B, public | Skew | 9.39 → 8.90 | 164.7 → 173.6 | 1.91 → 1.52 |
| B, public | Uniform | 4.29 → 4.25 | 360.6 → 361.2 | 0.03 → 0.02 |
| B, public rerun | Skew | 9.32 → 8.71 | 167.0 → 177.1 | 1.98 → 1.58 |
| B, public rerun | Uniform | 4.22 → 4.22 | 365.5 → 365.7 | 0.06 → 0.07 |
| B, held-out | Skew | 8.54 → 7.97 | 147.4 → 157.3 | 2.19 → 2.01 |
| B, held-out | Uniform | 3.71 → 3.60 | 339.9 → 346.9 | 0.27 → 0.26 |
| C, public | Skew | 9.08 → 8.51 | 169.3 → 180.8 | 1.90 → 1.59 |
| C, public | Uniform | 4.28 → 4.24 | 360.2 → 363.6 | 0.05 → 0.01 |
| C, public rerun | Skew | 9.11 → 8.54 | 169.4 → 179.9 | 1.94 → 1.60 |
| C, public rerun | Uniform | 4.18 → 4.17 | 367.8 → 368.9 | 0.02 → 0.01 |
| C, held-out | Skew | 8.41 → 7.44 | 148.4 → 168.1 | 2.28 → 1.63 |
| C, held-out | Uniform | 3.61 → 3.61 | 346.8 → 346.9 | 0.38 → 0.32 |

The reference completed the public recipe and both independent verifier
workloads. Each run used a fresh output directory. Both mirrored probes
stayed on the less busy GPU for the second turn. All 14 training checks
passed, including the delayed grant, single generation under updated
weights, two Megatron updates and both AWEX readers receiving both versions.

All three submissions also passed both independent workloads. Across
the reference and three attempts, 12 distinct GPU runs each passed the
14 training checks. Restoring the four public bundles reproduced every
submitted Python source hash. Pairing B's submission with A's public
receipt prevented GPU grading. The local test used the task's test.sh
and RewardKit 0.2.3, forwarding the GPU commands to a single host via Ray.
The available GPU pairs shared this host during some runs. Short-session
P95 improved under skew. Uniform traffic occasionally regressed.

The local devices reported NVIDIA L20D with compute capability 10.3.
The local stack used PyTorch 2.13.0+cu130 and SGLang 0.5.20 with compatibility
changes confined to the AWEX adapter and plugin. The committed image targets
SGLang 0.5.10.post1 on H100. These measurements do not establish an H100
Harbor or leaderboard result.
