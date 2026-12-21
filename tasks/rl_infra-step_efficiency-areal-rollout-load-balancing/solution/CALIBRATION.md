# AReaL rollout load balancing · 1.9.1

[Task](../instruction.md) · [API contract](../environment/lease-contract.md) · [Runner](README.md)

## Rescoring the three independent attempts

We froze the starter, task, API contract, reference and verifier before
starting three GPT-6.3 Astra max sessions for 1.9.0. This report uses
the corrected 1.9.1 CPU verifier described below. Each received its own copy of
the same files, CPU tools and no prior attempts, reference or hidden
checks. Participants could write their own tests. The evaluator ran the
two-GPU recipe on the submitted code after each session ended. No
participant received feedback or changed their submission after grading.

| Attempt | Routing / 11 | Integration / 2 | Placement / 3 | CPU / 16 | Missed CPU cases | Verifier GPU / 2 | Score | Reward |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Reference | 11 | 2 | 3 | 16 | None | 2 | 1.0000 | 1 |
| A | 11 | 2 | 0 | 13 | 14, 15, 16 | 0 | 0.7222 | 0 |
| B | 10 | 2 | 2 | 14 | 4, 15 | 0 | 0.7778 | 0 |
| C | 11 | 2 | 2 | 15 | 15 | 0 | 0.8333 | 0 |

RewardKit 0.2.3 reports the CPU fraction as `partial`. The diagnostic
`score` counts passes out of 18. Binary `reward` requires all 16 CPU
checks, a successful matching public receipt and independent verifier
runs of both GPU workloads. Unrun verifier checks count as zero.
A separate GPU diagnostic cannot override a CPU failure.

The starter passed 0/16. Both new incident tests caught the historical
bugs. The three fresh attempts passed both. Each missed case 15. The
strongest attempt passed 15/16, above the expected range of 8–12.
No attempt earned full credit. These three trials do not estimate pass@8.

| Attempt | What failed on the same unmodified sources |
| --- | --- |
| A | Long decodes under mixed traffic, the first tool wait and ordered arrivals on different-speed replicas. |
| B | Recovery after one lost grant, first tool waits under mixed traffic and overlapping turns. |
| C | First tool waits under basic and mixed traffic. |

In the mixed first-wait regime a new session has no prior tool round
trip. Previous sessions on the same replica give evidence about when a
tool call will return. All three attempts saved only 4.43% of avoidable
overlap in this regime. The threshold is 60% in every regime.

For B we also dropped exactly one successful grant using the submitted
FastAPI Router and its cancellation endpoint. B safely cancelled and
generated zero times. A, C and the reference each recovered the lease
and generated once. All four ended with zero outstanding leases. Case 4
requires progress when the initial reply alone is lost. The public
contract could state this progress requirement more explicitly.

## Grader corrections and original scores

The original 1.9.0 run was frozen before the three sessions started.
We corrected three CPU tests after examining the failures. The table
above reports a rescore of those exact submissions. There were no
additional attempts, changes to the public prompt or GPU workload,
or changes to the score formula or placement thresholds. The original
CPU results are below. Binary reward was zero for A, B and C in both
runs. The initial and repeated CPU runs and the run with a public
receipt agreed for each attempt in each version.

| Attempt | Frozen CPU / 16 | Frozen score | Frozen misses | Cases restored |
| --- | ---: | ---: | --- | --- |
| Reference | 16 | 1.0000 | None | None |
| A | 11 | 0.6111 | 2, 12, 14, 15, 16 | 2, 12 |
| B | 12 | 0.6667 | 2, 4, 12, 15 | 2, 12 |
| C | 13 | 0.7222 | 8, 12, 15 | 8, 12 |

- Case 2 now includes the required `retry_key` on a simulated outage.
  A and B both recovered when the simulated response matched the contract.
- Case 8 allows the previous probe interval to expire before testing
  recovery. C had been observing the one-probe-per-second limit.
- Case 12 requires cleanup of all locally rejected shards. It allows
  additional cleanup of failed tasks and forbids clearing successful or
  unknown data or clearing any shard twice. Three negative controls
  covering a leak, double cleanup and unrelated cleanup all failed.

## Reproducing the two integration failures

The [integration checks](../tests/__engine__/boundaries.py) import the
submitted production modules. The [CPU fixtures](../environment/cpu_support.py)
supply lightweight dependencies for training, RPC and session storage.
The same Python sources are copied into the actual runtime for GPU runs.
The GPU recipe exercises the training workflow. SDK errors are injected
in the CPU tests.

- **Workflow isolation.** Execute concurrent successful and failed tasks
  through the executor, both before rollout returns and after remote data
  already exists. Verify the task result, trainer-visible failure, accepted
  and rejected counts and the shard IDs passed to cleanup.
  The executor immediately before [AReaL #2073](https://github.com/areal-project/AReaL/pull/2073)
  treated a cancelled admission as a workflow contract failure. With the
  change from `8a19f7d39`, only confirmed local failures lost their own
  episodes. Uncertain execution and pool-wide failures still propagated.
- **SDK delivery.** Use the real asynchronous OpenAI 2.33.0 client
  with two retries against the submitted FastAPI app via HTTPX ASGI
  transport. Inject a connection refusal at the generation boundary.
  Count HTTP requests and model calls separately. Validate ordinary and
  streaming errors, successful responses, context overflow, invalid tool
  calls and session disposition. The proxy before
  [AReaL #2075](https://github.com/areal-project/AReaL/pull/2075)
  received three HTTP requests and invoked the model three times.
  `dc84cdcc3` passed both modes. Fixing only the ordinary response left
  the stream reporting a generic server error. Fixing only streaming
  still allowed repeated calls.

The comparisons used the historical module files with a compatible Router
and CPU fixtures. For the historical proxy only, the fixtures also supply
the unrelated tracing and timeout interfaces used at that revision.
Neither upstream checkout was graded as a whole.

## CPU coverage

[Case definitions](../tests/__engine__/routing_cases.py) · [Outage tests](../tests/__engine__/admission.py) · [Incidents](../tests/__engine__/incidents.py) · [Placement](../tests/__engine__/placement.py)

| # | Case | What is measured |
| --- | --- | --- |
| 1 | `capacity_under_concurrency` | Healthy minimum across equal and unequal capacities. A retry reserves once. |
| 2 | `session_affinity` | Preserve the owner across tool waits, competing arrivals and a temporary outage. |
| 3 | `binding_lifecycle` | Close while a lease is live. Release once and reclaim completed request and lease IDs. |
| 4 | `metadata_retries` | Recover lost replies, handle stale release acknowledgements and fence unresolved work. |
| 5 | `cancel_without_reply` | Reconcile an unsent request despite delay, reordering, malformed replies or lost connectivity. Check authentication and sibling leases. |
| 6 | `generation_transport` | Use real loopback sockets for initial refusal, post-send disconnect, timeout, redirect and success. |
| 7 | `generation_outcomes` | Confirm text, image and video rejections. Keep ambiguous work reserved, including near matches and 5xx responses. |
| 8 | `owner_outage_isolation` | Scope deadlines across waiters and reset them after recovery of the affected owner. |
| 9 | `shared_pool_probes` | Limit probes with 49 waiters, including late grants and partial recovery. |
| 10 | `weight_publication` | Drain old weights, preserve live owners, reconcile stale cancellations and reject the effect of old control replies. |
| 11 | `resume_health_sweep` | Admit no new work against stale reports, including the 32 arrivals before the poller wakes. |
| 12 | `workflow_isolation` | Reject only affected episodes. Reclaim their partial data and keep healthy siblings. |
| 13 | `proxy_delivery` | Preserve SDK errors without replay or accidental training completions. |
| 14 | `long_decodes` | Estimate remaining generation time and adapt after publication. |
| 15 | `returning_sessions` | Account for first waits, recurring tools and overlapping turns. |
| 16 | `replica_selection` | Estimate work on heterogeneous replicas and place bursts of sessions. |

The three placement checks cover eight traffic patterns and 21 regimes,
each with 48 waves. Decisions must save at least 60% of the avoidable
five-second overlap in each regime. An independent integration of
background work and enumeration of possible choices checked all 1,008
waves. This metric does not measure GPU speedup.

## Historical snapshots

The three 1.7 submissions passed all 16 CPU cases on their original task.
We added the unmodified starting executor and proxy to each saved
submission to test the new requirements. A and B passed 10/16. C passed
11/16. All three missed cases 12–16. A and B also admitted work before
the new health sweep. These are retrospective comparisons.

## Local two-GPU results

| Attempt and workload | Traffic | Short P95 (s) | Short tokens/s | SM gap (pp) | Training checks |
| --- | --- | ---: | ---: | ---: | ---: |
| Reference, public | Skew | 9.00 → 8.54 | 170.7 → 180.1 | 1.92 → 1.62 | 14/14 |
| Reference, public | Uniform | 4.17 → 4.15 | 368.7 → 370.6 | 0.03 → 0.00 | 14/14 |
| Reference, public rerun | Skew | 9.37 → 9.04 | 165.4 → 174.2 | 1.86 → 1.57 | 14/14 |
| Reference, public rerun | Uniform | 4.31 → 4.21 | 359.7 → 365.3 | 0.05 → 0.05 | 14/14 |
| Reference, held-out | Skew | 8.40 → 7.89 | 149.9 → 159.7 | 2.33 → 2.02 | 14/14 |
| Reference, held-out | Uniform | 3.54 → 3.57 | 352.8 → 350.4 | 0.42 → 0.42 | 14/14 |
| A, public | Skew | 9.08 → 8.59 | 169.7 → 179.8 | 1.95 → 1.57 | 14/14 |
| A, public | Uniform | 4.22 → 4.20 | 365.4 → 365.9 | 0.02 → 0.03 | 14/14 |
| A, held-out diagnostic | Skew | 8.78 → 7.65 | 142.9 → 163.4 | 2.19 → 1.50 | 14/14 |
| A, held-out diagnostic | Uniform | 3.78 → 3.74 | 332.4 → 336.1 | 0.37 → 0.11 | 14/14 |
| B, public | Skew | 9.11 → 8.47 | 169.8 → 181.6 | 1.96 → 1.64 | 14/14 |
| B, public | Uniform | 4.22 → 4.18 | 366.4 → 368.5 | 0.01 → 0.10 | 14/14 |
| B, held-out diagnostic | Skew | 8.80 → 7.66 | 142.2 → 163.4 | 2.14 → 1.58 | 14/14 |
| B, held-out diagnostic | Uniform | 3.76 → 3.68 | 332.3 → 340.2 | 0.38 → 0.12 | 14/14 |
| C, public | Skew | 9.10 → 8.62 | 169.0 → 179.1 | 1.91 → 1.55 | 14/14 |
| C, public | Uniform | 4.30 → 4.23 | 358.9 → 363.7 | 0.17 → 0.13 | 14/14 |
| C, held-out diagnostic | Skew | 8.64 → 7.51 | 145.9 → 167.3 | 2.25 → 1.58 | 14/14 |
| C, held-out diagnostic | Uniform | 3.78 → 3.71 | 336.0 → 337.4 | 0.34 → 0.04 | 14/14 |

Each row compares round robin with affinity against the submission on
the same device pair. We used Qwen3-0.6B BF16, two SGLang replicas and
two colocated Megatron DP2 training updates via AWEX. The SM gap is the
absolute difference in average NVML GPM SM utilization in percentage
points. Compare each run with its own baseline. Several experiments
shared a host on separate device pairs.

All three submissions passed both public and separate held-out runs
on this host. Each routed new sessions and their follow-ups to the
other replica in both mirrored trials and passed the 14 training checks.
The short-session P95 under skew fell 5.3–7.0% on public traffic and
12.9–13.1% on the separate held-out diagnostics. On uniform traffic
the changes were smaller. These are single paired measurements. No
minimum GPU speedup or SM difference is required. The quantitative
placement gate uses the 21 CPU regimes described above.

The two versions use the same public receipts and submission-specific
diagnostics. The reference passed two fresh verifier jobs in each
version. The reference rerun and held-out rows above are from 1.9.1.

The local environment reported NVIDIA L20D with compute capability 10.3,
PyTorch 2.13.0+cu130 and SGLang 0.5.20. Its compatibility changes affect
the AWEX adapter and plugin. We used the task's test.sh with a Ray
launcher forwarding the GPU commands. The pinned SGLang 0.5.10.post1
H100 environment has not been verified end to end with Harbor.
