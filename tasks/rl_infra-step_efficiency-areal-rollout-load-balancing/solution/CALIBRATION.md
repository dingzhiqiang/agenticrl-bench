# AReaL Agentic GRPO scheduling · 2.0.0

[Problem](../instruction.md) · [Observable behavior and pass criteria](../environment/lease-contract.md) · [Reproduction](README.md)

## Results

| Source | Safety /5 | Returns /4 | Prediction /4 | Continuous /3 | CPU /16 | Missed CPU IDs | Verifier GPU /2 | Score | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Starter | 0 | 0 | 0 | 0 | 0 | 1–16 | Unrun | 0.0000 | 0 |
| Least outstanding with safety fixes | 5 | 0 | 0 | 0 | 5 | 6–16 | Unrun | 0.2778 | 0 |
| Reference | 5 | 4 | 4 | 3 | 16 | None | 2 | 1.0000 | 1 |
| A | 4 | 2 | 2 | 2 | 10 | 3, 7, 9, 11, 13, 15 | 0 | 0.5556 | 0 |
| B | 4 | 0 | 1 | 2 | 7 | 3, 6, 7, 8, 9, 10, 11, 13, 15 | 0 | 0.3889 | 0 |
| C | 4 | 2 | 0 | 2 | 8 | 3, 7, 9, 10, 11, 12, 13, 16 | 0 | 0.4444 | 0 |

The 16 CPU points consist of five safety groups, eight placement cases
and three continuous simulations. The safety groups contain 13 separately
executed incident checks. There is no partial credit within a group. After
those five groups and a valid public run, the verifier runs two fresh
workloads. Each has one point for meeting its performance and correctness
requirements. The other 11 CPU checks need not all pass to measure those
points. RewardKit reports CPU passes divided by 16 as `partial`, total
passes divided by 18 as `score` and 1 only for all 18 as `reward`.

We froze the task and ran three independent GPT-6.3 Astra max sessions.
Each had the same starter, instructions, service contract and CPU tools.
The sessions received no reference, tests, scores or other attempts.
The organizer ran the public GPU command on their final files without
allowing subsequent edits. This approximates the CPU development portion
of an agent trial. In Harbor the participant also has GPU access.
This sample measures three single attempts. It cannot establish pass@8.

The frozen run recorded 10, 7 and 8 CPU passes. All three lost the
dispatch point because an assertion required a new socket on the very
first cancellation attempt, even after a malformed but otherwise
successful HTTP response. The public requirements allow recovery on a
working connection within the retry budget. This assertion overstated
the difficulty and prevented all three submissions from receiving GPU
points. We ran both workloads for diagnosis. See the separately recorded
2.0.1 rescore for the corrected behavior.

All three missed tool phases, return bursts, residual service and
changes after weight publication. The same submissions passed all
workflow and SDK incidents. Passing the latter alone offers little
evidence of scheduling quality.

## What each CPU point checks

[Grouping](../tests/__engine__/groups.py) · [Scenarios](../tests/__engine__/routing_cases.py) · [Placement](../tests/__engine__/placement.py) · [Service simulation](../tests/__engine__/continuous.py)

| ID | Case | Requirements |
| --- | --- | --- |
| 1 | capacity_under_concurrency | Cold placement, weighted capacity, simultaneous arrivals and duplicate reservations. |
| 2 | session_lifetime | Keep the same owner through outages and tool use. Close safely during retries and reclaim completed IDs. |
| 3 | dispatch_safety | Recover lost replies under a deadline and attempt limit. Reconcile cancelled requests, route once, classify rejection, transport and execution failures. |
| 4 | publication_and_recovery | Scope outages and probes, drain before publication, retire late grants and obtain fresh health reports on resume. |
| 5 | agent_boundaries | Preserve healthy episodes, reclaim failed shards, expose fatal errors, and prevent SDK replay in ordinary and streaming chat. |
| 6 | first_return | Estimate the cost of waiting agents without a previous round trip. |
| 7 | tool_phases | Repeated tool sequences with different phases, jitter and interruptions. |
| 8 | parallel_turns | Overlapping requests per agent, out-of-order completion, cancelled siblings and retries. |
| 9 | return_burst | Several sessions return together on a lightly loaded replica. Also place simultaneous new calls under heterogeneous load. |
| 10 | decode_skew | Heavy tails and unequal counts. The replica with fewer active leases may have more work. |
| 11 | residual_service | Different actual time left for running requests, including traces with identical marginal timings. |
| 12 | replica_drift | Service populations differ and change after periods of inactivity. |
| 13 | new_policy_version | Histories change at a publication boundary. Existing owners persist. |
| 14 | continuous_arrivals | Long resident generations compete with a stream of short trajectories. |
| 15 | synchronized_returns | Returning tool calls and new arrivals contend for the same slots. |
| 16 | training_steps | Alternating workloads, changing service times, a transient outage and multiple weight versions. |

In cases 6–13 each regime uses 48 waves. The decision sees only past
events at the registry's monotonic time. The verifier integrates the
actual subsequent five-second overlap. Each regime must save 60% of
the avoidable interference. The latter three cases use a FIFO queue per
replica with one service slot per capacity unit. Each completion releases
its lease before starting a tool delay. A slower response delays its own
future turns and changes the queues observed by subsequent arrivals.
Six streams of 12 waves per case use the same arrivals and budgets for
the submission and for least outstanding. The simulated clock and
generated request IDs are independent.

## Paired GPU measurements

| Run | P95 (s) | P95 change | Wins | Wave change | Tokens/s | SM gap (pp) | Resident change | Uniform wave change | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference public | 5.07 → 2.47 | -50.87% | 4 | -14.64% | 229.7 → 266.9 | 2.25 → 1.23 | -9.00% | -6.24% | Yes |
| Reference fresh public | 5.00 → 2.49 | -49.97% | 4 | -12.87% | 231.8 → 265.5 | 2.20 → 1.20 | -9.09% | +0.45% | Yes |
| Reference held-out | 5.19 → 4.40 | -8.91% | 4 | -6.86% | 242.4 → 264.9 | 1.88 → 1.21 | -5.05% | +0.01% | Yes |
| A public | 4.93 → 2.49 | -49.54% | 4 | -11.89% | 233.8 → 268.1 | 2.09 → 1.28 | -8.11% | -6.37% | Yes |
| A held-out diagnostic | 5.40 → 4.85 | -10.12% | 3 | -3.62% | 232.7 → 241.5 | 1.82 → 1.06 | -3.71% | -1.05% | Yes |
| B public | 5.01 → 2.47 | -50.41% | 4 | -14.37% | 234.4 → 268.9 | 2.27 → 1.30 | -8.42% | -0.31% | Yes |
| B held-out diagnostic | 5.10 → 4.80 | -5.12% | 3 | -2.27% | 238.3 → 246.4 | 1.81 → 1.31 | -2.54% | +1.23% | No |
| C public | 5.08 → 2.48 | -51.10% | 4 | -14.11% | 231.6 → 267.3 | 2.16 → 1.23 | -9.85% | +0.17% | Yes |
| C held-out diagnostic | 5.05 → 4.70 | -5.80% | 3 | -2.86% | 247.1 → 254.8 | 1.85 → 1.34 | -2.76% | -7.12% | No |

Each row uses four fixed pairs. Ratios are medians of the four individual
candidate/baseline ratios. The baseline is least outstanding with affinity.
The absolute times are medians per arm, so dividing the displayed times
may differ slightly from the median of ratios. The resident column covers
the slower existing agent, and the uniform column covers two additional
control pairs. SM gap is the median absolute difference between the two
replicas' mean NVML GPM SM utilization in percentage points during a wave.
SM utilization and round robin are diagnostic. A row marked diagnostic
cannot add a verifier point.

All three public runs improved long-decode P95 by about half.
In the diagnostic run with returning agents, each submission won three
pairs. A reduced median P95 by 10.12%, B by 5.12% and C by 5.80%.
Only A met the 6% requirement. No diagnostic result entered the score.
The reference won four pairs in both verifier workloads and passed the
training checks. The large gain on long decodes does not by itself show
that a policy can anticipate returns.

### Origin of the traffic

The source was one historical Arena agent run. Its non-auxiliary proxy
records covered 19,860 calls across 1,913 sessions and 17,947 inter-call
intervals. The median session had nine calls. The median gap between
the end of one call and the next start was 1.12 seconds, with a 192.16 s
P95. This includes time spent outside the proxy, not necessarily all
tool execution. Among 2,166 calls with matched generation lengths,
the median and P95 were 221 and 3,504 tokens. These are observations
from one workload.

We selected consecutive call windows and retained quantized lengths and
gaps only. Divide output length by eight, round and clamp to 16–416
tokens. Multiply the gap in seconds by 12, round and clamp to 4–90
ticks. One tick is the median wall time per token across three concurrent
two-replica calibration decodes of 96 tokens. The first call has no
preceding tool delay. No prompts, answers, task identifiers, session
identifiers or absolute timestamps are included.

These are controlled stress scenarios. We selected heavy decodes,
short jobs and sessions that switch from a short reply to a long reply.
The burst order and initial owner imbalance are constructed. There are
two resident sessions and nine or ten new agents. The verifier mirrors
the busy device and rotates the short-session budgets. The return workload
starts a shared tool batch once both first turns finish. This fixes the
arrival phase even if one replica is slightly faster.

Each agent makes three real SGLang generations using Qwen3-0.6B BF16,
greedy decoding and a fixed token budget. A deterministic arithmetic
tool and the previous reply excerpt extend the prompt. Its wait is
simulated. With 9 or 10 new agents per wave, nearest-rank P95 is the
slowest new agent. The timer includes intentional tool waits, queueing,
generation and session close. Measurements start at scheduled arrival,
so delaying admission cannot shorten the metric. Every measured policy
has the same per-turn budgets. Each workload also runs one round-robin
wave. The two GSM8K training updates run separately on the same GPUs.
They check Megatron DP2, both SGLang replicas, AWEX publication, an old
grant received after pause, generation on the new weights and clean drain.
The replay timings do not establish a full GRPO training-step speedup.

### Calibration before the three attempts

The previous three submissions, evaluated unchanged, scored 7, 7 and
8 CPU points. The starter scored 0. A reference with just least
outstanding for placement and all correctness fixes scored 5. None of
these historical controls was counted as a new Astra attempt.

The first candidate policy improved skewed traffic but increased uniform
wall time by 16–18%. We retained the uniform guard. A later calibration
exposed arrival races at the end of the residents' first generation.
The final return scenario uses a common tool-entry event. The calibrated
reference achieved 9.4% and 8.4% median tail reduction in two independent
runs. The corresponding self-comparison of least outstanding changed
P95 by 0.4%. The public long-decode self-comparison changed P95 by 0.9%.
The frozen thresholds require 8% for long decodes and 6% for returns,
three wins in four paired waves and the published resident and wall-time
guards. These thresholds have only been exercised on the local stack.

The local runner used a single machine and isolated two-device jobs.
The runtime reported NVIDIA L20D (SM 10.3), PyTorch 2.13.0+cu130,
SGLang 0.5.20 and compatibility changes in the AWEX adapter and plugin.
The local Ray bridge forwarded the GPU commands from the task verifier.
Some jobs shared the host on disjoint device pairs. We validated Harbor
configuration generation. The pinned H100 and SGLang 0.5.10.post1 images
still need an end-to-end Harbor run.
