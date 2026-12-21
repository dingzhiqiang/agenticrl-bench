# AReaL Agentic GRPO scheduling · 2.0.1

[Problem](../instruction.md) · [Observable behavior and pass criteria](../environment/lease-contract.md) · [Reproduction](README.md)

## Results

| Source | Safety /5 | Returns /4 | Prediction /4 | Continuous /3 | CPU /16 | Missed CPU IDs | Verifier GPU /2 | Score | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Starter | 0 | 0 | 0 | 0 | 0 | 1–16 | Unrun | 0.0000 | 0 |
| Least outstanding with safety fixes | 5 | 0 | 0 | 0 | 5 | 6–16 | Unrun | 0.2778 | 0 |
| Reference | 5 | 4 | 4 | 3 | 16 | None | 2 | 1.0000 | 1 |
| A | 5 | 2 | 2 | 2 | 11 | 7, 9, 11, 13, 15 | 1 | 0.6667 | 0 |
| B | 5 | 0 | 1 | 2 | 8 | 6, 7, 8, 9, 10, 11, 13, 15 | 1 | 0.5000 | 0 |
| C | 5 | 2 | 0 | 2 | 9 | 7, 9, 10, 11, 12, 13, 16 | 1 | 0.5556 | 0 |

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

The three independent attempts scored 11, 8 and 9 CPU points, averaging
9.33/16. The target was around eight. All five safety groups passed on
each submission. Both CPU passes and the subsequent full run agreed
on every missed case. All three missed cases 7, 9, 11 and 13. In these
cases, ordering, competing bursts or changes across policy versions matter
even when recent request counts look similar.

| Attempt | Passed placement and continuous cases |
| --- | --- |
| A | First return, parallel turns, decode skew, replica drift, continuous arrivals and training steps |
| B | Replica drift, continuous arrivals and training steps |
| C | First return, parallel turns, continuous arrivals and synchronized returns |

### Change after the blind run

The frozen 2.0.0 test scored 10/16, 7/16 and 8/16 respectively. It required
the very first cancellation attempt to switch sockets after a malformed
route reply. All three attempts lost case 3 and were excluded from scored
GPU runs. This was stricter than the public recovery requirement.

In 2.0.1 the fault relay actually aborts cancellation on the affected
connection. A submission must retire the same request on a working
connection within the original budget, with at most three attempts and
no generation. Omitting cancellation, changing request identity and
taking a fourth attempt all failed negative controls. The three submissions
recovered, gaining one CPU point each. The starter, the earlier submissions
and the reference retained their CPU scores.

This is a rescore of the same three submissions. No participant saw the
failure reports. The participant materials, reference patch, score formula,
traffic and thresholds are unchanged. The verifier reran both GPU workloads
from the same source and public receipt. Separate diagnostic runs from
2.0.0 never entered the score.

### Stability and failure analysis

The most difficult fixed regimes gave the following fractions of
avoidable interference saved. A negative number means the choices
produced more overlap than uniform placement in that regime. Each
regime requires at least 60%.

| Regime | A | B | C |
| --- | ---: | ---: | ---: |
| 7 · Tool stages in a repeated order | −42.12% | −40.97% | −23.77% |
| 11 · Remaining work conditional on tool time | −1.09% | 35.54% | −1.79% |
| 13 · Service distribution after publication, basic epoch shift | −37.27% | −43.30% | −31.68% |

In case 9 a replay with additional logging showed A and B each put
two simultaneous new sessions on the same replica after an initial
capacity tie. The weight version was correct. C separated the arrivals
but saved only 14.00% of avoidable interference in the convoy regime.

For a separate sensitivity check we shifted every placement and
continuous stream seed by 10,000, 20,000, …, 60,000, preserving the
mix of one-slot and two-slot replicas. We held the five safety scores
fixed and used all six sets. These are six variations on the scheduling
workload, without any new model attempts or changes to official scoring.

| Source | CPU totals for six alternative sets | Cases with a different verdict from the fixed set |
| --- | --- | --- |
| Reference | 16, 16, 16, 16, 15, 16 | 15 |
| Least outstanding with safety fixes | 5, 5, 5, 5, 5, 5 | None |
| A | 11, 11, 11, 11, 11, 11 | None |
| B | 8, 8, 8, 8, 8, 7 | 12 |
| C | 10, 10, 10, 10, 10, 9 | 12, 15, 16 |

The largest change in the total was one point. Some decisions are close
to a boundary. For instance B's P95 ratio was 0.90018 in case 15 against
a 0.90 limit. On the fifth alternative set the reference's ratio in that
case was 0.90098. Keep the streams fixed when comparing submissions.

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
| Reference fresh public | 4.95 → 2.49 | -49.48% | 4 | -12.78% | 234.1 → 268.0 | 2.29 → 1.24 | -7.86% | +0.58% | Yes |
| Reference held-out | 5.18 → 4.41 | -10.30% | 4 | -10.03% | 235.4 → 264.3 | 1.87 → 1.23 | -5.61% | -0.40% | Yes |
| A public | 4.93 → 2.49 | -49.54% | 4 | -11.89% | 233.8 → 268.1 | 2.09 → 1.28 | -8.11% | -6.37% | Yes |
| A fresh public | 5.09 → 2.50 | -50.99% | 4 | -15.35% | 231.5 → 268.9 | 2.24 → 1.20 | -9.03% | -0.97% | Yes |
| A held-out | 5.09 → 4.69 | -5.70% | 3 | -3.42% | 245.7 → 252.8 | 1.86 → 1.42 | -3.92% | +0.20% | No |
| B public | 5.01 → 2.47 | -50.41% | 4 | -14.37% | 234.4 → 268.9 | 2.27 → 1.30 | -8.42% | -0.31% | Yes |
| B fresh public | 5.15 → 2.47 | -52.13% | 4 | -14.51% | 228.9 → 268.7 | 2.25 → 1.25 | -11.19% | -2.00% | Yes |
| B held-out | 5.18 → 4.86 | -3.69% | 2 | -2.19% | 236.9 → 244.6 | 1.82 → 1.32 | -4.00% | +2.35% | No |
| C public | 5.08 → 2.48 | -51.10% | 4 | -14.11% | 231.6 → 267.3 | 2.16 → 1.23 | -9.85% | +0.17% | Yes |
| C fresh public | 4.98 → 2.43 | -51.11% | 4 | -14.39% | 236.1 → 273.2 | 2.38 → 1.40 | -8.64% | -0.95% | Yes |
| C held-out | 5.18 → 4.80 | -5.98% | 3 | -1.39% | 241.9 → 248.9 | 1.68 → 1.32 | -1.46% | +6.46% | No |

Each row uses four fixed pairs. Ratios are medians of the four individual
candidate/baseline ratios. The baseline is least outstanding with affinity.
The absolute times are medians per arm, so dividing the displayed times
may differ slightly from the median of ratios. The resident column covers
the slower existing agent, and the uniform column covers two additional
control pairs. SM gap is the median absolute difference between the two
replicas' mean NVML GPM SM utilization in percentage points during a wave.
SM utilization and round robin are diagnostic. A row marked diagnostic
cannot add a verifier point.

### Repeated measurements

The first tool-return run is the original verifier measurement for the
reference and a diagnostic for A, B and C. Only the fresh verifier runs
count in 2.0.1. Numbers below are P95 reductions versus least outstanding.
A positive number means lower latency. Pair columns show percentages in
the original order. No pair was dropped.

| Source | Long decode, public → verifier | Tool return, first → verifier | Tool return, first pairs | Tool return, verifier pairs |
| --- | --- | --- | --- | --- |
| Reference | +50.87% (pass) → +49.48% (pass) | +8.91% (pass) → +10.30% (pass) | +34.1 / +8.8 / +9.1 / +4.9 | +34.5 / +11.7 / +8.9 / +3.5 |
| A | +49.54% (pass) → +50.99% (pass) | +10.12% (pass) → +5.70% (miss) | +8.3 / -7.9 / +13.3 / +11.9 | +7.5 / -6.6 / +12.1 / +3.9 |
| B | +50.41% (pass) → +52.13% (pass) | +5.12% (miss) → +3.69% (miss) | +6.1 / -6.9 / +12.3 / +4.1 | +8.7 / -4.1 / +12.1 / -1.4 |
| C | +51.10% (pass) → +51.11% (pass) | +5.80% (miss) → +5.98% (miss) | +13.3 / -6.9 / +8.4 / +3.2 | +14.2 / -8.8 / +7.8 / +4.1 |

We added a third run of the tool-return traffic for each submission
to check sensitivity near the threshold. These were two-GPU replays
without another training phase. They used the same runtime sources and
budgets. They cannot earn or replace a score.

| Replay only | P95 reduction | Pairs (%) | Wins | Wave change | Resident change | Uniform change | Performance criteria |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| A | +7.41% | +7.4 / +4.9 / +12.4 / +7.4 | 4 | -4.60% | -5.07% | +1.79% | Pass |
| B | +6.25% | +9.2 / -7.8 / +12.7 / +3.3 | 3 | -4.01% | -3.81% | -0.01% | Pass |
| C | +6.16% | +14.6 / -8.6 / +8.0 / +4.4 | 3 | -1.56% | -1.58% | -1.73% | Pass |

The reference passed every scored check. The three submissions improved
P95 by 51–52% on long decodes. In the scored tool-return replay A and C won
three pairs, but their median reductions fell short of 6%. B won two
pairs. All three met the time limits on residents, whole waves and
uniform traffic. All 14 training checks passed in every full run.

We compared session owners in the raw events to understand the variation.
C assigned all 40 new sessions across the four pairs to the same respective
replica roles (initially busy or initially free) in each of its three runs. Its least-outstanding baseline did too.
Yet the median reduction moved from 5.80% to 5.98% to 6.16%. Timing
variation alone can change the verdict this close to the boundary.
In A's fourth pair the seventh arrival went to the initially free replica in the first
run and the initially busy replica in the verifier. That pair's reduction moved from
11.92% to 3.93%. Here the replay also produced different routing decisions.

For context, the medians of the three block reductions were 7.41%
for A, 5.12% for B and 5.98% for C. All three passed the performance
criteria in the last, replay-only block. No additional GPU points
were assigned.

Treat the return point as sensitive to timing on this hardware. The
official scores use the predeclared four pairs. The diagnostics cannot
replace them. For a future release we recommend predeclaring multiple
independent four-pair blocks and checking their variance on the target
H100 image before accepting a threshold. This sample does not establish
that the three submissions consistently fail the return workload.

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
