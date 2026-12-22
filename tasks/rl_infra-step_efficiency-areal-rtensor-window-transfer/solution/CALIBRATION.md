# Calibration · RTensor vision delivery v3.1.0

[Task](../instruction.md) · [Contract](../environment/protocol.md) · [Golden](transport.patch) · [Reproduction](README.md)

| Submission | Transfer /5 | Training /3 | Combined /1 | Total | Score | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Golden (Oracle) | 5 | 3 | 1 | 9/9 | 1.0000 | 1 |
| Astra A | 2 | 3 | 0 | 5/9 | 0.5556 | 0 |
| Astra B | 2 | 2 | 0 | 4/9 | 0.4444 | 0 |
| Astra C | 2 | 2 | 0 | 4/9 | 0.4444 | 0 |
| Starter | 0 | 0 | 0 | 0/9 | 0.0000 | 0 |
| Transfer only | 5 | 0 | 0 | 5/9 | 0.5556 | 0 |
| Training only | 0 | 3 | 0 | 3/9 | 0.3333 | 0 |
| Previous Golden | 5 | 1 | 1 | 7/9 | 0.7778 | 0 |

Each of the nine scenarios earns one point when all its checks pass. RewardKit
reports the fraction passed as `score` and requires 9/9 for `reward`.
The smoke test carries no points. Each partial control replaces just one
starter module with the corresponding Golden module. Previous Golden
is the v3.0 solution run unchanged on v3.1. It failed history and
recovery after source eviction. For example, one 24 MiB history turn
used 216,493 control bytes and seven control operations. Limits are
16,384 bytes and five operations for this turn.

Three independent GPT-6.3 Astra max sessions received separate copies of
the v3.1 starter, instructions, contract and smoke test. They were instructed
to work locally in separate directories, without other attempts, the
Golden implementation, external sources or verifier feedback. Each
submitted once. The verifier restored two checksummed modules. We scored
the first run and repeated it twice unchanged to check stability.
The task, grader and reference patch were fixed before these sessions
started. All three were given the pinned Python interpreter for local
tests. The earlier pilot submissions are reported separately below.

The three fresh attempts passed 5/9, 4/9 and 4/9 scenarios (13/27,
48.1% overall). Each passed 29/34 individual checks, including all six
recurring CPU workloads. Each scenario requires every check in it.
Two of A's failures were in the same completion scenario. B and C had
a separate failure on a mixed container with ordinary tensors next
to image views. Even if that check were waived, both would score 5/9.

All three shared a blocked executor across the two transfer paths.
A stalled native read held up local delivery, and a delayed local
image open held up remote workers in the combined replay. These are
two directions of the same scheduling risk. Cancellation also waited
for the outstanding native read, and a retirement failure obscured
the original read error. The three runs of each submission produced
the same scores and failed checks.

## Scenario results

| ID | Scenario | Golden | Astra A | Astra B | Astra C |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `worker.export` | Pass | Pass | Pass | Pass |
| 2 | `actor.snapshot` | Pass | Pass | Pass | Pass |
| 3 | `actor.progress` | Pass | Fail | Fail | Fail |
| 4 | `actor.cancellation` | Pass | Fail | Fail | Fail |
| 5 | `actor.completion` | Pass | Fail | Fail | Fail |
| 6 | `training.history` | Pass | Pass | Fail | Fail |
| 7 | `training.delta` | Pass | Pass | Pass | Pass |
| 8 | `training.recovery` | Pass | Pass | Pass | Pass |
| 9 | `training.pipeline` | Pass | Fail | Fail | Fail |

The [verifier](../tests/__engine__/grade.py) runs 34 checks in fresh
interpreters. All pressure scenarios use the same resource limits. A
single systematic overrun can therefore affect several scenarios.

| ID | Incident and acceptance criteria |
| ---: | --- |
| 1 | [Worker export](../tests/__engine__/producer.py) handles awkward strides and partial windows, independent resource pools, failed setup, lost ACKs, eight-way release races and a slow registration close. |
| 2 | [Actor snapshot](../tests/__engine__/consumer.py) checks request order, duplicate independence, descriptors and expanded size. The [live worker](../tests/__engine__/live.py) replaces a shard between windows before serving a fresh request. |
| 3 | [Progress](../tests/__engine__/consumer.py) queues another worker behind retries and continuations. A local fetch must finish while an outstanding native read blocks with one thread in the default executor. |
| 4 | [Cancellation](../tests/__engine__/consumer.py) interleaves requests across workers. Check sibling cleanup, caller cancellation during a native read and admission while the read is outstanding. |
| 5 | [Completion](../tests/__engine__/consumer.py) covers busy retries, ACK loss, pre-post failure, corruption, uncertain completion and failure to retire a destination that could still receive data. |
| 6 | [Trajectory history](../tests/__engine__/pressure.py) compacts 12 padded trajectories, retains eight batches from a 24 MiB image, then evicts the source mapping. Check token isolation, crop aliases and node-local sharing. |
| 7 | [Image deltas](../tests/__engine__/pressure.py) change referenced pixels and skipped channels, rotate sources and edit 24 images with eight crops. [View checks](../tests/__engine__/vision.py) cover a broadcast view with 3.6 billion logical elements, NaN payloads, signed zero, tails and layout changes. |
| 8 | [Recovery](../tests/__engine__/vision.py) exercises disjoint and overlapping groups, incomplete mounts, unrelated files of equal size, source eviction, a corrupted receive and a valid follow-up update. |
| 9 | [Combined path](../tests/__engine__/vision.py) stalls the actor while it opens a local image while 15 simulated remote workers serve the actor. Verify duplicate independence, exact payloads and four-rank delivery. A [separate replay](../tests/__engine__/pressure.py) retains 12 trajectories across changes of source and adds six small tool observations to recurring turns. |

## Resource measurements

| Pressure workload | Max extra RssAnon per rank (MiB) | Max control bytes | Max operations |
| --- | ---: | ---: | ---: |
| pressure.history | 1.62 | 1,602 | 5 |
| pressure.sparse | 6.56 | 1,129 | 5 |
| pressure.many | 0.54 | 13,046 | 5 |
| pressure.branches | 0.58 | 1,301 | 5 |
| pressure.rollback | 1.00 | 1,724 | 5 |
| pressure.trajectories | 1.20 | 3,039 | 5 |

These are the highest observed values across all ranks in three Golden
evaluations. The verifier samples anonymous RSS above each warmed rank's
baseline. It inspects kernel file identities and offsets separately.
The limits are 12 MiB extra anonymous RSS per rank, 16 KiB aggregate
serialized control input per distribution and five control operations
per rank. Unchanged resident images allow two. See [measurement
details](README.md) for sampling limitations.

Each row below shows the Golden rank and evaluation with the highest
ratio of median CPU time to its local allowance. The six workloads have
different images and update patterns. The verifier measures 11 recurring
turns after warmup on four Gloo ranks. Each rank gets two local byte
copies plus 2 ms, or six copies plus 2 ms for the sparse workload.
The untimed checks include a write through NumPy that leaves PyTorch's
version counter unchanged. The old output must remain intact and the
next result must reflect that write.

| Workload | Median process CPU (ms) | Allowance (ms) | Fraction used |
| --- | ---: | ---: | ---: |
| pressure.history | 2.67 | 5.42 | 49.4% |
| pressure.sparse | 4.88 | 9.68 | 50.4% |
| pressure.many | 3.14 | 4.70 | 66.8% |
| pressure.branches | 2.85 | 3.87 | 73.7% |
| pressure.rollback | 4.38 | 4.98 | 87.8% |
| pressure.trajectories | 3.12 | 5.00 | 62.5% |

The live worker delivered 800,828 logical bytes in six windows of 272,412
total payload bytes. Two additional unscored Golden replays ran at larger
sizes. [Worker replay](replay_large.py) reconstructed 512 MiB from 320 MiB,
rejected a stale continuation and fetched a fresh batch.
[Actor replay](replay_actor.py) served a 64 MiB BF16 image to four ranks on
two simulated nodes. The current output occupied two image mappings
totaling 128 MiB. Initial delivery, changing one pixel and changing only
the source rank sent 64 MiB, 4 KiB and zero image bytes respectively.

## Fault injection and prior versions

Each of 34 separate faulty edits to the Golden answer failed its targeted
check. Examples include losing a slot on failed setup, reusing a destination
while a read may still be active, deep-copying images during compaction,
broadcasting every block digest, materializing sparse inputs, using a
single cache for multiple groups and publishing a damaged batch. These
diagnostic runs carry no points.

The first pilot covered transfer alone. Its initial scores of 15, 13 and
13 out of 16 reflected two verifier mistakes. The test treated a losing
expiry callback as an ACK and created scripted local files with the wrong
permissions. After correction, all three original submissions passed 16/16.
[Version 1](https://github.com/dingzhiqiang/agenticrl-bench/blob/3eb923aee50c33332f577fc06e1182c448e59a05/tasks/rl_infra-step_efficiency-areal-rtensor-window-transfer/solution/CALIBRATION.md)
added the Gloo path. All three fresh attempts passed 13/13.

Version 2 added trajectory compaction, contention and retained batches.
The three first runs scored 7, 9 and 7 out of 11. We corrected ambiguous
zero-byte descriptors, allowed safe late acknowledgements and shutdown
errors, and removed a directory cleanup race across groups. The same
solutions then scored 9, 11 and 9 out of 11.

Version 3.0 added recurring CPU limits. Three pilot submissions earned
2/11, 8/11 and 8/11. The mount check had rejected safe implementations
that sent bytes before a follower reported an error. We removed that
ordering assumption and retained the collective abort, cleanup and
recovery checks. Rechecking the mount case gave adjusted totals of
2/11, 9/11 and 9/11. The first submission had also used an optional
package outside the benchmark runtime and fell back to a slower path.

Version 3.1 keeps the same public task and groups the 34 checks into
nine workflows. Cancellation and uncertain completion have distinct
outcomes. Compaction and retained history share one result, as do
sparse crops and block deltas, and subgroup isolation and rollback.
The combined test now exercises progress in the opposite direction from
the actor test. Both can fail when transport modes share a blocked
executor. The pressure replays add source eviction, larger token
metadata and multi-trajectory updates. Replaying the three pilot
submissions gave 2/9, 5/9 and 5/9. The three sessions at the top of
this report were launched after these changes.

## Environment

Linux, Python 3.12, CPU PyTorch 2.4.0, NumPy 1.26.4, aiohttp 3.11.12
and RewardKit 0.2.3. The verifier ran as an unprivileged account on a
shared host. Configuration and preflight were checked with Harbor 0.23.0.
The Docker images and a hosted Harbor job remain unverified. HTTP, Linux
shared memory and Gloo ran locally with separate processes. Native RDMA
completion was simulated. These results do not measure cluster bandwidth,
GPU utilization or training step speedup.
