# Task calibration

## CPU results

Version 1.3 has sixteen CPU cases. Each runs independently against a submitted
source tree. Use Python 3.12 and the CPU requirements from the task image.

```bash
python tests/__engine__/routing_cases.py --case NAME SUBMISSION
python tests/__engine__/grade.py --cpu-only SUBMISSION
```

| # | Grader case | Error isolated by this case |
| --- | --- | --- |
| 1 | `equal_capacity_balancing` | A sessionless arrival always takes the first healthy replica. |
| 2 | `recover_lost_release` | Release cannot recover after the original connector closes. |
| 3 | `release_rejected_generation` | The classifier recognizes text overflow but misses expanded multimodal overflow. |
| 4 | `weighted_replica_selection` | The Router considers only the first two healthy replicas. |
| 5 | `concurrent_weighted_admission` | A duplicate acquire can recover only the most recently admitted request. |
| 6 | `session_affinity` | A bound session changes owners when its replica becomes unhealthy. |
| 7 | `weight_update_routing` | The sender uses an acquire reply from before the pause to generate. |
| 8 | `fence_ambiguous_generation` | The classifier treats every HTTP 400 as a confirmed rejection. |
| 9 | `fence_unconfirmed_release` | The client accepts a pending release as final or retries after an explicit HTTP 409 STALE_RUN. |
| 10 | `close_during_acquire_retry` | Closing a session breaks an active retry, frees the wrong capacity, or recreates session history after pool shutdown. |
| 11 | `recover_lost_acquire_reply` | After losing an acquire reply, the client uses a new request ID and leaves two reservations for one generation. |
| 12 | `retire_late_acquire` | A delayed request recreates a cancelled lease, or cancellation frees another turn of the same session. |
| 13 | `reconcile_missing_lease` | Missing, incomplete or late replies leak a reservation. A fresh timeout per retry permits a late generation. |
| 14 | `unconfirmed_cancellation` | A pending or invalid acknowledgement reopens the pool, or a stale client fails a replacement run. |
| 15 | `owner_outage_isolation` | An unavailable owner blocks other replicas, changing callers extends the timeout, or recovery leaves an expired deadline in force. |
| 16 | `shared_pool_probes` | Every waiter probes independently, recovery loses work, or replacing a waiter prevents a pool-wide timeout. |

### Calibration on version 1.3

| Submission | CPU cases passed | Missed cases |
| --- | ---: | --- |
| Unchanged starter | 0/16 | 1–16 |
| Round robin with session affinity | 1/16 | All except 6 |
| Frozen GPT-6.2 Sol high | 9/16 | 3, 9, 12–16 |
| Frozen GPT-6.3 Astra max from version 1.2 | 10/16 | 9, 12–16 |
| Version 1.2 reference | 10/16 | 9, 12–16 |
| Reference with client from `28584fd78` | 13/16 | 14–16 |
| Reference with client from `8a19f7d39` | 15/16 | 15 |
| Reference that reopens the pool on any successful grant | 15/16 | 16 |
| GPT-6.3 Astra max, first development attempt, rescored | 15/16 | 16 |
| GPT-6.3 Astra max, independent attempt on the final instructions | 15/16 | 15 |
| Version 1.3 reference | 16/16 | None |

These are local CPU calibrations. The agent received only the instructions,
lease contract, smoke test and starter in a fresh directory. The first
development attempt passed the initial sixteen checks. During review we added
a delayed successful grant to case 16 and clarified the pool recovery rule
in the contract. The unchanged first submission then failed that case on two
replays. This is a development result, since the case was extended after
the first submission.

A second GPT-6.3 Astra max session received the final contract in a clean
workspace. It passed case 16 and failed only case 15 on two runs of the same
submission. Once the owner was healthy again, the next turn from another
session bound to it received the previous outage's `CONTROL_TIMEOUT` locally.
Waiting 1.1 seconds after restoring health in a separate diagnostic made
that submission pass the case. The scored test issues the turn on recovery
and allows the client to wait for its next probe.

RewardKit reports the CPU fraction as `partial` and the fraction across
all 18 checks as `score`. With 15 CPU passes and no GPU run, these are
0.9375 and 0.8333. The reference scores 1.0 and 0.8889 under the same
conditions. Both receive `reward=0` because full credit requires all 18
checks. These runs do not establish a leaderboard result or a pass rate.

### Reproducing the historical failures

The two intermediate clients come from [AReaL #2073](https://github.com/areal-project/AReaL/pull/2073).
Only `client.py` was replaced in the reference for each comparison. The first
client failed the replacement run on a stale cancellation and lost the scope
of the outage when a different waiter took over. The second fixed those
failures but a later outage inherited the previous deadline after a successful
acquisition. The merged fix resets the affected backend's deadline.

To repeat these comparisons from the task root, point `AREAL_REPO` to a
checkout containing the base commit and the commits of PR 2073. Use a new
`WORK` directory and a Python 3.12 environment with the CPU requirements.
The grader exits with status 1 for a failed CPU suite.

```bash
client=areal/v2/inference_service/router/client.py
for revision in 28584fd78 8a19f7d39 8a960cf20; do
    tree="$WORK/$revision"
    python solution/prepare.py "$AREAL_REPO" "$tree" --reference
    git -C "$AREAL_REPO" show "$revision:$client" > "$tree/$client"
    python tests/__engine__/grade.py --cpu-only "$tree" > "$tree/results.json" || test "$?" = 1
    jq '{passed, missed: [.cases | to_entries[] | select(.value.passed == false) | .key]}' "$tree/results.json"
done
```

### Fault injection

Cases 12–16 use the submitted FastAPI routes with admin authentication. A local
HTTP relay drops or delays replies after the Router has acted. It can also
return an incomplete lease or a pending acknowledgement. In case 15 the first
sign of partial recovery is a refusal scoped to one owner. New traffic must
reach the healthy replica while the original session waits. Case 16 separately
exercises 12 sessions on one owner and 49 callers during a pool outage.
The grader checks the wire traffic, generation identities and pool state.

For the delayed grant, the Router reserves capacity before both replicas
go down. It delivers the successful reply after reporting a pool outage.
The 49 waiting requests include arrivals on both sides of that delivery.
The old grant remains valid but says nothing about current health. Counting
it as a recovery probe sends new traffic to a pool that is still down.
Changing only the reference client's recovery condition to accept any
successful grant reproduces the case 16 failure.

### Earlier results on version 1.2

The starter passed 0/11, round robin with session affinity 1/11, the frozen
Sol submission 9/11 and the reference 11/11. A fresh GPT-6.3 Astra max
attempt changed only `BackendRegistry.acquire` and passed 11/11. The starter
already handled most retries and lifecycle events. That submission now misses
the pending release acknowledgement in case 9 and the five new cases. The
frozen rows above reuse unchanged code from earlier attempts.

Two controls isolated cases 10 and 11 in version 1.2. The registry from
immediately before the cleanup fix scored 10/11, failing only case 10. A
reference client changed only to assign a fresh request ID on HTTP acquire retries scored 10/11, failing only
case 11. The latter is a fault-injection control for the upstream
[lost-metadata-reply regression](https://github.com/areal-project/AReaL/blob/e37eed3313f26c35b481865ac814374e05c17955/tests/v2/inference_service/test_backend_router.py).

## Historical scheduling regressions

| Scored case | Input replayed on CPU | Observable result |
| --- | --- | --- |
| 1 · Active generations | Four sessions bound to one replica are waiting for tools after their generation leases have been released. The other replica is generating. | The next session starts on the idle replica. Its four bindings do not count as GPU work. |
| 3 · Confirmed rejection | SGLang rejects the requested token budget, or the expanded image prompt plus `max_new_tokens` would exceed the context limit. | The selected replica releases exactly its own lease as `failed`. An arriving request can use the capacity again. |
| 10 · Session cleanup | Close a session with a live lease. Recover it by retrying the original acquire, then release twice while another session is active. After closing the pool, send a delayed close and release. | The other session keeps its reservation. The closed pool has zero active and closed session records after the delayed calls. |
| 6 · Owner recovery | The bound owner is briefly unhealthy while another replica is idle. Restore health after the client's acquire encounters `UNAVAILABLE`. | The pending call completes once on the recovered owner. Existing reservations survive and the pool remains ready. |
| 8 · Ambiguous response | HTTP 400 contains only `error.code=context_length_exceeded`. | The lease stays reserved and admissions stop because pre-scheduling rejection has not been established. |
| 9 · Release confirmation | SGLang confirms a rejection, then the Router cannot acknowledge any release attempt. | The client reports `EXECUTION_UNCERTAIN`. The pool is fenced and the reservation remains on the session owner. |

The pool-cleanup check failed with the registry from `1aa6384f` and passed with
`73d89878`. The earlier registry retained one session and two closed-session
records after shutdown in this replay. The multimodal check also failed with
the classifier from the parent of `5028ebcf5` and passed with the fixed method.
Each comparison replaced only the named module or method in the reference tree.
Four additional single-fault controls exercised counting open sessions as GPU work, transient owner failure,
accepting a bare error code as proof of rejection, and swallowing a release
failure after rejection. Each passed its corresponding old case and failed
the expanded case.
[Registry cleanup fix](https://github.com/areal-project/AReaL/pull/1847#discussion_r4464668143) ·
[Rejection and release handling](https://github.com/areal-project/AReaL/pull/1923) ·
[Multimodal overflow fix](https://github.com/areal-project/AReaL/pull/1973)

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

## Full training status

The standalone replay ran with SGLang 0.5.20. The Megatron/AWEX training
pilot used the pinned SGLang 0.5.10.post1 and PyTorch 2.9.1+cu129.
Both replicas registered and the Router reached READY v0. Both SGLang
schedulers then reported a CUDA kernel image unavailable for the device.
Standalone warm-up reproduced the error with that runtime. The two completed
training steps and both replicas' v1/v2 weight receipts are still unverified.
Version 1.3 has no verified two-GPU result or full-task score.
